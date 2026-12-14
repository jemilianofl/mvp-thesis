"""
Módulo 08a: pérdida forestal anual de Hansen et al. (Global Forest Change) por celda de la malla.

Sirve como referencia independiente para evaluar el modelo (experimento E3). No usa Google Earth
Engine: descarga los mosaicos públicos de 10° x 10° directamente del bucket de Google Cloud
Storage (unos 190 MB de "lossyear" y otro tanto de "treecover2000" para la península) y calcula,
para cada celda y año, la superficie perdida.

Salidas: Datos/01_Crudos/hansen_poligonos.csv (pérdida por año dentro de cada polígono de campo) y
Datos/01_Crudos/hansen_celdas.parquet con una fila por celda y año:
  ID_POLIGONO, ANIO, PERDIDA_HA, PERDIDA_PCT_CELDA, BOSQUE2000_HA, AREA_CELDA_HA
  * Sólo cuenta como bosque el píxel con cobertura arbórea en 2000 >= UMBRAL_DOSEL (30 %, el
    criterio habitual de Hansen y de Global Forest Watch).
  * PERDIDA_PCT_CELDA = PERDIDA_HA / AREA_CELDA_HA * 100 (el umbral tau del diseño experimental).

Uso (desde Codigo_v2/):
  python 08a_hansen_celdas.py                 # descarga lo que falte y calcula
  python 08a_hansen_celdas.py --version GFC-2024-v1.12
Si la descarga falla (p. ej. un proxy con certificado propio), copia los .tif a
Datos/01_Crudos/hansen/ desde otra red; el script los reutiliza.
"""
import argparse
import math
import os
import urllib.request

import geopandas as gpd
import numpy as np
import pandas as pd

import config

VERSION_DEF = "GFC-2025-v1.13"     # pérdida hasta 2025
URL = "https://storage.googleapis.com/earthenginepartners-hansen/{v}/Hansen_{v}_{capa}_{t}.tif"
TILES = ["30N_100W", "30N_090W", "20N_100W", "20N_090W"]   # esquina superior izquierda de cada mosaico
UMBRAL_DOSEL = 30
DIR_HANSEN = os.path.join(config.DIR_DATOS, "01_Crudos", "hansen")
RUTA_SALIDA = os.path.join(config.DIR_DATOS, "01_Crudos", "hansen_celdas.parquet")
FILAS_BLOQUE = 2000
R_TIERRA = 6371007.2


def descargar(version):
    os.makedirs(DIR_HANSEN, exist_ok=True)
    rutas = {}
    for t in TILES:
        for capa in ["lossyear", "treecover2000"]:
            destino = os.path.join(DIR_HANSEN, f"Hansen_{version}_{capa}_{t}.tif")
            if not os.path.exists(destino):
                url = URL.format(v=version, capa=capa, t=t)
                print(f"   descargando {os.path.basename(destino)} ...", flush=True)
                tmp = destino + ".parcial"
                urllib.request.urlretrieve(url, tmp)
                os.replace(tmp, destino)
            rutas[(t, capa)] = destino
    return rutas


def area_pixel_m2(lat, dlat, dlon):
    """Área de un píxel geográfico centrado en `lat` (vector)."""
    return (R_TIERRA ** 2) * math.radians(dlon) * np.abs(
        np.sin(np.radians(lat + dlat / 2)) - np.sin(np.radians(lat - dlat / 2)))


def procesar(version):
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window, from_bounds

    malla = gpd.read_file(config.RUTA_MALLA).to_crs(4326)
    malla["ID_POLIGONO"] = malla["ID_POLIGONO"].astype(str)
    malla = malla.reset_index(drop=True)
    n = len(malla)
    formas = [(g, i + 1) for i, g in enumerate(malla.geometry)]   # 0 = fuera de la malla
    x0, y0, x1, y1 = malla.total_bounds
    rutas = descargar(version)
    perdida = np.zeros((n + 1) * 26)        # índice celda*26 + año (0 = sin pérdida, 1..25 = 2001..2025)
    bosque = np.zeros(n + 1)
    area = np.zeros(n + 1)
    for t in TILES:
        with rasterio.open(rutas[(t, "lossyear")]) as fl, rasterio.open(rutas[(t, "treecover2000")]) as ft:
            b = fl.bounds
            if b.right <= x0 or b.left >= x1 or b.top <= y0 or b.bottom >= y1:
                continue
            w = from_bounds(max(x0, b.left), max(y0, b.bottom), min(x1, b.right), min(y1, b.top), fl.transform)
            w = w.round_offsets().round_lengths()
            dlon, dlat = fl.transform.a, -fl.transform.e
            print(f"   {t}: ventana de {w.width:,} x {w.height:,} píxeles", flush=True)
            for f0 in range(0, int(w.height), FILAS_BLOQUE):
                alto = int(min(FILAS_BLOQUE, w.height - f0))
                win = Window(w.col_off, w.row_off + f0, w.width, alto)
                tr = fl.window_transform(win)
                idx = rasterize(formas, out_shape=(alto, int(w.width)), transform=tr, fill=0, dtype="int32")
                if not idx.any():
                    continue
                ly = fl.read(1, window=win).astype("int32")
                tc = ft.read(1, window=win)
                lat = tr.f - dlat * (np.arange(alto) + 0.5)
                ap = np.broadcast_to(area_pixel_m2(lat, dlat, dlon)[:, None], idx.shape)
                dentro = idx > 0
                es_bosque = dentro & (tc >= UMBRAL_DOSEL)
                area += np.bincount(idx[dentro], weights=ap[dentro], minlength=n + 1)
                bosque += np.bincount(idx[es_bosque], weights=ap[es_bosque], minlength=n + 1)
                ly = np.clip(ly, 0, 25)
                perdida += np.bincount(idx[es_bosque] * 26 + ly[es_bosque], weights=ap[es_bosque],
                                       minlength=(n + 1) * 26)
    perdida = perdida.reshape(n + 1, 26)[1:, 1:] / 1e4    # ha, años 2001..2025
    area_ha, bosque_ha = area[1:] / 1e4, bosque[1:] / 1e4
    anios = np.arange(2001, 2026)
    df = pd.DataFrame({
        "ID_POLIGONO": np.repeat(malla["ID_POLIGONO"].values, len(anios)),
        "ANIO": np.tile(anios, n),
        "PERDIDA_HA": perdida.ravel(),
        "BOSQUE2000_HA": np.repeat(bosque_ha, len(anios)),
        "AREA_CELDA_HA": np.repeat(area_ha, len(anios)),
    })
    df["PERDIDA_PCT_CELDA"] = np.where(df["AREA_CELDA_HA"] > 0, 100 * df["PERDIDA_HA"] / df["AREA_CELDA_HA"], np.nan)
    ultimo = int(version.split("-")[1])
    df = df[df["ANIO"] <= ultimo].reset_index(drop=True)
    df.attrs["version"] = version
    df.to_parquet(RUTA_SALIDA, index=False)
    tot = df.groupby("ANIO")["PERDIDA_HA"].sum()
    print(f"Guardado {RUTA_SALIDA}: {df['ID_POLIGONO'].nunique():,} celdas, años {df['ANIO'].min()}-{df['ANIO'].max()}")
    print("Pérdida total en la malla (ha):")
    print(tot.round(0).astype(int).to_string())
    return df


def poligonos(version):
    """Pérdida anual de Hansen dentro de cada polígono de verificación en campo.

    Da una fecha (año) de remoción independiente del modelo para cada sitio:
    ANIO_PRINCIPAL = año posterior a la referencia con más pérdida dentro del polígono."""
    import importlib.util
    import rasterio
    from rasterio.mask import mask
    spec = importlib.util.spec_from_file_location("m07", os.path.join(config.DIR_BASE, "07_figuras_validacion.py"))
    m07 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m07)
    sitios = m07.cargar_sitios()
    rutas = descargar(version)
    filas = []
    for _, st in sitios.iterrows():
        p = st.geometry.representative_point()
        t = ("30N" if p.y >= 20 else "20N") + "_" + ("090W" if p.x >= -90 else "100W")
        capas = {}
        for capa in ["lossyear", "treecover2000"]:
            with rasterio.open(rutas[(t, capa)]) as f:
                a, tr = mask(f, [st.geometry], crop=True, filled=True, nodata=255)
                capas[capa] = a[0].astype(int)
        ly, tc = capas["lossyear"], capas["treecover2000"]
        v = ly != 255
        lat = tr.f + tr.e * (np.arange(ly.shape[0]) + 0.5)
        ap_ = np.broadcast_to(area_pixel_m2(lat, -tr.e, tr.a)[:, None], ly.shape) / 1e4
        fila = {"archivo": st["archivo"], "SITIO": st["SITIO"], "AREA_HA": round(st["AREA_HA"], 2),
                "DOSEL2000_MEDIANA": float(np.median(tc[v])) if v.any() else np.nan}
        por_anio = {2000 + k: float(ap_[v & (ly == k)].sum()) for k in range(1, 26)}
        for a_, ha in por_anio.items():
            fila[f"PERDIDA_{a_}"] = round(ha, 3)
        recientes = {a_: ha for a_, ha in por_anio.items() if a_ > int(config.REFERENCIA_FIN[:4])}
        total = sum(recientes.values())
        fila["PERDIDA_POST_REF_HA"] = round(total, 2)
        fila["PERDIDA_POST_REF_PCT"] = round(100 * total / st["AREA_HA"], 1) if st["AREA_HA"] else np.nan
        fila["ANIO_PRINCIPAL"] = max(recientes, key=recientes.get) if total > 0 else np.nan
        filas.append(fila)
    df = pd.DataFrame(filas)
    ruta = os.path.join(config.DIR_DATOS, "01_Crudos", "hansen_poligonos.csv")
    df.to_csv(ruta, index=False, encoding="utf-8-sig")
    print(f"Guardado {ruta}")
    print(df[["SITIO", "AREA_HA", "PERDIDA_POST_REF_PCT", "ANIO_PRINCIPAL"]].to_string(index=False))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=VERSION_DEF)
    ap.add_argument("--solo-poligonos", action="store_true")
    a = ap.parse_args()
    if not a.solo_poligonos:
        procesar(a.version)
    poligonos(a.version)
