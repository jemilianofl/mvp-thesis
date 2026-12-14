"""
Módulo 07: figuras de validación con los polígonos de verificación en campo.

Para cada sitio de control (Datos/01_Crudos/poligonos_maestros.geojson, agrupado por archivo
de origen) genera:
  * Imagen ANTES y DESPUÉS en color verdadero (Sentinel-2 desde 2017, Landsat antes) con el
    contorno del polígono de campo y de las celdas de la malla que lo tocan.
  * Mapa de cambio de NDVI (después - antes).
  * Serie del modelo en esas celdas: NDVI observado, NDVI esperado (línea base), probabilidad
    de la LSTM y observaciones anómalas, con la fecha de cambio y las ventanas de las imágenes.
  * Una tabla resumen (validacion_poligonos.csv) con NDVI antes/después dentro del polígono,
    fecha en que el modelo detecta el cambio y si hubo alerta.

Fecha de cambio de cada sitio:
  1. Si existe Datos/01_Crudos/fechas_remocion.csv (columnas: archivo, fecha) se usa esa fecha
     de campo. Si no, y Hansen registra pérdida en el polígono (hansen_poligonos.csv, de
     08a_hansen_celdas.py), las imágenes comparan la temporada seca anterior y posterior a ese año
     y se reporta si el cambio local del modelo coincide con él.
  2. Si no, la primera fecha después de la referencia con una caída LOCAL sostenida de NDVI:
     anomalía del sitio menos la anomalía mediana de toda la península ese día, para que una
     sequía regional (p. ej. primavera de 2020 o de 2024) no cuente como cambio del sitio.
     La primera alerta de la LSTM también se reporta, junto con el % de la península que
     estaba en alerta esa fecha.
  3. Si el modelo nunca alerta, se compara la temporada seca del periodo de referencia
     (ene-may 2018) contra la temporada seca más reciente.

Las imágenes se piden a Google Earth Engine como miniaturas (sólo el recuadro del sitio,
unos cientos de KB por imagen); no se exporta nada a Drive.

Uso (desde Codigo_v2/, después de correr el modelo):
  python 07_figuras_validacion.py                       # todos los sitios
  python 07_figuras_validacion.py --sitio bacalar       # sólo sitios cuyo nombre contenga "bacalar"
  python 07_figuras_validacion.py --sin-imagenes        # sólo series y tabla (no usa GEE)
"""
import argparse
import io
import json
import os
import re
import warnings

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

warnings.filterwarnings("ignore")

RUTA_POLIGONOS = os.path.join(config.DIR_DATOS, "01_Crudos", "poligonos_maestros.geojson")
RUTA_FECHAS = os.path.join(config.DIR_DATOS, "01_Crudos", "fechas_remocion.csv")
RUTA_HANSEN_POL = os.path.join(config.DIR_DATOS, "01_Crudos", "hansen_poligonos.csv")   # de 08a_hansen_celdas.py
PCT_MIN_HANSEN = 20.0    # % del polígono perdido después de la referencia para usar el año de Hansen
SALIDA_DEF = os.path.abspath(os.path.join(config.DIR_BASE, "..", "figuras_tesis", "validacion"))
CRS_AREA = 6372
UMBRAL_LOCAL = 0.05   # caída sostenida de NDVI del sitio respecto al resto de la península


# ------------------------------------------------------------------ datos
def _solo_poligonos(geom):
    """Geometría 2D, válida y sólo con partes poligonales.

    Los KML/KMZ traen altura (x, y, z) y a veces puntos o líneas; Earth Engine rechaza esas
    geometrías con "Invalid GeoJSON geometry"."""
    from shapely import force_2d, make_valid
    from shapely.geometry import MultiPolygon, Polygon
    if geom is None or geom.is_empty:
        return geom
    geom = make_valid(force_2d(geom))
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    partes = [g for g in getattr(geom, "geoms", []) if isinstance(g, (Polygon, MultiPolygon))]
    if not partes:
        return Polygon()
    from shapely.ops import unary_union
    return unary_union(partes)


def cargar_sitios():
    g = gpd.read_file(RUTA_POLIGONOS).to_crs(4326)
    g["geometry"] = [_solo_poligonos(x) for x in g.geometry]
    g = g[~g.geometry.is_empty & g.geometry.notna()]
    g["archivo"] = g["archivo"].fillna("sin_archivo").astype(str)
    g["origen"] = g["origen"].fillna("").astype(str)
    sitios = g.dissolve(by=["origen", "archivo"]).reset_index()[["origen", "archivo", "geometry"]]
    sitios["geometry"] = [_solo_poligonos(x) for x in sitios.geometry]
    sitios["SITIO"] = [re.sub(r"[^\w]+", "_", os.path.splitext(a)[0]).strip("_") for a in sitios["archivo"]]
    sitios["AREA_HA"] = sitios.to_crs(CRS_AREA).area / 1e4
    if os.path.exists(RUTA_FECHAS):
        f = pd.read_csv(RUTA_FECHAS, parse_dates=["fecha"])
        sitios = sitios.merge(f.rename(columns={"fecha": "FECHA_CAMPO"})[["archivo", "FECHA_CAMPO"]], on="archivo", how="left")
    else:
        sitios["FECHA_CAMPO"] = pd.NaT
    if os.path.exists(RUTA_HANSEN_POL):
        h = pd.read_csv(RUTA_HANSEN_POL, encoding="utf-8-sig")[["archivo", "ANIO_PRINCIPAL", "PERDIDA_POST_REF_PCT"]]
        sitios = sitios.merge(h.rename(columns={"ANIO_PRINCIPAL": "HANSEN_ANIO", "PERDIDA_POST_REF_PCT": "HANSEN_PCT"}),
                              on="archivo", how="left")
        sitios.loc[sitios["HANSEN_PCT"] < PCT_MIN_HANSEN, "HANSEN_ANIO"] = np.nan
    else:
        sitios["HANSEN_ANIO"], sitios["HANSEN_PCT"] = np.nan, np.nan
    return sitios


def cargar_modelo():
    ruta = os.path.join(config.DIR_INFERENCIA, "riesgo_observaciones.parquet")
    if not os.path.exists(ruta):
        raise SystemExit(f"No existe {ruta}: corre primero el modelo (orquestador_global.py local).")
    cols = ["ID_POLIGONO", "FECHA", "NDVI", "NDVI_ESPERADO", "ANOM_NDVI", "PROBABILIDAD_COLAPSO", "CONSENSO"]
    obs = pd.read_parquet(ruta, columns=cols)
    obs["ID_POLIGONO"] = obs["ID_POLIGONO"].astype(str)
    obs["FECHA"] = pd.to_datetime(obs["FECHA"])
    malla = gpd.read_file(config.RUTA_MALLA).to_crs(4326)
    malla["ID_POLIGONO"] = malla["ID_POLIGONO"].astype(str)
    return obs, malla


def senal_regional(obs):
    """Por fecha: mediana de la anomalía de NDVI en todas las celdas observadas ese día y
    porcentaje de celdas con alerta. Sirve para separar un evento regional (sequía, incendios,
    polvo del Sahara) de un cambio local en el sitio."""
    o = obs.dropna(subset=["ANOM_NDVI"])
    r = o.groupby("FECHA").agg(ANOM_REGIONAL=("ANOM_NDVI", "median"), N_CELDAS=("ID_POLIGONO", "size"),
                               PCT_ALERTA_REGIONAL=("PROBABILIDAD_COLAPSO", lambda x: 100 * float((x >= config.UMBRAL_ALERTA).mean())))
    # Fechas con pocas celdas observadas (una sola escena chica) no representan a la región
    r = r[r["N_CELDAS"] >= 50]
    return r.reset_index()


def serie_sitio(obs, ids):
    """Serie diaria del sitio: promedio de las celdas que tocan el polígono (máximo para la probabilidad)."""
    d = obs[obs["ID_POLIGONO"].isin(ids)]
    if d.empty:
        return d
    return d.groupby("FECHA").agg(NDVI=("NDVI", "mean"), NDVI_ESPERADO=("NDVI_ESPERADO", "mean"),
                                  ANOM_NDVI=("ANOM_NDVI", "mean"), PROB=("PROBABILIDAD_COLAPSO", "max"),
                                  CONSENSO=("CONSENSO", "max")).reset_index().sort_values("FECHA")


def agregar_local(s, regional):
    """ANOM_LOCAL = anomalía del sitio menos la anomalía regional del mismo día (o la más cercana
    en ±8 días)."""
    if s.empty:
        return s.assign(ANOM_REGIONAL=np.nan, PCT_ALERTA_REGIONAL=np.nan, ANOM_LOCAL=np.nan)
    s = pd.merge_asof(s.sort_values("FECHA"), regional.sort_values("FECHA"), on="FECHA",
                      direction="nearest", tolerance=pd.Timedelta(days=8))
    s["ANOM_LOCAL"] = s["ANOM_NDVI"] - s["ANOM_REGIONAL"]
    return s


def fecha_cambio_local(s, umbral=UMBRAL_LOCAL, n=5):
    """Primera fecha después de la referencia en que la mediana móvil (n observaciones) de la
    anomalía LOCAL cae por debajo de -umbral y no se recupera en las siguientes n observaciones.
    Un evento regional no cuenta porque se resta la anomalía de toda la península."""
    post = s[s["FECHA"] > pd.Timestamp(config.REFERENCIA_FIN)].dropna(subset=["ANOM_LOCAL"]).reset_index(drop=True)
    if len(post) < 2 * n:
        return pd.NaT
    med = post["ANOM_LOCAL"].rolling(n, center=True, min_periods=n).median()
    bajo = med < -umbral
    sostenido = bajo.rolling(n).sum().shift(-(n - 1)) >= n
    i = sostenido[sostenido].index
    return post.loc[i[0], "FECHA"] if len(i) else pd.NaT


def fecha_cambio_modelo(s, persistencia=3):
    post = s[s["FECHA"] > pd.Timestamp(config.REFERENCIA_FIN)].reset_index(drop=True)
    alto = (post["PROB"] >= config.UMBRAL_ALERTA).astype(int)
    racha = alto.rolling(persistencia).sum()
    i = racha[racha >= persistencia].index
    return post.loc[i[0] - persistencia + 1, "FECHA"] if len(i) else pd.NaT


def ventanas_anio(anio):
    """Con sólo el año de pérdida (Hansen): temporada seca (ene-may) del año anterior contra la
    del año siguiente, o la más reciente si aún no llega."""
    hoy = pd.Timestamp(config.FECHA_FIN)
    anio = int(anio)
    d = min(anio + 1, hoy.year if hoy.month > 5 else hoy.year - 1)
    if d <= anio:
        return f"{anio - 1}-01-01", f"{anio - 1}-05-31", f"{anio}-09-01", hoy.strftime("%Y-%m-%d")
    return f"{anio - 1}-01-01", f"{anio - 1}-05-31", f"{d}-01-01", f"{d}-05-31"


def ventanas(fecha):
    """(antes_ini, antes_fin, despues_ini, despues_fin) como texto YYYY-MM-DD."""
    hoy = pd.Timestamp(config.FECHA_FIN)
    if pd.isna(fecha):
        ultimo_seco = hoy.year if hoy.month > 5 else hoy.year - 1
        return "2018-01-01", "2018-05-31", f"{ultimo_seco}-01-01", f"{ultimo_seco}-05-31"
    # Misma época del año un año antes (evita confundir la temporada seca con pérdida)
    a_ini, a_fin = fecha - pd.Timedelta(days=365 + 60), fecha - pd.Timedelta(days=365 - 60)
    d_ini, d_fin = fecha + pd.Timedelta(days=15), min(fecha + pd.Timedelta(days=150), hoy)
    if d_fin - d_ini < pd.Timedelta(days=30):
        d_ini = d_fin - pd.Timedelta(days=60)
    f = lambda t: t.strftime("%Y-%m-%d")
    return f(a_ini), f(a_fin), f(d_ini), f(d_fin)


# ------------------------------------------------------------------ Google Earth Engine
def _sensor(ini):
    return "S2" if ini >= config.FUENTES["S2"][1] else ("L8" if ini >= config.FUENTES["L8"][1] else "L5")


def compuesto(region, ini, fin):
    import utils_gee as ug
    s = _sensor(ini)
    col = ug.coleccion_optica(s, region, ini, fin)
    if s != "S2" and ini < config.FUENTES["L8"][1]:
        col = col.merge(ug.coleccion_optica("L7", region, ini, fin))
    return col.median(), s, col.size()


def miniatura(img, rect, vis):
    import requests
    from PIL import Image
    url = img.getThumbURL({**vis, "region": rect, "dimensions": 600, "format": "png", "crs": "EPSG:4326"})
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGBA"))


def imagenes_sitio(geom, caja, ventana):
    import ee
    region = ee.Geometry.Rectangle(list(caja), "EPSG:4326", False)
    from shapely.geometry import mapping
    pol = ee.Geometry(json.loads(json.dumps(mapping(geom))), "EPSG:4326", False)
    a_ini, a_fin, d_ini, d_fin = ventana
    antes, s_a, n_a = compuesto(region, a_ini, a_fin)
    despues, s_d, n_d = compuesto(region, d_ini, d_fin)
    vis_rgb = {"bands": ["RED", "GREEN", "BLUE"], "min": 0.0, "max": 0.18, "gamma": 1.3}
    dndvi = despues.select("NDVI").subtract(antes.select("NDVI"))
    vis_d = {"min": -0.4, "max": 0.4, "palette": ["b2182b", "f4a582", "f7f7f7", "a6dba0", "1b7837"]}
    stats = (ee.Image.cat([antes.select("NDVI").rename("A"), despues.select("NDVI").rename("D")])
             .reduceRegion(ee.Reducer.mean(), pol, 10, maxPixels=1e9))
    info = ee.Dictionary({"st": stats, "na": n_a, "nd": n_d}).getInfo()
    return {
        "antes": miniatura(antes, region, vis_rgb), "despues": miniatura(despues, region, vis_rgb),
        "dndvi": miniatura(dndvi, region, vis_d), "sensor_antes": s_a, "sensor_despues": s_d,
        "n_antes": info["na"], "n_despues": info["nd"],
        "ndvi_antes": info["st"].get("A"), "ndvi_despues": info["st"].get("D"),
    }


# ------------------------------------------------------------------ figura
def figura(sitio, celdas, s, fecha, ventana, imgs, ruta, f_alerta=pd.NaT, h_anio=np.nan):
    caja = sitio["CAJA"]
    con_img = imgs is not None
    fig = plt.figure(figsize=(14, 9 if con_img else 4.8))
    gs = fig.add_gridspec(2 if con_img else 1, 3, height_ratios=[1.15, 1] if con_img else [1], hspace=0.28, wspace=0.08)
    titulo = f"{sitio['origen']} · {sitio['SITIO']} ({sitio['AREA_HA']:.1f} ha, {len(celdas)} celdas de la malla)"
    fig.suptitle(titulo, fontsize=13, fontweight="bold")
    if con_img:
        a_ini, a_fin, d_ini, d_fin = ventana
        paneles = [("antes", f"Antes: {a_ini} a {a_fin}\n{imgs['sensor_antes']}, {imgs['n_antes']} escenas"),
                   ("despues", f"Después: {d_ini} a {d_fin}\n{imgs['sensor_despues']}, {imgs['n_despues']} escenas"),
                   ("dndvi", "Cambio de NDVI (después − antes)\nrojo = pérdida de vegetación")]
        for k, (clave, texto) in enumerate(paneles):
            ax = fig.add_subplot(gs[0, k])
            ax.imshow(imgs[clave], extent=[caja[0], caja[2], caja[1], caja[3]], interpolation="nearest")
            celdas.boundary.plot(ax=ax, color="white" if clave != "dndvi" else "#555555", linewidth=0.6, alpha=0.7)
            gpd.GeoSeries([sitio.geometry]).boundary.plot(ax=ax, color="#ffeb3b" if clave != "dndvi" else "black", linewidth=1.8)
            ax.set_xlim(caja[0], caja[2]); ax.set_ylim(caja[1], caja[3])
            ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
            ax.set_title(texto, fontsize=9.5)
        if imgs.get("ndvi_antes") is not None and imgs.get("ndvi_despues") is not None:
            fig.text(0.5, 0.505, f"NDVI medio dentro del polígono: {imgs['ndvi_antes']:.3f} → {imgs['ndvi_despues']:.3f} "
                     f"(Δ = {imgs['ndvi_despues'] - imgs['ndvi_antes']:+.3f})", ha="center", fontsize=10)
    ax = fig.add_subplot(gs[-1, :])
    if s.empty:
        ax.text(0.5, 0.5, "El modelo no tiene observaciones en las celdas de este sitio", ha="center", va="center",
                transform=ax.transAxes)
    else:
        ax.axvspan(pd.Timestamp(config.REFERENCIA_INICIO), pd.Timestamp(config.REFERENCIA_FIN), color="#10b981", alpha=0.1,
                   label="Periodo de referencia")
        ax.scatter(s["FECHA"], s["NDVI"], s=5, color="#1e88e5", alpha=0.6, label="NDVI observado (promedio de celdas)")
        ax.plot(s["FECHA"], s["NDVI_ESPERADO"], color="#2e7d32", linewidth=1.2, label="NDVI esperado (línea base)")
        if "ANOM_REGIONAL" in s and s["ANOM_REGIONAL"].notna().any():
            reg = (s["NDVI_ESPERADO"] + s["ANOM_REGIONAL"]).rolling(5, center=True, min_periods=1).median()
            ax.plot(s["FECHA"], reg, color="#616161", linewidth=0.9, linestyle="--",
                    label="Esperado + anomalía de toda la península")
        an = s[s["CONSENSO"] == 1]
        ax.scatter(an["FECHA"], an["NDVI"], s=12, color="#e53935", label="Observación anómala (IF + LOF)", zorder=3)
        ax.set_ylabel("NDVI")
        ax2 = ax.twinx()
        ax2.plot(s["FECHA"], s["PROB"], color="#f59e0b", linewidth=0.7, alpha=0.75, label="Probabilidad LSTM (máx.)")
        ax2.axhline(config.UMBRAL_ALERTA, color="#f59e0b", linestyle=":", linewidth=0.8)
        ax2.set_ylim(0, 100); ax2.set_ylabel("Probabilidad (%)")
        if con_img:
            for ini, fin in [(ventana[0], ventana[1]), (ventana[2], ventana[3])]:
                ax.axvspan(pd.Timestamp(ini), pd.Timestamp(fin), color="#9e9e9e", alpha=0.18)
        if not pd.isna(h_anio):
            ax.axvspan(pd.Timestamp(f"{int(h_anio)}-01-01"), pd.Timestamp(f"{int(h_anio)}-12-31"), color="#7c3aed",
                       alpha=0.12, label=f"Pérdida según Hansen: {int(h_anio)}")
        if not pd.isna(f_alerta) and (pd.isna(fecha) or f_alerta != fecha):
            ax.axvline(f_alerta, color="#f59e0b", linestyle=":", linewidth=1.2, label=f"Primera alerta LSTM: {f_alerta:%Y-%m-%d}")
        if not pd.isna(fecha):
            ax.axvline(fecha, color="#e53935", linestyle="--", linewidth=1.2, label=f"Cambio local: {fecha:%Y-%m-%d}")
        loc = mdates.AutoDateLocator(minticks=6, maxticks=14)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
        ax.set_title("Serie del modelo en las celdas que tocan el polígono", fontsize=10)
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ principal
def main(filtro=None, sin_imagenes=False, salida=SALIDA_DEF):
    os.makedirs(salida, exist_ok=True)
    sitios = cargar_sitios()
    if filtro:
        sitios = sitios[sitios["SITIO"].str.contains(filtro, case=False) | sitios["archivo"].str.contains(filtro, case=False)]
    obs, malla = cargar_modelo()
    regional = senal_regional(obs)
    if not sin_imagenes:
        import utils_gee as ug
        ug.inicializar()
    filas = []
    print(f"{len(sitios)} sitios de verificación")
    for _, st in sitios.iterrows():
        celdas = malla[malla.intersects(st.geometry)]
        s = agregar_local(serie_sitio(obs, set(celdas["ID_POLIGONO"])), regional)
        f_modelo = fecha_cambio_modelo(s) if not s.empty else pd.NaT
        f_local = fecha_cambio_local(s) if not s.empty else pd.NaT
        h_anio = st["HANSEN_ANIO"]
        if not pd.isna(st["FECHA_CAMPO"]):
            fecha, ventana, ref_txt = st["FECHA_CAMPO"], ventanas(st["FECHA_CAMPO"]), "campo"
        elif not pd.isna(h_anio):
            fecha, ventana, ref_txt = f_local, ventanas_anio(h_anio), "Hansen"
        else:
            fecha, ventana, ref_txt = f_local, ventanas(f_local), "modelo"
        # Concordancia con el año de pérdida de Hansen (independiente del modelo)
        coincide, antel, alerta_h, pct_h, pct_otros = np.nan, np.nan, pd.NaT, np.nan, np.nan
        if not pd.isna(h_anio):
            h_anio = int(h_anio)
            coincide = (not pd.isna(f_local)) and h_anio <= f_local.year <= h_anio + 1
            publicacion = pd.Timestamp(f"{h_anio + 1}-04-01")   # Hansen publica cada año hacia abril
            if coincide:
                antel = (publicacion - f_local).days
            v = s[(s["FECHA"] >= f"{h_anio}-01-01") & (s["FECHA"] <= f"{h_anio + 1}-12-31") & (s["PROB"] >= config.UMBRAL_ALERTA)]
            alerta_h = v["FECHA"].min() if len(v) else pd.NaT
            # Contraste: % de observaciones en alerta en el año de pérdida frente a los demás años de monitoreo
            mon = s[s["FECHA"] > pd.Timestamp(config.REFERENCIA_FIN)].dropna(subset=["PROB"])
            if len(mon):
                alto = mon["PROB"] >= config.UMBRAL_ALERTA
                en = mon["FECHA"].dt.year == h_anio
                pct_h = round(100 * float(alto[en].mean()), 1) if en.any() else np.nan
                pct_otros = round(100 * float(alto[~en].mean()), 1) if (~en).any() else np.nan
        pct_reg = np.nan
        if not pd.isna(f_modelo):
            r = regional[(regional["FECHA"] - f_modelo).abs() <= pd.Timedelta(days=8)]
            pct_reg = round(float(r["PCT_ALERTA_REGIONAL"].mean()), 1) if len(r) else np.nan
        # Recuadro: el sitio con margen (al menos ~600 m) para ver el contexto
        x0, y0, x1, y1 = st.geometry.bounds
        m = max(0.006, 0.35 * max(x1 - x0, y1 - y0))
        st = st.copy()
        st["CAJA"] = (x0 - m, y0 - m, x1 + m, y1 + m)
        imgs = None
        if not sin_imagenes:
            try:
                imgs = imagenes_sitio(st.geometry, st["CAJA"], ventana)
            except Exception as e:
                print(f"   [!] {st['SITIO']}: sin imágenes ({str(e)[:150]})")
        ruta = os.path.join(salida, f"validacion_{st['SITIO']}.png")
        figura(st, celdas, s, fecha, ventana, imgs, ruta, f_modelo, st['HANSEN_ANIO'])
        post = s[s["FECHA"] > pd.Timestamp(config.REFERENCIA_FIN)] if not s.empty else s
        fila = {"sitio": st["SITIO"], "origen": st["origen"], "archivo": st["archivo"], "area_ha": round(st["AREA_HA"], 2),
                "n_celdas": len(celdas), "celdas": "|".join(sorted(celdas["ID_POLIGONO"])), "n_observaciones": len(s),
                "fecha_campo": st["FECHA_CAMPO"],
                "fecha_cambio_local": f_local, "cambio_local_detectado": not pd.isna(f_local),
                "fecha_primera_alerta_lstm": f_modelo, "alerta_detectada": not pd.isna(f_modelo),
                "pct_peninsula_en_alerta_esa_fecha": pct_reg,
                "hansen_anio_perdida": h_anio if not pd.isna(h_anio) else np.nan,
                "hansen_pct_poligono_perdido": st["HANSEN_PCT"],
                "cambio_local_coincide_con_hansen": coincide,
                "dias_antes_de_publicacion_hansen": antel,
                "primera_alerta_lstm_en_anio_hansen": alerta_h,
                "pct_obs_alerta_anio_hansen": pct_h,
                "pct_obs_alerta_otros_anios": pct_otros,
                "referencia_imagenes": ref_txt,
                "prob_max_despues_referencia": round(float(post["PROB"].max()), 1) if len(post) else np.nan,
                "pct_obs_anomalas_despues_referencia": round(100 * float(post["CONSENSO"].mean()), 1) if len(post) else np.nan,
                "antes": f"{ventana[0]} a {ventana[1]}", "despues": f"{ventana[2]} a {ventana[3]}"}
        if imgs:
            fila.update({"ndvi_poligono_antes": imgs["ndvi_antes"], "ndvi_poligono_despues": imgs["ndvi_despues"],
                         "delta_ndvi_poligono": (imgs["ndvi_despues"] - imgs["ndvi_antes"])
                         if imgs["ndvi_antes"] is not None and imgs["ndvi_despues"] is not None else np.nan})
        filas.append(fila)
        txt = lambda f: f"{f:%Y-%m-%d}" if not pd.isna(f) else "no detectado"
        print(f"   {st['SITIO']}: {len(celdas)} celdas, cambio local {txt(f_local)}, primera alerta LSTM {txt(f_modelo)}"
              f"{f' ({pct_reg:.0f}% de la península en alerta)' if not pd.isna(pct_reg) else ''} -> {ruta}")
    tabla = pd.DataFrame(filas)
    tabla.to_csv(os.path.join(salida, "validacion_poligonos.csv"), index=False, encoding="utf-8-sig")
    if len(tabla):
        print(f"\nSitios con cambio local sostenido: {int(tabla['cambio_local_detectado'].sum())} de {len(tabla)}")
        conh = tabla.dropna(subset=["hansen_anio_perdida"])
        if len(conh):
            print(f"Sitios con pérdida en Hansen: {len(conh)}; el cambio local cae en ese año o el siguiente en "
                  f"{int(conh['cambio_local_coincide_con_hansen'].fillna(False).astype(bool).sum())}")
        print(f"Sitios con alguna alerta LSTM: {int(tabla['alerta_detectada'].sum())} de {len(tabla)} "
              f"(ver pct_peninsula_en_alerta_esa_fecha: si es alto, fue un evento regional)")
    print(f"Figuras y tabla en: {salida}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sitio", help="filtrar sitios por nombre de archivo")
    ap.add_argument("--sin-imagenes", action="store_true", help="no pedir imágenes a GEE (sólo series y tabla)")
    ap.add_argument("--salida", default=SALIDA_DEF)
    a = ap.parse_args()
    main(a.sitio, a.sin_imagenes, a.salida)
