"""
Módulo 02d (v2): elevación y tipo de suelo por celda.

Corrige el cruce por identificador de la v1 (que comparaba HEX_n con el índice de la
tabla) usando siempre la columna ID_POLIGONO. Requiere la capa edafológica recortada
por 01d_recorte_inegi.py (v1).
"""
import os

import geopandas as gpd
import pandas as pd

import config


def elevacion_gee(centroides):
    import ee
    import utils_gee as ug
    ug.inicializar()
    dem = ee.Image("USGS/SRTMGL1_003")
    filas = []
    for i in range(0, len(centroides), 2000):
        fc = ug.a_feature_collection(centroides.iloc[i:i + 2000], centroides=True)
        r = dem.reduceRegions(fc, ee.Reducer.first(), 30)
        filas.append(ug.obtener_directo(r.map(lambda f: f.setGeometry(None))))
    df = pd.concat(filas).rename(columns={"first": "ELEVACION"})
    return df[["ID_POLIGONO", "ELEVACION"]]


def main():
    config.asegurar_carpetas()
    malla = gpd.read_file(config.RUTA_MALLA)
    malla["ID_POLIGONO"] = malla["ID_POLIGONO"].astype(str)
    cent = malla.copy()
    cent["geometry"] = malla.to_crs(6372).centroid.to_crs(4326)
    out = cent[["ID_POLIGONO"]].copy()

    if os.path.exists(config.RUTA_EDAFOLOGIA):
        suelo = gpd.read_file(config.RUTA_EDAFOLOGIA).to_crs(4326)
        candidatas = ["DOMINANTE", "DESC_TIPO", "TIPO_SUELO", "SUELO", "TIPO", "CLASE", "TIPO_PRIM"]
        col = next((c for c in candidatas if c in suelo.columns), None)
        if col:
            cruce = gpd.sjoin(cent, suelo[[col, "geometry"]], how="left", predicate="within")
            cruce = cruce.drop_duplicates("ID_POLIGONO")
            out = out.merge(cruce[["ID_POLIGONO", col]].rename(columns={col: "TIPO_SUELO"}), on="ID_POLIGONO", how="left")
    if "TIPO_SUELO" not in out:
        out["TIPO_SUELO"] = None

    out = out.merge(elevacion_gee(cent), on="ID_POLIGONO", how="left")
    out["TIPO_SUELO"] = out["TIPO_SUELO"].fillna("Sin dato (mar o fuera de la capa)")
    out.to_parquet(os.path.join(config.DIR_FISICAS, "variables_fisicas.parquet"), index=False)
    print(f"Variables físicas de {len(out)} celdas. Sin elevación: {out['ELEVACION'].isna().sum()}")


if __name__ == "__main__":
    main()
