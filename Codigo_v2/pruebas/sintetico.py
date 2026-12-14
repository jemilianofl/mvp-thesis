"""Datos sintéticos para probar Codigo_v2 de punta a punta (no son datos reales)."""
import os, sys, numpy as np, pandas as pd, geopandas as gpd
out = sys.argv[1]; n_cel = int(sys.argv[2]) if len(sys.argv) > 2 else 40
fin = sys.argv[3] if len(sys.argv) > 3 else "2026-12-10"
rng = np.random.default_rng(0)
malla = gpd.read_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Datos", "01_Crudos", "malla_regional_yucatan.geojson"))
malla = malla.sample(n_cel, random_state=1)
os.makedirs(f"{out}/01_Crudos", exist_ok=True)
malla.to_file(f"{out}/01_Crudos/malla_regional_yucatan.geojson", driver="GeoJSON")
v2 = f"{out}/v2"
for d in ["clima", "opticas", "radar", "fisicas"]: os.makedirs(f"{v2}/{d}", exist_ok=True)
c = malla.to_crs(6372).centroid.to_crs(4326)
est = pd.DataFrame({"ESTACION": ["E1", "E2", "E3"], "LATITUD": [20.9, 19.0, 18.5], "LONGITUD": [-89.6, -90.5, -88.3], "ESTADO": ["YUC", "CAMP", "QROO"]})
est.to_parquet(f"{v2}/clima/estaciones.parquet")
fechas = pd.date_range("1984-01-01", fin, freq="D")
cl = []
for e in est.ESTACION:
    doy = fechas.dayofyear.values
    lluvia = np.where(rng.random(len(fechas)) < 0.25 + 0.2*np.sin(2*np.pi*(doy-120)/365), rng.gamma(2, 6, len(fechas)), 0)
    cl.append(pd.DataFrame({"ESTACION": e, "FECHA": fechas, "TMAX": 32 + 3*np.sin(2*np.pi*(doy-100)/365) + rng.normal(0, 1, len(fechas)),
                            "TMIN": 21 + rng.normal(0, 1, len(fechas)), "PRECIP": lluvia, "ORIGEN_T": "ESTACION", "ORIGEN_P": "ESTACION"}))
pd.concat(cl).to_parquet(f"{v2}/clima/clima_diario_estaciones.parquet")
opt, rad = [], []
for k, cel in enumerate(malla.ID_POLIGONO):
    degrada = k % 4 == 0
    t0 = pd.Timestamp("2021-06-01") + pd.Timedelta(days=int(rng.integers(0, 600)))
    for sensor, ini, f, paso in [("L5", "1984-03-16", "2012-05-05", 16), ("L7", "1999-05-28", "2013-04-11", 16), ("L8", "2013-03-18", fin, 16), ("L9", "2021-10-31", fin, 16), ("S2", "2017-03-28", fin, 5)]:
        fs = pd.date_range(pd.Timestamp(ini) + pd.Timedelta(days=int(rng.integers(0, paso))), f, freq=f"{paso}D")
        fs = fs[rng.random(len(fs)) > 0.45]
        doy = fs.dayofyear.values
        ndvi = 0.72 + 0.08*np.sin(2*np.pi*(doy-200)/365) + rng.normal(0, 0.03, len(fs))
        if degrada: ndvi = ndvi - np.where(fs > t0, 0.35, 0)
        opt.append(pd.DataFrame({"ID_POLIGONO": cel, "FECHA": fs, "SENSOR": sensor, "NDVI": ndvi, "BSI": -0.2 - 0.3*(ndvi-0.7) + rng.normal(0, .02, len(fs)),
                                 "GCI": 3*ndvi + rng.normal(0, .1, len(fs)), "N_VALIDOS": 30000, "FRAC_VALIDA": rng.uniform(0.4, 1, len(fs))}))
    fs = pd.date_range("2014-10-10", fin, freq="12D")
    rad.append(pd.DataFrame({"ID_POLIGONO": cel, "FECHA": fs, "RADAR_VV": -7 + rng.normal(0, .5, len(fs)) - np.where(degrada & (fs > t0), 2, 0),
                             "RADAR_VH": -13 + rng.normal(0, .5, len(fs)), "N_VALIDOS": 40000}))
opt = pd.concat(opt); rad = pd.concat(rad)
for a, p in opt.groupby(opt.FECHA.dt.year): p.to_parquet(f"{v2}/opticas/opticas_{a}.parquet", index=False)
for a, p in rad.groupby(rad.FECHA.dt.year): p.to_parquet(f"{v2}/radar/radar_{a}.parquet", index=False)
pd.DataFrame({"ID_POLIGONO": malla.ID_POLIGONO, "TIPO_SUELO": "Leptosol", "ELEVACION": 20.0}).to_parquet(f"{v2}/fisicas/variables_fisicas.parquet")
print("opticas", len(opt), "radar", len(rad))
