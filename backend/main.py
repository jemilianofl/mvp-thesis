"""
Backend del Sistema de Alerta Temprana de Degradación (Península de Yucatán).

Lee el historial COMPLETO por observación que escribe Codigo_v2/06_inferencia_diaria.py
(Datos/06_Inferencia/riesgo_observaciones_app.parquet) y calcula al vuelo el estado de
cualquier día: para cada celda se toma su última observación hasta esa fecha y se
reporta la edad del dato. Así el usuario puede elegir cualquier fecha desde la primera
escena disponible (Landsat 5, 1984) y buscar la línea base de degradación.

Si todavía no existe el parquet, se usa el CSV anterior (01_Reporte_Riesgo_Regional.csv),
que sólo trae los últimos días.

Ejecutar desde la carpeta backend/:
    uvicorn main:app --reload
"""
import json
import math
import warnings
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

warnings.filterwarnings("ignore")

app = FastAPI(title="Sistema de Alerta Temprana de Degradación de Suelos")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

DIR_ACTUAL = Path(__file__).resolve().parent
DIR_RAIZ = DIR_ACTUAL if (DIR_ACTUAL / "Datos").exists() else DIR_ACTUAL.parent
DIR_DATOS = DIR_RAIZ / "Datos"

RUTA_MALLA = DIR_DATOS / "01_Crudos" / "malla_regional_yucatan.geojson"
RUTA_HISTORIAL = DIR_DATOS / "06_Inferencia" / "riesgo_observaciones_app.parquet"
RUTA_CSV_RIESGO = DIR_DATOS / "06_Inferencia" / "01_Reporte_Riesgo_Regional.csv"
RUTA_CELDA_ESTACION = DIR_DATOS / "v2" / "series" / "celda_estacion.parquet"
RUTA_CLIMA = DIR_DATOS / "v2" / "series" / "clima_agregado.parquet"
RUTA_CONTROL = DIR_DATOS / "01_Crudos" / "poligonos_maestros.geojson"

EDAD_MAX_DIAS = 32           # igual que config.EDAD_MAX_DIAS del pipeline
UMBRAL_ALERTA = 50.0
REFERENCIA = {"inicio": "2017-01-01", "fin": "2019-12-31"}

VARIABLES = ['NDVI', 'BSI', 'GCI', 'ANOM_NDVI', 'ANOM_BSI', 'RADAR_VV', 'RADAR_VH',
             'PRECIP_30D', 'PRECIP_90D', 'TMAX_30D', 'ESTRES_30D', 'DT_DIAS']
VARIABLES_PANEL = VARIABLES + ['PRECIP_DIA', 'TMAX_DIA', 'EDAD_OBS_DIAS']

cache = {}


# ------------------------------------------------------------------ utilidades
def _limpiar_id(s):
    return s.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)


def _num(v, nd=3):
    """Número apto para JSON (NaN e infinito -> None)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, nd)


def _cargar_historial():
    if RUTA_HISTORIAL.exists():
        df = pd.read_parquet(RUTA_HISTORIAL)
        df['FECHA'] = pd.to_datetime(df['FECHA']).dt.normalize()
        fuente = RUTA_HISTORIAL.name
    elif RUTA_CSV_RIESGO.exists():
        # Formato anterior: una fila por celda y día; se conservan sólo los días con observación
        df = pd.read_csv(RUTA_CSV_RIESGO)
        col = next(c for c in ['FECHA_ULTIMA_OBS', 'FECHA_DIA', 'FECHA_MES'] if c in df.columns)
        df['FECHA'] = pd.to_datetime(df[col], errors='coerce').dt.normalize()
        df = df.dropna(subset=['FECHA']).drop_duplicates(['ID_POLIGONO', 'FECHA'])
        fuente = RUTA_CSV_RIESGO.name
    else:
        return pd.DataFrame(), None
    df['ID_POLIGONO'] = _limpiar_id(df['ID_POLIGONO'])
    if 'PROBABILIDAD_COLAPSO' not in df.columns:
        df['PROBABILIDAD_COLAPSO'] = np.nan
    if 'NIVEL_RIESGO' in df.columns:
        df['NIVEL_RIESGO'] = df['NIVEL_RIESGO'].astype(str)
    return df.sort_values(['FECHA', 'ID_POLIGONO']).reset_index(drop=True), fuente


def _cargar_clima():
    if not (RUTA_CELDA_ESTACION.exists() and RUTA_CLIMA.exists()):
        return None
    asign = pd.read_parquet(RUTA_CELDA_ESTACION, columns=['ID_POLIGONO', 'ESTACION_REF'])
    asign['ID_POLIGONO'] = _limpiar_id(asign['ID_POLIGONO'])
    clima = pd.read_parquet(RUTA_CLIMA, columns=['ESTACION_REF', 'FECHA', 'PRECIP_DIA', 'TMAX_DIA'])
    clima['FECHA'] = pd.to_datetime(clima['FECHA']).dt.normalize()
    return asign, clima


def _clima_celdas(ids, fecha_ini, fecha_fin):
    """Lluvia y temperatura del día (estación asignada) para unas celdas y un rango de fechas."""
    c = cache.get('clima')
    if c is None:
        return None
    asign, clima = c
    a = asign[asign['ID_POLIGONO'].isin(ids)]
    cl = clima[(clima['FECHA'] >= fecha_ini) & (clima['FECHA'] <= fecha_fin)]
    return a.merge(cl, on='ESTACION_REF', how='inner').drop(columns='ESTACION_REF')


@app.on_event("startup")
def inicializar_motor():
    print("🚀 Levantando backend (historial completo por observación)...")
    cache.clear()
    if RUTA_MALLA.exists():
        malla = gpd.read_file(RUTA_MALLA).to_crs(4326)
        malla['ID_POLIGONO'] = _limpiar_id(malla['ID_POLIGONO'])
        geo = json.loads(malla[['ID_POLIGONO', 'geometry']].to_json())
        cache['malla_features'] = geo['features']
        print(f"   Malla: {len(malla):,} celdas")

    if RUTA_CONTROL.exists():
        # Polígonos de verificación en campo, un sitio por archivo de origen
        ctl = gpd.read_file(RUTA_CONTROL).to_crs(4326)
        ctl['geometry'] = ctl.geometry.buffer(0)
        ctl['archivo'] = ctl['archivo'].fillna('sin_archivo').astype(str)
        ctl['origen'] = ctl['origen'].fillna('').astype(str)
        ctl = ctl.dissolve(by=['origen', 'archivo']).reset_index()[['origen', 'archivo', 'geometry']]
        ctl['SITIO'] = ctl['archivo'].str.replace(r'\.(kml|kmz)$', '', regex=True)
        ctl['AREA_HA'] = (ctl.to_crs(6372).area / 1e4).round(1)
        cache['control'] = json.loads(ctl.to_json())

    df, fuente = _cargar_historial()
    cache['historial'] = df
    cache['clima'] = _cargar_clima()
    if df.empty:
        print("   [!] No hay historial de inferencia todavía.")
        cache['fechas_obs'], cache['alertas'], cache['resumen_anual'] = [], [], []
        return
    print(f"   Historial ({fuente}): {len(df):,} observaciones, "
          f"{df['FECHA'].min():%Y-%m-%d} a {df['FECHA'].max():%Y-%m-%d}")

    alerta = (df['PROBABILIDAD_COLAPSO'] >= UMBRAL_ALERTA)
    fechas = pd.DataFrame({'n_celdas': df.groupby('FECHA').size(),
                           'n_alerta': alerta.groupby(df['FECHA']).sum()})
    cache['fechas_obs'] = [{"fecha": f.strftime('%Y-%m-%d'), "n_celdas": int(r.n_celdas), "alerta": bool(r.n_alerta > 0)}
                           for f, r in fechas.iloc[::-1].iterrows()]
    cache['alertas'] = [x['fecha'] for x in cache['fechas_obs'] if x['alerta']]

    # Resumen anual de toda la península: ayuda a ubicar en qué años está la línea base
    d = df.assign(ANIO=df['FECHA'].dt.year, ALERTA=alerta.astype(float))
    agg = {'n_obs': ('ID_POLIGONO', 'size'), 'n_celdas': ('ID_POLIGONO', 'nunique'),
           'pct_alerta': ('ALERTA', 'mean')}
    for col, nombre in [('NDVI', 'ndvi_mediana'), ('ANOM_NDVI', 'anom_ndvi_mediana')]:
        if col in d.columns:
            agg[nombre] = (col, 'median')
    if 'CONSENSO' in d.columns:
        agg['pct_anomalas'] = ('CONSENSO', 'mean')
    anual = d.groupby('ANIO').agg(**agg).reset_index()
    for c in ('pct_alerta', 'pct_anomalas'):
        if c in anual:
            anual[c] *= 100
    cache['resumen_anual'] = [{k: (int(v) if k == 'ANIO' else _num(v)) for k, v in r.items()}
                              for r in anual.to_dict('records')]


def estado_en_fecha(fecha):
    """Una fila por celda: última observación <= fecha, edad del dato y clima del día."""
    df = cache.get('historial', pd.DataFrame())
    f = pd.Timestamp(fecha).normalize()
    if df.empty:
        return pd.DataFrame(columns=['ID_POLIGONO'])
    corte = df['FECHA'].searchsorted(f, side='right')        # df está ordenado por FECHA
    if corte == 0:
        return pd.DataFrame(columns=['ID_POLIGONO'])
    ult = df.iloc[:corte].drop_duplicates('ID_POLIGONO', keep='last').copy()
    ult = ult.rename(columns={'FECHA': 'FECHA_ULTIMA_OBS'})
    ult['EDAD_OBS_DIAS'] = (f - ult['FECHA_ULTIMA_OBS']).dt.days
    if 'NIVEL_RIESGO' not in ult.columns:
        ult['NIVEL_RIESGO'] = 'ESTABLE'
    viejo = ult['EDAD_OBS_DIAS'] > EDAD_MAX_DIAS
    ult.loc[viejo, 'NIVEL_RIESGO'] = 'SIN_OBS_RECIENTE'
    ult.loc[viejo, 'PROBABILIDAD_COLAPSO'] = np.nan
    cl = _clima_celdas(ult['ID_POLIGONO'], f, f)
    if cl is not None:
        ult = ult.merge(cl.drop(columns='FECHA'), on='ID_POLIGONO', how='left')
    ult['FECHA_ULTIMA_OBS'] = ult['FECHA_ULTIMA_OBS'].dt.strftime('%Y-%m-%d')
    return ult


# ------------------------------------------------------------------ API
@app.get("/api/fechas")
def obtener_linea_tiempo():
    """Rango de fechas disponible, días con observación y días con alerta."""
    df = cache.get('historial', pd.DataFrame())
    if df.empty:
        return {"fecha_min": None, "fecha_max": None, "ultima_observacion": None,
                "referencia": REFERENCIA, "fechas": [], "alertas": []}
    return {
        "fecha_min": df['FECHA'].min().strftime('%Y-%m-%d'),
        "fecha_max": max(df['FECHA'].max(), pd.Timestamp(datetime.now().date())).strftime('%Y-%m-%d'),
        "ultima_observacion": df['FECHA'].max().strftime('%Y-%m-%d'),
        "referencia": REFERENCIA,
        "fechas": cache.get('fechas_obs', []),   # días con al menos una observación (más reciente primero)
        "alertas": cache.get('alertas', []),
    }


@app.get("/api/resumen_anual")
def resumen_anual():
    """NDVI mediano, anomalías y % de alertas por año en toda la península."""
    return {"referencia": REFERENCIA, "anios": cache.get('resumen_anual', [])}


@app.get("/api/capas/regional")
def obtener_capa_regional(fecha: str = None):
    feats = cache.get('malla_features')
    if not feats:
        return {"type": "FeatureCollection", "features": []}
    df_hist = cache.get('historial', pd.DataFrame())
    if not fecha:
        fecha = df_hist['FECHA'].max().strftime('%Y-%m-%d') if not df_hist.empty else datetime.now().strftime('%Y-%m-%d')
    est = estado_en_fecha(fecha)
    props = est.set_index('ID_POLIGONO').to_dict('index') if not est.empty else {}
    salida = []
    for ft in feats:
        pid = ft['properties']['ID_POLIGONO']
        p = props.get(pid)
        if p is None:
            pr = {"ID_POLIGONO": pid, "NIVEL_RIESGO": "SIN DATOS", "PROBABILIDAD_COLAPSO": None}
        else:
            pr = {"ID_POLIGONO": pid}
            for k, v in p.items():
                pr[k] = v if isinstance(v, str) else _num(v)
        salida.append({"type": "Feature", "geometry": ft['geometry'], "properties": pr})
    return {"type": "FeatureCollection", "features": salida}


@app.get("/api/capas/control")
def obtener_capa_control(fecha: str = None):
    """Polígonos de verificación en campo (no dependen de la fecha)."""
    return cache.get('control', {"type": "FeatureCollection", "features": []})


@app.get("/api/serie_tiempo/{id_poligono}")
def obtener_serie_tiempo(id_poligono: str, fecha: str = None, dias: int = 7):
    """Estado diario de la celda en los `dias` días que terminan en `fecha`."""
    df = cache.get('historial', pd.DataFrame())
    fecha_fin = pd.Timestamp(fecha).normalize() if fecha else pd.Timestamp(datetime.now().date())
    dias = max(1, min(dias, 3660))
    rango = pd.date_range(fecha_fin - pd.Timedelta(days=dias - 1), fecha_fin, freq='D')
    obs = df[df['ID_POLIGONO'] == id_poligono] if not df.empty else pd.DataFrame()
    base = pd.DataFrame({'FECHA_DIA': rango})
    if not obs.empty:
        o = obs.drop(columns=['ID_POLIGONO']).rename(columns={'FECHA': 'FECHA_ULTIMA_OBS'})
        base = pd.merge_asof(base, o, left_on='FECHA_DIA', right_on='FECHA_ULTIMA_OBS', direction='backward')
        base['EDAD_OBS_DIAS'] = (base['FECHA_DIA'] - base['FECHA_ULTIMA_OBS']).dt.days
    cl = _clima_celdas([id_poligono], rango[0], rango[-1])
    if cl is not None and not cl.empty:
        base = base.merge(cl.drop(columns='ID_POLIGONO'), left_on='FECHA_DIA', right_on='FECHA', how='left')

    resultados = []
    for row in base.to_dict('records'):
        d = {"fecha": row['FECHA_DIA'].strftime('%Y-%m-%d')}
        for col in VARIABLES_PANEL:
            d[col] = _num(row.get(col))
        edad = row.get('EDAD_OBS_DIAS')
        sin_obs = edad is None or pd.isna(edad) or edad > EDAD_MAX_DIAS
        d['Riesgo_IA'] = None if sin_obs else _num(row.get('PROBABILIDAD_COLAPSO'), 1)
        nr = row.get('NIVEL_RIESGO')
        d['NIVEL_RIESGO'] = 'SIN_OBS_RECIENTE' if sin_obs else (str(nr) if pd.notna(nr) else 'SIN DATOS')
        fu = row.get('FECHA_ULTIMA_OBS')
        d['FECHA_ULTIMA_OBS'] = fu.strftime('%Y-%m-%d') if fu is not None and pd.notna(fu) else 'SIN DATOS'
        resultados.append(d)
    return resultados


@app.get("/api/historial/{id_poligono}")
def obtener_historial(id_poligono: str, desde: str = None, hasta: str = None):
    """Todas las observaciones de una celda (para ver la línea base y cuándo se aparta de ella)."""
    df = cache.get('historial', pd.DataFrame())
    if df.empty:
        raise HTTPException(404, "Sin historial")
    obs = df[df['ID_POLIGONO'] == id_poligono]
    if desde:
        obs = obs[obs['FECHA'] >= pd.Timestamp(desde)]
    if hasta:
        obs = obs[obs['FECHA'] <= pd.Timestamp(hasta)]
    cols = [c for c in ['NDVI', 'NDVI_ESPERADO', 'ANOM_NDVI', 'BSI', 'ANOM_BSI', 'PROBABILIDAD_COLAPSO',
                        'CONSENSO', 'RADAR_IMPUTADO'] if c in obs.columns]
    observaciones = []
    for r in obs.to_dict('records'):
        d = {"fecha": r['FECHA'].strftime('%Y-%m-%d')}
        d.update({c: _num(r[c]) for c in cols})
        if 'SENSORES' in r:
            d['SENSORES'] = str(r['SENSORES'])
        observaciones.append(d)
    anual = []
    if not obs.empty and 'NDVI' in obs.columns:
        g = obs.groupby(obs['FECHA'].dt.year)
        a = pd.DataFrame({'ndvi_mediana': g['NDVI'].median(), 'n_obs': g.size()})
        if 'ANOM_NDVI' in obs.columns:
            a['anom_ndvi_mediana'] = g['ANOM_NDVI'].median()
        if 'CONSENSO' in obs.columns:
            a['pct_anomalas'] = 100 * g['CONSENSO'].mean()
        anual = [{"anio": int(k), **{c: _num(v) for c, v in r.items()}} for k, r in a.iterrows()]
    return {"id_poligono": id_poligono, "referencia": REFERENCIA,
            "observaciones": observaciones, "anual": anual}


@app.get("/api/fechas/recargar")
def recargar_linea_tiempo():
    inicializar_motor()
    return obtener_linea_tiempo()
