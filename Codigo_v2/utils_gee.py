"""
Funciones comunes para Google Earth Engine (GEE).

Cambios respecto a la versión 1:
  * Se procesa CADA escena (no compuestos mensuales) de Landsat 8, Landsat 9 y Sentinel-2.
  * Máscara de nubes por píxel: QA_PIXEL en Landsat y Cloud Score+ en Sentinel-2.
  * Se aplica el factor de escala de Landsat C2 L2 (x 2.75e-5 - 0.2) antes de calcular índices.
  * Cada observación registra cuántos píxeles despejados tuvo, para filtrar por calidad.
  * No hay fechas fijas: el rango se recibe como parámetro.

Dos formas de ejecución:
  - histórico: crea tareas Export.table.toDrive (una por sensor, año y lote de celdas).
  - incremental: consulta con getInfo los últimos días y devuelve un DataFrame.
"""
import json
import time

import ee
import geopandas as gpd
import pandas as pd
from shapely.geometry import mapping

import config

BANDAS = ["BLUE", "GREEN", "RED", "NIR", "SWIR1"]


def inicializar():
    try:
        ee.Initialize(project=config.GEE_PROYECTO)
    except Exception:
        ee.Authenticate(auth_mode="localhost")
        ee.Initialize(project=config.GEE_PROYECTO)


# ------------------------------------------------------------------ malla
def cargar_malla():
    g = gpd.read_file(config.RUTA_MALLA).to_crs(4326)
    g["ID_POLIGONO"] = g["ID_POLIGONO"].astype(str)
    # Área en m2 en una proyección equivalente (para la fracción de píxeles válidos)
    g["AREA_M2"] = g.to_crs(6372).area
    return g


def a_feature_collection(gdf, centroides=False):
    feats = []
    for _, r in gdf.iterrows():
        geom = r.geometry.centroid if centroides else r.geometry
        if centroides:
            eg = ee.Geometry.Point([geom.x, geom.y])
        else:
            # La malla está recortada a la costa: hay Polygon y MultiPolygon (islas, esteros)
            eg = ee.Geometry(json.loads(json.dumps(mapping(geom))), "EPSG:4326", False)
        props = {"ID_POLIGONO": r["ID_POLIGONO"]}
        if "AREA_M2" in r:
            props["AREA_M2"] = float(r["AREA_M2"])
        feats.append(ee.Feature(eg, props))
    return ee.FeatureCollection(feats)


# ------------------------------------------------------------------ índices
def agregar_indices(img):
    ndvi = img.normalizedDifference(["NIR", "RED"]).rename("NDVI")
    bsi = img.expression(
        "((S + R) - (N + B)) / ((S + R) + (N + B))",
        {"S": img.select("SWIR1"), "R": img.select("RED"), "N": img.select("NIR"), "B": img.select("BLUE")},
    ).rename("BSI")
    gci = img.select("NIR").divide(img.select("GREEN")).subtract(1).rename("GCI")
    return img.addBands([ndvi, bsi, gci])


# ------------------------------------------------------------------ Landsat 5, 7, 8 y 9
# Bandas de reflectancia (Collection 2, Level 2) en el orden BLUE, GREEN, RED, NIR, SWIR1
BANDAS_LANDSAT = {
    "L5": ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5"],   # TM
    "L7": ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5"],   # ETM+
    "L8": ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6"],   # OLI
    "L9": ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6"],   # OLI-2
}
# Armonización TM/ETM+ -> OLI (Roy et al., 2016, Remote Sensing of Environment 185: 57-70,
# coeficientes OLS de reflectancia de superficie). Sin esto el NDVI de 1984-2013 queda
# sistemáticamente desplazado respecto al de Landsat 8 y aparecería un "cambio" artificial
# en 2013 justo cuando cambia el sensor.
ROY_PENDIENTE = [0.8474, 0.8483, 0.9047, 0.8462, 0.8937]
ROY_INTERCEPTO = [0.0003, 0.0088, 0.0061, 0.0412, 0.0254]


def _preparar_landsat(sensor):
    def f(img):
        qa = img.select("QA_PIXEL")
        # Bits: 1 nube dilatada, 2 cirros (sólo OLI), 3 nube, 4 sombra de nube -> deben ser 0
        despejado = (qa.bitwiseAnd(1 << 1).eq(0)
                     .And(qa.bitwiseAnd(1 << 2).eq(0))
                     .And(qa.bitwiseAnd(1 << 3).eq(0))
                     .And(qa.bitwiseAnd(1 << 4).eq(0)))
        sr = (img.select(BANDAS_LANDSAT[sensor], BANDAS)
              .multiply(2.75e-05).add(-0.2))                    # escala oficial C2 L2
        if sensor in ("L5", "L7"):
            sr = sr.multiply(ee.Image.constant(ROY_PENDIENTE)).add(ee.Image.constant(ROY_INTERCEPTO)).rename(BANDAS)
        # Reflectancias fuera de [0, 1] son pixeles saturados o de relleno (bandeado SLC-off en L7)
        sr = sr.updateMask(despejado).updateMask(sr.reduce(ee.Reducer.min()).gt(0)) \
               .updateMask(sr.reduce(ee.Reducer.max()).lt(1))
        return agregar_indices(sr).copyProperties(img, ["system:time_start"]).set("SENSOR", sensor)
    return f


def coleccion_landsat(id_coleccion, sensor, region, inicio, fin, nubes_max=None):
    col = ee.ImageCollection(id_coleccion).filterBounds(region).filterDate(inicio, fin)
    if nubes_max is not None:
        col = col.filter(ee.Filter.lt("CLOUD_COVER", nubes_max))
    return col.map(_preparar_landsat(sensor))


# ------------------------------------------------------------------ Sentinel-2
def coleccion_s2(region, inicio, fin, nubes_max=None):
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate(inicio, fin)
    if nubes_max is not None:
        s2 = s2.filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", nubes_max))
    s2 = s2.linkCollection(cs, ["cs_cdf"])

    def f(img):
        sr = img.select(["B2", "B3", "B4", "B8", "B11"], BANDAS).divide(10000)
        sr = sr.updateMask(img.select("cs_cdf").gte(config.UMBRAL_CLOUDSCORE))
        return agregar_indices(sr).copyProperties(img, ["system:time_start"]).set("SENSOR", "S2")
    return s2.map(f)


def coleccion_optica(sensor, region, inicio, fin, nubes_max=None):
    # Se recorta el rango a la vida útil del sensor (p. ej. L7 sólo hasta 2013)
    _, ini_s, fin_s = config.FUENTES[sensor]
    inicio = max(inicio, ini_s)
    if fin_s is not None:
        fin = min(fin, fin_s)
    if sensor in BANDAS_LANDSAT:
        return coleccion_landsat(config.FUENTES[sensor][0], sensor, region, inicio, fin, nubes_max)
    if sensor == "S2":
        return coleccion_s2(region, inicio, fin, nubes_max)
    raise ValueError(sensor)


# ------------------------------------------------------------------ Sentinel-1
def coleccion_radar(region, inicio, fin):
    def f(img):
        # Promediar en escala lineal (potencia) y no en dB
        lin = ee.Image(10).pow(img.select(["VV", "VH"]).divide(10))
        return lin.copyProperties(img, ["system:time_start"]).set("SENSOR", "S1")
    return (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(region).filterDate(inicio, fin)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .map(f))


# ------------------------------------------------------------------ reducción por escena
def reducir_coleccion(col, fc, bandas, banda_conteo, escala):
    """Para cada escena, promedio de cada banda y número de píxeles válidos en cada celda."""
    reductor = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)

    def por_imagen(img):
        celdas = fc.filterBounds(img.geometry())
        fecha = img.date().format("YYYY-MM-dd")
        return (img.select(bandas).reduceRegions(collection=celdas, reducer=reductor, scale=escala, tileScale=4)
                .map(lambda ft: ft.set({"FECHA": fecha, "SENSOR": img.get("SENSOR")}).setGeometry(None))
                .filter(ee.Filter.gt(f"{banda_conteo}_count", 0)))
    return col.map(por_imagen).flatten()


def columnas_salida(bandas, banda_conteo):
    return ["ID_POLIGONO", "AREA_M2", "FECHA", "SENSOR"] + [f"{b}_mean" for b in bandas] + [f"{banda_conteo}_count"]


def exportar_drive(fc, descripcion, selectores):
    tarea = ee.batch.Export.table.toDrive(collection=fc, description=descripcion,
                                          folder=config.GEE_CARPETA_DRIVE, fileFormat="CSV",
                                          selectors=selectores)
    tarea.start()
    return tarea


class CuotaAgotada(RuntimeError):
    """GEE rechazó la consulta por cuota: reintentar sólo gasta más."""


_PALABRAS_CUOTA = ("quota", "eecu", "too many requests", "rate limit", "resource_exhausted", "429")


def es_error_cuota(e):
    m = str(e).lower()
    return any(p in m for p in _PALABRAS_CUOTA)


def obtener_directo(fc, reintentos=3):
    """getInfo con reintentos (modo incremental, pocas fechas)."""
    for i in range(reintentos):
        try:
            feats = fc.getInfo().get("features", [])
            return pd.DataFrame([f["properties"] for f in feats])
        except Exception as e:  # cuota o tiempo de espera
            if es_error_cuota(e):
                raise CuotaAgotada(str(e)[:300]) from e
            if i == reintentos - 1:
                raise
            time.sleep(10 * (i + 1))
    return pd.DataFrame()
