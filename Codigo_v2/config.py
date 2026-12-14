"""
Configuración central del pipeline v2.

Todos los módulos leen sus parámetros de aquí. No hay fechas fijas: la fecha
final siempre es "hoy" (UTC), a menos que se defina la variable de entorno
SAT_FECHA_FIN (útil para reproducir una corrida pasada).
"""
import os
from datetime import datetime, timezone

# ------------------------------------------------------------------ rutas
DIR_BASE = os.path.dirname(os.path.abspath(__file__))
DIR_DATOS = os.environ.get("SAT_DIR_DATOS", os.path.abspath(os.path.join(DIR_BASE, "..", "Datos")))
DIR_V2 = os.path.join(DIR_DATOS, "v2")

# Malla hexagonal recortada al polígono de la península (la genera Codigo/00b_generador_malla.py)
RUTA_MALLA = os.path.join(DIR_DATOS, "01_Crudos", "malla_regional_yucatan.geojson")
RUTA_LIMITE = os.path.join(DIR_DATOS, "01_Crudos", "limite_peninsula.geojson")
RUTA_EDAFOLOGIA = os.path.join(DIR_DATOS, "02_Procesados", "capas_inegi", "edafologia_peninsula.geojson")

DIR_DESCARGAS_GEE = os.path.join(DIR_V2, "descargas_gee")      # CSV exportados a Drive y bajados aquí
DIR_CLIMA = os.path.join(DIR_V2, "clima")
DIR_OPTICAS = os.path.join(DIR_V2, "opticas")
DIR_RADAR = os.path.join(DIR_V2, "radar")
DIR_FISICAS = os.path.join(DIR_V2, "fisicas")
DIR_SERIES = os.path.join(DIR_V2, "series")
DIR_DETECCION = os.path.join(DIR_V2, "deteccion")
DIR_MODELO = os.path.join(DIR_V2, "modelo")
DIR_INFERENCIA = os.path.join(DIR_V2, "inferencia")
# Ruta que ya lee el backend actual (se mantiene para no tocar la aplicación)
RUTA_CSV_APP = os.path.join(DIR_DATOS, "06_Inferencia", "01_Reporte_Riesgo_Regional.csv")
# Historial COMPLETO por observación (desde FECHA_INICIO) que lee el backend para que el
# usuario pueda elegir cualquier fecha y buscar la línea base. El CSV de arriba sólo trae
# los últimos DIAS_ESTADO_DIARIO días (compatibilidad con la versión anterior de la app).
RUTA_APP_OBS = os.path.join(DIR_DATOS, "06_Inferencia", "riesgo_observaciones_app.parquet")

# ------------------------------------------------------------------ fechas
# Disponibilidad real de cada fuente en Google Earth Engine (catálogo STAC, consultado
# el 12-dic-2026). El histórico arranca con la fuente más antigua disponible para que el
# usuario pueda buscar la línea base de degradación tan atrás como existan imágenes.
FUENTES = {
    #       sensor          inicio          fin (None = sigue activo)
    "L5": ("LANDSAT/LT05/C02/T1_L2", "1984-03-16", "2012-05-05"),   # Landsat 5 TM
    "L7": ("LANDSAT/LE07/C02/T1_L2", "1999-05-28", "2013-04-11"),   # Landsat 7 ETM+ (sólo hasta que entra L8;
                                                                   # después tiene bandeado SLC-off y deriva orbital)
    "L8": ("LANDSAT/LC08/C02/T1_L2", "2013-03-18", None),           # Landsat 8 OLI
    "L9": ("LANDSAT/LC09/C02/T1_L2", "2021-10-31", None),           # Landsat 9 OLI-2
    "S2": ("COPERNICUS/S2_SR_HARMONIZED", "2017-03-28", None),      # Sentinel-2 L2A (Cloud Score+ desde 2015)
    "S1": ("COPERNICUS/S1_GRD", "2014-10-03", None),                # Sentinel-1 radar (VV, VH)
    "DAYMET": ("NASA/ORNL/DAYMET_V4", "1980-01-01", None),          # clima diario (publicación anual)
}
SENSORES_OPTICOS = ["L5", "L7", "L8", "L9", "S2"]

# Inicio del análisis: por defecto la primera escena de Landsat 5 (16-mar-1984).
# Para una corrida más corta: SAT_FECHA_INICIO=2013-03-18 (sólo Landsat 8 en adelante).
FECHA_INICIO = os.environ.get("SAT_FECHA_INICIO", FUENTES["L5"][1])
FECHA_FIN = os.environ.get("SAT_FECHA_FIN", datetime.now(timezone.utc).strftime("%Y-%m-%d"))
# Periodo de referencia: se considera el comportamiento "normal" de cada celda.
# Los detectores y la línea base estacional se ajustan sólo con estos años.
# Con el histórico desde 1984 se puede mover a un periodo anterior (p. ej. 1995-2000)
# para buscar una línea base previa a la degradación. Cambiarlo obliga a recalcular
# la integración completa (03 --completo) y los detectores.
REFERENCIA_INICIO = os.environ.get("SAT_REFERENCIA_INICIO", "2017-01-01")
REFERENCIA_FIN = os.environ.get("SAT_REFERENCIA_FIN", "2019-12-31")


def sensor_activo(sensor, inicio, fin):
    """True si el sensor tiene datos en algún día de [inicio, fin)."""
    _, ini_s, fin_s = FUENTES[sensor]
    return fin > ini_s and (fin_s is None or inicio <= fin_s)


# ------------------------------------------------------------------ Google Earth Engine
GEE_PROYECTO = os.environ.get("GEE_PROYECTO", "flash-physics-471715-s8")
GEE_CARPETA_DRIVE = "SAT_Yucatan_v2"
GEE_LOTE_CELDAS = 150          # celdas por llamada en modo incremental (getInfo; si GEE la rechaza se parte sola)
GEE_HILOS = int(os.environ.get("SAT_GEE_HILOS", 6))   # consultas simultáneas a GEE en modo incremental
GEE_LOTE_EXPORT = 2000         # celdas por tarea de exportación en modo histórico
ESCALA_OPTICA_M = 30           # escala de reducción común para Landsat y Sentinel-2 (histórico)
# Modo incremental: GEE cobra (EECU) más o menos por píxel procesado. A 90 m se procesan 9 veces menos
# píxeles que a 30 m y una celda de ~36 km² sigue teniendo ~4 400 píxeles, así que el promedio casi no
# cambia. Se puede ajustar con SAT_ESCALA_INCREMENTAL_M (30 = igual que el histórico).
ESCALA_INCREMENTAL_M = int(os.environ.get("SAT_ESCALA_INCREMENTAL_M", 90))
# Escenas con más nubes que esto (metadato de la escena, no cuesta cómputo) no se procesan
NUBES_MAX_ESCENA = float(os.environ.get("SAT_NUBES_MAX_ESCENA", 80))
UMBRAL_CLOUDSCORE = 0.60       # Cloud Score+ (cs_cdf) mínimo para considerar un píxel despejado

# ------------------------------------------------------------------ control de calidad
FRAC_VALIDA_MIN = 0.30         # fracción mínima de la celda sin nubes para aceptar una observación
TOLERANCIA_RADAR_DIAS = 12     # radar más reciente aceptado para una observación óptica
# Incremental: se reprocesan los últimos días ya integrados porque GEE publica escenas con
# retraso (Landsat ~1-2 semanas, Sentinel-2 ~2-5 días)
MARGEN_REPROCESO_DIAS = int(os.environ.get("SAT_MARGEN_DIAS", 16))
VENTANA_INCREMENTAL_DIAS = 10  # 02a incremental consulta GEE en tramos de este tamaño (consultas chicas)
EDAD_MAX_DIAS = 32             # si la última observación es más vieja, la celda queda "sin observación reciente"
UMBRAL_SELVA = 0.30            # NDVI mediano del periodo de referencia para considerar vegetación arbolada

# ------------------------------------------------------------------ variables
# Vector de características común a detectores y LSTM (orden fijo)
VARIABLES = [
    "NDVI", "BSI", "GCI",                 # estado espectral observado
    "ANOM_NDVI", "ANOM_BSI",              # diferencia contra lo esperado para la fecha
    "RADAR_VV", "RADAR_VH",               # estructura del dosel (no depende de nubes)
    "PRECIP_30D", "PRECIP_90D",           # humedad reciente
    "TMAX_30D", "ESTRES_30D",             # calor y estrés hídrico
    "DT_DIAS",                            # días desde la observación anterior
]
# Los detectores por celda no usan DT_DIAS (no describe el estado de la vegetación)
VARIABLES_DETECTORES = [v for v in VARIABLES if v != "DT_DIAS"]

# ------------------------------------------------------------------ modelos
CONTAMINACION = 0.05
MIN_OBS_REFERENCIA = 20
SEMILLA = 42
VENTANA_LSTM = 6               # número de observaciones previas que ve la red
# La red se entrena sólo con observaciones de la era con radar (Sentinel-1 desde oct-2014);
# antes de esa fecha RADAR_VV/VH van imputados. La inferencia sí cubre todo el histórico.
LSTM_INICIO_ENTRENAMIENTO = os.environ.get("SAT_LSTM_INICIO", "2015-01-01")
LSTM_CORTE_ENTRENAMIENTO = "2023-12-31"
LSTM_CORTE_VALIDACION = "2024-12-31"
LSTM_PERDIDA = "bce"           # "bce" (entropía cruzada ponderada) o "focal"
ALFA_SUAVIZADO = 0.8
UMBRAL_ALERTA = 50.0
UMBRAL_CRITICO = 80.0
APLICAR_REGLA_NDVI = False     # regla de "calibración por bioma" de la versión 1 (ver tesis, E4)
DIAS_ESTADO_DIARIO = 180       # días hacia atrás que se escriben en la salida diaria para la app


def asegurar_carpetas():
    for d in [DIR_DESCARGAS_GEE, DIR_CLIMA, DIR_OPTICAS, DIR_RADAR, DIR_FISICAS,
              DIR_SERIES, DIR_DETECCION, DIR_MODELO, DIR_INFERENCIA, os.path.dirname(RUTA_CSV_APP)]:
        os.makedirs(d, exist_ok=True)
