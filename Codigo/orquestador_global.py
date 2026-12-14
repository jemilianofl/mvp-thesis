"""
Orquestador global del Sistema de Alerta Temprana (Península de Yucatán).

Es el único punto de entrada. Ejecuta los módulos de la versión 1 que siguen
vigentes (malla, descarga de estaciones del SMN y recorte de INEGI) y después
el pipeline v2 (carpeta Codigo_v2, al lado de esta carpeta).

Uso (desde la carpeta Codigo/, con el entorno virtual activado):
    python orquestador_global.py inicial      Primera vez: malla, estaciones, INEGI, clima,
                                              variables físicas y exportaciones a Drive.
    python orquestador_global.py consolidar   Después de bajar los CSV de Drive: integra,
                                              detecta (con ablaciones de E1), entrena la LSTM,
                                              infiere y genera las figuras de la tesis.
    python orquestador_global.py diario       Rutina diaria INCREMENTAL: sólo descarga y procesa
                                              fechas posteriores a las ya registradas (programar
                                              con cron o el Programador de tareas de Windows).
    python orquestador_global.py reentrenar   Rutina diaria + reentrenamiento de la LSTM.
    python orquestador_global.py inventario   Dice qué datos hay en disco (sensores, años, celdas). No descarga.
    python orquestador_global.py local        Corre el modelo completo SÓLO con los datos ya descargados:
                                              malla, consolida CSV, integra, detecta, entrena la LSTM,
                                              infiere y genera figuras. No usa GEE ni Daymet.
    python orquestador_global.py figuras      Sólo regenera las figuras y datos_tesis.txt.
    python orquestador_global.py modelo       Retoma desde la LSTM: entrena, infiere y genera figuras
                                              (útil si falló el módulo 5 después de la detección).
    python orquestador_global.py v1           Secuencia original de la versión 1 (sólo como
                                              referencia; tiene los errores documentados).

Opciones:
    --sin-scraping   No vuelve a descargar las estaciones del SMN (usa lo que ya hay en la BD).
"""
import logging
import os
import subprocess
import sys
import time
from datetime import datetime

DIR_V1 = os.path.dirname(os.path.abspath(__file__))
DIR_RAIZ = os.path.dirname(DIR_V1)
DIR_V2 = os.path.join(DIR_RAIZ, "Codigo_v2")
DIR_DATOS = os.environ.get("SAT_DIR_DATOS", os.path.join(DIR_RAIZ, "Datos"))

RUTA_MALLA = os.path.join(DIR_DATOS, "01_Crudos", "malla_regional_yucatan.geojson")
RUTA_EDAFOLOGIA = os.path.join(DIR_DATOS, "02_Procesados", "capas_inegi", "edafologia_peninsula.geojson")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(),
              logging.FileHandler(os.path.join(DIR_V1, "mlops_pipeline.log"), encoding="utf-8")],
)

# (nombre, carpeta, argumentos, archivo que, si existe, permite omitir el paso)
# La malla se regenera siempre (tarda segundos y es determinista): así nunca queda la versión
# rectangular anterior. Usa el límite Datos/01_Crudos/limite_peninsula.geojson del repositorio.
V1_MALLA = ("Malla recortada a la península", DIR_V1, ["00b_generador_malla.py"], None)
V1_ESTACIONES = ("Estaciones SMN (v1)", DIR_V1, [os.path.join("01_Data_Engineering", "01a_scraping_conagua.py")], None)
V1_INEGI = ("Recorte INEGI (v1)", DIR_V1, [os.path.join("01_Data_Engineering", "01d_recorte_inegi.py")], RUTA_EDAFOLOGIA)

CLIMA = ("Módulo 1: clima diario", DIR_V2, ["01e_clima_diario.py"], None)
FISICAS = ("Variables físicas", DIR_V2, ["02d_variables_fisicas.py"], None)
SAT_HIST = ("Módulo 2: exportación histórica a Drive", DIR_V2, ["02a_observaciones_satelitales.py", "historico"], None)
SAT_CONS = ("Módulo 2: consolidar CSV de Drive", DIR_V2, ["02a_observaciones_satelitales.py", "consolidar"], None)
SAT_INC = ("Módulo 2: escenas nuevas (sólo fechas posteriores)", DIR_V2, ["02a_observaciones_satelitales.py", "incremental"], None)
# Incremental: procesan sólo lo nuevo; si no hay serie previa compatible recalculan todo solos
INTEGRA = ("Módulo 3: integración y línea base (incremental)", DIR_V2, ["03_integracion_series.py"], None)
DETECTA = ("Módulo 4: detección (incremental)", DIR_V2, ["04_deteccion_anomalias.py"], None)
INFIERE = ("Módulo 6: inferencia (incremental)", DIR_V2, ["06_inferencia_diaria.py"], None)
# Recálculo completo
INTEGRA_C = ("Módulo 3: integración y línea base (completo)", DIR_V2, ["03_integracion_series.py", "--completo"], None)
DETECTA_C = ("Módulo 4: detección IF, LOF, consenso (completo)", DIR_V2, ["04_deteccion_anomalias.py", "--completo"], None)
ABL_CLIMA = ("Módulo 4: ablación sin clima (E1)", DIR_V2, ["04_deteccion_anomalias.py", "--ablacion", "sin_clima", "--completo"], None)
ABL_ESPEC = ("Módulo 4: ablación espectral (E1)", DIR_V2, ["04_deteccion_anomalias.py", "--ablacion", "espectral", "--completo"], None)
LSTM = ("Módulo 5: entrenamiento LSTM", DIR_V2, ["05_lstm.py"], None)
INFIERE_C = ("Módulo 6: inferencia (completo)", DIR_V2, ["06_inferencia_diaria.py", "--completo"], None)
FIGURAS = ("Figuras y cifras de la tesis", DIR_V2,
           ["generar_figuras_tesis.py", "--salida", os.path.join(DIR_RAIZ, "figuras_tesis")], None)

MODOS = {
    "inicial": [V1_MALLA, V1_ESTACIONES, V1_INEGI, CLIMA, FISICAS, SAT_HIST],
    "consolidar": [SAT_CONS, INTEGRA_C, DETECTA_C, ABL_CLIMA, ABL_ESPEC, LSTM, INFIERE_C, FIGURAS],
    "diario": [V1_ESTACIONES, CLIMA, SAT_INC, INTEGRA, DETECTA, INFIERE],
    "reentrenar": [V1_ESTACIONES, CLIMA, SAT_INC, INTEGRA, DETECTA, LSTM, INFIERE_C],
    # Sólo con los datos que ya están en disco: no descarga nada ni usa Google Earth Engine
    "local": [V1_MALLA, SAT_CONS, INTEGRA_C, DETECTA_C, ABL_CLIMA, ABL_ESPEC, LSTM, INFIERE_C, FIGURAS],
    "inventario": [("Inventario de datos en disco", DIR_V2, ["inventario_datos.py"], None)],
    "figuras": [FIGURAS],
    "modelo": [LSTM, INFIERE_C, FIGURAS],
}

# Secuencia original de la versión 1, conservada sólo como referencia
V1_LEGADO = [V1_MALLA] + [(n, DIR_V1, [r], None) for n, r in [
    ("Scraping CONAGUA", os.path.join("01_Data_Engineering", "01a_scraping_conagua.py")),
    ("Corrección Daymet", os.path.join("01_Data_Engineering", "01b_correccion_sesgo_daymet.py")),
    ("Malla Parquet", os.path.join("01_Data_Engineering", "01c_actualizacion_malla_parquet.py")),
    ("Recorte INEGI", os.path.join("01_Data_Engineering", "01d_recorte_inegi.py")),
    ("Extracción GEE", os.path.join("02_Feature_Engineering", "02a_extraccion_gee.py")),
    ("Ensamblador Tensor", os.path.join("02_Feature_Engineering", "02b_ensamblador_tensor.py")),
    ("Enriquecimiento", os.path.join("02_Feature_Engineering", "02c_enriquecimiento_tensor.py")),
    ("Máscaras Uso de Suelo", os.path.join("02_Feature_Engineering", "02d_mascaras_uso_suelo.py")),
    ("Inyección Potencial", os.path.join("02_Feature_Engineering", "02e_inyeccion_potencial.py")),
    ("Generador Secuencias LSTM", os.path.join("05_Deep_Learning", "05a_generador_secuencias.py")),
    ("Motor Isolation Forest", os.path.join("03_Baseline_Models", "03a_motor_isolation_forest.py")),
    ("Motor LOF", os.path.join("03_Baseline_Models", "03b_motor_lof.py")),
    ("Ensamble Evolutivo", os.path.join("03_Baseline_Models", "03c_ensamble_evolutivo.py")),
    ("Entrenamiento LSTM", os.path.join("05_Deep_Learning", "05b_modelo_lstm.py")),
    ("Ensamble de Inferencia", os.path.join("06_Inference", "06a_ensamble.py")),
    ("Validación Física", os.path.join("06_Inference", "06b_validacion_fisica.py")),
]]


def ejecutar(nombre, carpeta, args, omitir_si_existe):
    if omitir_si_existe and os.path.exists(omitir_si_existe):
        logging.info(f"OMITIDO (ya existe {os.path.relpath(omitir_si_existe, DIR_RAIZ)}): {nombre}")
        return
    script = os.path.join(carpeta, args[0])
    if not os.path.exists(script):
        raise FileNotFoundError(f"No se encontró {script}")

    logging.info(f"INICIANDO: {nombre}")
    t = time.time()
    # En Windows los procesos hijos escriben en cp1252 si no se fuerza UTF-8;
    # sin esto, cualquier acento en la salida detiene el orquestador.
    entorno = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                   FECHA_ACTUALIZACION=datetime.now().strftime("%Y-%m-%d"))
    proc = subprocess.Popen([sys.executable, script] + args[1:], cwd=carpeta, env=entorno,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    # La salida se muestra en vivo (las descargas pueden tardar horas)
    ultimas = []
    for linea in proc.stdout:
        linea = linea.rstrip()
        if linea:
            logging.info(f"   {linea}")
            ultimas = (ultimas + [linea])[-40:]
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"Falló «{nombre}» (código {proc.returncode}). Últimas líneas:\n" + "\n".join(ultimas))
    logging.info(f"COMPLETADO: {nombre} en {(time.time() - t) / 60:.1f} min\n")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1 or args[0] not in list(MODOS) + ["v1"]:
        print(__doc__)
        sys.exit(1)
    modo = args[0]
    pasos = V1_LEGADO if modo == "v1" else list(MODOS[modo])
    if "--sin-scraping" in sys.argv:
        pasos = [p for p in pasos if p is not V1_ESTACIONES]
    if modo != "v1" and not os.path.isdir(DIR_V2):
        logging.critical(f"No se encontró la carpeta del pipeline v2: {DIR_V2}")
        sys.exit(1)

    logging.info("=" * 70)
    logging.info(f"PIPELINE SAT YUCATÁN, modo {modo}, fecha {datetime.now():%Y-%m-%d}")
    logging.info(f"Datos: {DIR_DATOS}")
    logging.info("=" * 70)
    inicio = time.time()
    try:
        for paso in pasos:
            ejecutar(*paso)
    except Exception as e:
        logging.critical(f"PIPELINE DETENIDO: {e}")
        sys.exit(1)
    logging.info(f"PIPELINE COMPLETADO en {(time.time() - inicio) / 60:.1f} min")
    if modo == "inicial":
        logging.info("Siguiente paso: espera las tareas en https://code.earthengine.google.com/tasks, "
                     f"baja los CSV de Drive (carpeta SAT_Yucatan_v2) a {os.path.join(DIR_DATOS, 'v2', 'descargas_gee')} "
                     "y ejecuta:  python orquestador_global.py consolidar")


if __name__ == "__main__":
    main()
