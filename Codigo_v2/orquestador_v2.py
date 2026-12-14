"""
Orquestador del pipeline v2.

Modos:
  inicial      Primera vez: clima completo, variables físicas y exportación histórica
               a Drive. Después de bajar los CSV, ejecutar `consolidar`.
  consolidar   Convierte los CSV de Drive en observaciones, integra, detecta,
               entrena la LSTM e infiere.
  diario       Rutina diaria: clima nuevo, escenas nuevas, integración, detección e
               inferencia con el modelo ya entrenado.
  reentrenar   Igual que diario, pero vuelve a entrenar la LSTM.

Ejemplo de programación diaria (Linux, cron, 6:00 h):
  0 6 * * *  cd /ruta/Codigo_v2 && python orquestador_v2.py diario >> bitacora.log 2>&1
"""
import logging
import os
import subprocess
import sys
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler("pipeline_v2.log", encoding="utf-8")])

PASOS = {
    "inicial": [["01e_clima_diario.py"], ["02d_variables_fisicas.py"], ["02a_observaciones_satelitales.py", "historico"]],
    # Recalcula todo (después de bajar CSV históricos, p. ej. al extender hacia 1984)
    "consolidar": [["02a_observaciones_satelitales.py", "consolidar"], ["03_integracion_series.py", "--completo"],
                   ["04_deteccion_anomalias.py", "--completo"], ["05_lstm.py"], ["06_inferencia_diaria.py", "--completo"]],
    # Incremental: sólo fechas posteriores a las ya registradas (03, 04 y 06 detectan solos qué es nuevo)
    "diario": [["01e_clima_diario.py"], ["02a_observaciones_satelitales.py", "incremental"],
               ["03_integracion_series.py"], ["04_deteccion_anomalias.py"], ["06_inferencia_diaria.py"]],
    "reentrenar": [["01e_clima_diario.py"], ["02a_observaciones_satelitales.py", "incremental"],
                   ["03_integracion_series.py"], ["04_deteccion_anomalias.py"], ["05_lstm.py"],
                   ["06_inferencia_diaria.py", "--completo"]],
}


def main(modo):
    inicio = time.time()
    logging.info(f"=== Pipeline v2, modo {modo} ===")
    for paso in PASOS[modo]:
        t = time.time()
        logging.info(f"Ejecutando {' '.join(paso)}")
        # En Windows los procesos hijos escriben en cp1252 si no se fuerza UTF-8;
        # sin esto, cualquier acento en la salida rompe la lectura.
        entorno = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        r = subprocess.run([sys.executable] + paso, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env=entorno,
                           cwd=os.path.dirname(os.path.abspath(__file__)))
        for linea in (r.stdout or "").splitlines():
            logging.info(f"   {linea}")
        if r.returncode != 0:
            logging.error((r.stderr or "")[-3000:])
            logging.critical(f"Se detuvo en {paso[0]}")
            sys.exit(1)
        logging.info(f"   {paso[0]} terminó en {(time.time() - t) / 60:.1f} min")
    logging.info(f"=== Completado en {(time.time() - inicio) / 60:.1f} min ===")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in PASOS:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])