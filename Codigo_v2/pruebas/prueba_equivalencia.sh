#!/bin/bash
# Prueba: el modo incremental da EXACTAMENTE lo mismo que el recálculo completo.
# Usa datos sintéticos (no reales). Uso, desde Codigo_v2/pruebas:
#   bash prueba_equivalencia.sh 400 2026-12-03
set -e
N=${1:-40}; CORTE=${2:-2026-12-03}; FIN=2026-12-10
AQUI=$(cd "$(dirname "$0")" && pwd); V2=$(dirname "$AQUI"); TMP=$(mktemp -d)
A=$TMP/A/Datos; B=$TMP/B/Datos
python3 "$AQUI/sintetico.py" "$A" "$N" "$FIN"
python3 "$AQUI/truncar.py" "$A" "$B" "$CORTE"
cd "$V2"; export TF_CPP_MIN_LOG_LEVEL=3
echo "1) B: corrida completa con datos hasta $CORTE y entrenamiento de la LSTM"
(export SAT_DIR_DATOS=$B SAT_FECHA_FIN=$CORTE; python3 03_integracion_series.py >/dev/null; python3 04_deteccion_anomalias.py >/dev/null
 python3 05_lstm.py --epocas 2 >/dev/null 2>&1; python3 06_inferencia_diaria.py >/dev/null 2>&1)
mkdir -p "$A/v2/modelo"; cp "$B"/v2/modelo/* "$A/v2/modelo/"
rm -rf "$B/v2/opticas" "$B/v2/radar"; cp -r "$A/v2/opticas" "$A/v2/radar" "$B/v2/"; cp "$A/v2/clima/clima_diario_estaciones.parquet" "$B/v2/clima/"
export SAT_FECHA_FIN=$FIN
echo "2) B: llegan datos hasta $FIN -> modo incremental"
(export SAT_DIR_DATOS=$B; python3 03_integracion_series.py | grep -i "incremental\|cambiaron"; python3 04_deteccion_anomalias.py | grep -i incremental; python3 06_inferencia_diaria.py 2>/dev/null | grep -i incremental)
echo "3) A: recálculo completo con todos los datos y el mismo modelo"
(export SAT_DIR_DATOS=$A; python3 03_integracion_series.py --completo >/dev/null; python3 04_deteccion_anomalias.py --completo >/dev/null; python3 06_inferencia_diaria.py --completo >/dev/null 2>&1)
echo "4) Comparación"
python3 "$AQUI/comparar.py" "$A" "$B"
rm -rf "$TMP"
