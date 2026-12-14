# Pipeline v2 — Sistema de alerta temprana, Península de Yucatán

## Cambios de diciembre de 2026 (leer primero)

### 0. Correr el modelo SÓLO con los datos ya descargados (sin GEE)
```
cd Codigo
python orquestador_global.py inventario   # qué hay en disco: sensores, años, celdas
python orquestador_global.py local        # malla, consolida los CSV de Datos/v2/descargas_gee,
                                          # integra, detecta, entrena la LSTM, infiere y figuras
```
No descarga nada. Los CSV deben estar en `Datos/v2/descargas_gee/` (nombres `obs_S2_2021_lote0.csv`, etc.).
`consolidar` ahora procesa los CSV por sensor y año (no todos a la vez en memoria) y descarta celdas
fuera de la península. Extender a 1984-2016 es opcional y se puede hacer después.

### 1. Malla recortada al polígono de la península
- `Codigo/00b_generador_malla.py` ya no entrega el rectángulo -92.5..-86.5 / 17.5..21.6
  (7 638 celdas con mar, Tabasco, Chiapas, el Petén y Belice). Ahora conserva sólo celdas en
  tierra de **Campeche, Yucatán y Quintana Roo** y las **recorta a la línea de costa**:
  **3 943 celdas**, 138 440 km² (99.9 % del área de los tres estados).
- El límite está en `Datos/01_Crudos/limite_peninsula.geojson` (Natural Earth 1:10m). Para usar el
  límite oficial de INEGI, coloca `00ent.shp` del Marco Geoestadístico en
  `Datos/01_Crudos/marco_geoestadistico/` y ejecuta `python 00b_generador_malla.py --rehacer-limite`.
- Se conserva la numeración `HEX_n`, así que las descargas de GEE ya hechas siguen sirviendo;
  `03` descarta las observaciones de celdas que quedaron fuera.
- `01d_recorte_inegi.py` recorta edafología y geología con el mismo polígono.
- Figura de control: `Datos/01_Crudos/reportes_metodologia/00c_Malla_Recortada_Peninsula.png`.

### 2. Histórico desde 1984
Disponibilidad real de cada fuente en Google Earth Engine (catálogo, consultado el 12-dic-2026):

| Fuente | Desde | Hasta | Uso |
|---|---|---|---|
| Landsat 5 TM | 16-mar-1984 | 5-may-2012 | NDVI, BSI, GCI (armonizado a OLI) |
| Landsat 7 ETM+ | 28-may-1999 | se usa hasta 11-abr-2013 | cubre el hueco 2012-2013 |
| Landsat 8 OLI | 18-mar-2013 | hoy | |
| Landsat 9 OLI-2 | 31-oct-2021 | hoy | |
| Sentinel-2 L2A | 28-mar-2017 | hoy | |
| Sentinel-1 (radar) | 3-oct-2014 | hoy | antes de esa fecha el radar va imputado (`RADAR_IMPUTADO = 1`) |
| Daymet V4 | 1-ene-1980 | último año publicado | clima |

- `config.FECHA_INICIO = 1984-03-16` (cambiable con la variable de entorno `SAT_FECHA_INICIO`).
- Landsat 5 y 7 se armonizan a Landsat 8 con los coeficientes de Roy et al. (2016); sin esto el
  NDVI "salta" en 2013 por el cambio de sensor.
- La LSTM se entrena sólo con la era con radar (`LSTM_INICIO_ENTRENAMIENTO = 2015-01-01`);
  la detección y la inferencia sí cubren todo el histórico.
- El periodo de referencia (`REFERENCIA_INICIO/FIN`, 2017-2019) se puede mover con
  `SAT_REFERENCIA_INICIO` y `SAT_REFERENCIA_FIN`, p. ej. a 1995-2000, para buscar una línea base
  anterior a la degradación. Cambiarlo recalcula todo automáticamente.
- **Para extender tus datos hacia atrás** (sólo descarga lo que falta):
  ```
  python 02a_observaciones_satelitales.py historico --desde 1984 --hasta 2016
  # bajar los CSV de Drive a Datos/v2/descargas_gee/ y luego:
  python ../Codigo/orquestador_global.py consolidar
  ```
  `01e_clima_diario.py` descarga Daymet de los años anteriores que falten.

### 3. La app permite elegir cualquier fecha
- `06` escribe el historial completo por observación en
  `Datos/06_Inferencia/riesgo_observaciones_app.parquet` (antes la app sólo recibía 180 días).
- `backend/main.py` calcula el estado de cualquier día (última imagen de cada celda hasta esa
  fecha y su edad). Nuevos servicios: `/api/historial/{celda}` y `/api/resumen_anual`.
- El frontend tiene selector de fecha sobre todo el rango, salto por año, lista de días con
  alerta y, por celda, la gráfica de NDVI observado contra NDVI esperado (línea base) con el
  periodo de referencia sombreado y una tabla anual.
- `backend/main.py` y `frontend/src/App.tsx` ya incluyen estos cambios: **ya no hay que copiar**
  `backend_main_v2.py` ni `frontend_App_v2.tsx` (se dejan sólo como referencia).

### 4. Actualización incremental
`python ../Codigo/orquestador_global.py diario` ya no recalcula todo:
- `02a incremental` descarga sólo escenas posteriores a la última fecha guardada (con 30 días de
  margen porque GEE publica escenas con retraso), en tramos de 30 días.
- `03` guarda los parámetros de la línea base de cada celda (`linea_base_celdas.parquet`, que sólo
  dependen del periodo de referencia) y procesa sólo las observaciones nuevas. Escribe en
  `actualizadas.parquet` las filas nuevas o que cambiaron.
- `04` evalúa sólo esas filas (y reparte las celdas entre núcleos); `06` calcula la LSTM sólo desde
  la primera fecha nueva de cada celda y continúa el suavizado.
- Se recalcula todo automáticamente si cambia la malla, el periodo de referencia o el modelo, o con
  `--completo`. El estado queda en `Datos/v2/estado_ingesta.json`.
- `pruebas/prueba_equivalencia.sh` demuestra con datos sintéticos que el resultado incremental es
  idéntico al recálculo completo (probado con 400 celdas y 450 mil observaciones).

---

Esta carpeta **no reemplaza** a `Codigo/`: se coloca a su lado y reutiliza la malla
(`Datos/01_Crudos/malla_regional_yucatan.geojson`), la base de estaciones (módulo 01a) y la
capa edafológica recortada (módulo 01d) de la versión 1.

### 5. Poner los datos al día (de la última fecha registrada a hoy)

El historial termina donde terminan los últimos CSV exportados de GEE y el clima. Para traer sólo lo
que falta, sin Drive y sin rehacer cálculos:

```
cd Codigo
python orquestador_global.py diario --sin-scraping
```

Hace, en orden: clima sólo hacia adelante (01e, sin rellenar 1984; Daymet aún no publica 2026, así que
para este año se usan las estaciones), observaciones satelitales nuevas (02a incremental: consultas
directas a GEE en ventanas de 10 días, en paralelo, desde 30 días antes de la última fecha), e
integración, detección e inferencia sólo para las celdas tocadas (03, 04, 06). Después reinicia el
backend o pulsa "Actualizar Datos Satelitales" en la app.

### 6. Figuras de validación con los polígonos de campo

```
cd Codigo_v2
python 07_figuras_validacion.py            # todos los sitios
python 07_figuras_validacion.py --sitio X  # uno solo
python 07_figuras_validacion.py --sin-imagenes   # sólo la serie del modelo, sin GEE
```

Salida en `figuras_tesis/validacion/`: por sitio, RGB antes, RGB después, diferencia de NDVI y la serie
del modelo, más `validacion_poligonos.csv`. Si conoces la fecha real de remoción de cada polígono,
ponla en `Datos/01_Crudos/fechas_remocion.csv` (columnas `archivo,fecha`); si no, se usa la fecha en
que el modelo detecta el cambio. Ojo: una celda mide ~36 km² y los polígonos ~4 ha, así que la señal
de la celda está diluida; las imágenes RGB/NDVI del polígono son la evidencia directa.

### 7. Actualización diaria gastando poca cuota de GEE

El plan no comercial de GEE da 540 000 EECU-segundos al mes y se renueva el día 1. Casi todo se gastó
en las exportaciones históricas; la actualización diaria ahora es mucho más barata:

* Reduce a 90 m en vez de 30 m (unas 9 veces menos cómputo). Cambiable con `SAT_ESCALA_INCREMENTAL_M`.
* No procesa escenas con más de 80 % de nubes (filtro por metadato, gratis): `SAT_NUBES_MAX_ESCENA`.
* Sólo vuelve 16 días atrás de la última fecha guardada (antes 30): `SAT_MARGEN_DIAS`.
* Si GEE responde "cuota agotada" se detiene en lugar de reintentar, y conserva lo ya guardado.

Programarlo todos los días a las 7:00 en Windows (ajusta las rutas):

```
schtasks /Create /SC DAILY /ST 07:00 /TN "Tesis diario" /TR "cmd /c cd /d C:\Users\DELL\Documents\Maestría\Tesis\Codigo && .venv\Scripts\python.exe orquestador_global.py diario --sin-scraping >> diario.log 2>&1"
```

Las fechas del historial no son consecutivas porque cada celda sólo tiene dato cuando pasa un
satélite y el cielo está despejado (Sentinel-2 cada ~5 días, Landsat 8/9 cada ~8, menos en lluvias).
Entre dos imágenes la app mantiene el último valor, hasta 32 días; después la celda queda en gris.

### 8. Validación con Hansen y resultados de los experimentos (sin GEE)

`Datos/01_Crudos/hansen_celdas.parquet` y `hansen_poligonos.csv` ya vienen calculados (Hansen GFC v1.13,
pérdida 2001-2025, dosel >= 30 %). Para recalcularlos: `python 08a_hansen_celdas.py` (descarga ~400 MB del
bucket público de Google, no usa cuota de Earth Engine).

```
cd Codigo_v2
python 07_figuras_validacion.py --sin-imagenes   # polígonos: año de pérdida de Hansen vs. modelo
python 08_resultados_experimentos.py             # E0 a E5 -> figuras_tesis/resultados/
```

`08` escribe `resultados.json`, tablas CSV por experimento y figuras (E0 Daymet vs. estaciones, E1 anomalías
por mes, sensibilidad a tau, curva PR de la LSTM frente a Hansen, mes de la primera alerta, mapas de Hansen
vs. alertas y de riesgo actual).

Además (13-dic):
- **Regla por presupuesto** (`E3.regla_presupuesto` en el json, `tablas/E3_regla_presupuesto.csv`,
  `E3_Antelacion_Presupuesto.png`): cada año se marca el 10 % de celdas con mayor probabilidad
  (`SAT_PRESUPUESTO` para cambiarlo). De ahí sale la antelación frente a la publicación de Hansen y la
  prueba de si marcar una celda anticipa pérdida al año siguiente.
- **Calibración y verificación** (`tablas/E5_calibracion_verificacion.csv`): los polígonos se dividen por
  grupos de sitios (los que comparten celda van juntos). Si sabes cuáles usaste de verdad para calibrar,
  crea `Datos/01_Crudos/roles_poligonos.csv` con columnas `sitio,rol` (`calibracion` o `verificacion`) y
  vuelve a correr 08. Corre antes 07 para que su CSV traiga la columna `celdas`.

### 9. Representatividad de los polígonos y densidad de la malla (sin GEE)

```
python 09_representatividad_malla.py             # -> figuras_tesis/representatividad/
```

Compara las celdas con polígono contra toda la malla (Kolmogorov-Smirnov y área de aplicabilidad de
Meyer y Pebesma, 2021), mide cuánto de su celda ocupa cada polígono y simula mallas ralas (1/2 a 1/9
de las celdas) para ver qué se pierde si se consulta menos área en Earth Engine. En tu equipo además
usa elevación, NDVI/BSI de referencia y calcula el submuestreo de escenas (`tablas/B_panel_rotativo.csv`).

## Qué cambia y por qué

| Problema en v1 | Solución en v2 | Módulo |
|---|---|---|
| Datos truncados al 30 de octubre de 2026: `range(2017, 2027)` y `meses_fin = 11` fijos en 02a | La fecha final es siempre "hoy" (o `SAT_FECHA_FIN`) | config.py |
| 1 dato al mes (mediana de Landsat 8); meses nublados interpolados | Cada escena de Landsat 8, Landsat 9 y Sentinel-2; sin interpolación | 02a |
| Sin factor de escala L2 ni máscara de nubes por píxel | Escala oficial + QA_PIXEL (Landsat) y Cloud Score+ (Sentinel-2); fracción de celda despejada | utils_gee |
| Radar en cero | Sentinel-1 VV y VH, promediado en escala lineal | 02a |
| Meses sin clima rellenados con 0 (0 °C es imposible en la región) | Estación → Daymet corregido (PyDaymet) → normal climatológica de la estación, sólo en días que Daymet aún no publica; origen marcado | 01e |
| Origen del clima decidido sólo por TMAX | Origen por variable (temperatura y lluvia) | 01e |
| 02b omitía todas las celdas `HEX_n` | Uniones siempre por `ID_POLIGONO` | todos |
| Wavelet que exigía serie regular | Línea base armónica con lluvia de 90 días como regresor; anomalía = observado − esperado | 03 |
| IF y LOF con variables distintas; convenciones −1/1 y 1/0 mezcladas; consenso nunca activo | Mismas variables, convención única 1 = anómalo | 04 |
| Contaminación fija: 5 % de meses anómalos en toda celda | Detectores entrenados con 2017–2019 y aplicados en modo novedad | 04 |
| 05a dejaba 11 de 12 variables en cero (columnas `_x/_y`) y etiquetas en 0 | Unión limpia; etiqueta = CONSENSO | 05 |
| Partición aleatoria con ventanas traslapadas | Celdas y periodos distintos en entrenamiento / validación / prueba | 05 |
| Entrena sin estandarizar e infiere estandarizado | Escalador ajustado en entrenamiento, guardado y reutilizado | 05, 06 |
| No se guardaba el modelo ni las figuras | Modelo, escalador, historial, métricas y figuras | 05 |
| Valores aleatorios (`np.random.uniform`) en la inferencia | Eliminados | 06 |
| Regla de NDVI decidía Alerta/Crítico | Opcional (`APLICAR_REGLA_NDVI`), desactivada; sólo para el experimento E4 | 06 |
| API repetía el dato mensual en cada día | Estado diario real + `EDAD_OBS_DIAS`; celdas con dato > 32 días = `SIN_OBS_RECIENTE` | 06 |

## Archivos

| Archivo | Función |
|---|---|
| `config.py` | Todos los parámetros (fechas, umbrales, variables, rutas) |
| `utils_gee.py` | Colecciones, máscaras de nubes, índices y extracción en Google Earth Engine |
| `01e_clima_diario.py` | Módulo 1: clima diario completo por estación (SMN + Daymet vía PyDaymet) |
| `02a_observaciones_satelitales.py` | Módulo 2: observaciones ópticas y de radar por celda |
| `02d_variables_fisicas.py` | Elevación y tipo de suelo por celda |
| `03_integracion_series.py` | Módulo 3: integración, línea base y variables derivadas |
| `04_deteccion_anomalias.py` | Módulo 4: Isolation Forest, LOF y consenso (incluye ablaciones para E1) |
| `05_lstm.py` | Módulo 5: secuencias y entrenamiento |
| `06_inferencia_diaria.py` | Módulo 6: probabilidad por observación, estado diario y archivo de la app |
| `orquestador_v2.py` | Ejecuta los módulos (modos inicial, consolidar, diario, reentrenar) |
| `generar_figuras_tesis.py` | Figuras de la tesis + `datos_tesis.txt` con las cifras |
| `backend_main_v2.py` | `backend/main.py` adaptado a datos diarios (reemplazarlo) |
| `frontend_App_v2.tsx` | `frontend/src/App.tsx` con celdas sin dato en gris (reemplazarlo) |

## Instalación
```
pip install pydaymet earthengine-api geopandas pandas pyarrow numpy scipy scikit-learn tensorflow joblib matplotlib pyproj sqlalchemy psycopg2-binary python-dotenv
earthengine authenticate
```
Variables de entorno (archivo `.env` o sistema):
```
GEE_PROYECTO=flash-physics-471715-s8
DB_CONNECTION_STRING=postgresql://usuario:contraseña@localhost:5432/climate_data
```

## Primera ejecución
1. Asegúrate de haber corrido de la v1: `00b` (malla), `01a` (estaciones) y `01d` (recorte INEGI).
2. `python orquestador_v2.py inicial`
   → crea en Google Earth Engine una tarea de exportación por satélite, año y lote de 2 000 celdas.
   Revisa su avance en https://code.earthengine.google.com/tasks (pueden tardar horas).
3. Descarga los CSV de la carpeta de Drive `SAT_Yucatan_v2` a `Datos/v2/descargas_gee/`.
4. `python orquestador_v2.py consolidar` → integra, detecta, entrena la LSTM e infiere.
5. Para el experimento E1:
   `python 04_deteccion_anomalias.py --ablacion sin_clima` y `--ablacion espectral`.
6. (Ya no es necesario copiar el backend ni el frontend: ver la sección de diciembre de 2026.)

## Operación diaria
```
python orquestador_v2.py diario
```
Programado con cron (Linux/Mac): `0 6 * * * cd /ruta/Codigo_v2 && python orquestador_v2.py diario >> bitacora.log 2>&1`
o con el Programador de tareas de Windows. Reentrenar periódicamente: `python orquestador_v2.py reentrenar`.

## Figuras y cifras para la tesis
```
python generar_figuras_tesis.py --salida ../figuras_tesis
python generar_figuras_tesis.py --salida ../figuras_tesis --celda HEX_2001 --fecha 2025-04-15
```
Copia el contenido de `figuras_tesis/` a la carpeta `Imagenes/` del proyecto de Overleaf.

## Qué se probó y qué no
- **Probado con datos sintéticos** (60 celdas, 10 años): 01e (fusión y corrección), 03, 04, 05, 06,
  el backend adaptado y el script de figuras. La cadena completa funciona de punta a punta.
- **No probado** (requiere conexión a Daymet y tu cuenta de Google Earth Engine): las descargas de 01e, 02a y 02d.
  La sintaxis está verificada. Si un nombre de colección o banda cambió en el catálogo de GEE,
  el error lo indicará en la primera ejecución; los identificadores usados son:
  `LANDSAT/LC08/C02/T1_L2`, `LANDSAT/LC09/C02/T1_L2`, `COPERNICUS/S2_SR_HARMONIZED`,
  `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`, `COPERNICUS/S1_GRD`,
  `USGS/SRTMGL1_003`.
  El modo incremental necesita que ya existan observaciones (corre antes `historico` y `consolidar`).

## Nota sobre Daymet
Daymet publica cada año completo varios meses después de que termina. Mientras tanto, los días
recientes sin dato de estación se completan con la normal climatológica (marcados como
`NORMAL_CLIMATOLOGICA`). Cuando Daymet publique el año, `01e` lo descarga automáticamente y esos
días se reemplazan; conviene reentrenar después.

## Decisiones que conviene revisar con tus directoras
- Periodo de referencia 2017–2019 (`REFERENCIA_INICIO/FIN`): si sabes de cambios en esos años en ciertas zonas, documentarlo.
- Umbral de fracción despejada (0.30), de vegetación (0.30 de NDVI) y edad máxima del dato (32 días).
- Si se conserva la regla de NDVI (`APLICAR_REGLA_NDVI`).
