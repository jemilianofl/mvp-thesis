"""
generar_figuras_tesis.py (pipeline v2)
--------------------------------------
Genera las figuras de la tesis que no produce el pipeline y escribe datos_tesis.txt
con las cifras que aparecen como [dato] en el documento. Sólo lee archivos.

Uso (desde Codigo_v2/):
    python generar_figuras_tesis.py --salida ../Imagenes
    python generar_figuras_tesis.py --salida ../Imagenes --celda HEX_2001 --fecha 2025-04-15

Figuras (copiar la carpeta resultante a Imagenes/ en Overleaf):
    Cap3/Densidad_Observaciones.png   Cap3/Clima_Origen.png
    Cap3/Linea_Base_Ejemplo.png       Cap3/Mapa_ES_SELVA.png
    Cap3/Trazado_Celda.png            Cap3/Correlacion_Variables.png
    Cap4/F_Anomalias_por_Mes.png      Cap4/Heatmap_Anomalias.png
    Cap4/LSTM_Curvas_Entrenamiento.png, Cap4/LSTM_Matriz_ROC.png (copiadas del módulo 05)
    Cap6/F_Distribucion_Probabilidad.png  Cap6/Mapa_Riesgo_Regional.png  Cap6/Mapa_Edad_Dato.png
"""
import argparse
import glob
import os
import shutil
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.facecolor": "white", "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
COLOR_NIVEL = {"ESTABLE": "#a5d6a7", "ALERTA": "#fdae61", "CRITICO": "#d73027", "SIN_OBS_RECIENTE": "#bdbdbd"}
R = {}  # cifras para la tesis


def ruta(*p):
    return os.path.join(*p)


def existe(p):
    if not os.path.exists(p):
        print(f"   [-] falta {p}")
        return False
    return True


def guardar(fig, salida, nombre):
    destino = ruta(salida, nombre)
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    fig.savefig(destino, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"   [ok] {destino}")


def malla():
    import geopandas as gpd
    g = gpd.read_file(config.RUTA_MALLA)
    g["ID_POLIGONO"] = g["ID_POLIGONO"].astype(str)
    R["celdas_malla"] = len(g)
    R["area_celda_km2_promedio"] = round(float((g.to_crs(6372).area / 1e6).mean()), 2)
    return g


def mapa(ax, g, valores, col, **kw):
    m = g.merge(valores, on="ID_POLIGONO", how="left")
    g.plot(ax=ax, color="#eeeeee", linewidth=0)
    m.dropna(subset=[col]).plot(ax=ax, column=col, linewidth=0, **kw)
    ax.set_xlabel("Longitud (°)"); ax.set_ylabel("Latitud (°)")


# ------------------------------------------------------------------ Cap. 3
def fig_densidad(g, salida):
    archivos = glob.glob(ruta(config.DIR_OPTICAS, "opticas_*.parquet"))
    if not archivos:
        return print("   [-] sin observaciones ópticas")
    opt = pd.concat([pd.read_parquet(f) for f in archivos])
    opt["FECHA"] = pd.to_datetime(opt["FECHA"])
    val = opt[opt["FRAC_VALIDA"] >= config.FRAC_VALIDA_MIN]
    R["escenas_celda_totales"] = len(opt)
    R["escenas_celda_validas"] = len(val)
    R["pct_escenas_descartadas_por_nubes"] = round(100 * (1 - len(val) / len(opt)), 1)
    R["observaciones_por_sensor"] = val["SENSOR"].value_counts().to_dict()
    anios = (val["FECHA"].max() - val["FECHA"].min()).days / 365.25
    por_celda = val.drop_duplicates(["ID_POLIGONO", "FECHA"]).groupby("ID_POLIGONO").size() / anios
    R["observaciones_por_celda_por_anio_mediana"] = round(float(por_celda.median()), 1)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    mapa(ax[0], g, por_celda.rename("OBS").reset_index(), "OBS", cmap="viridis", legend=True,
         legend_kwds={"label": "Observaciones válidas por año", "shrink": 0.8})
    ax[0].set_title("(a) Observaciones válidas por celda y año", fontweight="bold")
    t = val.groupby([val["FECHA"].dt.year, "SENSOR"]).size().unstack(fill_value=0)
    t.plot(kind="bar", stacked=True, ax=ax[1], color={"L5": "#9e9e9e", "L7": "#616161", "L8": "#1565c0", "L9": "#42a5f5", "S2": "#2e7d32"})
    ax[1].set_xlabel("Año"); ax[1].set_ylabel("Observaciones celda-fecha"); ax[1].set_title("(b) Aporte de cada sensor", fontweight="bold")
    guardar(fig, salida, "Cap3/Densidad_Observaciones.png")


def fig_clima_origen(salida):
    p = ruta(config.DIR_CLIMA, "clima_diario_estaciones.parquet")
    if not existe(p):
        return
    c = pd.read_parquet(p)
    c["FECHA"] = pd.to_datetime(c["FECHA"])
    R["clima_origen_precip_pct"] = (100 * c["ORIGEN_P"].value_counts(normalize=True)).round(1).to_dict()
    R["clima_origen_temp_pct"] = (100 * c["ORIGEN_T"].value_counts(normalize=True)).round(1).to_dict()
    R["clima_ultima_fecha"] = str(c["FECHA"].max().date())
    t = c.groupby([c["FECHA"].dt.year, "ORIGEN_P"]).size().unstack(fill_value=0)
    t = 100 * t.div(t.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(10, 4))
    t.plot(kind="bar", stacked=True, ax=ax, color={"ESTACION": "#2e7d32", "DAYMET_CORREGIDO": "#fb8c00", "DAYMET_SIN_CORREGIR": "#c62828", "NORMAL_CLIMATOLOGICA": "#9e9e9e"})
    ax.set_ylabel("% de días-estación"); ax.set_xlabel("Año"); ax.legend(title="Origen de la precipitación")
    ax.set_title("Origen del dato diario de precipitación por año", fontweight="bold")
    guardar(fig, salida, "Cap3/Clima_Origen.png")


def serie():
    p = ruta(config.DIR_SERIES, "serie_observaciones.parquet")
    return pd.read_parquet(p) if existe(p) else None


def elegir_celda(s, celda):
    if celda:
        return celda
    v = s[s["ES_SELVA"] == 1].groupby("ID_POLIGONO")["ANOM_NDVI"].min()
    return v.idxmin() if len(v) else None


def fig_linea_base(s, celda, salida):
    d = s[s["ID_POLIGONO"] == celda].sort_values("FECHA")
    fig, ax = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    ax[0].scatter(d["FECHA"], d["NDVI"], s=8, color="#2e7d32", label="NDVI observado")
    ax[0].plot(d["FECHA"], d["NDVI_ESPERADO"], color="black", lw=1.2, label="NDVI esperado (línea base)")
    ax[0].axvspan(pd.Timestamp(config.REFERENCIA_INICIO), pd.Timestamp(config.REFERENCIA_FIN), color="#e3f2fd", label="Periodo de referencia")
    ax[0].legend(fontsize=8, ncol=3); ax[0].set_title(f"Celda {celda}", fontweight="bold")
    ax[1].bar(d["FECHA"], d["ANOM_NDVI"], width=4, color=np.where(d["ANOM_NDVI"] < 0, "#c62828", "#1565c0"))
    ax[1].axhline(0, color="black", lw=0.8); ax[1].set_title("Anomalía = observado - esperado", fontweight="bold")
    guardar(fig, salida, "Cap3/Linea_Base_Ejemplo.png")


def fig_selva(g, salida):
    p = ruta(config.DIR_SERIES, "resumen_celdas.parquet")
    if not existe(p):
        return
    r = pd.read_parquet(p)
    R["celdas_con_observaciones"] = len(r)
    R["celdas_evaluables"] = int(r["EVALUABLE"].sum())
    R["celdas_vegetacion"] = int(r["ES_SELVA"].sum())
    R["dias_entre_observaciones_mediana"] = float(r["DIAS_ENTRE_OBS_MEDIANA"].median())
    R["rmse_linea_base_ndvi_mediana"] = round(float(r["RMSE_REF_NDVI"].median()), 4)
    R["pct_radar_imputado_mediana"] = round(float(r["PCT_RADAR_IMPUTADO"].median()), 1)
    r["CLASE"] = np.where(~r["EVALUABLE"], "No evaluable", np.where(r["ES_SELVA"] == 1, "Vegetación arbolada", "Otras coberturas"))
    m = g.merge(r[["ID_POLIGONO", "CLASE"]], on="ID_POLIGONO", how="left").fillna({"CLASE": "Sin observaciones"})
    fig, ax = plt.subplots(figsize=(8, 6))
    for clase, color in {"Vegetación arbolada": "#2e7d32", "Otras coberturas": "#d7b56d",
                         "No evaluable": "#90a4ae", "Sin observaciones": "#eeeeee"}.items():
        sub = m[m["CLASE"] == clase]
        if len(sub):
            sub.plot(ax=ax, color=color, linewidth=0, label=f"{clase} ({len(sub):,})")
    ax.legend(loc="lower right"); ax.set_title("Clasificación de celdas", fontweight="bold")
    guardar(fig, salida, "Cap3/Mapa_ES_SELVA.png")


def fig_trazado(s, celda, fecha, salida):
    d = s[s["ID_POLIGONO"] == celda].sort_values("FECHA")
    det_p = ruta(config.DIR_DETECCION, "detecciones.parquet")
    inf_p = ruta(config.DIR_INFERENCIA, "riesgo_observaciones.parquet")
    if os.path.exists(det_p):
        d = d.merge(pd.read_parquet(det_p).drop(columns=["ES_SELVA"]), on=["ID_POLIGONO", "FECHA"], how="left")
    if os.path.exists(inf_p):
        d = d.merge(pd.read_parquet(inf_p, columns=["ID_POLIGONO", "FECHA", "PROB_LSTM", "PROBABILIDAD_COLAPSO", "NIVEL_RIESGO"]),
                    on=["ID_POLIGONO", "FECHA"], how="left")
    clima = pd.read_parquet(ruta(config.DIR_SERIES, "clima_agregado.parquet"))
    clima = clima[clima["ESTACION_REF"] == d["ESTACION_REF"].iloc[0]]
    fig, ax = plt.subplots(5, 1, figsize=(11, 11), sharex=True)
    ax[0].scatter(d["FECHA"], d["NDVI"], s=6, color="#2e7d32", label="NDVI")
    ax[0].plot(d["FECHA"], d["NDVI_ESPERADO"], color="black", lw=1, label="NDVI esperado")
    ax[0].scatter(d["FECHA"], d["BSI"], s=6, color="#8d6e63", label="BSI")
    ax[0].legend(ncol=3, fontsize=8); ax[0].set_title(f"(a) Observaciones espectrales — celda {celda}", loc="left", fontweight="bold")
    ax[1].bar(clima["FECHA"], clima["PRECIP_DIA"], width=1, color="#90caf9", label="Lluvia diaria (mm)")
    ax1b = ax[1].twinx(); ax1b.plot(clima["FECHA"], clima["PRECIP_90D"], color="#0d47a1", label="Lluvia 90 días"); ax1b.grid(False)
    ax[1].set_title("(b) Clima diario de la estación asignada", loc="left", fontweight="bold")
    ax[1].legend(loc="upper left", fontsize=8); ax1b.legend(loc="upper right", fontsize=8)
    ax[2].plot(d["FECHA"], d["RADAR_VH"], color="#6a1b9a", label="VH (dB)"); ax[2].plot(d["FECHA"], d["RADAR_VV"], color="#ab47bc", label="VV (dB)")
    ax[2].legend(fontsize=8); ax[2].set_title("(c) Radar Sentinel-1", loc="left", fontweight="bold")
    if "SCORE_IF" in d:
        ax[3].plot(d["FECHA"], d["SCORE_IF"], color="gray", lw=0.8, label="Puntuación IF")
        for col, mk, colr, lab in [("ANOM_IF", "o", "#fb8c00", "IF"), ("ANOM_LOF", "s", "#1e88e5", "LOF"), ("CONSENSO", "*", "#c62828", "Consenso")]:
            m = d[col] == 1
            ax[3].scatter(d.loc[m, "FECHA"], d.loc[m, "SCORE_IF"], marker=mk, color=colr, s=40 if mk != "*" else 120, label=lab, zorder=3)
        ax[3].legend(ncol=4, fontsize=8)
    ax[3].set_title("(d) Observaciones anómalas por detector", loc="left", fontweight="bold")
    if "PROBABILIDAD_COLAPSO" in d:
        ax[4].plot(d["FECHA"], d["PROBABILIDAD_COLAPSO"], color="black")
        ax[4].axhspan(config.UMBRAL_ALERTA, config.UMBRAL_CRITICO, color="#fdae61", alpha=0.3, label="Alerta")
        ax[4].axhspan(config.UMBRAL_CRITICO, 100, color="#d73027", alpha=0.3, label="Crítico")
        ax[4].set_ylim(0, 100); ax[4].legend(fontsize=8)
    ax[4].set_title("(e) Probabilidad de cambio anómalo", loc="left", fontweight="bold")
    guardar(fig, salida, "Cap3/Trazado_Celda.png")
    if fecha:
        f = pd.Timestamp(fecha)
        fila = d[d["FECHA"] <= f].tail(1)
        if len(fila):
            x = fila.iloc[0]
            R[f"trazado_{celda}_{fecha}"] = {k: (round(float(x[k]), 4) if isinstance(x[k], (float, np.floating)) else x[k])
                                            for k in ["FECHA", "SENSORES", "FRAC_VALIDA", "NDVI", "NDVI_ESPERADO", "ANOM_NDVI",
                                                      "BSI", "RADAR_VH", "PRECIP_30D", "PRECIP_90D", "ESTRES_30D",
                                                      "ESTACION_REF", "SCORE_IF", "ANOM_IF", "ANOM_LOF", "CONSENSO",
                                                      "PROB_LSTM", "PROBABILIDAD_COLAPSO", "NIVEL_RIESGO"] if k in x}


def fig_correlacion(s, salida):
    d = s[s["ES_SELVA"] == 1][config.VARIABLES].dropna()
    if d.empty:
        return
    c = d.corr()
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(c.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(c)), c.columns, fontsize=8)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
    ax.grid(False); fig.colorbar(im, ax=ax, shrink=0.8, label="Correlación de Pearson")
    ax.set_title("Correlación entre variables (celdas de vegetación)", fontweight="bold")
    alta = [(a, b, round(float(c.loc[a, b]), 2)) for i, a in enumerate(c.columns) for b in c.columns[i + 1:] if abs(c.loc[a, b]) > 0.9]
    R["pares_correlacion_mayor_0.9"] = alta
    guardar(fig, salida, "Cap3/Correlacion_Variables.png")


# ------------------------------------------------------------------ Cap. 4
def fig_heatmap(salida):
    p = ruta(config.DIR_DETECCION, "detecciones.parquet")
    if not existe(p):
        return
    d = pd.read_parquet(p).dropna(subset=["CONSENSO"])
    d = d[d["ES_SELVA"] == 1]
    d["MES"] = d["FECHA"].dt.to_period("M").dt.to_timestamp()
    t = d.pivot_table(index="ID_POLIGONO", columns="MES", values="CONSENSO", aggfunc="mean") * 100
    t = t.loc[t.mean(axis=1).sort_values(ascending=False).index[:80]]
    fig, ax = plt.subplots(figsize=(13, 6))
    im = ax.imshow(t.values, aspect="auto", cmap="Reds", vmin=0, vmax=100, interpolation="nearest")
    paso = max(1, len(t.columns) // 12)
    ax.set_xticks(range(0, len(t.columns), paso), [c.strftime("%Y-%m") for c in t.columns[::paso]], rotation=45, ha="right", fontsize=8)
    ax.set_yticks([]); ax.set_ylabel(f"{len(t)} celdas con más anomalías"); ax.grid(False)
    fig.colorbar(im, ax=ax, label="% de observaciones del mes marcadas por consenso")
    ax.set_title("Anomalías por celda y mes", fontweight="bold")
    guardar(fig, salida, "Cap4/Heatmap_Anomalias.png")


def fig_anomalias_mes(salida):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(1, 13)
    hubo = False
    for suf, lab, color, off in [("", "Con clima", "#c62828", 0.2), ("_sin_clima", "Sin clima", "#757575", -0.2)]:
        p = ruta(config.DIR_DETECCION, f"detecciones{suf}.parquet")
        if not os.path.exists(p):
            continue
        d = pd.read_parquet(p).dropna(subset=["CONSENSO"])
        d = d[d["ES_SELVA"] == 1]
        mon = ~((d["FECHA"] >= config.REFERENCIA_INICIO) & (d["FECHA"] <= config.REFERENCIA_FIN))
        t = d[mon].groupby(d["FECHA"].dt.month)["CONSENSO"].mean().reindex(x, fill_value=0) * 100
        R[f"pct_consenso_monitoreo{suf or '_con_clima'}"] = round(float(100 * d.loc[mon, "CONSENSO"].mean()), 2)
        ax.bar(x + off, t.values, 0.4, color=color, label=lab)
        hubo = True
    if not hubo:
        return plt.close(fig)
    ax.axvspan(2.5, 5.5, color="#ffe082", alpha=0.35, label="Fin de temporada seca")
    ax.set_xticks(x); ax.set_xticklabels(MESES); ax.set_ylabel("% de observaciones anómalas (consenso)")
    ax.legend(); ax.set_title("Anomalías por mes del año, con y sin variables climáticas", fontweight="bold")
    guardar(fig, salida, "Cap4/F_Anomalias_por_Mes.png")


def copiar_lstm(salida):
    for n in ["LSTM_Curvas_Entrenamiento.png", "LSTM_Matriz_ROC.png"]:
        p = ruta(config.DIR_MODELO, n)
        if os.path.exists(p):
            os.makedirs(ruta(salida, "Cap4"), exist_ok=True)
            shutil.copy(p, ruta(salida, "Cap4", n))
            print(f"   [ok] {ruta(salida, 'Cap4', n)}")
    p = ruta(config.DIR_MODELO, "metricas.json")
    if os.path.exists(p):
        import json
        R["lstm_metricas"] = json.load(open(p, encoding="utf-8"))


# ------------------------------------------------------------------ Cap. 6
def figs_operacion(g, salida):
    p = ruta(config.DIR_INFERENCIA, "estado_actual.parquet")
    o = ruta(config.DIR_INFERENCIA, "riesgo_observaciones.parquet")
    if not (existe(p) and existe(o)):
        return
    act = pd.read_parquet(p)
    obs = pd.read_parquet(o)
    dia = act["FECHA"].max()
    R["fecha_estado_actual"] = str(pd.Timestamp(dia).date())
    R["niveles_estado_actual"] = act["NIVEL_RIESGO"].value_counts().to_dict()
    R["edad_dato_mediana_dias"] = float(act["EDAD_OBS_DIAS"].median())
    R["pct_celdas_con_dato_menor_16_dias"] = round(float(100 * (act["EDAD_OBS_DIAS"] <= 16).mean()), 1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].hist(obs["PROBABILIDAD_COLAPSO"].dropna(), bins=50, color="#546e7a"); ax[0].set_yscale("log")
    for u in [config.UMBRAL_ALERTA, config.UMBRAL_CRITICO]:
        ax[0].axvline(u, ls="--", color="red")
    ax[0].set_xlabel("Probabilidad (%)"); ax[0].set_ylabel("Observaciones"); ax[0].set_title("(a) Distribución de la probabilidad", fontweight="bold")
    ax[1].scatter(obs["ANOM_NDVI"], obs["PROBABILIDAD_COLAPSO"], s=2, alpha=0.2, color="#37474f")
    ax[1].set_xlabel("Anomalía de NDVI"); ax[1].set_ylabel("Probabilidad (%)"); ax[1].set_title("(b) Probabilidad frente a la anomalía de NDVI", fontweight="bold")
    guardar(fig, salida, "Cap6/F_Distribucion_Probabilidad.png")

    m = g.merge(act[["ID_POLIGONO", "NIVEL_RIESGO"]], on="ID_POLIGONO", how="left")
    fig, ax = plt.subplots(figsize=(8, 6))
    m[m["NIVEL_RIESGO"].isna()].plot(ax=ax, color="#f5f5f5", linewidth=0)
    for nivel, color in COLOR_NIVEL.items():
        sub = m[m["NIVEL_RIESGO"] == nivel]
        if len(sub):
            sub.plot(ax=ax, color=color, linewidth=0, label=f"{nivel.replace('_', ' ').capitalize()} ({len(sub):,})")
    ax.legend(loc="lower right"); ax.set_title(f"Nivel de riesgo por celda, {pd.Timestamp(dia):%Y-%m-%d}", fontweight="bold")
    guardar(fig, salida, "Cap6/Mapa_Riesgo_Regional.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    mapa(ax, g, act[["ID_POLIGONO", "EDAD_OBS_DIAS"]], "EDAD_OBS_DIAS", cmap="magma_r", legend=True,
         vmin=0, vmax=config.EDAD_MAX_DIAS * 1.5, legend_kwds={"label": "Días desde la última observación", "shrink": 0.8})
    ax.set_title(f"Edad del dato por celda, {pd.Timestamp(dia):%Y-%m-%d}", fontweight="bold")
    guardar(fig, salida, "Cap6/Mapa_Edad_Dato.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salida", default="figuras_tesis")
    ap.add_argument("--celda", default=None)
    ap.add_argument("--fecha", default=None, help="AAAA-MM-DD para la tabla de recorrido de una celda")
    a = ap.parse_args()
    g = malla()
    print("Cap. 3"); fig_densidad(g, a.salida); fig_clima_origen(a.salida); fig_selva(g, a.salida)
    s = serie()
    if s is not None:
        celda = elegir_celda(s, a.celda)
        R["celda_ejemplo"] = celda
        if celda:
            fig_linea_base(s, celda, a.salida)
            fig_trazado(s, celda, a.fecha, a.salida)
        fig_correlacion(s, a.salida)
    print("Cap. 4"); fig_anomalias_mes(a.salida); fig_heatmap(a.salida); copiar_lstm(a.salida)
    print("Cap. 6"); figs_operacion(g, a.salida)
    with open("datos_tesis.txt", "w", encoding="utf-8") as fh:
        for k, v in R.items():
            fh.write(f"{k}: {v}\n")
    print("\nCifras para la tesis (datos_tesis.txt):")
    print(open("datos_tesis.txt", encoding="utf-8").read())


if __name__ == "__main__":
    main()
