"""
Módulo 08: resultados de los experimentos E0 a E5 de la tesis (Capítulo 4), sin Earth Engine.

Lee lo que ya produjo el pipeline y la referencia de Hansen por celda (08a_hansen_celdas.py) y
escribe en figuras_tesis/resultados/:
  * resultados.json      todas las cifras (para la presentación y los \\dato{} de la tesis)
  * tablas/*.csv          una tabla por experimento
  * *.png                 figuras de resultados

Definiciones (Capítulo 4 de la tesis):
  * Referencia de Hansen: una celda-año es positiva si la pérdida es >= tau % de la celda
    (tau = 1 %; se repite con 0.5, 2 y 5 %). Sólo celdas de vegetación (ES_SELVA = 1) y años de
    monitoreo (después de la referencia y hasta el último año de Hansen).
  * Predicción celda-año: positiva si al menos MIN_MARCAS observaciones del año están marcadas
    (1 = definición de la tesis; también se reporta con 3 para ver el efecto de exigir persistencia).
  * McNemar: sobre los aciertos de dos detectores en las mismas celdas-año.
  * Regla operativa (presupuesto): cada año se marca sólo el 10 % de celdas con mayor
    probabilidad de la LSTM (SAT_PRESUPUESTO). Con ella se mide la antelación real.
  * Antelación (regla >= 1, sólo referencia): para celdas-año positivas en Hansen y con alerta, días entre la primera alerta
    del año y (a) el 31 de diciembre de ese año y (b) el 1 de abril del año siguiente, fecha
    aproximada en que se publica cada actualización anual de Hansen.

Uso (desde Codigo_v2/, después de correr el modelo y 07_figuras_validacion.py):
  python 08_resultados_experimentos.py
"""
import argparse
import json
import os
import warnings

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

import config

warnings.filterwarnings("ignore")

SALIDA_DEF = os.path.abspath(os.path.join(config.DIR_BASE, "..", "figuras_tesis", "resultados"))
RUTA_HANSEN = os.path.join(config.DIR_DATOS, "01_Crudos", "hansen_celdas.parquet")
RUTA_VALIDACION = os.environ.get("SAT_RUTA_VALIDACION", os.path.abspath(os.path.join(config.DIR_BASE, "..", "figuras_tesis", "validacion", "validacion_poligonos.csv")))
TAU_PRINCIPAL = 1.0
TAUS = [0.5, 1.0, 2.0, 5.0]
ANIO_INI = int(config.REFERENCIA_FIN[:4]) + 1
COLORES = {"IF": "#2563eb", "LOF": "#16a34a", "Consenso": "#dc2626", "LSTM": "#f59e0b",
           "espectral": "#7c3aed", "sin_clima": "#0891b2", "completo": "#dc2626"}
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]


def r3(x, n=3):
    try:
        return None if x is None or not np.isfinite(x) else round(float(x), n)
    except TypeError:
        return x


def leer(ruta, columnas=None):
    if not os.path.exists(ruta):
        print(f"   [!] No existe {ruta}")
        return None
    if columnas:
        import pyarrow.parquet as pq
        disponibles = set(pq.read_schema(ruta).names)
        columnas = [c for c in columnas if c in disponibles]
    df = pd.read_parquet(ruta, columns=columnas)
    if "ID_POLIGONO" in df:
        df["ID_POLIGONO"] = df["ID_POLIGONO"].astype(str)
    if "FECHA" in df:
        df["FECHA"] = pd.to_datetime(df["FECHA"])
    return df


def guardar_fig(fig, salida, nombre):
    fig.savefig(os.path.join(salida, nombre), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"   figura {nombre}")


# ------------------------------------------------------------------ métricas
def matriz(y, yhat):
    y, yhat = np.asarray(y, bool), np.asarray(yhat, bool)
    vp, fp = int((y & yhat).sum()), int((~y & yhat).sum())
    fn, vn = int((y & ~yhat).sum()), int((~y & ~yhat).sum())
    p = vp / (vp + fp) if vp + fp else np.nan
    e = vp / (vp + fn) if vp + fn else np.nan
    f1 = 2 * p * e / (p + e) if p and e and np.isfinite(p) and np.isfinite(e) else np.nan
    k = cohen_kappa_score(y, yhat) if len(set(y)) > 1 or len(set(yhat)) > 1 else np.nan
    return {"n": int(len(y)), "positivos_referencia": int(y.sum()), "alertas": int(yhat.sum()),
            "VP": vp, "FP": fp, "FN": fn, "VN": vn, "precision": r3(p), "exhaustividad": r3(e),
            "f1": r3(f1), "kappa": r3(k), "tasa_alerta": r3(yhat.mean())}


def ranking(y, score, anios=None, presupuesto=0.10):
    """Métricas que no dependen de un umbral: con ~80 observaciones por celda y año, la regla
    "al menos una marca" alerta casi todas las celdas-año, así que se evalúa el ORDEN.
    score = fracción de observaciones marcadas en el año (o probabilidad máxima de la LSTM).
    prec_presupuesto: precisión si sólo se revisa el 10 % de celdas-año con mayor puntaje.
    auc_dentro_anio: AUC promedio calculado año por año (quita el efecto de años secos regionales)."""
    y, score = np.asarray(y, bool), np.asarray(score, float)
    out = {"prevalencia": r3(y.mean())}
    if len(set(y)) < 2:
        return out
    k = max(1, int(presupuesto * len(y)))
    top = np.argsort(-score, kind="stable")[:k]
    out.update({"roc_auc": r3(roc_auc_score(y, score)), "pr_auc": r3(average_precision_score(y, score)),
                "precision_presupuesto_10pct": r3(y[top].mean()), "exhaustividad_presupuesto_10pct": r3(y[top].sum() / y.sum()),
                "lift_presupuesto_10pct": r3(y[top].mean() / y.mean(), 2)})
    if anios is not None:
        anios = np.asarray(anios)
        a = [roc_auc_score(y[anios == t], score[anios == t]) for t in np.unique(anios) if len(set(y[anios == t])) > 1]
        out["auc_dentro_anio"] = r3(np.mean(a)) if a else None
    return out


def mcnemar(y, a, b):
    """n01: acierta sólo a; n10: acierta sólo b."""
    y = np.asarray(y, bool)
    ok_a, ok_b = np.asarray(a, bool) == y, np.asarray(b, bool) == y
    n01, n10 = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    if n01 + n10 == 0:
        return {"n01": n01, "n10": n10, "chi2": 0.0, "p": 1.0, "significativa": False}
    c = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    p = float(chi2.sf(c, 1))
    return {"n01": n01, "n10": n10, "chi2": r3(c, 2), "p": float(f"{p:.3g}"), "significativa": bool(p < 0.05)}


# ------------------------------------------------------------------ celda-año
def hansen_ref(celdas_veg):
    h = leer(RUTA_HANSEN)
    if h is None:
        raise SystemExit("Falta hansen_celdas.parquet: corre primero 08a_hansen_celdas.py")
    h = h[h["ID_POLIGONO"].isin(celdas_veg) & (h["ANIO"] >= ANIO_INI)]
    return h[["ID_POLIGONO", "ANIO", "PERDIDA_PCT_CELDA", "PERDIDA_HA"]]


def por_celda_anio(df, banderas):
    """Número de observaciones evaluadas y de marcas por celda y año."""
    d = df.assign(ANIO=df["FECHA"].dt.year)
    agg = {"N_OBS": ("FECHA", "size")}
    agg.update({f"N_{b}": (b, "sum") for b in banderas})
    return d.groupby(["ID_POLIGONO", "ANIO"]).agg(**agg).reset_index()


def unir(ca, h):
    u = ca.merge(h, on=["ID_POLIGONO", "ANIO"], how="inner")
    return u[u["N_OBS"] > 0]


# ------------------------------------------------------------------ E0
def e0_clima(res, salida):
    print("E0: Daymet frente a estaciones")
    clima = leer(os.path.join(config.DIR_CLIMA, "clima_diario_estaciones.parquet"))
    dm = leer(os.path.join(config.DIR_CLIMA, "daymet_en_estaciones.parquet"))
    if clima is None or dm is None or dm.empty:
        res["E0"] = None
        return
    clima["ESTACION"] = clima["ESTACION"].astype(str)
    dm["ESTACION"] = dm["ESTACION"].astype(str)
    d = clima.merge(dm[["ESTACION", "FECHA", "TMAX_G", "TMIN_G", "PRECIP_G"]], on=["ESTACION", "FECHA"], how="inner")
    d["MES"] = d["FECHA"].dt.month
    cal = d["FECHA"].dt.year <= 2021          # factores con 2017-2021 (tesis), evaluación 2022 en adelante
    eva = d["FECHA"].dt.year >= 2022
    filas, figdat = [], {}
    for var, var_g, origen, aditiva, unidad in [("TMAX", "TMAX_G", "ORIGEN_T", True, "°C"),
                                                ("TMIN", "TMIN_G", "ORIGEN_T", True, "°C"),
                                                ("PRECIP", "PRECIP_G", "ORIGEN_P", False, "mm")]:
        x = d[(d[origen] == "ESTACION")].dropna(subset=[var, var_g])
        c, e = x[cal.loc[x.index]], x[eva.loc[x.index]].copy()
        if c.empty or e.empty:
            continue
        g = c.groupby(["ESTACION", "MES"])
        if aditiva:
            f = (g[var].mean() - g[var_g].mean()).rename("F")
            e = e.join(f, on=["ESTACION", "MES"])
            e["CORR"] = e[var_g] + e["F"].fillna(0)
        else:
            f = (g[var].mean() / g[var_g].mean().replace(0, np.nan)).clip(upper=3).rename("F")
            e = e.join(f, on=["ESTACION", "MES"])
            e["CORR"] = e[var_g] * e["F"].fillna(1)
        if not aditiva:   # la lluvia se compara en totales mensuales (los días aislados son muy ruidosos)
            e["YM"] = e["FECHA"].dt.to_period("M")
            m = e.groupby(["ESTACION", "YM"]).agg(n=(var, "size"), O=(var, "sum"), G=(var_g, "sum"), C=("CORR", "sum"))
            e2 = m[m["n"] >= 25]
            o, gg, cc, unidad = e2["O"], e2["G"], e2["C"], "mm/mes"
        else:
            o, gg, cc = e[var], e[var_g], e["CORR"]
        fila = {"variable": var, "unidad": unidad, "n": int(len(o)),
                "sesgo_antes": r3((gg - o).mean(), 2), "sesgo_despues": r3((cc - o).mean(), 2),
                "rmse_antes": r3(np.sqrt(((gg - o) ** 2).mean()), 2), "rmse_despues": r3(np.sqrt(((cc - o) ** 2).mean()), 2),
                "mae_antes": r3((gg - o).abs().mean(), 2), "mae_despues": r3((cc - o).abs().mean(), 2),
                "r_antes": r3(np.corrcoef(gg, o)[0, 1]), "r_despues": r3(np.corrcoef(cc, o)[0, 1])}
        filas.append(fila)
        figdat[var] = (o.values, gg.values, cc.values, unidad)
    origen = {}
    for col in ["ORIGEN_P", "ORIGEN_T"]:
        origen[col] = {k: r3(v, 1) for k, v in (100 * clima[col].value_counts(normalize=True)).items()}
    res["E0"] = {"tabla": filas, "origen_pct": origen, "periodo_calibracion": "2017-2021", "periodo_evaluacion": "2022+"}
    pd.DataFrame(filas).to_csv(os.path.join(salida, "tablas", "E0_clima.csv"), index=False, encoding="utf-8-sig")
    if figdat:
        fig, axs = plt.subplots(1, len(figdat), figsize=(4.2 * len(figdat), 4))
        for ax, (var, (o, g, c, u)) in zip(np.atleast_1d(axs), figdat.items()):
            idx = np.random.default_rng(0).choice(len(o), min(len(o), 4000), replace=False)
            ax.scatter(o[idx], g[idx], s=3, alpha=0.3, color="#9ca3af", label="Daymet original")
            ax.scatter(o[idx], c[idx], s=3, alpha=0.3, color="#2563eb", label="Daymet corregido")
            lo, hi = np.nanmin(o), np.nanmax(o)
            ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
            ax.set_xlabel(f"Estación ({u})"); ax.set_ylabel(f"Daymet ({u})"); ax.set_title(var)
        np.atleast_1d(axs)[0].legend(markerscale=4, fontsize=8)
        fig.suptitle("E0 · Daymet frente a estaciones del SMN (evaluación 2022 en adelante)")
        guardar_fig(fig, salida, "E0_Daymet_vs_Estaciones.png")


# ------------------------------------------------------------------ E1 y E2
def e1_e2_detectores(res, salida, celdas_veg, h):
    print("E1/E2: detectores y conjuntos de variables")
    variantes = {"completo": "detecciones.parquet", "sin_clima": "detecciones_sin_clima.parquet",
                 "espectral": "detecciones_espectral.parquet"}
    nombres = {"completo": "Todas", "sin_clima": "Sin clima", "espectral": "Sólo espectrales"}
    filas, meses, preds, rk = [], {}, {}, []
    for v, archivo in variantes.items():
        d = leer(os.path.join(config.DIR_DETECCION, archivo), ["ID_POLIGONO", "FECHA", "ANOM_IF", "ANOM_LOF", "CONSENSO"])
        if d is None:
            continue
        d = d.dropna(subset=["CONSENSO"])
        d = d[d["ID_POLIGONO"].isin(celdas_veg)]
        mon = d[d["FECHA"].dt.year >= ANIO_INI]
        # Distribución mensual de las anomalías de consenso en monitoreo (H1)
        dist = mon[mon["CONSENSO"] == 1]["FECHA"].dt.month.value_counts(normalize=True).reindex(range(1, 13), fill_value=0)
        tasa = mon.groupby(mon["FECHA"].dt.month)["CONSENSO"].mean().reindex(range(1, 13))
        meses[v] = {"pct_anomalias_mar_may": r3(100 * dist.loc[[3, 4, 5]].sum(), 1),
                    "distribucion_mensual_pct": [r3(100 * x, 2) for x in dist.values],
                    "tasa_mensual_pct": [r3(100 * x, 2) for x in tasa.values],
                    "pct_consenso_monitoreo": r3(100 * mon["CONSENSO"].mean(), 2)}
        ca = unir(por_celda_anio(mon, ["ANOM_IF", "ANOM_LOF", "CONSENSO"]), h)
        y = ca["PERDIDA_PCT_CELDA"] >= TAU_PRINCIPAL
        for det, col in [("IF", "N_ANOM_IF"), ("LOF", "N_ANOM_LOF"), ("Consenso", "N_CONSENSO")]:
            for k in (1, 3):
                m = matriz(y, ca[col] >= k)
                filas.append({"detector": det, "variables": nombres[v], "min_marcas": k, **m})
            rk.append({"detector": det, "variables": nombres[v],
                       **ranking(y, ca[col] / ca["N_OBS"], ca["ANIO"].values)})
            preds[(v, det)] = ca[col] >= 1
        if v == "completo":
            base = ca
    tabla = pd.DataFrame(filas)
    tabla.to_csv(os.path.join(salida, "tablas", "E1_E2_detectores_vs_hansen.csv"), index=False, encoding="utf-8-sig")
    res["E1"] = {"meses": meses, "nota": "consenso en celdas de vegetación, años de monitoreo"}
    res["E2"] = {"tabla": tabla.to_dict("records"), "tau": TAU_PRINCIPAL, "ranking": rk}
    pd.DataFrame(rk).to_csv(os.path.join(salida, "tablas", "E1_E2_ranking_vs_hansen.csv"), index=False, encoding="utf-8-sig")
    if "base" in locals():
        y = base["PERDIDA_PCT_CELDA"] >= TAU_PRINCIPAL
        res["E2"]["mcnemar"] = {
            "IF_vs_LOF": mcnemar(y, preds[("completo", "IF")], preds[("completo", "LOF")]),
            "IF_vs_Consenso": mcnemar(y, preds[("completo", "IF")], preds[("completo", "Consenso")]),
            "LOF_vs_Consenso": mcnemar(y, preds[("completo", "LOF")], preds[("completo", "Consenso")])}
        res["E2"]["prevalencia_hansen"] = r3(y.mean())
        res["E2"]["celdas_anio"] = int(len(base))
    if meses:
        fig, ax = plt.subplots(figsize=(8, 3.8))
        for v, m in meses.items():
            ax.plot(range(1, 13), m["tasa_mensual_pct"], marker="o", color=COLORES[v],
                    label=f"{nombres[v]} (mar–may: {m['pct_anomalias_mar_may']:.0f} % de las anomalías)")
        ax.axvspan(2.5, 5.5, color="#fde68a", alpha=0.35, label="Temporada seca (mar–may)")
        ax.set_xticks(range(1, 13)); ax.set_xticklabels(MESES)
        ax.set_ylabel("% de observaciones anómalas (consenso)")
        ax.set_title("E1 · Anomalías por mes con distintos conjuntos de variables (monitoreo, celdas de vegetación)")
        ax.legend(fontsize=8, frameon=False)
        guardar_fig(fig, salida, "E1_Anomalias_por_Mes.png")
    return base if "base" in locals() else None


# ------------------------------------------------------------------ E3, E4 y sensibilidad a tau
PRESUPUESTO = float(os.environ.get("SAT_PRESUPUESTO", 0.10))
PUBLICACION_HANSEN_MMDD = "04-01"


def regla_presupuesto(ca, d, salida):
    """Regla operativa de decisión celda-año: cada año se marca sólo el PRESUPUESTO (10 %) de celdas
    con mayor probabilidad máxima de la LSTM, como si un equipo de campo pudiera revisar esa fracción.
    Sustituye a "al menos una alerta", que marca ~98 % de las celdas-año.
    Antelación: fecha en que la probabilidad de la celda alcanza por primera vez en el año el umbral
    de ese año (el P_MAX de la última celda dentro del presupuesto), frente a la publicación de Hansen.
    Anticipación: si la bandera del año Y-1 eleva la probabilidad de pérdida NUEVA en el año Y."""
    ca = ca.copy()
    y = (ca["PERDIDA_PCT_CELDA"] >= TAU_PRINCIPAL).values
    rk = ca.groupby("ANIO")["P_MAX"].rank(pct=True, ascending=False, method="first")
    ca["BANDERA"] = (rk <= PRESUPUESTO).values
    umbral = ca[ca["BANDERA"]].groupby("ANIO")["P_MAX"].min().rename("UMBRAL_ANIO")
    out = {"presupuesto": PRESUPUESTO, "puntaje": "P_MAX por año", **matriz(y, ca["BANDERA"])}
    out["lift"] = r3(out["precision"] / y.mean(), 2) if out["precision"] == out["precision"] else None
    out["por_anio"] = []
    for a, g in ca.groupby("ANIO"):
        yy = (g["PERDIDA_PCT_CELDA"] >= TAU_PRINCIPAL).values
        m = matriz(yy, g["BANDERA"])
        out["por_anio"].append({"anio": int(a), "prevalencia": r3(yy.mean()), "umbral_p": r3(umbral.get(a), 2),
                                "precision": m["precision"], "exhaustividad": m["exhaustividad"],
                                "lift": r3(m["precision"] / yy.mean(), 2) if yy.mean() and m["precision"] == m["precision"] else None})
    ca["FECHA_ALERTA_PRESUPUESTO"] = pd.NaT
    if d is not None and len(umbral):
        dd = d[["ID_POLIGONO", "ANIO", "FECHA", "P"]].merge(umbral, left_on="ANIO", right_index=True)
        f = dd[dd["P"] >= dd["UMBRAL_ANIO"]].groupby(["ID_POLIGONO", "ANIO"])["FECHA"].min().rename("F")
        ca = ca.merge(f, on=["ID_POLIGONO", "ANIO"], how="left")
        ca["FECHA_ALERTA_PRESUPUESTO"] = ca["F"].where(ca["BANDERA"])
        ca = ca.drop(columns="F")
        vp = ca[ca["BANDERA"] & y & ca["FECHA_ALERTA_PRESUPUESTO"].notna()]
        if len(vp):
            publ = pd.to_datetime((vp["ANIO"] + 1).astype(str) + "-" + PUBLICACION_HANSEN_MMDD)
            dias = (publ - vp["FECHA_ALERTA_PRESUPUESTO"]).dt.days
            mes = vp["FECHA_ALERTA_PRESUPUESTO"].dt.month
            out["antelacion"] = {"celdas_anio_detectadas": int(len(vp)),
                                 "mediana_dias_antes_publicacion_hansen": r3(dias.median(), 0),
                                 "p25_dias": r3(dias.quantile(.25), 0), "p75_dias": r3(dias.quantile(.75), 0),
                                 "mes_mediano_alerta": int(mes.median()),
                                 "pct_alerta_primer_semestre": r3(100 * (mes <= 6).mean(), 1)}
            fig, ax = plt.subplots(figsize=(7, 3.4))
            cnt = mes.value_counts().reindex(range(1, 13), fill_value=0)
            ax.bar(range(1, 13), cnt.values, color=COLORES["LSTM"])
            ax.set_xticks(range(1, 13)); ax.set_xticklabels(MESES); ax.set_ylabel("Celdas-año")
            ax.set_title(f"Mes de alerta (presupuesto {PRESUPUESTO:.0%}) en celdas con pérdida según Hansen\n"
                         f"mediana: {out['antelacion']['mediana_dias_antes_publicacion_hansen']:.0f} días antes de la publicación anual de Hansen")
            guardar_fig(fig, salida, "E3_Antelacion_Presupuesto.png")
    # Anticipación: bandera en Y-1 frente a pérdida nueva en Y (celdas sin pérdida en Y-1)
    prev = ca[["ID_POLIGONO", "ANIO", "BANDERA"]].assign(Y=y)
    prev["ANIO"] = prev["ANIO"] + 1
    m = ca[["ID_POLIGONO", "ANIO"]].assign(Y=y).merge(prev, on=["ID_POLIGONO", "ANIO"], suffixes=("", "_PREV"))
    m = m[~m["Y_PREV"]]
    if len(m) and m["BANDERA"].any():
        a, b = m.loc[m["BANDERA"], "Y"].mean(), m.loc[~m["BANDERA"], "Y"].mean()
        out["anticipacion_anio_siguiente"] = {"n": int(len(m)), "p_perdida_con_bandera_previa": r3(a),
                                              "p_perdida_sin_bandera_previa": r3(b), "riesgo_relativo": r3(a / b, 2) if b else None}
    ca[["ID_POLIGONO", "ANIO", "P_MAX", "BANDERA", "FECHA_ALERTA_PRESUPUESTO", "PERDIDA_PCT_CELDA"]] \
        .to_csv(os.path.join(salida, "tablas", "E3_regla_presupuesto.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(out["por_anio"]).to_csv(os.path.join(salida, "tablas", "E3_presupuesto_por_anio.csv"), index=False, encoding="utf-8-sig")
    return out


def e3_e4_lstm(res, salida, celdas_veg, h, malla):
    print("E3/E4: red LSTM, regla de NDVI y sensibilidad a tau")
    r = leer(os.path.join(config.DIR_INFERENCIA, "riesgo_observaciones.parquet"),
             ["ID_POLIGONO", "FECHA", "NDVI", "PROB_LSTM", "PROB_SUAVIZADA", "PROBABILIDAD_COLAPSO",
              "ANOM_IF", "ANOM_LOF", "CONSENSO"])
    if r is None:
        res["E3"] = None
        return
    met_path = os.path.join(config.DIR_MODELO, "metricas.json")
    fidelidad = None
    if os.path.exists(met_path):
        with open(met_path, encoding="utf-8") as fh:
            met = json.load(fh)
        fidelidad = met.get("prueba_fidelidad_vs_consenso")
        res["LSTM_entrenamiento"] = {k: met.get(k) for k in ["n_celdas", "n_secuencias", "cortes", "epocas_entrenadas", "ventana"]}
    r = r[r["ID_POLIGONO"].isin(celdas_veg) & (r["FECHA"].dt.year >= ANIO_INI)].copy()
    p = r["PROB_SUAVIZADA"] if "PROB_SUAVIZADA" in r else r["PROBABILIDAD_COLAPSO"]
    import importlib.util
    spec = importlib.util.spec_from_file_location("m06", os.path.join(config.DIR_BASE, "06_inferencia_diaria.py"))
    m06 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m06)
    r["ALERTA_LSTM"] = (p > config.UMBRAL_ALERTA).astype(int)
    r["ALERTA_NDVI"] = (m06.regla_ndvi(r["NDVI"].values, np.zeros(len(r))) > config.UMBRAL_ALERTA).astype(int)
    r["ALERTA_AMBAS"] = (m06.regla_ndvi(r["NDVI"].values, p.values) > config.UMBRAL_ALERTA).astype(int)
    r["P"] = p
    d = r.assign(ANIO=r["FECHA"].dt.year)
    ca = d.groupby(["ID_POLIGONO", "ANIO"]).agg(
        N_OBS=("FECHA", "size"), P_MAX=("P", "max"), P_P90=("P", lambda x: np.nanpercentile(x, 90)),
        N_ALERTA_LSTM=("ALERTA_LSTM", "sum"), N_ALERTA_NDVI=("ALERTA_NDVI", "sum"), N_ALERTA_AMBAS=("ALERTA_AMBAS", "sum"),
        N_CONSENSO=("CONSENSO", "sum"), N_ANOM_IF=("ANOM_IF", "sum"), N_ANOM_LOF=("ANOM_LOF", "sum")).reset_index()
    primera = d[d["ALERTA_LSTM"] == 1].groupby(["ID_POLIGONO", "ANIO"])["FECHA"].min().rename("PRIMERA_ALERTA")
    ca = unir(ca.merge(primera, on=["ID_POLIGONO", "ANIO"], how="left"), h)

    # Celdas de prueba de la LSTM (misma partición determinista que 05_lstm.py)
    celdas_prueba, corte_va = None, None
    try:
        spec = importlib.util.spec_from_file_location("m05", os.path.join(config.DIR_BASE, "05_lstm.py"))
        m05 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m05)
        df5 = m05.cargar()
        _, _, c_te = m05.particion_celdas(df5["ID_POLIGONO"].unique())
        celdas_prueba = set(map(str, c_te))
        corte_va = pd.Timestamp((res.get("LSTM_entrenamiento") or {}).get("cortes", {}).get("validacion", config.LSTM_CORTE_VALIDACION))
    except Exception as e:
        print(f"   [!] No se pudo reconstruir la partición de prueba de la LSTM ({str(e)[:100]})")

    def evaluar(sub, tau):
        y = (sub["PERDIDA_PCT_CELDA"] >= tau).values
        out = {"tau": tau, "n": int(len(sub)), "prevalencia": r3(y.mean())}
        if len(set(y)) > 1:
            out["pr_auc"] = r3(average_precision_score(y, sub["P_MAX"].fillna(0)))
            out["roc_auc"] = r3(roc_auc_score(y, sub["P_MAX"].fillna(0)))
        out["ranking_p_max"] = ranking(y, sub["P_MAX"].fillna(0), sub["ANIO"].values)
        out["ranking_fraccion_alertas"] = ranking(y, sub["N_ALERTA_LSTM"] / sub["N_OBS"], sub["ANIO"].values)
        out["umbral_1_alerta"] = matriz(y, sub["N_ALERTA_LSTM"] >= 1)
        out["umbral_3_alertas"] = matriz(y, sub["N_ALERTA_LSTM"] >= 3)
        return out

    e3 = {"fidelidad_vs_consenso": fidelidad, "hansen_todas_las_celdas": evaluar(ca, TAU_PRINCIPAL)}
    if celdas_prueba:
        sub = ca[ca["ID_POLIGONO"].isin(celdas_prueba) & (ca["ANIO"] >= (corte_va.year if corte_va is not None else ANIO_INI))]
        if len(sub):
            e3["hansen_celdas_prueba"] = evaluar(sub, TAU_PRINCIPAL)
    # Antelación respecto a la referencia anual
    y = ca["PERDIDA_PCT_CELDA"] >= TAU_PRINCIPAL
    vp = ca[y & ca["PRIMERA_ALERTA"].notna()].copy()
    if len(vp):
        fin_anio = pd.to_datetime(vp["ANIO"].astype(str) + "-12-31")
        publ = pd.to_datetime((vp["ANIO"] + 1).astype(str) + "-04-01")
        vp["DIAS_A_FIN_ANIO"] = (fin_anio - vp["PRIMERA_ALERTA"]).dt.days
        vp["DIAS_A_PUBLICACION"] = (publ - vp["PRIMERA_ALERTA"]).dt.days
        e3["antelacion"] = {"celdas_anio_con_perdida_y_alerta": int(len(vp)),
                            "mediana_dias_antes_fin_anio": r3(vp["DIAS_A_FIN_ANIO"].median(), 0),
                            "mediana_dias_antes_publicacion_hansen": r3(vp["DIAS_A_PUBLICACION"].median(), 0),
                            "pct_primera_alerta_primer_semestre": r3(100 * (vp["PRIMERA_ALERTA"].dt.month <= 6).mean(), 1)}
        fig, ax = plt.subplots(figsize=(7, 3.4))
        cnt = vp["PRIMERA_ALERTA"].dt.month.value_counts().reindex(range(1, 13), fill_value=0)
        ax.bar(range(1, 13), cnt.values, color="#f59e0b")
        ax.set_xticks(range(1, 13)); ax.set_xticklabels(MESES)
        ax.set_ylabel("Celdas-año")
        ax.set_title(f"E3 · Mes de la primera alerta en celdas con pérdida según Hansen (τ = {TAU_PRINCIPAL:g} %)\n"
                     f"mediana: {e3['antelacion']['mediana_dias_antes_publicacion_hansen']:.0f} días antes de la publicación anual de Hansen")
        guardar_fig(fig, salida, "E3_Mes_Primera_Alerta.png")
    e3["regla_presupuesto"] = regla_presupuesto(ca, d, salida)
    res["E3"] = e3

    # E4
    y = ca["PERDIDA_PCT_CELDA"] >= TAU_PRINCIPAL
    reglas = {"LSTM sola (umbral 50 %)": "N_ALERTA_LSTM", "Regla de NDVI sola": "N_ALERTA_NDVI",
              "LSTM con regla de NDVI": "N_ALERTA_AMBAS"}
    e4 = [{"configuracion": k, **matriz(y, ca[c] >= 1)} for k, c in reglas.items()]
    res["E4"] = {"tabla": e4, "mcnemar_lstm_vs_ambas": mcnemar(y, ca["N_ALERTA_LSTM"] >= 1, ca["N_ALERTA_AMBAS"] >= 1)}
    pd.DataFrame(e4).to_csv(os.path.join(salida, "tablas", "E4_reglas.csv"), index=False, encoding="utf-8-sig")

    # Sensibilidad a tau (todas las celdas-año de vegetación)
    sens = []
    for tau in TAUS:
        yy = ca["PERDIDA_PCT_CELDA"] >= tau
        for nombre, col in [("IF", "N_ANOM_IF"), ("LOF", "N_ANOM_LOF"), ("Consenso", "N_CONSENSO"), ("LSTM", "N_ALERTA_LSTM")]:
            m = matriz(yy, ca[col] >= 1)
            sens.append({"tau": tau, "detector": nombre, **m})
        if len(set(yy)) > 1:
            sens.append({"tau": tau, "detector": "LSTM (PR-AUC)", "pr_auc": r3(average_precision_score(yy, ca["P_MAX"].fillna(0))),
                         "prevalencia": r3(yy.mean())})
    sens = pd.DataFrame(sens)
    sens.to_csv(os.path.join(salida, "tablas", "Sensibilidad_tau.csv"), index=False, encoding="utf-8-sig")
    res["sensibilidad_tau"] = sens.to_dict("records")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for nombre in ["IF", "LOF", "Consenso", "LSTM"]:
        s = sens[sens["detector"] == nombre]
        axs[0].plot(s["tau"], s["f1"], marker="o", color=COLORES[nombre], label=nombre)
        axs[1].plot(s["tau"], s["precision"], marker="o", color=COLORES[nombre], label=nombre)
    for ax, t in zip(axs, ["F1", "Precisión"]):
        ax.set_xscale("log"); ax.set_xticks(TAUS); ax.set_xticklabels([f"{t_:g} %" for t_ in TAUS])
        ax.set_xlabel("τ (pérdida mínima en la celda según Hansen)"); ax.set_title(t)
    axs[0].legend(frameon=False)
    fig.suptitle("Sensibilidad al umbral τ de la referencia de Hansen (celda-año, vegetación)")
    guardar_fig(fig, salida, "Sensibilidad_Tau.png")

    # Curva precisión-exhaustividad frente a Hansen
    from sklearn.metrics import precision_recall_curve
    if len(set(y)) > 1:
        pr, rc, _ = precision_recall_curve(y, ca["P_MAX"].fillna(0))
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(rc, pr, color=COLORES["LSTM"], label=f"LSTM (PR-AUC = {e3['hansen_todas_las_celdas'].get('pr_auc', np.nan):.2f})")
        ax.axhline(y.mean(), color="gray", ls="--", label=f"Azar (prevalencia = {y.mean():.2f})")
        ax.set_xlabel("Exhaustividad"); ax.set_ylabel("Precisión")
        ax.set_title(f"E3 · LSTM frente a Hansen (τ = {TAU_PRINCIPAL:g} %)")
        ax.legend(frameon=False, fontsize=8)
        guardar_fig(fig, salida, "E3_PR_vs_Hansen.png")

    # Mapas: pérdida de Hansen y alertas del sistema, misma escala temporal
    try:
        tot_h = h.groupby("ID_POLIGONO")["PERDIDA_PCT_CELDA"].sum().rename("H")
        frac = ca.groupby("ID_POLIGONO").apply(lambda d: d["N_ALERTA_LSTM"].sum() / d["N_OBS"].sum()).rename("A") * 100
        anios_alerta = frac
        g = malla.merge(tot_h, left_on="ID_POLIGONO", right_index=True, how="left") \
                 .merge(frac, left_on="ID_POLIGONO", right_index=True, how="left")
        fig, axs = plt.subplots(1, 2, figsize=(12, 5.4))
        g.plot(ax=axs[0], column="H", cmap="Reds", vmin=0, vmax=max(1, np.nanpercentile(g["H"], 98)), legend=True,
               missing_kwds={"color": "#f3f4f6"}, legend_kwds={"label": "% de la celda", "shrink": 0.7})
        axs[0].set_title(f"Pérdida forestal según Hansen, {ANIO_INI}–{int(h['ANIO'].max())}")
        g.plot(ax=axs[1], column="A", cmap="Oranges", vmin=np.nanpercentile(g["A"], 2), vmax=np.nanpercentile(g["A"], 98),
               legend=True, missing_kwds={"color": "#f3f4f6"}, legend_kwds={"label": "% de observaciones en alerta", "shrink": 0.7})
        axs[1].set_title(f"Observaciones en alerta (LSTM > {config.UMBRAL_ALERTA:.0f} %)")
        for ax in axs:
            ax.set_axis_off()
        guardar_fig(fig, salida, "Mapa_Hansen_vs_Alertas.png")
        rho = pd.concat([tot_h, anios_alerta], axis=1).dropna().corr(method="spearman").iloc[0, 1]
        res["E3"]["spearman_celda_perdida_vs_anios_alerta"] = r3(rho)
    except Exception as e:
        print(f"   [!] Mapa Hansen vs alertas: {str(e)[:120]}")
    ca.to_csv(os.path.join(salida, "tablas", "celda_anio_lstm_hansen.csv"), index=False, encoding="utf-8-sig")


# ------------------------------------------------------------------ E5
RUTA_ROLES = os.path.join(config.DIR_DATOS, "01_Crudos", "roles_poligonos.csv")


def grupo_sitio(fila):
    """Sitios que comparten celda (o que son partes del mismo predio) van siempre al mismo grupo,
    para que calibración y verificación no compartan información."""
    import re
    if isinstance(fila.get("celdas"), str) and fila["celdas"]:
        return fila["celdas"]
    s = re.sub(r"^poligonos?_(\d_)?", "", str(fila["sitio"]))
    return re.sub(r"(_POL.*|_\d)$", "", s)


def asignar_roles(v):
    """Rol de cada polígono: calibración o verificación.
    Si existe Datos/01_Crudos/roles_poligonos.csv (columnas sitio, rol) se usa tal cual: ahí van los
    polígonos con que de verdad se calibró. Si no, división determinista por grupos de sitios,
    estratificada por si tienen pérdida en Hansen y equilibrando el número de polígonos."""
    v = v.copy()
    v["GRUPO"] = v.apply(grupo_sitio, axis=1)
    if os.path.exists(RUTA_ROLES):
        r = pd.read_csv(RUTA_ROLES, encoding="utf-8-sig")
        v = v.merge(r[["sitio", "rol"]].rename(columns={"rol": "ROL"}), on="sitio", how="left")
        v["ROL"] = v["ROL"].fillna("verificacion").str.lower().str.replace("ó", "o")
        return v, "archivo roles_poligonos.csv"
    import zlib
    g = v.groupby("GRUPO").agg(n=("sitio", "size"), con_h=("hansen_anio_perdida", lambda x: x.notna().any())).reset_index()
    g["h"] = g["GRUPO"].map(lambda x: zlib.crc32(x.encode()))
    roles = {}
    for _, estrato in g.groupby("con_h"):
        cuenta = {"calibracion": 0, "verificacion": 0}
        for _, fila in estrato.sort_values(["n", "h"], ascending=[False, True]).iterrows():
            rol = min(cuenta, key=lambda k: (cuenta[k], k))
            roles[fila["GRUPO"]] = rol
            cuenta[rol] += fila["n"]
    v["ROL"] = v["GRUPO"].map(roles)
    return v, "división determinista por grupos de sitios (estratificada por pérdida en Hansen)"


def resumen_e5(v):
    e5 = {"n_poligonos": int(len(v)), "n_grupos_independientes": int(v["GRUPO"].nunique())}
    if "cambio_local_detectado" in v:
        e5["con_cambio_local"] = int(v["cambio_local_detectado"].fillna(False).astype(bool).sum())
    if "alerta_detectada" in v:
        e5["con_alguna_alerta_lstm"] = int(v["alerta_detectada"].fillna(False).astype(bool).sum())
    if "hansen_anio_perdida" in v:
        conh = v.dropna(subset=["hansen_anio_perdida"])
        e5["con_perdida_hansen"] = int(len(conh))
        e5["cambio_local_coincide_hansen"] = int(conh["cambio_local_coincide_con_hansen"].fillna(False).astype(bool).sum())
        e5["mediana_dias_antes_publicacion_hansen"] = r3(conh["dias_antes_de_publicacion_hansen"].median(), 0)
        e5["con_alerta_lstm_en_anio_hansen"] = int(conh["primera_alerta_lstm_en_anio_hansen"].notna().sum())
        f = pd.to_datetime(conh["primera_alerta_lstm_en_anio_hansen"], errors="coerce")
        publ = pd.to_datetime((conh["hansen_anio_perdida"].astype(int) + 1).astype(str) + "-04-01")
        dias = (publ - f).dt.days.dropna()
        e5["mediana_dias_primera_alerta_a_publicacion_hansen"] = r3(dias.median(), 0) if len(dias) else None
        if "pct_obs_alerta_anio_hansen" in conh:
            e5["mediana_pct_alerta_anio_hansen"] = r3(conh["pct_obs_alerta_anio_hansen"].median(), 1)
            e5["mediana_pct_alerta_otros_anios"] = r3(conh["pct_obs_alerta_otros_anios"].median(), 1)
            e5["sitios_mas_alerta_en_anio_hansen"] = int((conh["pct_obs_alerta_anio_hansen"] > conh["pct_obs_alerta_otros_anios"]).sum())
    if "pct_peninsula_en_alerta_esa_fecha" in v:
        e5["mediana_pct_peninsula_en_alerta_primera_alerta"] = r3(v["pct_peninsula_en_alerta_esa_fecha"].median(), 1)
    return e5


def e5_poligonos(res, salida=SALIDA_DEF):
    print("E5: polígonos de control (calibración y verificación)")
    if not os.path.exists(RUTA_VALIDACION):
        print(f"   [!] No existe {RUTA_VALIDACION}: corre antes 07_figuras_validacion.py --sin-imagenes")
        res["E5"] = None
        return
    v = pd.read_csv(RUTA_VALIDACION, encoding="utf-8-sig")
    v, criterio = asignar_roles(v)
    e5 = resumen_e5(v)
    e5["criterio_division"] = criterio
    e5["por_grupo"] = {rol: resumen_e5(g) for rol, g in v.groupby("ROL")}
    filas = [{"grupo": k, **{kk: vv for kk, vv in d.items()}} for k, d in [("todos", e5), *e5["por_grupo"].items()]]
    pd.DataFrame(filas).drop(columns=["por_grupo", "criterio_division"], errors="ignore") \
        .to_csv(os.path.join(salida, "tablas", "E5_calibracion_verificacion.csv"), index=False, encoding="utf-8-sig")
    v[["sitio", "GRUPO", "ROL"]].to_csv(os.path.join(salida, "tablas", "E5_roles_poligonos.csv"), index=False, encoding="utf-8-sig")
    e5["sitios"] = v.to_dict("records")
    res["E5"] = e5


# ------------------------------------------------------------------ generales
def generales(res, salida, malla):
    print("Cifras generales")
    serie = leer(os.path.join(config.DIR_SERIES, "serie_observaciones.parquet"), ["ID_POLIGONO", "FECHA", "SENSOR", "SENSORES", "DT_DIAS"])
    resumen = leer(os.path.join(config.DIR_SERIES, "resumen_celdas.parquet"))
    actual = leer(os.path.join(config.DIR_INFERENCIA, "estado_actual.parquet"))
    g = {"celdas_malla": int(len(malla)), "area_celda_km2_mediana": r3(malla.to_crs(6372).area.median() / 1e6, 1)}
    if serie is not None:
        g.update({"observaciones": int(len(serie)), "celdas_con_observaciones": int(serie["ID_POLIGONO"].nunique()),
                  "fecha_min": f"{serie['FECHA'].min():%Y-%m-%d}", "fecha_max": f"{serie['FECHA'].max():%Y-%m-%d}",
                  "dias_entre_observaciones_mediana": r3(serie["DT_DIAS"].median(), 1)})
        col = "SENSORES" if "SENSORES" in serie else ("SENSOR" if "SENSOR" in serie else None)
        if col:
            s = serie[col].astype(str).str.split(r"[+,|/ ]").explode()
            g["observaciones_por_sensor"] = {k: int(v) for k, v in s.value_counts().items() if k and k != "nan"}
        porano = serie.groupby(serie["FECHA"].dt.year).size()
        g["observaciones_por_anio"] = {int(k): int(v) for k, v in porano.items()}
    if resumen is not None:
        for c in ["EVALUABLE", "ES_SELVA"]:
            if c in resumen:
                g[f"celdas_{c.lower()}"] = int(resumen[c].fillna(0).astype(bool).sum())
    if actual is not None:
        g["fecha_estado_actual"] = f"{actual['FECHA'].max():%Y-%m-%d}"
        g["niveles_estado_actual"] = {k: int(v) for k, v in actual["NIVEL_RIESGO"].value_counts().items()}
        if "EDAD_OBS_DIAS" in actual:
            g["edad_dato_mediana_dias"] = r3(actual["EDAD_OBS_DIAS"].median(), 0)
        try:
            gg = malla.merge(actual[["ID_POLIGONO", "NIVEL_RIESGO"]], on="ID_POLIGONO", how="left")
            colores = {"ESTABLE": "#86efac", "ALERTA": "#f97316", "CRITICO": "#ef4444", "SIN_OBS_RECIENTE": "#9e9e9e"}
            fig, ax = plt.subplots(figsize=(7, 6))
            for k, c in colores.items():
                sub = gg[gg["NIVEL_RIESGO"] == k]
                if len(sub):
                    sub.plot(ax=ax, color=c, linewidth=0, label=f"{k.replace('_', ' ').capitalize()} ({len(sub):,})")
            ax.set_axis_off(); ax.legend(loc="lower left", fontsize=8, frameon=False)
            ax.set_title(f"Nivel de riesgo por celda al {g['fecha_estado_actual']}")
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(color=c, label=f"{k.replace('_', ' ').capitalize()} ({int((gg['NIVEL_RIESGO'] == k).sum()):,})")
                               for k, c in colores.items()], loc="lower left", fontsize=8, frameon=False)
            guardar_fig(fig, salida, "Mapa_Riesgo_Actual.png")
        except Exception as e:
            print(f"   [!] Mapa de riesgo: {str(e)[:120]}")
    h = leer(RUTA_HANSEN)
    if h is not None:
        g["hansen_perdida_ha_por_anio"] = {int(k): int(v) for k, v in h.groupby("ANIO")["PERDIDA_HA"].sum().items()}
    det = leer(os.path.join(config.DIR_DETECCION, "detecciones.parquet"), ["FECHA", "ANOM_IF", "ANOM_LOF", "CONSENSO"])
    if det is not None:
        det = det.dropna(subset=["CONSENSO"])
        ref = (det["FECHA"] >= config.REFERENCIA_INICIO) & (det["FECHA"] <= config.REFERENCIA_FIN)
        g["pct_anomalas"] = {c: {"referencia": r3(100 * det.loc[ref, c].mean(), 2), "monitoreo": r3(100 * det.loc[~ref, c].mean(), 2)}
                             for c in ["ANOM_IF", "ANOM_LOF", "CONSENSO"]}
    res["generales"] = g


def main(salida=SALIDA_DEF):
    os.makedirs(os.path.join(salida, "tablas"), exist_ok=True)
    malla = gpd.read_file(config.RUTA_MALLA).to_crs(4326)
    malla["ID_POLIGONO"] = malla["ID_POLIGONO"].astype(str)
    resumen = leer(os.path.join(config.DIR_SERIES, "resumen_celdas.parquet"))
    celdas_veg = set(resumen.loc[resumen["ES_SELVA"].fillna(0).astype(int) == 1, "ID_POLIGONO"]) if resumen is not None else set(malla["ID_POLIGONO"])
    h = hansen_ref(celdas_veg)
    res = {"referencia": [config.REFERENCIA_INICIO, config.REFERENCIA_FIN], "anios_monitoreo": [ANIO_INI, int(h["ANIO"].max())],
           "tau_principal": TAU_PRINCIPAL, "celdas_vegetacion": len(celdas_veg)}
    for paso in (lambda: generales(res, salida, malla), lambda: e0_clima(res, salida),
                 lambda: e1_e2_detectores(res, salida, celdas_veg, h), lambda: e3_e4_lstm(res, salida, celdas_veg, h, malla),
                 lambda: e5_poligonos(res, salida)):
        try:
            paso()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"   [!] Paso con error, se continúa: {e}")
    with open(os.path.join(salida, "resultados.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False, default=str)
    print(f"\nListo: {salida}\\resultados.json (más tablas/ y figuras). Comprime la carpeta y compártela.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=SALIDA_DEF)
    main(ap.parse_args().salida)
