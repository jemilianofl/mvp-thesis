"""
Módulo 09: representatividad de los polígonos de control y densidad de la malla (sin Earth Engine).

Responde dos preguntas:

  A. ¿Los polígonos de control representan a la malla?
     Se comparan las celdas que contienen polígonos con todas las celdas de vegetación usando
     covariables que no dependen del modelo: bosque en 2000 y pérdida histórica y reciente según
     Hansen, posición (latitud y longitud) y, si existen en tu equipo, elevación y NDVI/BSI medios
     del periodo de referencia. Se usan tres pruebas:
       * Kolmogorov-Smirnov por covariable (celdas con polígono frente a la malla).
       * Área de aplicabilidad (Meyer y Pebesma, 2021): índice de disimilitud de cada celda frente a
         las celdas con polígono, con umbral obtenido dejando fuera un grupo de sitios a la vez.
       * Dilución: qué fracción de su celda ocupa cada polígono y si su pérdida, por sí sola,
         alcanzaría el umbral tau = 1 % con que se define la referencia de Hansen.

  B. ¿Se puede aligerar la malla para ahorrar cuota de Earth Engine?
     El costo de reduceRegions es proporcional a los píxeles procesados, es decir, al área de las
     celdas que se consultan y al número de escenas. Agrandar los hexágonos no reduce los píxeles;
     lo que ahorra es consultar menos área (malla rala) o consultar cada celda con menos frecuencia
     (panel rotativo). Se simulan mallas ralas espacialmente equilibradas que conservan 1/2, 1/3,
     1/4, 1/6 y 1/9 de las celdas (20 repeticiones con desplazamiento aleatorio, conservando siempre
     las celdas con polígono) y se mide qué se pierde:
       * Distribución de covariables (KS máximo frente a la malla completa).
       * Error de la pérdida anual de Hansen estimada para la península (estadística regional).
       * Pérdida de Hansen 2020-2025 que cae dentro de celdas consultadas (cobertura de eventos).
       * AUC de la LSTM frente a Hansen y precisión con presupuesto en las celdas conservadas.
       * Distancia máxima de una celda de vegetación a la celda consultada más cercana.
     También se estima el submuestreo temporal (cada celda procesa una de cada k escenas), que
     conserva toda la malla a costa de espaciar las observaciones (requiere tus series locales).

Uso (desde Codigo_v2/, después de 08a y 08):
  python 09_representatividad_malla.py
Salida: figuras_tesis/representatividad/ (json, tablas/*.csv y figuras).
"""
import argparse
import importlib.util
import json
import os
import warnings

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

import config

warnings.filterwarnings("ignore")

SALIDA_DEF = os.path.abspath(os.path.join(config.DIR_BASE, "..", "figuras_tesis", "representatividad"))
RUTA_HANSEN = os.path.join(config.DIR_DATOS, "01_Crudos", "hansen_celdas.parquet")
RUTA_HANSEN_POL = os.path.join(config.DIR_DATOS, "01_Crudos", "hansen_poligonos.csv")
RUTA_CELDA_ANIO = os.environ.get("SAT_RUTA_CELDA_ANIO", os.path.abspath(os.path.join(
    config.DIR_BASE, "..", "figuras_tesis", "resultados", "tablas", "celda_anio_lstm_hansen.csv")))
CRS_M = 6372
TAU = 1.0
ANIO_INI = int(config.REFERENCIA_FIN[:4]) + 1
FRACCIONES = [1 / 2, 1 / 3, 1 / 4, 1 / 6, 1 / 9]
REPETICIONES = 20
PRESUPUESTO = 0.10
NOMBRES = {"BOSQUE2000_PCT": "Bosque en 2000 (% de la celda)", "PERDIDA_HIST_PCT": "Pérdida 2001-2019 (%)",
           "PERDIDA_MON_PCT": "Pérdida 2020-2025 (%)", "LAT": "Latitud", "LON": "Longitud",
           "ELEVACION": "Elevación (m)", "NDVI_REF": "NDVI medio 2017-2019", "BSI_REF": "BSI medio 2017-2019"}


def r3(x, n=3):
    try:
        return None if x is None or not np.isfinite(x) else round(float(x), n)
    except TypeError:
        return x


def guardar_fig(fig, salida, nombre):
    fig.tight_layout()
    fig.savefig(os.path.join(salida, nombre), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"   figura {nombre}")


def leer_opcional(ruta, columnas=None):
    if not os.path.exists(ruta):
        return None
    try:
        return pd.read_parquet(ruta, columns=columnas)
    except Exception:
        try:
            return pd.read_parquet(ruta)
        except Exception:
            return None


# ------------------------------------------------------------------ insumos
def cargar_sitios():
    spec = importlib.util.spec_from_file_location("m07", os.path.join(config.DIR_BASE, "07_figuras_validacion.py"))
    m07 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m07)
    return m07.cargar_sitios()


def covariables(malla):
    h = pd.read_parquet(RUTA_HANSEN)
    area = h.groupby("ID_POLIGONO")[["AREA_CELDA_HA", "BOSQUE2000_HA"]].first()
    hist = h[h["ANIO"] < ANIO_INI].groupby("ID_POLIGONO")["PERDIDA_HA"].sum()
    mon = h[h["ANIO"] >= ANIO_INI].groupby("ID_POLIGONO")["PERDIDA_HA"].sum()
    cov = pd.DataFrame({"AREA_HA": area["AREA_CELDA_HA"],
                        "BOSQUE2000_PCT": 100 * area["BOSQUE2000_HA"] / area["AREA_CELDA_HA"],
                        "PERDIDA_HIST_PCT": 100 * hist / area["AREA_CELDA_HA"],
                        "PERDIDA_MON_PCT": 100 * mon / area["AREA_CELDA_HA"],
                        "PERDIDA_MON_HA": mon}).fillna(0)
    c = malla.to_crs(CRS_M).centroid
    cc = gpd.GeoSeries(c, crs=CRS_M).to_crs(4326)
    xy = pd.DataFrame({"ID_POLIGONO": malla["ID_POLIGONO"].values, "LAT": cc.y.values, "LON": cc.x.values,
                       "X": c.x.values, "Y": c.y.values}).set_index("ID_POLIGONO")
    cov = xy.join(cov, how="left")
    # Opcionales del equipo del usuario
    resumen = leer_opcional(os.path.join(config.DIR_SERIES, "resumen_celdas.parquet"))
    veg = None
    if resumen is not None:
        resumen["ID_POLIGONO"] = resumen["ID_POLIGONO"].astype(str)
        r = resumen.set_index("ID_POLIGONO")
        if "ELEVACION" in r:
            cov = cov.join(r["ELEVACION"])
        if "ES_SELVA" in r:
            veg = set(r.index[r["ES_SELVA"].fillna(0).astype(int) == 1])
    serie = leer_opcional(os.path.join(config.DIR_SERIES, "serie_observaciones.parquet"), ["ID_POLIGONO", "FECHA", "NDVI", "BSI"])
    if serie is not None and {"NDVI", "BSI"} <= set(serie.columns):
        serie["ID_POLIGONO"] = serie["ID_POLIGONO"].astype(str)
        ref = serie[(serie["FECHA"] >= config.REFERENCIA_INICIO) & (serie["FECHA"] <= config.REFERENCIA_FIN)]
        cov = cov.join(ref.groupby("ID_POLIGONO")[["NDVI", "BSI"]].mean().rename(columns={"NDVI": "NDVI_REF", "BSI": "BSI_REF"}))
    return cov, veg, serie


def cargar_celda_anio():
    if not os.path.exists(RUTA_CELDA_ANIO):
        print(f"   [!] No existe {RUTA_CELDA_ANIO}: las métricas de la LSTM se omiten (corre antes 08).")
        return None
    ca = pd.read_csv(RUTA_CELDA_ANIO, encoding="utf-8-sig")
    ca["ID_POLIGONO"] = ca["ID_POLIGONO"].astype(str)
    ca["Y"] = ca["PERDIDA_PCT_CELDA"] >= TAU
    ca["FRAC"] = ca["N_ALERTA_LSTM"] / ca["N_OBS"]
    return ca


def grupo_sitio(nombre):
    import re
    s = re.sub(r"^poligonos?_(\d_)?", "", str(nombre))
    return re.sub(r"(_POL.*|_\d)$", "", s)


# ------------------------------------------------------------------ A
def indice_disimilitud(z_malla, z_ent, grupos):
    """Área de aplicabilidad (Meyer y Pebesma, 2021) con pesos iguales.
    DI = distancia a la celda de entrenamiento más cercana / distancia media entre celdas de entrenamiento.
    El umbral es el bigote superior (Q3 + 1.5 RIC) del DI de cada celda de entrenamiento frente a las de
    los demás grupos de sitios."""
    d = np.sqrt(((z_ent[:, None, :] - z_ent[None, :, :]) ** 2).sum(-1))
    dbar = d[np.triu_indices(len(z_ent), 1)].mean()
    di_ent = np.array([d[i, grupos != grupos[i]].min() for i in range(len(z_ent))]) / dbar
    q1, q3 = np.percentile(di_ent, [25, 75])
    umbral = q3 + 1.5 * (q3 - q1)
    di = cKDTree(z_ent).query(z_malla)[0] / dbar
    return di, umbral, di_ent


def parte_a(cov, veg, sitios, malla, salida, res):
    print("A. Representatividad de los polígonos de control")
    m = malla.set_index("ID_POLIGONO")
    filas = []
    for _, st in sitios.iterrows():
        cel = m[m.intersects(st.geometry)]
        for cid in cel.index:
            filas.append({"SITIO": st["SITIO"], "GRUPO": grupo_sitio(st["SITIO"]), "ID_POLIGONO": cid,
                          "AREA_POLIGONO_HA": st["AREA_HA"]})
    sc = pd.DataFrame(filas)
    celdas_pol = sorted(set(sc["ID_POLIGONO"]))
    grupo_celda = sc.groupby("ID_POLIGONO")["GRUPO"].first()
    vars_ = [v for v in NOMBRES if v in cov and cov[v].notna().sum() > 0.8 * len(cov)]
    base = cov.loc[cov.index.isin(veg)].dropna(subset=vars_)
    pol = cov.loc[celdas_pol].dropna(subset=vars_)
    tabla = []
    for v in vars_:
        ks = ks_2samp(pol[v], base[v])
        lo, hi = pol[v].min(), pol[v].max()
        tabla.append({"covariable": NOMBRES[v], "mediana_celdas_poligono": r3(pol[v].median()),
                      "mediana_malla": r3(base[v].median()), "p10_malla": r3(base[v].quantile(.1)), "p90_malla": r3(base[v].quantile(.9)),
                      "pct_malla_dentro_rango_poligonos": r3(100 * base[v].between(lo, hi).mean(), 1),
                      "ks_D": r3(ks.statistic), "ks_p": float(f"{ks.pvalue:.3g}")})
    tabla = pd.DataFrame(tabla)
    tabla.to_csv(os.path.join(salida, "tablas", "A_covariables_poligonos_vs_malla.csv"), index=False, encoding="utf-8-sig")

    mu, sd = base[vars_].mean(), base[vars_].std().replace(0, 1)
    z = ((base[vars_] - mu) / sd).values
    zp = ((pol[vars_] - mu) / sd).values
    di, umbral, di_ent = indice_disimilitud(z, zp, grupo_celda.loc[pol.index].values)
    base = base.assign(DI=di, DENTRO_AOA=di <= umbral)
    # Sin coordenadas: ¿son representativos en condiciones de bosque y pérdida, sin importar dónde están?
    vars_sin_xy = [v for v in vars_ if v not in ("LAT", "LON")]
    zs = ((base[vars_sin_xy] - mu[vars_sin_xy]) / sd[vars_sin_xy]).values
    zps = ((pol[vars_sin_xy] - mu[vars_sin_xy]) / sd[vars_sin_xy]).values
    di2, umbral2, _ = indice_disimilitud(zs, zps, grupo_celda.loc[pol.index].values)
    base["DENTRO_AOA_SIN_XY"] = di2 <= umbral2
    base[["DI", "DENTRO_AOA", "DENTRO_AOA_SIN_XY"]].to_csv(os.path.join(salida, "tablas", "A_area_aplicabilidad.csv"), encoding="utf-8-sig")

    # Dilución en la celda
    hp = pd.read_csv(RUTA_HANSEN_POL, encoding="utf-8-sig") if os.path.exists(RUTA_HANSEN_POL) else None
    dil = sc.merge(cov[["AREA_HA", "BOSQUE2000_PCT"]], left_on="ID_POLIGONO", right_index=True)
    dil = dil.groupby("SITIO").agg(AREA_POLIGONO_HA=("AREA_POLIGONO_HA", "first"), N_CELDAS=("ID_POLIGONO", "size"),
                                   AREA_CELDA_HA=("AREA_HA", "max"), BOSQUE_CELDA_PCT=("BOSQUE2000_PCT", "mean")).reset_index()
    dil["FRACCION_DE_CELDA_PCT"] = 100 * dil["AREA_POLIGONO_HA"] / dil["AREA_CELDA_HA"]
    if hp is not None:
        dil = dil.merge(hp[["SITIO", "DOSEL2000_MEDIANA", "PERDIDA_POST_REF_HA", "ANIO_PRINCIPAL"]], on="SITIO", how="left")
        anual = hp.set_index("SITIO")[[c for c in hp.columns if c.startswith("PERDIDA_20")]].max(axis=1)
        dil["PERDIDA_ANIO_MAX_HA"] = dil["SITIO"].map(anual)
        dil["PERDIDA_ANIO_MAX_PCT_CELDA"] = 100 * dil["PERDIDA_ANIO_MAX_HA"] / dil["AREA_CELDA_HA"]
        dil["ALCANZA_TAU_SOLO"] = dil["PERDIDA_ANIO_MAX_PCT_CELDA"] >= TAU
    dil.to_csv(os.path.join(salida, "tablas", "A_dilucion_poligonos.csv"), index=False, encoding="utf-8-sig")

    a = {"n_sitios": int(sitios["SITIO"].nunique()), "n_grupos_independientes": int(sc["GRUPO"].nunique()),
         "n_celdas_con_poligono": len(celdas_pol), "n_celdas_vegetacion": int(len(base)),
         "covariables": vars_, "tabla": tabla.to_dict("records"),
         "covariables_con_diferencia_significativa": tabla.loc[tabla["ks_p"] < 0.05, "covariable"].tolist(),
         "aoa": {"umbral_DI": r3(umbral), "pct_celdas_dentro": r3(100 * base["DENTRO_AOA"].mean(), 1),
                 "pct_celdas_dentro_sin_coordenadas": r3(100 * base["DENTRO_AOA_SIN_XY"].mean(), 1),
                 "pct_perdida_2020_2025_dentro": r3(100 * base.loc[base["DENTRO_AOA"], "PERDIDA_MON_HA"].sum() / base["PERDIDA_MON_HA"].sum(), 1)},
         "dilucion": {"mediana_area_poligono_ha": r3(dil["AREA_POLIGONO_HA"].median(), 1),
                      "mediana_fraccion_celda_pct": r3(dil["FRACCION_DE_CELDA_PCT"].median(), 2),
                      "max_fraccion_celda_pct": r3(dil["FRACCION_DE_CELDA_PCT"].max(), 2)}}
    if "ALCANZA_TAU_SOLO" in dil:
        a["dilucion"]["sitios_que_solos_alcanzan_tau"] = int(dil["ALCANZA_TAU_SOLO"].sum())
        a["dilucion"]["sitios_con_perdida"] = int((dil["PERDIDA_ANIO_MAX_HA"] > 0).sum())
    res["A"] = a

    # Figuras
    n = len(vars_)
    fig, axs = plt.subplots(2, (n + 1) // 2, figsize=(3.3 * ((n + 1) // 2), 6))
    for ax, v, (_, t) in zip(axs.flat, vars_, tabla.iterrows()):
        ax.hist(base[v], bins=40, color="#cbd5e1", density=True)
        for x in pol[v]:
            ax.axvline(x, color="#b5531c", lw=0.8, alpha=0.8)
        ax.set_title(f"{NOMBRES[v]}\nKS D = {t['ks_D']:.2f}, p = {t['ks_p']:.2g}", fontsize=8)
        ax.tick_params(labelsize=7); ax.set_yticks([])
    for ax in list(axs.flat)[n:]:
        ax.set_axis_off()
    fig.suptitle("Celdas con polígono de control (líneas) frente a todas las celdas de vegetación (histograma)", fontsize=10)
    guardar_fig(fig, salida, "A_Covariables_Poligonos_vs_Malla.png")

    g = malla.merge(base[["DI", "DENTRO_AOA"]], left_on="ID_POLIGONO", right_index=True, how="left")
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.4))
    g.plot(ax=axs[0], column="DI", cmap="viridis_r", vmax=np.nanpercentile(g["DI"], 98), legend=True,
           missing_kwds={"color": "#f3f4f6"}, legend_kwds={"label": "Índice de disimilitud", "shrink": 0.7})
    axs[0].set_title("Disimilitud frente a las celdas con polígono")
    g.plot(ax=axs[1], color=np.where(g["DENTRO_AOA"] == True, "#2f6b4f", np.where(g["DI"].isna(), "#f3f4f6", "#e5e7eb")), linewidth=0)
    axs[1].set_title(f"Área de aplicabilidad: {a['aoa']['pct_celdas_dentro']:.0f} % de las celdas de vegetación")
    for ax in axs:
        sitios.to_crs(malla.crs).centroid.plot(ax=ax, color="#b5531c", markersize=14, marker="^")
        ax.set_axis_off()
    guardar_fig(fig, salida, "A_Area_Aplicabilidad.png")
    return celdas_pol


# ------------------------------------------------------------------ B
def malla_rala(cov, fraccion, rng, forzar):
    """Una celda por bloque cuadrado de área = área de celda / fracción, la más cercana al centro del bloque."""
    xy = cov[["X", "Y"]].values
    s = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])        # separación entre centros
    area_celda = s * s * np.sqrt(3) / 2
    b = np.sqrt(area_celda / fraccion)
    off = rng.uniform(0, b, 2)
    ij = np.floor((xy - off) / b).astype(int)
    centro = (ij + 0.5) * b + off
    dist = np.hypot(*(xy - centro).T)
    df = pd.DataFrame({"I": ij[:, 0], "J": ij[:, 1], "D": dist}, index=cov.index)
    elegidas = set(df.sort_values("D").groupby(["I", "J"]).head(1).index)
    return elegidas | set(forzar)


def metricas_subconjunto(sel, cov, veg_idx, ca, h_anual_total, vars_, base_cov):
    sub = cov.loc[cov.index.isin(sel) & cov.index.isin(veg_idx)]
    out = {"pct_celdas": 100 * len(sub) / len(veg_idx),
           "pct_area": 100 * sub["AREA_HA"].sum() / cov.loc[veg_idx, "AREA_HA"].sum()}
    out["ks_max"] = max(ks_2samp(sub[v].dropna(), base_cov[v].dropna()).statistic for v in vars_)
    out["pct_perdida_cubierta"] = 100 * sub["PERDIDA_MON_HA"].sum() / cov.loc[veg_idx, "PERDIDA_MON_HA"].sum()
    # Estimación regional de la pérdida anual (expansión por área)
    if h_anual_total is not None:
        hh = h_anual_total[h_anual_total["ID_POLIGONO"].isin(sub.index)].groupby("ANIO")["PERDIDA_HA"].sum()
        est = hh * (cov.loc[veg_idx, "AREA_HA"].sum() / sub["AREA_HA"].sum())
        real = h_anual_total.groupby("ANIO")["PERDIDA_HA"].sum()
        e = (est.reindex(real.index).fillna(0) - real).abs() / real
        out["error_perdida_anual_pct"] = 100 * e.mean()
    # Huecos: distancia de cualquier celda de vegetación a la consultada más cercana
    d = cKDTree(sub[["X", "Y"]].values).query(cov.loc[veg_idx, ["X", "Y"]].values)[0] / 1000
    out["dist_max_km"] = d.max()
    out["dist_p95_km"] = np.percentile(d, 95)
    if ca is not None:
        c = ca[ca["ID_POLIGONO"].isin(sub.index)]
        if c["Y"].nunique() > 1:
            out["auc_lstm"] = roc_auc_score(c["Y"], c["P_MAX"].fillna(0))
            rk = c.groupby("ANIO")["P_MAX"].rank(pct=True, ascending=False, method="first") <= PRESUPUESTO
            out["precision_presupuesto"] = c.loc[rk, "Y"].mean()
            out["pct_eventos_hansen_cubiertos"] = 100 * c["Y"].sum() / ca["Y"].sum()
            fr = c.groupby("ANIO")["FRAC"].mean()
            fr_all = ca.groupby("ANIO")["FRAC"].mean()
            out["error_tasa_alerta_anual_pp"] = 100 * (fr - fr_all).abs().mean()
    return out


def panel_rotativo(serie, ks=(1, 2, 3, 4)):
    """Submuestreo temporal: cada celda procesa sólo una de cada k escenas disponibles (desfase distinto
    por celda). Ahorra ~(1 - 1/k) de la cuota y conserva toda la malla, pero espacia las observaciones.
    Nota: consultar con menos frecuencia sin saltar escenas NO ahorra, porque el modo incremental
    descarga igualmente todas las escenas acumuladas desde la última corrida."""
    out = []
    if serie is None:
        return out
    s = serie[["ID_POLIGONO", "FECHA"]].dropna()
    s = s[s["FECHA"] > pd.Timestamp(config.REFERENCIA_FIN)].drop_duplicates().sort_values(["ID_POLIGONO", "FECHA"])
    s["N"] = s.groupby("ID_POLIGONO").cumcount()
    import zlib
    desf = s["ID_POLIGONO"].map(lambda x: zlib.crc32(str(x).encode()))
    for k in ks:
        v = s[(s["N"] + desf) % k == 0]
        dt = v.groupby("ID_POLIGONO")["FECHA"].diff().dt.days
        out.append({"una_de_cada_k_escenas": k, "ahorro_cuota_pct": round(100 * (1 - 1 / k), 1),
                    "mediana_dias_entre_observaciones": r3(dt.median(), 1),
                    "p90_dias_entre_observaciones": r3(dt.quantile(.9), 1)})
    return out


def parte_b(cov, veg, celdas_pol, ca, serie, malla, salida, res):
    print("B. Densidad de la malla y ahorro de cuota")
    veg_idx = cov.index[cov.index.isin(veg)]
    vars_ = [v for v in NOMBRES if v in cov and cov[v].notna().sum() > 0.8 * len(cov)]
    base_cov = cov.loc[veg_idx]
    h = pd.read_parquet(RUTA_HANSEN)
    h = h[h["ID_POLIGONO"].isin(veg_idx) & (h["ANIO"] >= ANIO_INI)][["ID_POLIGONO", "ANIO", "PERDIDA_HA"]]
    rng = np.random.default_rng(42)
    filas = [{"fraccion_objetivo": 1.0, "rep": 0, **metricas_subconjunto(set(veg_idx), cov, veg_idx, ca, h, vars_, base_cov)}]
    ejemplo = None
    for f in FRACCIONES:
        for rep in range(REPETICIONES):
            sel = malla_rala(cov.loc[veg_idx], f, rng, celdas_pol)
            filas.append({"fraccion_objetivo": f, "rep": rep, **metricas_subconjunto(sel, cov, veg_idx, ca, h, vars_, base_cov)})
            if abs(f - 1 / 4) < 1e-9 and rep == 0:
                ejemplo = sel
    t = pd.DataFrame(filas)
    t.to_csv(os.path.join(salida, "tablas", "B_mallas_ralas_repeticiones.csv"), index=False, encoding="utf-8-sig")
    resumen = t.groupby("fraccion_objetivo").agg(["mean", "std"]).drop(columns="rep", level=0)
    resumen.columns = [f"{a}_{b}" for a, b in resumen.columns]
    resumen = resumen.reset_index().sort_values("fraccion_objetivo", ascending=False)
    resumen["ahorro_cuota_pct"] = 100 - resumen["pct_area_mean"]
    resumen.round(3).to_csv(os.path.join(salida, "tablas", "B_mallas_ralas_resumen.csv"), index=False, encoding="utf-8-sig")
    rot = panel_rotativo(serie)
    if rot:
        pd.DataFrame(rot).to_csv(os.path.join(salida, "tablas", "B_panel_rotativo.csv"), index=False, encoding="utf-8-sig")
    sep = np.median(cKDTree(base_cov[["X", "Y"]].values).query(base_cov[["X", "Y"]].values, k=2)[0][:, 1]) / 1000
    res["B"] = {"separacion_centros_km": r3(sep, 2), "repeticiones": REPETICIONES,
                "mallas_ralas": [{k: r3(v, 3) for k, v in fila.items()} for fila in resumen.to_dict("records")],
                "panel_rotativo": rot or "requiere serie_observaciones.parquet (corre en tu equipo)"}

    # Figura de compromiso
    x = resumen["pct_celdas_mean"]
    paneles = [("pct_perdida_cubierta", "Pérdida 2020-2025 dentro\nde celdas consultadas (%)"),
               ("error_perdida_anual_pct", "Error de la pérdida anual\nestimada para la península (%)"),
               ("ks_max", "KS máximo de covariables\nfrente a la malla completa"),
               ("dist_max_km", "Distancia máxima a una\ncelda consultada (km)")]
    if "auc_lstm_mean" in resumen:
        paneles += [("auc_lstm", "AUC de la LSTM frente\na Hansen"), ("precision_presupuesto", "Precisión con presupuesto\ndel 10 %")]
    fig, axs = plt.subplots(2, (len(paneles) + 1) // 2, figsize=(4 * ((len(paneles) + 1) // 2), 6.5))
    for ax, (c, t_) in zip(axs.T.flat, paneles):
        if f"{c}_mean" not in resumen:
            ax.set_axis_off(); continue
        m, s = resumen[f"{c}_mean"], resumen[f"{c}_std"].fillna(0)
        ax.fill_between(x, m - s, m + s, color="#2f6b4f", alpha=0.2)
        ax.plot(x, m, marker="o", color="#2f6b4f")
        ax.set_title(t_, fontsize=9); ax.set_xlabel("Celdas consultadas (%)", fontsize=8)
        ax.invert_xaxis(); ax.tick_params(labelsize=8)
    fig.suptitle(f"Mallas ralas espacialmente equilibradas ({REPETICIONES} repeticiones; ahorro de cuota ≈ 100 % − celdas consultadas)", fontsize=10)
    guardar_fig(fig, salida, "B_Compromiso_Malla_Rala.png")
    if ejemplo is not None:
        g = malla[malla["ID_POLIGONO"].isin(veg_idx)]
        fig, ax = plt.subplots(figsize=(6.5, 6))
        g.plot(ax=ax, color="#e5e7eb", linewidth=0)
        g[g["ID_POLIGONO"].isin(ejemplo)].plot(ax=ax, color="#2f6b4f", linewidth=0)
        g[g["ID_POLIGONO"].isin(celdas_pol)].plot(ax=ax, color="#b5531c", linewidth=0)
        ax.set_title("Ejemplo de malla rala con 1/4 de las celdas\n(verde: consultadas; naranja: celdas con polígono)", fontsize=10)
        ax.set_axis_off()
        guardar_fig(fig, salida, "B_Ejemplo_Malla_1de4.png")


def main(salida=SALIDA_DEF):
    os.makedirs(os.path.join(salida, "tablas"), exist_ok=True)
    malla = gpd.read_file(config.RUTA_MALLA).to_crs(4326)
    malla["ID_POLIGONO"] = malla["ID_POLIGONO"].astype(str)
    cov, veg, serie = covariables(malla)
    ca = cargar_celda_anio()
    if veg is None:
        veg = set(ca["ID_POLIGONO"]) if ca is not None else set(cov.index[cov["BOSQUE2000_PCT"] >= 30])
        print(f"   Celdas de vegetación tomadas de {'celda_anio_lstm_hansen.csv' if ca is not None else 'bosque 2000 >= 30 %'}: {len(veg):,}")
    sitios = cargar_sitios()
    res = {"tau": TAU, "anios_monitoreo_desde": ANIO_INI}
    celdas_pol = parte_a(cov, veg, sitios, malla, salida, res)
    parte_b(cov, veg, celdas_pol, ca, serie, malla, salida, res)
    with open(os.path.join(salida, "resultados_representatividad.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False, default=str)
    print(f"\nListo: {salida}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=SALIDA_DEF)
    main(ap.parse_args().salida)
