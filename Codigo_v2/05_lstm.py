"""
Módulo 05 (v2): secuencias y entrenamiento de la red LSTM.

Corrige los problemas de la v1:
  * Las variables se toman de la serie y las etiquetas de la detección SIN mezclar
    columnas repetidas (en la v1 pandas renombraba NDVI a NDVI_x/NDVI_y y 11 de 12
    variables quedaban en cero).
  * La etiqueta es CONSENSO (1/0); la v1 buscaba una columna inexistente.
  * Las variables se estandarizan con un escalador ajustado SÓLO con entrenamiento,
    que se guarda y se reutiliza en la inferencia.
  * Partición espacial y temporal: celdas distintas y periodos distintos en
    entrenamiento, validación y prueba (sin ventanas traslapadas entre conjuntos).
  * Se guardan el modelo, el escalador, el historial, las métricas y las figuras.
  * La secuencia es de observaciones (no de meses) e incluye DT_DIAS, para que la
    red sepa cuánto tiempo pasó entre una observación y otra.
"""
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler

import config


def cargar():
    serie = pd.read_parquet(os.path.join(config.DIR_SERIES, "serie_observaciones.parquet"))
    det = pd.read_parquet(os.path.join(config.DIR_DETECCION, "detecciones.parquet"),
                          columns=["ID_POLIGONO", "FECHA", "CONSENSO"])
    df = serie[["ID_POLIGONO", "FECHA", "ES_SELVA"] + config.VARIABLES].merge(det, on=["ID_POLIGONO", "FECHA"], how="inner")
    df = df[df["ES_SELVA"] == 1].dropna(subset=config.VARIABLES + ["CONSENSO"])
    return df.sort_values(["ID_POLIGONO", "FECHA"]).reset_index(drop=True)


def particion_celdas(celdas, semilla=config.SEMILLA):
    rng = np.random.default_rng(semilla)
    c = np.array(sorted(celdas))
    rng.shuffle(c)
    n = len(c)
    return set(c[: int(0.70 * n)]), set(c[int(0.70 * n): int(0.85 * n)]), set(c[int(0.85 * n):])


def ventanas(df, escalador, w=config.VENTANA_LSTM):
    """Una ventana por observación: las w últimas observaciones de la celda hasta esa fecha."""
    X, y, meta = [], [], []
    vals_all = escalador.transform(df[config.VARIABLES].values)
    for cel, idx in df.groupby("ID_POLIGONO").indices.items():
        v = vals_all[idx]
        for j in range(len(idx)):
            sec = v[max(0, j - w + 1): j + 1]
            if len(sec) < w:  # inicio de la serie: se repite la primera observación
                sec = np.vstack([np.repeat(sec[:1], w - len(sec), axis=0), sec])
            X.append(sec)
            y.append(df["CONSENSO"].values[idx[j]])
            meta.append(idx[j])
    return np.asarray(X, np.float32), np.asarray(y, np.int32), np.asarray(meta)


def construir_modelo(n_var):
    import tensorflow as tf
    from tensorflow.keras import layers, models
    m = models.Sequential([
        layers.Input(shape=(config.VENTANA_LSTM, n_var)),
        layers.LSTM(64, return_sequences=True), layers.BatchNormalization(), layers.Dropout(0.3),
        layers.LSTM(32), layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(16, activation="relu"), layers.Dense(1, activation="sigmoid"),
    ])
    perdida = (tf.keras.losses.BinaryFocalCrossentropy(alpha=0.25, gamma=2.0)
               if config.LSTM_PERDIDA == "focal" else "binary_crossentropy")
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=perdida,
              metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc"), tf.keras.metrics.AUC(name="roc_auc")])
    return m


def metricas(y, p, umbral=0.5):
    yhat = (p >= umbral).astype(int)
    out = {"n": int(len(y)), "positivos": int(y.sum()),
           "precision": float(precision_score(y, yhat, zero_division=0)),
           "exhaustividad": float(recall_score(y, yhat, zero_division=0)),
           "f1": float(f1_score(y, yhat, zero_division=0)),
           "kappa": float(cohen_kappa_score(y, yhat)) if len(set(y)) > 1 else None,
           "matriz_confusion": confusion_matrix(y, yhat, labels=[0, 1]).tolist()}
    if len(set(y)) > 1:
        out["pr_auc"] = float(average_precision_score(y, p))
        out["roc_auc"] = float(roc_auc_score(y, p))
    return out


def figuras(hist, y, p):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hist["loss"], label="Entrenamiento")
    if "val_loss" in hist:
        ax[0].plot(hist["val_loss"], label="Validación")
    ax[0].set_title("Pérdida por época"); ax[0].set_xlabel("Época"); ax[0].legend()
    ax[1].plot(hist["pr_auc"], label="Entrenamiento")
    if "val_pr_auc" in hist:
        ax[1].plot(hist["val_pr_auc"], label="Validación")
    ax[1].set_title("PR-AUC por época"); ax[1].set_xlabel("Época"); ax[1].legend()
    fig.savefig(os.path.join(config.DIR_MODELO, "LSTM_Curvas_Entrenamiento.png"), dpi=250, bbox_inches="tight")
    plt.close(fig)
    if len(set(y)) < 2:
        return
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    cm = confusion_matrix(y, (p >= 0.5).astype(int), labels=[0, 1])
    ax[0].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontweight="bold")
    ax[0].set_xticks([0, 1], ["Normal", "Anómalo"]); ax[0].set_yticks([0, 1], ["Normal", "Anómalo"])
    ax[0].set_xlabel("Predicción"); ax[0].set_ylabel("Etiqueta"); ax[0].set_title("Matriz de confusión (prueba)")
    fpr, tpr, _ = roc_curve(y, p)
    ax[1].plot(fpr, tpr, color="#c62828", label=f"AUC = {roc_auc_score(y, p):.3f}"); ax[1].plot([0, 1], [0, 1], "--", color="gray")
    ax[1].set_xlabel("Tasa de falsos positivos"); ax[1].set_ylabel("Tasa de verdaderos positivos"); ax[1].set_title("Curva ROC"); ax[1].legend()
    pr, rc, _ = precision_recall_curve(y, p)
    ax[2].plot(rc, pr, color="#1565c0", label=f"PR-AUC = {average_precision_score(y, p):.3f}")
    ax[2].axhline(y.mean(), ls="--", color="gray", label=f"Azar = {y.mean():.3f}")
    ax[2].set_xlabel("Exhaustividad"); ax[2].set_ylabel("Precisión"); ax[2].set_title("Curva precisión-exhaustividad"); ax[2].legend()
    fig.savefig(os.path.join(config.DIR_MODELO, "LSTM_Matriz_ROC.png"), dpi=250, bbox_inches="tight")
    plt.close(fig)


def main(epocas=100):
    import tensorflow as tf
    tf.random.set_seed(config.SEMILLA)
    config.asegurar_carpetas()
    df = cargar()
    c_tr, c_va, c_te = particion_celdas(df["ID_POLIGONO"].unique())
    f = df["FECHA"]
    corte_tr, corte_va = pd.Timestamp(config.LSTM_CORTE_ENTRENAMIENTO), pd.Timestamp(config.LSTM_CORTE_VALIDACION)
    if (f > corte_tr).sum() == 0 or (f > corte_va).sum() == 0:
        # Con datos parciales (p. ej. una corrida de prueba) no hay fechas después de los cortes
        # fijos; se usan los percentiles 70 y 85 de las fechas disponibles y se avisa.
        corte_tr, corte_va = f.quantile(0.70).normalize(), f.quantile(0.85).normalize()
        print(f"   [!] Sin datos después de los cortes configurados; se usan cortes por percentil: "
              f"{corte_tr:%Y-%m-%d} y {corte_va:%Y-%m-%d}")
    ini_tr = pd.Timestamp(config.LSTM_INICIO_ENTRENAMIENTO)
    m_tr = df["ID_POLIGONO"].isin(c_tr) & (f >= ini_tr) & (f <= corte_tr)
    escalador = StandardScaler().fit(df.loc[m_tr, config.VARIABLES].values)
    X, y, meta = ventanas(df, escalador)
    cel, fe = df["ID_POLIGONO"].values[meta], df["FECHA"].values[meta]
    t_tr, t_va = np.datetime64(corte_tr), np.datetime64(corte_va)
    tr = np.isin(cel, list(c_tr)) & (fe >= np.datetime64(ini_tr)) & (fe <= t_tr)
    va = np.isin(cel, list(c_va)) & (fe > t_tr) & (fe <= t_va)
    te = np.isin(cel, list(c_te)) & (fe > t_va)
    print(f"Secuencias: total {len(y):,} | entrenamiento {tr.sum():,} | validación {va.sum():,} | prueba {te.sum():,}")
    print(f"Porcentaje de anómalas: {100 * y.mean():.2f} %")
    if y[tr].sum() == 0:
        raise SystemExit("No hay ejemplos anómalos en entrenamiento: revisar la detección (módulo 04).")

    n0, n1 = (y[tr] == 0).sum(), (y[tr] == 1).sum()
    pesos = {0: len(y[tr]) / (2 * n0), 1: len(y[tr]) / (2 * n1)}
    modelo = construir_modelo(X.shape[2])
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=15, restore_best_weights=True),
          tf.keras.callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max", factor=0.5, patience=5, min_lr=1e-5)]
    if va.sum() == 0:
        raise SystemExit("No hay secuencias de validación: revisar los cortes de fecha en config.py.")
    h = modelo.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=epocas, batch_size=32,
                   class_weight=pesos, callbacks=cb, verbose=2)
    p_te = modelo.predict(X[te], verbose=0).ravel() if te.sum() else np.array([])

    modelo.save(os.path.join(config.DIR_MODELO, "modelo_lstm.keras"))
    joblib.dump(escalador, os.path.join(config.DIR_MODELO, "escalador.joblib"))
    hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    resultado = {"variables": config.VARIABLES, "ventana": config.VENTANA_LSTM, "perdida": config.LSTM_PERDIDA,
                 "pesos_clase": {str(k): float(v) for k, v in pesos.items()},
                 "n_celdas": {"entrenamiento": len(c_tr), "validacion": len(c_va), "prueba": len(c_te)},
                 "n_secuencias": {"entrenamiento": int(tr.sum()), "validacion": int(va.sum()), "prueba": int(te.sum())},
                 "cortes": {"entrenamiento": str(corte_tr.date()), "validacion": str(corte_va.date())},
                 "epocas_entrenadas": len(hist["loss"]),
                 "prueba_fidelidad_vs_consenso": metricas(y[te], p_te) if te.sum() else None}
    with open(os.path.join(config.DIR_MODELO, "historia.json"), "w") as fh:
        json.dump(hist, fh, indent=1)
    with open(os.path.join(config.DIR_MODELO, "metricas.json"), "w", encoding="utf-8") as fh:
        json.dump(resultado, fh, indent=2, ensure_ascii=False)
    figuras(hist, y[te], p_te)
    print(json.dumps(resultado["prueba_fidelidad_vs_consenso"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=100)
    main(ap.parse_args().epocas)
