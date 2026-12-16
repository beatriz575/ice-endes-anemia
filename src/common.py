"""Funciones y constantes compartidas por los scripts del proyecto."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import partial_dependence
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEMILLA = 42
RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"
PROCESADO = RAIZ / "data" / "processed" / "ninos_anemia_2024.csv"
FIGURAS = RAIZ / "figures"
RESULTADOS = RAIZ / "results"

PREDICTORES = [
    "edad_meses",   # HC1  (RECH6)
    "altitud_m",    # HV040 (RECH0): altitud del conglomerado
    "mujer",        # HC27 == 2
    "rural",        # HV025 == 2
    "educ_madre",   # HC61: 0 sin educ., 1 primaria, 2 secundaria, 3 superior
    "orden_nac",    # HC64: orden de nacimiento
    "tam_hogar",    # HV009: personas en el hogar
]

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})


def cargar_datos():
    """Lee la base procesada y devuelve (df, X, y). X con columnas float."""
    if not PROCESADO.exists():
        raise FileNotFoundError(
            "Falta data/processed/ninos_anemia_2024.csv. "
            "Ejecuta primero: python src/01_preparar_datos.py")
    df = pd.read_csv(PROCESADO)
    X = df[PREDICTORES].astype(float)  # sklearn exige float para calcular ICE
    y = df["anemia"]
    return df, X, y


def crear_modelo_logistico():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000))


def crear_modelo_boosting():
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200,
        min_samples_leaf=150, l2_regularization=1.0, random_state=SEMILLA)


def entrenar_modelos():
    """Entrena ambos modelos con 75 % de los datos. Devuelve (modelos, Xtr, Xte, ytr, yte)."""
    _, X, y = cargar_datos()
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=SEMILLA, stratify=y)
    modelos = {
        "Regresión logística": crear_modelo_logistico().fit(Xtr, ytr),
        "Gradient Boosting": crear_modelo_boosting().fit(Xtr, ytr),
    }
    return modelos, Xtr, Xte, ytr, yte


def curvas_ice(modelo, X, variable, grid_resolution=60, percentiles=(0.0, 1.0)):
    """Una curva ICE por fila de X. Devuelve (grid, matriz n_filas x n_grid)."""
    res = partial_dependence(modelo, X, [variable], kind="individual",
                             grid_resolution=grid_resolution,
                             percentiles=percentiles)
    return res["grid_values"][0], res["individual"][0]


def dibujar_ice(ax, grid, ice, pdp, titulo, ylabel=True):
    """Curvas ICE en gris y PDP (promedio) en rojo."""
    for curva in ice:
        ax.plot(grid, curva, color="0.65", alpha=0.35, lw=0.8)
    ax.plot(grid, pdp, color="crimson", lw=3, label="PDP (promedio)")
    ax.set_title(titulo)
    ax.set_xlabel("Edad del niño (meses)")
    if ylabel:
        ax.set_ylabel("Probabilidad predicha de anemia")
    ax.legend(frameon=False)