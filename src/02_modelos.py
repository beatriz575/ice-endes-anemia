"""Paso 2: entrena y compara los dos modelos (regresión logística vs. Gradient Boosting).

Uso:  python src/02_modelos.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from common import (PREDICTORES, RESULTADOS, SEMILLA, cargar_datos,
                    crear_modelo_boosting, crear_modelo_logistico, entrenar_modelos)

RESULTADOS.mkdir(exist_ok=True)
modelos, Xtr, Xte, ytr, yte = entrenar_modelos()
_, X, y = cargar_datos()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
fabricas = {"Regresión logística": crear_modelo_logistico,
            "Gradient Boosting": crear_modelo_boosting}

filas = []
for nombre, modelo in modelos.items():
    p = modelo.predict_proba(Xte)[:, 1]
    auc_cv = cross_val_score(fabricas[nombre](), X, y, cv=cv, scoring="roc_auc")
    filas.append({
        "modelo": nombre,
        "auc_test": round(roc_auc_score(yte, p), 3),
        "auc_cv5_media": round(auc_cv.mean(), 3),
        "auc_cv5_sd": round(auc_cv.std(), 3),
        "brier": round(brier_score_loss(yte, p), 3),
        "exactitud": round(accuracy_score(yte, p >= 0.5), 3),
    })

tabla = pd.DataFrame(filas)
print(tabla.to_string(index=False))
tabla.to_csv(RESULTADOS / "metricas_modelos.csv", index=False)

# Razones de odds de la logística (por cada aumento de 1 desviación estándar)
logistica = modelos["Regresión logística"]
coef = logistica[-1].coef_[0]
odds = pd.DataFrame({"variable": PREDICTORES, "odds_ratio_por_1_sd": np.exp(coef).round(3)})
print("\nRazones de odds (regresión logística, por 1 desviación estándar):")
print(odds.to_string(index=False))
odds.to_csv(RESULTADOS / "odds_ratios_logistica.csv", index=False)