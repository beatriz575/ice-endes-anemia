"""Paso 3: ICE, PDP y c-ICE para la EDAD del niño (meses).

Compara cómo se ven las curvas ICE en la regresión logística y en Gradient Boosting.
Uso:  python src/03_ice_edad.py
"""
import matplotlib.pyplot as plt
import numpy as np

from common import FIGURAS, SEMILLA, curvas_ice, dibujar_ice, entrenar_modelos

FIGURAS.mkdir(exist_ok=True)
modelos, Xtr, Xte, ytr, yte = entrenar_modelos()

# Se calculan las curvas de TODO el conjunto de prueba (misma malla de edades para todos);
# se dibujan solo 200 niños al azar para no saturar el gráfico. El PDP usa a todos.
rng = np.random.default_rng(SEMILLA)
idx = rng.choice(len(Xte), size=200, replace=False)

res = {}
for nombre, modelo in modelos.items():
    grid, ice_total = curvas_ice(modelo, Xte, "edad_meses")
    res[nombre] = (grid, ice_total[idx], ice_total.mean(axis=0))

# --- Figura 1: ICE + PDP (Gradient Boosting) ---
grid, ice, pdp = res["Gradient Boosting"]
fig, ax = plt.subplots(figsize=(8, 5))
dibujar_ice(ax, grid, ice, pdp, "ICE y PDP de la edad - Gradient Boosting")
ax.axvline(24, color="steelblue", ls="--", lw=1)
ax.text(24.5, ax.get_ylim()[1] * 0.97, "cambio de punto de corte\n(10,5 → 11,0 g/dL)",
        color="steelblue", va="top", fontsize=8)
fig.tight_layout()
fig.savefig(FIGURAS / "01_ice_edad_boosting.png")

# --- Figura 2: regresión logística vs Gradient Boosting (mismo eje Y) ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, (nombre, (g, i, p)), mostrar_y in zip(axes, res.items(), (True, False)):
    dibujar_ice(ax, g, i, p, nombre, ylabel=mostrar_y)
fig.suptitle("ICE de la edad: ¿las curvas son paralelas o se cruzan?")
fig.tight_layout()
fig.savefig(FIGURAS / "02_ice_edad_logistica_vs_boosting.png")

# --- Figura 3: c-ICE (curvas centradas en los 6 meses) ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, (nombre, (g, i, p)), mostrar_y in zip(axes, res.items(), (True, False)):
    dibujar_ice(ax, g, i - i[:, [0]], p - p[0], f"c-ICE - {nombre}", ylabel=False)
    if mostrar_y:
        ax.set_ylabel("Cambio en la probabilidad respecto a los 6 meses")
fig.tight_layout()
fig.savefig(FIGURAS / "03_cice_edad.png")

# --- Números para interpretar ---
print("Dispersión entre curvas (cambio de probabilidad entre 6 y 59 meses):")
for nombre, (g, i, p) in res.items():
    cambio = i[:, -1] - i[:, 0]
    print(f"  {nombre}: media {cambio.mean():+.3f} | sd entre niños {cambio.std():.3f}")
g, i, p = res["Gradient Boosting"]
k = list(g).index(24.0)
print(f"\nPDP boosting: prob. a los 23 m = {p[k-1]:.3f}, a los 24 m = {p[k]:.3f}")
print("Figuras guardadas en figures/")