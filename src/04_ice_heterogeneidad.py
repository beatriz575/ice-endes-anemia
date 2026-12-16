"""Paso 4: ¿el efecto de la edad (y de la altitud) es igual para todos los niños?

ICE coloreado por grupo de altitud (edad) y por área urbano/rural (altitud).
Uso:  python src/04_ice_heterogeneidad.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURAS, RESULTADOS, SEMILLA, curvas_ice, entrenar_modelos

FIGURAS.mkdir(exist_ok=True)
RESULTADOS.mkdir(exist_ok=True)
modelos, Xtr, Xte, ytr, yte = entrenar_modelos()

ETIQ = ["Menos de 2 500 m", "2 500 a 3 500 m", "Más de 3 500 m"]
COLORES = {ETIQ[0]: "#2a9d8f", ETIQ[1]: "#e9a03b", ETIQ[2]: "#6a4c93"}
grupo_alt = pd.cut(Xte["altitud_m"], bins=[-np.inf, 2500, 3500, np.inf], labels=ETIQ).to_numpy()

# Curvas de TODO el conjunto de prueba (misma malla); se dibuja una muestra equilibrada
# de 70 niños por grupo de altitud.
rng = np.random.default_rng(SEMILLA)
pos = np.concatenate([rng.choice(np.where(grupo_alt == g)[0], 70, replace=False) for g in ETIQ])
grupo_m = grupo_alt[pos]

# ---------- ICE de la edad coloreado por altitud ----------
resumen, curvas = [], {}
for nombre, modelo in modelos.items():
    grid, ice_total = curvas_ice(modelo, Xte, "edad_meses")
    ice = ice_total[pos]
    curvas[nombre] = (grid, ice)
    cambio = ice[:, -1] - ice[:, 0]
    for g in ETIQ:
        m = grupo_m == g
        resumen.append({"modelo": nombre, "grupo_altitud": g, "n_curvas": int(m.sum()),
                        "cambio_prob_6_a_59_meses": round(cambio[m].mean(), 3),
                        "sd_entre_ninos": round(cambio[m].std(), 3)})
tabla = pd.DataFrame(resumen)
print(tabla.to_string(index=False))
tabla.to_csv(RESULTADOS / "heterogeneidad_edad_por_altitud.csv", index=False)

grid, ice = curvas["Gradient Boosting"]
fig, ax = plt.subplots(figsize=(8, 5))
for g in ETIQ:
    m = grupo_m == g
    for curva in ice[m]:
        ax.plot(grid, curva, color=COLORES[g], alpha=0.25, lw=0.8)
    ax.plot(grid, ice[m].mean(axis=0), color=COLORES[g], lw=3, label=g)
ax.set_xlabel("Edad del niño (meses)")
ax.set_ylabel("Probabilidad predicha de anemia")
ax.set_title("ICE de la edad por altitud - Gradient Boosting")
ax.legend(title="Altitud (línea gruesa = promedio del grupo)", frameon=False)
fig.tight_layout()
fig.savefig(FIGURAS / "04_ice_edad_por_altitud.png")

# c-ICE por altitud: regresión logística vs Gradient Boosting
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, (nombre, (g_, ice_)), mostrar_y in zip(axes, curvas.items(), (True, False)):
    c = ice_ - ice_[:, [0]]
    for g in ETIQ:
        m = grupo_m == g
        for curva in c[m]:
            ax.plot(g_, curva, color=COLORES[g], alpha=0.2, lw=0.8)
        ax.plot(g_, c[m].mean(axis=0), color=COLORES[g], lw=3, label=g)
    ax.set_title(f"c-ICE por altitud - {nombre}")
    ax.set_xlabel("Edad del niño (meses)")
    if mostrar_y:
        ax.set_ylabel("Cambio en la probabilidad respecto a los 6 meses")
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(FIGURAS / "05_cice_edad_por_altitud_modelos.png")

# ---------- ICE de la altitud coloreado por área ----------
rural = Xte["rural"].to_numpy()
pos2 = np.concatenate([rng.choice(np.where(rural == v)[0], 150, replace=False) for v in (0, 1)])
grid_a, ice_a_total = curvas_ice(modelos["Gradient Boosting"], Xte, "altitud_m",
                                 grid_resolution=40, percentiles=(0.02, 0.98))
ice_a, rural_m = ice_a_total[pos2], rural[pos2]
fig, ax = plt.subplots(figsize=(8, 5))
for valor, nombre, color in [(0, "Urbano", "#2a9d8f"), (1, "Rural", "#d1495b")]:
    m = rural_m == valor
    for curva in ice_a[m]:
        ax.plot(grid_a, curva, color=color, alpha=0.25, lw=0.8)
    ax.plot(grid_a, ice_a[m].mean(axis=0), color=color, lw=3, label=nombre)
ax.set_xlabel("Altitud del conglomerado (m s. n. m.)")
ax.set_ylabel("Probabilidad predicha de anemia")
ax.set_title("ICE de la altitud por área de residencia - Gradient Boosting")
ax.legend(title="Área (línea gruesa = promedio)", frameon=False)
fig.tight_layout()
fig.savefig(FIGURAS / "06_ice_altitud_por_area.png")
print("\nFiguras guardadas en figures/")