# ICE (Individual Conditional Expectation) aplicado a la anemia infantil - ENDES 2024

| Dato | Detalle |
|---|---|
| **Autora** | Beatriz Umiña Machaca |
| **Código de estudiante** | 230035 |
| **Curso** | Ciencia de Datos, VIII semestre |
| **Subtema asignado** | Individual Conditional Expectation (ICE) |
| **Video de la exposición** | Pendiente (se agregará al publicarlo en YouTube) |
| **Repositorio** | https://github.com/beatriz575/ice-endes-anemia |

## Pregunta de investigación

¿Cómo cambia la probabilidad de anemia en niños de 6 a 59 meses según su **edad** y la **altitud** donde viven, y ese efecto es igual para todos los niños o varía entre grupos? Los gráficos ICE muestran una curva por niño, de modo que revelan diferencias que el promedio (PDP) esconde.

## Datos

Encuesta Demográfica y de Salud Familiar (ENDES) 2024 del INEI. Los datos **no se incluyen** en el repositorio (peso y licencia); se descargan del portal oficial y los scripts los procesan.

| Módulo INEI | Archivo | Contenido usado |
|---|---|---|
| 1638 - Peso y talla - Anemia | `RECH6_2024.csv` | edad, sexo, anemia (`HC57A`), educación de la madre, orden de nacimiento |
| 1629 - Características del Hogar | `RECH0_2024.csv` | altitud (`HV040`), área urbano/rural (`HV025`), tamaño del hogar |

- **Variable respuesta:** anemia sí/no, definida con la directriz OMS 2024 / RM 251-2024-MINSA (`HC57A`: grave, moderada y leve = anemia). La hemoglobina ya viene ajustada por altitud.
- **Población analizada:** 18 358 niños de 6 a 59 meses con hemoglobina medida. Prevalencia sin ponderar: 31,4 % (Puno: 45,7 %, n = 510).

## Estructura

```
├── src/
│   ├── common.py                 # funciones compartidas (modelos, curvas ICE, gráficos)
│   ├── 01_preparar_datos.py      # une RECH6 + RECH0 y crea la base de análisis
│   ├── 02_modelos.py             # regresión logística vs Gradient Boosting
│   ├── 03_ice_edad.py            # ICE, PDP y c-ICE de la edad
│   └── 04_ice_heterogeneidad.py  # ICE por grupos de altitud y por área
├── data/raw/                     # aquí van los CSV descargados (no se suben)
├── data/processed/               # base procesada (se genera, no se sube)
├── figures/                      # gráficos generados
└── results/                      # tablas generadas
```

## Cómo reproducir

Requiere Python 3.10 o superior y Git. Ejecutar los comandos desde la carpeta raíz del proyecto.

1. Clonar e instalar dependencias:
   ```bash
   git clone https://github.com/beatriz575/ice-endes-anemia.git
   cd ice-endes-anemia
   python -m venv .venv
   # Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Descargar los datos en <https://proyectos.inei.gob.pe/microdatos> → *Consulta por encuestas* → ENDES, año 2024, periodo Único → módulos **1629** y **1638** en formato CSV. Descomprimir y copiar `RECH0_2024.csv` y `RECH6_2024.csv` a `data/raw/`.
3. Ejecutar en orden:
   ```bash
   python src/01_preparar_datos.py
   python src/02_modelos.py
   python src/03_ice_edad.py
   python src/04_ice_heterogeneidad.py
   ```
   Las figuras quedan en `figures/` y las tablas en `results/`. Se usan semillas fijas; los números pueden variar mínimamente según la versión de scikit-learn.

## Método

1. **Modelos:** regresión logística (línea base) y Gradient Boosting (`HistGradientBoostingClassifier`), con 75 % de entrenamiento y 25 % de prueba estratificada.
2. **ICE:** para cada niño se varía una sola variable (edad o altitud) manteniendo fijas las demás, y se registra la probabilidad predicha. El **PDP** es el promedio de esas curvas. El **c-ICE** centra las curvas en su punto inicial para comparar pendientes.
3. **Comparación:** se contrastan las curvas de ambos modelos y se separan las curvas por grupos de altitud y por área.

## Resultados principales

| Modelo | AUC (prueba) | AUC (validación cruzada 5 pliegues) |
|---|---|---|
| Regresión logística | 0,637 | 0,641 ± 0,002 |
| Gradient Boosting | 0,657 | 0,658 ± 0,004 |

- La capacidad predictiva es **modesta** en ambos modelos: la anemia depende de factores que la encuesta no mide bien. El objetivo del ejemplo es **interpretar** el modelo, no maximizar la precisión.
- **Edad:** la probabilidad de anemia cae unos 0,30 entre los 6 y los 59 meses. En la regresión logística las curvas son casi iguales entre niños (desviación estándar 0,028); en Gradient Boosting varían más (0,056), es decir, el efecto de la edad **no es igual para todos**.
- **Altitud y edad:** con Gradient Boosting, el descenso de probabilidad entre los 6 y los 59 meses es menor en altitudes mayores a 3 500 m (-0,23) que por debajo de 2 500 m (-0,31). La regresión logística casi no distingue estos grupos (-0,27 a -0,30).
- **Saltos en la curva de edad:** hay una caída hacia los 12 meses y un aumento a los 24 meses. El aumento a los 24 meses coincide con el cambio del punto de corte de anemia (10,5 g/dL a 11,0 g/dL), por lo que es un efecto de la definición y no necesariamente biológico.
- **Altitud:** las curvas ICE de la altitud son casi paralelas entre niños y entre áreas: el efecto de la altitud es parecido para todos, así que el PDP la resume bien. Esto es coherente con que la hemoglobina ya viene ajustada por altitud.

## Limitaciones

- No se aplican los factores de ponderación de la encuesta (`peso_muestral` se guarda en la base procesada pero no se usa); los porcentajes no son estimaciones oficiales.
- ICE asume que se pueden variar las variables de forma independiente; altitud, área y educación de la madre están correlacionadas, así que algunas combinaciones evaluadas pueden ser poco realistas.
- Son asociaciones, no efectos causales.
- No se incluyen índice de riqueza ni suplementación con hierro, que estarían en otros módulos de ENDES.
- Los gráficos y las cifras de heterogeneidad usan muestras para no saturar: 200 niños para la edad, 70 por grupo de altitud y 150 por área (urbana y rural). El PDP de la edad usa todo el conjunto de prueba.

## Referencias

- Goldstein, A., Kapelner, A., Bleich, J. y Pitkin, E. (2015). *Peeking Inside the Black Box: Visualizing Statistical Learning with Plots of Individual Conditional Expectation*. Journal of Computational and Graphical Statistics, 24(1), 44-65.
- INEI. Encuesta Demográfica y de Salud Familiar (ENDES) 2024. Portal de microdatos.
- Documentación de scikit-learn: *Partial dependence and individual conditional expectation plots*.