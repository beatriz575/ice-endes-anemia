"""Paso 1: une RECH6 (niños) con RECH0 (hogar) y crea la base de análisis.

Entrada (colocar en data/raw/):
    RECH6_2024.csv  -> ENDES 2024, módulo 1638 "Peso y talla - Anemia"
    RECH0_2024.csv  -> ENDES 2024, módulo 1629 "Características del Hogar"
Salida:
    data/processed/ninos_anemia_2024.csv

Uso (desde la carpeta raíz del proyecto):
    python src/01_preparar_datos.py
"""
import numpy as np
import pandas as pd

from common import PROCESADO, RAW


def leer_csv(nombre):
    ruta = RAW / nombre
    if not ruta.exists():
        raise FileNotFoundError(
            f"No encuentro {ruta}. Descarga el módulo desde el portal de "
            "microdatos del INEI y copia el CSV en data/raw/ (ver README).")
    df = pd.read_csv(ruta, encoding="latin-1", low_memory=False)
    # La primera columna trae un carácter extra (BOM): "ï»¿ID1" -> "ID1"
    df.columns = [c.replace("ï»¿", "").replace("\ufeff", "") for c in df.columns]
    return df


ninos = leer_csv("RECH6_2024.csv")
hogar = leer_csv("RECH0_2024.csv")
print(f"Niños (RECH6): {len(ninos):,} filas | Hogares (RECH0): {len(hogar):,} filas")

# Unión: un niño pertenece a un solo hogar (llave HHID)
cols_hogar = ["HHID", "HV024", "HV025", "HV040", "HV009", "HV005"]
df = ninos.merge(hogar[cols_hogar], on="HHID", how="left", validate="many_to_one")
assert df["HV040"].notna().all(), "Hay niños sin hogar asociado"

# Filtros: 6 a 59 meses, hemoglobina medida (HC55 == 0) y nivel de anemia válido
df = df[(df["HC1"] >= 6) & (df["HC55"] == 0) & (df["HC57A"].between(1, 4))].copy()

# Variable respuesta: anemia con la directriz OMS 2024 (HC57A: 1 grave ... 4 sin anemia)
df["anemia"] = (df["HC57A"] < 4).astype(int)

# Predictores
df["mujer"] = (df["HC27"] == 2).astype(int)
df["rural"] = (df["HV025"] == 2).astype(int)
df["educ_madre"] = df["HC61"].replace({8: np.nan, 9: np.nan})  # 8 = no sabe, 9 = sin dato

salida = pd.DataFrame({
    "hhid": df["HHID"],
    "region_cod": df["HV024"],          # 21 = Puno
    "edad_meses": df["HC1"],
    "altitud_m": df["HV040"],
    "mujer": df["mujer"],
    "rural": df["rural"],
    "educ_madre": df["educ_madre"],
    "orden_nac": df["HC64"],
    "tam_hogar": df["HV009"],
    "peso_muestral": df["HV005"] / 1_000_000,
    "nivel_anemia": df["HC57A"],
    "anemia": df["anemia"],
})

PROCESADO.parent.mkdir(parents=True, exist_ok=True)
salida.to_csv(PROCESADO, index=False)

print(f"\nBase final: {len(salida):,} niños de 6 a 59 meses")
print(f"Prevalencia de anemia (sin ponderar): {salida['anemia'].mean():.1%}")
puno = salida[salida["region_cod"] == 21]
print(f"Puno: {len(puno)} niños, anemia {puno['anemia'].mean():.1%}")
print(f"Valores faltantes en educ_madre: {salida['educ_madre'].isna().sum()}")
print(f"Guardado en: {PROCESADO}")