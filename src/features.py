"""Definiciones compartidas por el cuaderno y el dashboard (Solemne 3, Grupo 15).

El cuaderno entrena el pipeline usando estas funciones y el dashboard las
reutiliza, de modo que el preprocesamiento de un registro nuevo es idéntico
al del entrenamiento.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GRUPO = 15          # número de grupo = semilla aleatoria de todo el proyecto
SEED = GRUPO

TARGET = "y"
# Variables excluidas por fuga de información:
# - `duration`: solo se conoce al terminar la llamada.
# - `campaign`: n° final de contactos de la campaña; se deja de llamar a quien suscribe, por lo que
#   su valor depende del resultado (observación O1 de la revisión con IA).
LEAKAGE_COLS = ["duration", "campaign"]

NUM_COLS = ["age", "balance", "day", "pdays", "previous"]
CAT_COLS = ["job", "marital", "education", "default", "housing", "loan",
            "contact", "month", "poutcome"]
INPUT_COLS = NUM_COLS + CAT_COLS

# Variables creadas en el requisito 3.4 (propuestas con ayuda de IA)
NEW_NUM_COLS = ["contactado_antes", "exito_previo", "n_creditos",
                "balance_log", "edad_extrema"]

CATEGORIES = {
    "job": ["admin.", "blue-collar", "entrepreneur", "housemaid", "management",
            "retired", "self-employed", "services", "student", "technician",
            "unemployed", "unknown"],
    "marital": ["married", "single", "divorced"],
    "education": ["primary", "secondary", "tertiary", "unknown"],
    "default": ["no", "yes"],
    "housing": ["no", "yes"],
    "loan": ["no", "yes"],
    "contact": ["cellular", "telephone", "unknown"],
    "month": ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
              "oct", "nov", "dec"],
    "poutcome": ["unknown", "failure", "other", "success"],
}

# Rangos válidos para el formulario / CSV del dashboard (requisito 9.4)
NUM_RANGES = {
    "age": (18, 100),
    "balance": (-20000, 200000),
    "day": (1, 31),
    "campaign": (1, 100),
    "pdays": (-1, 999),
    "previous": (0, 300),
}

LABELS_ES = {
    "age": "Edad (años)", "balance": "Saldo medio anual (€)",
    "day": "Día del mes del contacto", "campaign": "N° contactos en esta campaña",
    "pdays": "Días desde el último contacto previo (-1 = nunca)",
    "previous": "N° contactos en campañas previas", "job": "Ocupación",
    "marital": "Estado civil", "education": "Educación",
    "default": "¿Crédito en mora?", "housing": "¿Crédito hipotecario?",
    "loan": "¿Crédito de consumo?", "contact": "Tipo de contacto",
    "month": "Mes del contacto", "poutcome": "Resultado campaña anterior",
}


def load_raw(path) -> pd.DataFrame:
    """Lee bank-full.csv (separador ';')."""
    return pd.read_csv(path, sep=";")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Crea las variables nuevas del requisito 3.4 a partir de las originales."""
    out = df.copy()
    out["contactado_antes"] = (out["pdays"] != -1).astype(int)
    out["exito_previo"] = (out["poutcome"] == "success").astype(int)
    out["n_creditos"] = ((out["housing"] == "yes").astype(int)
                         + (out["loan"] == "yes").astype(int)
                         + (out["default"] == "yes").astype(int))
    out["balance_log"] = np.sign(out["balance"]) * np.log1p(np.abs(out["balance"]))
    out["edad_extrema"] = ((out["age"] < 26) | (out["age"] > 59)).astype(int)
    return out


def validate_records(df: pd.DataFrame) -> list[str]:
    """Devuelve una lista de errores legibles; vacía si los registros son válidos."""
    errors: list[str] = []
    missing = [c for c in INPUT_COLS if c not in df.columns]
    if missing:
        errors.append("Faltan columnas: " + ", ".join(missing)
                      + ". Use la plantilla CSV del dashboard.")
        return errors
    if len(df) == 0:
        return ["El archivo no contiene filas."]
    for c in NUM_COLS:
        vals = pd.to_numeric(df[c], errors="coerce")
        bad = vals.isna()
        if bad.any():
            rows = ", ".join(str(i + 1) for i in np.where(bad)[0][:5])
            errors.append(f"'{c}' debe ser numérico y no vacío (filas {rows}).")
            continue
        lo, hi = NUM_RANGES[c]
        out = (vals < lo) | (vals > hi)
        if out.any():
            rows = ", ".join(str(i + 1) for i in np.where(out)[0][:5])
            errors.append(f"'{c}' fuera del rango válido [{lo}, {hi}] (filas {rows}).")
        if c in ("age", "day", "pdays", "previous") and (vals % 1 != 0).any():
            errors.append(f"'{c}' debe ser un número entero.")
    for c in CAT_COLS:
        vals = df[c].astype(str).str.strip().str.lower()
        bad = ~vals.isin(CATEGORIES[c])
        if bad.any():
            ejemplos = ", ".join(sorted(set(df.loc[bad, c].astype(str)))[:3])
            errors.append(f"'{c}' tiene valores no válidos ({ejemplos}). "
                          f"Permitidos: {', '.join(CATEGORIES[c])}.")
    if not errors:
        pd_ = pd.to_numeric(df["pdays"]); pr = pd.to_numeric(df["previous"])
        if ((pd_ == -1) & (pr > 0)).any() or ((pd_ != -1) & (pr == 0)).any():
            errors.append("Inconsistencia: si 'pdays' = -1 (nunca contactado), "
                          "'previous' debe ser 0, y viceversa.")
    return errors


def clean_records(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza tipos y texto de registros ya validados."""
    out = df[INPUT_COLS].copy()
    for c in NUM_COLS:
        out[c] = pd.to_numeric(out[c])
    for c in CAT_COLS:
        out[c] = out[c].astype(str).str.strip().str.lower()
    return out
