"""Lectura uniforme de los archivos de la ENAHO 2004-2025 (CSV con ',' o ';', coma decimal desde 2025, o Stata .dta en 2004-2007)."""
import re
from pathlib import Path
import numpy as np
import pandas as pd

PATRON = {"100": r"enaho01-{a}-100\.(csv|dta)$", "200": r"enaho01-{a}-200\.(csv|dta)$",
          "300": r"enaho01a-{a}-300\.(csv|dta)$", "sum": r"sumaria-{a}\.(csv|dta)$"}


def ruta(carpeta, anio, modulo):
    rx = re.compile(PATRON[modulo].format(a=anio), re.I)
    for base in [Path(carpeta), Path(carpeta) / str(anio)]:
        if base.exists():
            for f in base.iterdir():
                if rx.search(f.name):
                    return f
    raise FileNotFoundError(f"{modulo} {anio} en {carpeta}")


def leer(carpeta, anio, modulo, columnas):
    f = ruta(carpeta, anio, modulo)
    columnas = [c.upper() for c in columnas]
    if f.suffix.lower() == ".dta":
        with pd.read_stata(f, convert_categoricals=False, iterator=True) as it:
            cab = {c.upper(): c for c in it.variable_labels().keys()}
        usa = [cab[c] for c in columnas if c in cab]
        d = pd.read_stata(f, columns=usa, convert_categoricals=False)
    else:
        sep = ";" if ";" in open(f, encoding="latin-1").readline() else ","
        cab = {c.upper(): c for c in pd.read_csv(f, nrows=0, encoding="latin-1", sep=sep).columns}
        usa = [cab[c] for c in columnas if c in cab]
        d = pd.read_csv(f, usecols=usa, encoding="latin-1", low_memory=False, sep=sep, dtype=str)
    d.columns = [c.upper() for c in d.columns]
    for c in d.columns:
        if not pd.api.types.is_numeric_dtype(d[c]):
            d[c] = pd.to_numeric(d[c].astype(str).str.strip().str.replace(",", ".", regex=False)
                                 .replace({"": np.nan, "nan": np.nan}), errors="coerce")
    return d
