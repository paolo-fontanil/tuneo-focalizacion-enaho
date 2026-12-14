"""
Construye la base de hogares para la focalización de la pobreza (proxy means test)
a partir de la ENAHO (INEI), años 2004 a 2025 (serie comparable del INEI).

Módulos usados:
  01  Características de la vivienda y del hogar  (Enaho01-AAAA-100.csv)
  02  Características de los miembros del hogar    (Enaho01-AAAA-200.csv)
  03  Educación                                    (Enaho01A-AAAA-300.csv)
  34  Sumaria (pobreza, factor de expansión)       (Sumaria-AAAA.csv)

Regla clave: solo se usan variables OBSERVABLES (vivienda, servicios, activos,
demografía, educación). No se usan ingreso ni gasto, porque la pobreza monetaria
se calcula con el gasto per cápita: usarlos sería fuga de información.

Uso:  python src/construir_base.py --datos datos/originales --salida datos/procesados
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import lector_enaho as le

LLAVE = ["CONGLOME", "VIVIENDA", "HOGAR"]
ANIOS = list(range(2004, 2026))                 # serie comparable de pobreza del INEI


def leer(ruta, columnas):
    """Lee solo las columnas pedidas (las que existan) de un CSV de la ENAHO."""
    sep = ";" if ";" in open(ruta, encoding="latin-1").readline() else ","   # desde 2025 el INEI usa ";"
    cab = pd.read_csv(ruta, nrows=0, encoding="latin-1", sep=sep).columns
    cols = [c for c in columnas if c in cab]
    d = pd.read_csv(ruta, usecols=cols, encoding="latin-1", low_memory=False, sep=sep)
    for c in d.columns:
        if not pd.api.types.is_numeric_dtype(d[c]):
            # desde 2025 los decimales vienen con coma ("87,28")
            d[c] = pd.to_numeric(d[c].astype(str).str.strip().str.replace(",", ".", regex=False)
                                 .replace("", np.nan), errors="coerce")
    return d


def num(s):
    return pd.to_numeric(s, errors="coerce")


def construir_anio(carpeta: Path, anio: int) -> pd.DataFrame:
    # ---------- Sumaria: variable objetivo, factor de expansión, diseño muestral ----------
    su = le.leer(carpeta, anio, "sum",
              LLAVE + ["UBIGEO", "DOMINIO", "ESTRATO", "MIEPERHO", "POBREZA", "FACTOR07"])
    su = su.dropna(subset=["POBREZA"])
    su["POBRE"] = (su["POBREZA"] <= 2).astype(int)            # 1 = pobre (extremo o no extremo)
    su["POBRE_EXTREMO"] = (su["POBREZA"] == 1).astype(int)

    # ---------- Módulo 100: vivienda, servicios y activos ----------
    v = le.leer(carpeta, anio, "100",
             LLAVE + ["RESULT", "P101", "P102", "P103", "P103A", "P104", "P105A", "P110",
                      "P111A", "P111", "P1121", "P113A", "P1141", "P1142", "P1143", "P1144", "P114B1"])
    v = v[v["RESULT"].isin([1, 2])].drop(columns="RESULT")     # encuestas completas/incompletas

    # ---------- Módulo 200: miembros del hogar ----------
    m = le.leer(carpeta, anio, "200",
             LLAVE + ["CODPERSO", "P203", "P204", "P207", "P208A"])
    m = m[m["P204"] == 1]                                      # solo miembros del hogar
    m["EDAD"] = num(m["P208A"])
    g = m.groupby(LLAVE)
    dem = pd.DataFrame({
        "N_MENORES_6": g["EDAD"].apply(lambda e: (e < 6).sum()),
        "N_MENORES_14": g["EDAD"].apply(lambda e: (e < 14).sum()),
        "N_MAYORES_65": g["EDAD"].apply(lambda e: (e >= 65).sum()),
        "N_EDAD_TRABAJAR": g["EDAD"].apply(lambda e: ((e >= 14) & (e < 65)).sum()),
    }).reset_index()
    jefe = m[m["P203"] == 1][LLAVE + ["P207", "EDAD"]].rename(
        columns={"P207": "JEFE_SEXO", "EDAD": "JEFE_EDAD"}).drop_duplicates(LLAVE)

    # ---------- Módulo 300: educación ----------
    e = le.leer(carpeta, anio, "300", LLAVE + ["CODPERSO", "P301A", "P302"])
    e = e.merge(m[LLAVE + ["CODPERSO", "P203", "EDAD"]], on=LLAVE + ["CODPERSO"], how="inner")
    ej = e[e["P203"] == 1][LLAVE + ["P301A", "P302"]].rename(
        columns={"P301A": "JEFE_EDUC", "P302": "JEFE_LEE"}).drop_duplicates(LLAVE)
    adultos = e[e["EDAD"] >= 15]
    emax = adultos.groupby(LLAVE)["P301A"].max().rename("EDUC_MAX_HOGAR").reset_index()

    # ---------- Unión ----------
    d = (su.merge(v, on=LLAVE, how="inner")
           .merge(dem, on=LLAVE, how="left")
           .merge(jefe, on=LLAVE, how="left")
           .merge(ej, on=LLAVE, how="left")
           .merge(emax, on=LLAVE, how="left"))
    d["ANIO"] = anio
    return d


def variables_derivadas(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["UBIGEO"] = d["UBIGEO"].astype(int).astype(str).str.zfill(6)
    d["DEPARTAMENTO"] = d["UBIGEO"].str[:2]
    d["AREA_RURAL"] = (d["ESTRATO"] >= 6).astype(int)           # estratos 6-8 = rural (INEI)
    d["REGION_NATURAL"] = d["DOMINIO"].map({1: "Costa", 2: "Costa", 3: "Costa", 4: "Sierra",
                                             5: "Sierra", 6: "Sierra", 7: "Selva", 8: "Lima Metropolitana"})
    d["PERSONAS_POR_HABITACION"] = d["MIEPERHO"] / d["P104"].clip(lower=1)
    d["RATIO_DEPENDENCIA"] = (d["N_MENORES_14"] + d["N_MAYORES_65"]) / d["N_EDAD_TRABAJAR"].clip(lower=1)
    # Servicios y activos como indicadores 0/1
    d["AGUA_RED_PUBLICA"] = d["P110"].isin([1, 2]).astype(int)
    # Desagüe: hasta 2011 la pregunta es P111; desde 2012, P111A (código 1 = red pública dentro de la vivienda en ambas)
    desague = d["P111A"].fillna(d["P111"]) if "P111" in d else d["P111A"]
    d["DESAGUE_RED_PUBLICA"] = (desague == 1).astype(int)
    d["ELECTRICIDAD"] = (d["P1121"] == 1).astype(int)
    # Combustible: en 2004-2006 los códigos son 1 electricidad, 2 gas, 3 kerosene, 4 carbón, 5 leña, 6 otro;
    # desde 2007: 1 electricidad, 2 gas GLP, 3 gas natural, 4 kerosene, 5 carbón, 6 leña, 7 otro (cuestionarios del INEI)
    antiguo = d["ANIO"] <= 2006
    d["COCINA_GAS_O_ELEC"] = d["P113A"].isin([1, 2]).astype(int)
    d["COCINA_LENIA_BOSTA"] = np.where(antiguo, d["P113A"].isin([4, 5, 6]), d["P113A"].isin([5, 6, 7])).astype(int)
    # En la ENAHO 2004 falta P113A en la mitad de los hogares: se deja como faltante, no como «no cocina con gas/leña»
    for c in ["COCINA_GAS_O_ELEC", "COCINA_LENIA_BOSTA"]:
        d[c] = d[c].astype(float).where(d["P113A"].notna() | (d["ANIO"] != 2004))
    # Paredes: en 2004-2006 «adobe o tapia» es un solo código (3) y el resto se corre un lugar; se llevan a los códigos de 2007+
    d["P102"] = np.where(antiguo, d["P102"].map({1: 1, 2: 2, 3: 3, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9}), d["P102"])
    d["CELULAR"] = (d["P1142"] == 1).astype(int)
    # ARMONIZACIÓN: en 2019-2020 P1144 = "¿Conexión a Internet?"; en 2024 P1144 pasa a
    # "Conexión a Internet (fijo/móvil)" (90 % de hogares) y la conexión fija se registra en P114B1.
    # Para comparar entre años se usa la conexión FIJA: P1144 (2004-2022) y P114B1 (2023-2025).
    # El cambio de la pregunta ocurre en la ENAHO 2023 (P1144 pasa de 51 % a 88 % de hogares; aparece P114B1).
    fija = (d["P114B1"] == 1) if "P114B1" in d else False
    d["INTERNET"] = np.where(d["ANIO"] >= 2023, fija, d["P1144"] == 1).astype(int)
    d["TV_CABLE"] = (d["P1143"] == 1).astype(int)
    d["TELEFONO_FIJO"] = (d["P1141"] == 1).astype(int)
    for c in ["JEFE_EDUC", "EDUC_MAX_HOGAR"]:                  # 99 = sin información
        d[c] = d[c].where(d[c] != 99)
    d["JEFE_MUJER"] = (d["JEFE_SEXO"] == 2).astype(int)
    d["JEFE_ANALFABETO"] = (d["JEFE_LEE"] == 2).astype(int)
    return d


CATEGORICAS = ["P101", "P102", "P103", "P103A", "P105A", "REGION_NATURAL"]
NUMERICAS = ["MIEPERHO", "P104", "PERSONAS_POR_HABITACION", "N_MENORES_6", "N_MENORES_14",
             "N_MAYORES_65", "RATIO_DEPENDENCIA", "JEFE_EDAD", "JEFE_EDUC", "EDUC_MAX_HOGAR",
             "AREA_RURAL", "AGUA_RED_PUBLICA", "DESAGUE_RED_PUBLICA", "ELECTRICIDAD",
             "COCINA_GAS_O_ELEC", "COCINA_LENIA_BOSTA", "CELULAR", "INTERNET", "TV_CABLE",
             "TELEFONO_FIJO", "JEFE_MUJER", "JEFE_ANALFABETO"]
DISENO = ["ANIO", "CONGLOME", "VIVIENDA", "HOGAR", "UBIGEO", "DEPARTAMENTO", "ESTRATO", "FACTOR07"]
OBJETIVO = ["POBRE", "POBRE_EXTREMO", "POBREZA"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="datos/originales")
    ap.add_argument("--salida", default="datos/procesados")
    a = ap.parse_args()
    carpeta, salida = Path(a.datos), Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)

    partes, bitacora = [], []
    for anio in ANIOS:
        d = construir_anio(carpeta, anio)
        bitacora.append({"anio": anio, "hogares_unidos": len(d)})
        partes.append(d)
    d = variables_derivadas(pd.concat(partes, ignore_index=True))
    for c in CATEGORICAS:
        if pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].astype("Int64").astype(str).replace("<NA>", "NA")
        else:
            d[c] = d[c].fillna("NA").astype(str)
    antes = len(d)
    d = d.dropna(subset=["JEFE_EDAD"])          # el resto de faltantes se imputa dentro del pipeline
    final = d[DISENO + OBJETIVO + NUMERICAS + CATEGORICAS]
    final.to_csv(salida / "enaho_hogares_pmt.csv", index=False)

    bit = pd.DataFrame(bitacora)
    bit.loc[len(bit)] = {"anio": "eliminados sin datos del jefe", "hogares_unidos": antes - len(d)}
    bit.to_csv(salida / "bitacora_construccion.csv", index=False)
    print(bit.to_string(index=False))
    print(final.groupby("ANIO").agg(hogares=("POBRE", "size"), pobres_muestra=("POBRE", "mean")).round(3))
    w = final.groupby("ANIO").apply(lambda x: np.average(x["POBRE"], weights=x["FACTOR07"] * 1))
    print("Tasa de pobreza ponderada por hogares (FACTOR07):\n", w.round(3))


if __name__ == "__main__":
    main()
