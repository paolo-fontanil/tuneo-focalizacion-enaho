"""Sensibilidad del análisis temporal (corte fuera de pliegue y ponderado):
(a) sin armonizar internet (P1144 crudo en 2024) y (b) sin la variable de internet."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV, GridSearchCV, cross_val_predict
import experimento as ex
from revision_util import cuantil_ponderado, ESPACIO
carp = Path(sys.argv[1])
d, num = ex.cargar()
v = pd.read_csv(carp / "Enaho01-2024-100.csv", encoding="latin-1", low_memory=False,
                usecols=lambda c: c in {"CONGLOME", "VIVIENDA", "HOGAR", "P1144"})
for c in ["CONGLOME", "VIVIENDA", "HOGAR"]:
    v[c] = pd.to_numeric(v[c]); d[c] = pd.to_numeric(d[c])
v["P1144_CRUDO"] = (pd.to_numeric(v["P1144"], errors="coerce") == 1).astype(int)
d = d.merge(v[["CONGLOME", "VIVIENDA", "HOGAR", "P1144_CRUDO"]], on=["CONGLOME", "VIVIENDA", "HOGAR"], how="left")
cv = StratifiedGroupKFold(5, shuffle=True, random_state=ex.SEMILLA)
filas = []
for variante, cols in [("sin armonizar", num), ("sin internet", [c for c in num if c != "INTERNET"])]:
    d19 = d[d.ANIO == 2019].reset_index(drop=True)
    X19, y19, g19, w19 = ex.X_de(d19, cols), d19.POBRE.values, d19.CONGLOME, d19.FACTOR07.values
    r19 = ex.tasa(y19, w19)
    rs = RandomizedSearchCV(ex.hgb(), ESPACIO, n_iter=ex.PRESUPUESTO, cv=cv, scoring="f1", n_jobs=2,
                            random_state=ex.SEMILLA).fit(X19, y19, groups=g19)
    lg = GridSearchCV(ex.logit_pmt(cols), {"m__C": [0.01, 0.1, 1, 10]}, cv=cv, scoring="f1", n_jobs=2).fit(X19, y19, groups=g19)
    fabs = {"Logit": lambda: lg.best_estimator_, "Por defecto": lambda: ex.hgb(), "Ajustado (aleatoria)": lambda: ex.hgb(**rs.best_params_)}
    for nombre, fab in fabs.items():
        poof = cross_val_predict(fab(), X19, y19, groups=g19, cv=cv, method="predict_proba", n_jobs=2)[:, 1]
        m = fab().fit(X19, y19); corte = cuantil_ponderado(poof, w19, 1 - r19)
        da = d[d.ANIO == 2024].copy()
        if variante == "sin armonizar":
            da["INTERNET"] = da["P1144_CRUDO"]
        pa = m.predict_proba(ex.X_de(da, cols))[:, 1]; ya, wa = da.POBRE.values, da.FACTOR07.values
        s = pa >= corte
        filas.append({"variante": variante, "modelo": nombre, "marcados_2024": ex.tasa(s.astype(int), wa) * 100,
                      "exclusion_corte_2019": (1 - (wa * ya * s).sum() / (wa * ya).sum()) * 100})
t = pd.DataFrame(filas); t.to_csv(ex.SALIDA / "18b_temporal_sensibilidad_corregida.csv", index=False)
print(t.round(1).to_string(index=False))
