"""
Sensibilidad de la prueba temporal: la variable INTERNET (P1144) pasa de 30 % de hogares en 2019
a 90 % en 2024, un salto que indica un cambio en la pregunta del cuestionario y no un cambio real.
Se repite la prueba temporal (entrenar en 2019, aplicar en 2020 y 2024) SIN esa variable.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

import experimento as ex

warnings.filterwarnings("ignore")
d, num = ex.cargar()
num = [c for c in num if c != "INTERNET"]
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=ex.SEMILLA)
espacio = {"learning_rate": ex.loguniform(0.01, 1), "max_leaf_nodes": ex.randint(4, 128),
           "min_samples_leaf": ex.randint(5, 300), "l2_regularization": ex.loguniform(1e-4, 10),
           "max_features": ex.uniform(0.3, 0.7)}

d19 = d[d["ANIO"] == 2019].reset_index(drop=True)
X19, y19, g19, w19 = ex.X_de(d19, num), d19["POBRE"], d19["CONGLOME"], d19["FACTOR07"]
rs = RandomizedSearchCV(ex.hgb(), espacio, n_iter=ex.PRESUPUESTO, cv=cv, scoring="f1",
                        n_jobs=ex.N_JOBS, random_state=ex.SEMILLA).fit(X19, y19, groups=g19)
lg = GridSearchCV(ex.logit_pmt(num), {"m__C": [0.01, 0.1, 1, 10]}, cv=cv, scoring="f1",
                  n_jobs=ex.N_JOBS).fit(X19, y19, groups=g19)
filas = []
for nombre, m in {"Logit PMT": lg.best_estimator_, "Por defecto": ex.hgb().fit(X19, y19),
                  "Tuneado (aleatoria)": rs.best_estimator_}.items():
    p19 = m.predict_proba(X19)[:, 1]
    corte = np.quantile(p19, 1 - ex.tasa(y19, w19))
    for anio in [2019, 2020, 2024]:
        da = d[d["ANIO"] == anio]
        Xa, ya, wa = ex.X_de(da, num), da["POBRE"].values, da["FACTOR07"].values
        pa = m.predict_proba(Xa)[:, 1]
        sel = pa >= corte
        filas.append({"modelo": nombre, "anio_prueba": anio,
                      "AUC": roc_auc_score(ya, pa, sample_weight=wa),
                      "tasa_pobreza_real": ex.tasa(ya, wa),
                      "tasa_marcada_con_corte_2019": ex.tasa(sel.astype(int), wa),
                      "exclusion_corte_2019": 1 - (wa * ya * sel).sum() / (wa * ya).sum(),
                      "exclusion_cobertura_correcta": ex.focalizacion(ya, pa, wa, ex.tasa(ya, wa))[0]})
r = pd.DataFrame(filas)
r.to_csv(ex.SALIDA / "07b_temporal_sin_internet.csv", index=False)
print(r.round(3).to_string(index=False))
