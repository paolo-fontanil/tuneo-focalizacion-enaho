"""
Interpretación (Semana 18) de los modelos de focalización, año 2024:
  - Logit PMT: razones de odds con statsmodels (equivalente en Python al `report` de easystats en R).
  - Modelo tuneado (mejores hiperparámetros de Optuna): importancia por permutación en el conjunto de prueba.
Requiere haber corrido antes src/experimento.py.
"""
import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.inspection import permutation_importance

from experimento import (CAT, SALIDA, SEMILLA, X_de, cargar, hgb, particion_por_conglomerado)

warnings.filterwarnings("ignore")

d, num = cargar()
d24 = d[d["ANIO"] == 2024].reset_index(drop=True)
ent, pru = particion_por_conglomerado(d24)

# ---------- Logit: razones de odds (variables numéricas estandarizadas + categóricas en dummies)
Xl = ent[num].copy()
Xl = Xl.fillna(Xl.median())
Xl = (Xl - Xl.mean()) / Xl.std().replace(0, 1)
Xl = pd.concat([Xl, pd.get_dummies(ent[["REGION_NATURAL"]], drop_first=True, dtype=float)], axis=1)
logit = sm.Logit(ent["POBRE"].values, sm.add_constant(Xl)).fit(disp=0, maxiter=200)
odds = pd.DataFrame({"variable": logit.params.index, "odds_ratio": np.exp(logit.params.values),
                     "p_valor": logit.pvalues.values}).query("variable != 'const'")
odds["efecto"] = np.where(odds["odds_ratio"] > 1, "aumenta", "reduce")
odds = odds.reindex(odds["odds_ratio"].apply(lambda r: abs(np.log(r))).sort_values(ascending=False).index)
odds.to_csv(SALIDA / "09_logit_odds.csv", index=False)

texto = [f"Logit (ENAHO 2024, n = {len(ent)} hogares de entrenamiento). Pseudo R² de McFadden = {logit.prsquared:.3f}."]
for _, r in odds.head(8).iterrows():
    p = '< 0.001' if r.p_valor < 0.001 else f'= {r.p_valor:.3f}'
    if r.variable.startswith("REGION_NATURAL_"):
        quien = f"Vivir en {r.variable.replace('REGION_NATURAL_', '')} (frente a la Costa)"
    else:
        quien = f"Un aumento de 1 desviación estándar en {r.variable}"
    texto.append(f"- {quien} {r.efecto} las odds de pobreza (OR = {r.odds_ratio:.2f}, p {p}).")
open(SALIDA / "09_logit_interpretacion.txt", "w", encoding="utf-8").write("\n".join(texto))

# ---------- Modelo tuneado: importancia por permutación
comp = pd.read_csv(SALIDA / "05_comparacion_estrategias.csv")
mejores = json.loads(comp.set_index("estrategia").loc["Bayesiana Optuna (25)", "mejores"])
m = hgb(**mejores).fit(X_de(ent, num), ent["POBRE"])
imp = permutation_importance(m, X_de(pru, num), pru["POBRE"], scoring="roc_auc", n_repeats=5,
                             random_state=SEMILLA, n_jobs=2)
pd.DataFrame({"variable": num + CAT, "caida_AUC": imp.importances_mean, "de": imp.importances_std}) \
  .sort_values("caida_AUC", ascending=False).to_csv(SALIDA / "10_importancia_permutacion.csv", index=False)
print("\n".join(texto))
print(pd.read_csv(SALIDA / "10_importancia_permutacion.csv").head(10).round(4).to_string(index=False))
