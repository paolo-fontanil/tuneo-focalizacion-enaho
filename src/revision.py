"""
Análisis añadidos tras la revisión independiente (revisión mayor):
  A. Prueba temporal corregida: punto de corte con predicciones FUERA DE PLIEGUE en 2019 y cuantil
     PONDERADO por FACTOR07; 2019 como línea base.
  B. Intervalos de confianza por bootstrap por conglomerado (1 000 réplicas) para la comparación de
     estrategias en 2024 y diferencias pareadas frente al modelo por defecto.
  C. Curva prescriptiva con el modelo ajustado de referencia (búsqueda aleatoria, mejor F1 de validación).
  D. Interpretación con el MISMO conjunto de variables del Logit PMT, errores robustos por conglomerado y
     razones de odds por presencia en las variables binarias.
  E. Tabla 1 descriptiva por año (ponderada).  F. Equidad: exclusión por subgrupo.  G. Faltantes.
  H. Armonización de internet (P1144 / P114B1) por año.
Uso: python src/revision.py [carpeta con los CSV originales de la ENAHO para H]
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold,
                                     cross_val_predict)

import experimento as ex

warnings.filterwarnings("ignore")
S = ex.SALIDA
B = 1000
rng = np.random.default_rng(2024)
d, num = ex.cargar()
BIN = [c for c in num if set(d[c].dropna().unique()) <= {0, 1}]
ESPACIO = {"learning_rate": ex.loguniform(0.01, 1), "max_leaf_nodes": ex.randint(4, 128),
           "min_samples_leaf": ex.randint(5, 300), "l2_regularization": ex.loguniform(1e-4, 10),
           "max_features": ex.uniform(0.3, 0.7)}
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=ex.SEMILLA)


def cuantil_ponderado(p, w, q):
    o = np.argsort(p)
    cw = np.cumsum(w[o]) / w.sum()
    return p[o][min(np.searchsorted(cw, q), len(p) - 1)]


def ic(x):
    return np.percentile(x, [2.5, 97.5])


def params(nombre):
    comp = pd.read_csv(S / "05_comparacion_estrategias.csv").set_index("estrategia")
    p = json.loads(comp.loc[nombre, "mejores"])
    for k in ("max_leaf_nodes", "min_samples_leaf"):
        if k in p:
            p[k] = int(p[k])
    return p


# ------------------------------------------------------------------ B + C: 2024
d24 = d[d["ANIO"] == 2024].reset_index(drop=True)
ent, pru = ex.particion_por_conglomerado(d24)
Xtr, ytr, gtr = ex.X_de(ent, num), ent["POBRE"], ent["CONGLOME"]
Xte, yte, wte = ex.X_de(pru, num), pru["POBRE"].values, pru["FACTOR07"].values
lg = GridSearchCV(ex.logit_pmt(num), {"m__C": [0.01, 0.1, 1, 10]}, cv=cv, scoring="f1", n_jobs=2).fit(Xtr, ytr, groups=gtr)
modelos = {"Logit (referencia)": lg.best_estimator_, "Por defecto": ex.hgb().fit(Xtr, ytr)}
for nombre, etiqueta in [("Malla 5x5", "Malla 5 × 5"), ("Aleatoria (25)", "Aleatoria"),
                         ("Bayesiana Optuna (25)", "Bayesiana (Optuna)"),
                         ("Reducción sucesiva (64 candidatos)", "Reducción sucesiva")]:
    modelos[etiqueta] = ex.hgb(**params(nombre)).fit(Xtr, ytr)
P = {k: m.predict_proba(Xte)[:, 1] for k, m in modelos.items()}

g = pru["CONGLOME"].values
grupos = {c: np.where(g == c)[0] for c in np.unique(g)}
claves = list(grupos)
boot = {k: {"excl": [], "auc": []} for k in P}
dif = {k: [] for k in P if k != "Por defecto"}
for _ in range(B):
    s = np.concatenate([grupos[c] for c in rng.choice(claves, len(claves))])
    cob = ex.tasa(yte[s], wte[s])
    base = None
    ex_s = {}
    for k, p in P.items():
        e = ex.focalizacion(yte[s], p[s], wte[s], cob)[0]
        ex_s[k] = e
        boot[k]["excl"].append(e * 100)
        boot[k]["auc"].append(roc_auc_score(yte[s], p[s], sample_weight=wte[s]))
    for k in dif:
        dif[k].append((ex_s["Por defecto"] - ex_s[k]) * 100)
filas = []
cob = ex.tasa(yte, wte)
for k, p in P.items():
    e = ex.focalizacion(yte, p, wte, cob)[0] * 100
    fila = {"estrategia": k, "exclusion": e, "excl_ic_inf": ic(boot[k]["excl"])[0], "excl_ic_sup": ic(boot[k]["excl"])[1],
            "AUC": roc_auc_score(yte, p, sample_weight=wte), "auc_ic_inf": ic(boot[k]["auc"])[0],
            "auc_ic_sup": ic(boot[k]["auc"])[1], "F1_ponderado": f1_score(yte, p >= 0.5, sample_weight=wte),
            "F1_sin_ponderar": f1_score(yte, p >= 0.5)}
    if k in dif:
        fila.update({"reduccion_vs_defecto": np.mean(dif[k]), "red_ic_inf": ic(dif[k])[0], "red_ic_sup": ic(dif[k])[1],
                     "prob_reduccion_positiva": np.mean(np.array(dif[k]) > 0)})
    filas.append(fila)
tb = pd.DataFrame(filas)
tb.to_csv(S / "13_bootstrap_estrategias.csv", index=False)
print(tb.round(3).to_string(index=False))

# C. curva prescriptiva con la aleatoria
curva = []
for k in ["Logit (referencia)", "Por defecto", "Aleatoria"]:
    for c in np.arange(0.05, 0.61, 0.05):
        e, i = ex.focalizacion(yte, P[k], wte, c)
        curva.append({"modelo": k, "cobertura": round(c, 2), "error_exclusion": e, "error_inclusion": i})
pd.DataFrame(curva).to_csv(S / "14_prescriptiva_aleatoria.csv", index=False)

# F. equidad por subgrupo (modelo aleatoria, cobertura nacional = tasa de pobreza)
p_al = P["Aleatoria"]
orden = np.argsort(-p_al)
acum = np.cumsum(wte[orden]) / wte.sum()
sel = np.zeros(len(p_al), bool)
sel[orden[acum <= cob]] = True
sub = {"Urbano": pru["AREA_RURAL"].values == 0, "Rural": pru["AREA_RURAL"].values == 1,
       "Costa": pru["REGION_NATURAL"].values == "Costa", "Sierra": pru["REGION_NATURAL"].values == "Sierra",
       "Selva": pru["REGION_NATURAL"].values == "Selva", "Lima Metropolitana": pru["REGION_NATURAL"].values == "Lima Metropolitana",
       "Jefe hombre": pru["JEFE_MUJER"].values == 0, "Jefa mujer": pru["JEFE_MUJER"].values == 1,
       "Puno": pru["DEPARTAMENTO"].astype(int).values == 21}
eq = []
for nombre, m in sub.items():
    def exc(idx):
        yy, ww, ss = yte[idx], wte[idx], sel[idx]
        return (1 - (ww * yy * ss).sum() / (ww * yy).sum()) * 100
    base_idx = np.where(m)[0]
    bs = []
    for _ in range(300):
        s = np.concatenate([grupos[c] for c in rng.choice(claves, len(claves))])
        s = s[m[s]]
        if yte[s].sum() > 0:
            bs.append(exc(s))
    eq.append({"subgrupo": nombre, "hogares_prueba": int(m.sum()), "pobres_prueba": int(yte[m].sum()),
               "tasa_pobreza": ex.tasa(yte[m], wte[m]) * 100, "exclusion": exc(base_idx),
               "ic_inf": ic(bs)[0], "ic_sup": ic(bs)[1]})
pd.DataFrame(eq).to_csv(S / "15_equidad_subgrupos.csv", index=False)
print(pd.DataFrame(eq).round(1).to_string(index=False))

# importancia por permutación del modelo de referencia (aleatoria)
imp = permutation_importance(modelos["Aleatoria"], Xte, yte, scoring="roc_auc", n_repeats=5,
                             random_state=ex.SEMILLA, n_jobs=2, sample_weight=wte)
pd.DataFrame({"variable": num + ex.CAT, "caida_AUC": imp.importances_mean, "de": imp.importances_std}) \
  .sort_values("caida_AUC", ascending=False).to_csv(S / "16_importancia_aleatoria.csv", index=False)

# ------------------------------------------------------------------ D. Logit interpretativo
Xl = ent[num + ex.CAT].copy()
cont = [c for c in num if c not in BIN]
Xl[cont] = Xl[cont].fillna(Xl[cont].median())
Xl[cont] = (Xl[cont] - Xl[cont].mean()) / Xl[cont].std()
Xl = pd.get_dummies(Xl, columns=ex.CAT, drop_first=True, dtype=float)
Xl = sm.add_constant(Xl.astype(float))
glm = sm.GLM(ent["POBRE"].values, Xl, family=sm.families.Binomial()).fit(
    cov_type="cluster", cov_kwds={"groups": ent["CONGLOME"].values})
ci = glm.conf_int()
odds = pd.DataFrame({"variable": glm.params.index, "OR": np.exp(glm.params.values),
                     "OR_ic_inf": np.exp(ci[0].values), "OR_ic_sup": np.exp(ci[1].values), "p": glm.pvalues.values})
odds["escala"] = np.where(odds.variable.isin(cont), "por 1 DE", "por presencia / frente a la referencia")
odds = odds[odds.variable != "const"]
odds.to_csv(S / "17_logit_pmt_odds.csv", index=False)
ll0 = sm.GLM(ent["POBRE"].values, np.ones((len(ent), 1)), family=sm.families.Binomial()).fit().llf
print("pseudo R2", 1 - glm.llf / ll0)
json.dump({"pseudo_r2_mcfadden": 1 - glm.llf / ll0}, open(S / "17_logit_pmt_info.json", "w"))

# ------------------------------------------------------------------ A. temporal corregido
d19 = d[d["ANIO"] == 2019].reset_index(drop=True)
X19, y19, g19, w19 = ex.X_de(d19, num), d19["POBRE"].values, d19["CONGLOME"], d19["FACTOR07"].values
r19 = ex.tasa(y19, w19)
rs19 = RandomizedSearchCV(ex.hgb(), ESPACIO, n_iter=ex.PRESUPUESTO, cv=cv, scoring="f1", n_jobs=2,
                          random_state=ex.SEMILLA).fit(X19, y19, groups=g19)
lg19 = GridSearchCV(ex.logit_pmt(num), {"m__C": [0.01, 0.1, 1, 10]}, cv=cv, scoring="f1", n_jobs=2).fit(X19, y19, groups=g19)
fabricas = {"Logit": lambda: lg19.best_estimator_, "Por defecto": lambda: ex.hgb(),
            "Ajustado (aleatoria)": lambda: ex.hgb(**rs19.best_params_)}
temp = []
for nombre, fab in fabricas.items():
    poof = cross_val_predict(fab(), X19, y19, groups=g19, cv=cv, method="predict_proba", n_jobs=2)[:, 1]
    m = fab().fit(X19, y19)
    corte = cuantil_ponderado(poof, w19, 1 - r19)
    for anio in [2019, 2020, 2024, 2025]:
        if anio == 2019:
            pa, ya, wa = poof, y19, w19
        else:
            da = d[d["ANIO"] == anio]
            pa, ya, wa = m.predict_proba(ex.X_de(da, num))[:, 1], da["POBRE"].values, da["FACTOR07"].values
        selc = pa >= corte
        temp.append({"modelo": nombre, "anio": anio, "AUC": roc_auc_score(ya, pa, sample_weight=wa),
                     "pobreza_hogares": ex.tasa(ya, wa) * 100, "marcados_corte_2019": ex.tasa(selc.astype(int), wa) * 100,
                     "exclusion_corte_2019": (1 - (wa * ya * selc).sum() / (wa * ya).sum()) * 100,
                     "exclusion_recalibrada": ex.focalizacion(ya, pa, wa, ex.tasa(ya, wa))[0] * 100,
                     "prob_media_predicha": float(np.average(pa, weights=wa))})
tt = pd.DataFrame(temp)
tt.to_csv(S / "18_temporal_corregido.csv", index=False)
print(tt.round(1).to_string(index=False))

# ------------------------------------------------------------------ E. Tabla 1 y G. faltantes
def wmean(x, w):
    m = x.notna()
    return np.average(x[m], weights=w[m])

t1 = []
for anio, da in d.groupby("ANIO"):
    w = da["FACTOR07"]
    t1.append({"anio": anio, "hogares": len(da), "hogares_pobres_muestra": int(da["POBRE"].sum()),
               "pobreza_hogares_%": wmean(da["POBRE"], w) * 100,
               "pobreza_personas_%": np.average(da["POBRE"], weights=w * da["MIEPERHO"]) * 100,
               "rural_%": wmean(da["AREA_RURAL"], w) * 100, "miembros": wmean(da["MIEPERHO"], w),
               "agua_red_%": wmean(da["AGUA_RED_PUBLICA"], w) * 100, "desague_red_%": wmean(da["DESAGUE_RED_PUBLICA"], w) * 100,
               "electricidad_%": wmean(da["ELECTRICIDAD"], w) * 100, "cocina_lenia_%": wmean(da["COCINA_LENIA_BOSTA"], w) * 100,
               "internet_fijo_%": wmean(da["INTERNET"], w) * 100, "celular_%": wmean(da["CELULAR"], w) * 100,
               "jefa_mujer_%": wmean(da["JEFE_MUJER"], w) * 100, "jefe_analfabeto_%": wmean(da["JEFE_ANALFABETO"], w) * 100})
pd.DataFrame(t1).to_csv(S / "19_tabla1_descriptiva.csv", index=False)
print(pd.DataFrame(t1).round(1).T.to_string())
falt = d[num + ex.CAT].replace("NA", np.nan).isna().sum()
falt[falt > 0].rename("faltantes").to_csv(S / "20_faltantes.csv")
print(falt[falt > 0])

# ------------------------------------------------------------------ H. armonización internet
if len(sys.argv) > 1:
    from pathlib import Path
    carpeta = Path(sys.argv[1])
    arm = []
    for anio in [2019, 2020, 2024, 2025]:
        ruta = carpeta / f"Enaho01-{anio}-100.csv"
        sep = ";" if ";" in open(ruta, encoding="latin-1").readline() else ","
        v = pd.read_csv(ruta, encoding="latin-1", low_memory=False, sep=sep,
                                  usecols=lambda c: c in {"RESULT", "P1144", "P114B1", "FACTOR07"})
        v = v[pd.to_numeric(v["RESULT"], errors="coerce").isin([1, 2])]
        p1144 = pd.to_numeric(v["P1144"], errors="coerce") == 1
        fila = {"anio": anio, "P1144_%": p1144.mean() * 100}
        if "P114B1" in v:
            fila["P114B1_fija_%"] = (pd.to_numeric(v["P114B1"], errors="coerce") == 1).mean() * 100
        arm.append(fila)
    pd.DataFrame(arm).to_csv(S / "21_armonizacion_internet.csv", index=False)
    print(pd.DataFrame(arm).round(1).to_string(index=False))
