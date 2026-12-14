"""
Experimento: búsqueda de hiperparámetros para focalizar la pobreza con la ENAHO.

Sigue el orden de la clase (Semana 14) con datos reales del Perú:
  1. Una perilla cambia todo (learning_rate)
  2. Búsqueda en malla 5x5 (mapa de calor)
  3. Búsqueda aleatoria (mismo presupuesto: 25)
  4. Optimización bayesiana (Optuna, TPE, 25)
  5. Reducción sucesiva (HalvingRandomSearchCV)
  6. Validación anidada (optimismo del máximo)
  7. Robustez temporal: entrenar en 2019 y aplicar en 2020 (COVID) y 2024
  8. Parte prescriptiva: presupuesto vs. error de exclusión

Diseño muestral: los pliegues se forman por CONGLOMERADO (un conglomerado nunca
queda repartido entre entrenamiento y validación) y las métricas de focalización
se ponderan con el factor de expansión FACTOR07.

Uso:  python src/experimento.py   (≈ 15-25 min con 2 núcleos)
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, HalvingRandomSearchCV, RandomizedSearchCV,
                                     StratifiedGroupKFold, cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEMILLA = 2024
N_JOBS = 2
PRESUPUESTO = 25
DATOS = Path("datos/procesados/enaho_hogares_pmt_2019_2020_2024.csv")
SALIDA = Path("resultados")
SALIDA.mkdir(exist_ok=True)

CAT = ["P101", "P102", "P103", "P103A", "P105A", "REGION_NATURAL"]
DISENO = ["ANIO", "CONGLOME", "VIVIENDA", "HOGAR", "UBIGEO", "DEPARTAMENTO", "ESTRATO", "FACTOR07"]
OBJ = ["POBRE", "POBRE_EXTREMO", "POBREZA"]


# ---------------------------------------------------------------- datos
def cargar():
    d = pd.read_csv(DATOS, dtype={c: str for c in CAT})
    num = [c for c in d.columns if c not in CAT + DISENO + OBJ]
    return d, num


def X_de(d, num):
    X = d[num + CAT].copy()
    for c in CAT:
        X[c] = X[c].astype("category")
    return X


def particion_por_conglomerado(d, frac_prueba=0.2, semilla=SEMILLA):
    """80/20 por conglomerado, estratificado por la tasa de pobreza (StratifiedGroupKFold, 1 pliegue)."""
    sgk = StratifiedGroupKFold(n_splits=int(1 / frac_prueba), shuffle=True, random_state=semilla)
    ent, pru = next(sgk.split(d, d["POBRE"], groups=d["CONGLOME"]))
    return d.iloc[ent].reset_index(drop=True), d.iloc[pru].reset_index(drop=True)


# ---------------------------------------------------------------- modelos
def hgb(**kw):
    base = dict(categorical_features="from_dtype", class_weight="balanced",
                early_stopping=False, max_iter=200, random_state=SEMILLA)
    base.update(kw)
    return HistGradientBoostingClassifier(**base)


def logit_pmt(num):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("prep", prep), ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))])


# ---------------------------------------------------------------- métricas
def focalizacion(y, p, w, cobertura):
    """Selecciona los hogares con mayor probabilidad hasta cubrir `cobertura` (proporción
    ponderada de hogares). Devuelve errores de exclusión e inclusión ponderados con FACTOR07."""
    orden = np.argsort(-p)
    y, w = np.asarray(y)[orden], np.asarray(w)[orden]
    acum = np.cumsum(w) / w.sum()
    sel = acum <= cobertura
    pobres = (w * y).sum()
    exclusion = 1 - (w * y * sel).sum() / pobres            # pobres que quedan fuera
    inclusion = (w * (1 - y) * sel).sum() / (w * sel).sum()  # seleccionados que no son pobres
    return exclusion, inclusion


def tasa(y, w):
    return float(np.average(y, weights=w))


def evaluar(nombre, modelo, Xte, yte, wte, extra=None):
    p = modelo.predict_proba(Xte)[:, 1]
    excl, incl = focalizacion(yte, p, wte, tasa(yte, wte))
    fila = {"estrategia": nombre, "F1_prueba": f1_score(yte, (p >= 0.5).astype(int)),
            "AUC_prueba": roc_auc_score(yte, p, sample_weight=wte),
            "error_exclusion": excl, "error_inclusion": incl}
    fila.update(extra or {})
    return fila


# ---------------------------------------------------------------- experimento principal (2024)
def main():
    t0 = time.time()
    d, num = cargar()
    d24 = d[d["ANIO"] == 2024].reset_index(drop=True)
    ent, pru = particion_por_conglomerado(d24)
    Xtr, ytr, gtr = X_de(ent, num), ent["POBRE"], ent["CONGLOME"]
    Xte, yte, wte = X_de(pru, num), pru["POBRE"], pru["FACTOR07"]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    info = {"hogares_2024": len(d24), "entrenamiento": len(ent), "prueba": len(pru),
            "conglomerados_entrenamiento": int(gtr.nunique()), "conglomerados_prueba": int(pru["CONGLOME"].nunique()),
            "tasa_pobreza_prueba_ponderada": tasa(yte, wte), "variables": len(num) + len(CAT)}
    filas = []

    # 0) Línea base: Logit (PMT clásico) y gradient boosting por defecto
    t = time.time()
    lg = GridSearchCV(logit_pmt(num), {"m__C": [0.01, 0.1, 1, 10]}, cv=cv, scoring="f1", n_jobs=N_JOBS)
    lg.fit(Xtr, ytr, groups=gtr)
    filas.append(evaluar("Logit PMT (referencia)", lg.best_estimator_, Xte, yte, wte,
                         {"F1_CV": lg.best_score_, "evaluaciones": 4, "ajustes": 20, "segundos": time.time() - t}))
    t = time.time()
    m0 = hgb()
    f1cv0 = cross_val_score(m0, Xtr, ytr, groups=gtr, cv=cv, scoring="f1", n_jobs=N_JOBS).mean()
    m0.fit(Xtr, ytr)
    filas.append(evaluar("Por defecto", m0, Xte, yte, wte,
                         {"F1_CV": f1cv0, "evaluaciones": 1, "ajustes": 5, "segundos": time.time() - t}))

    # 1) Una perilla cambia todo
    lrs = np.logspace(-3, 0, 10)
    perilla = []
    for lr in lrs:
        s = cross_val_score(hgb(learning_rate=lr), Xtr, ytr, groups=gtr, cv=cv, scoring="f1", n_jobs=N_JOBS)
        perilla.append({"learning_rate": lr, "F1_CV": s.mean(), "F1_CV_de": s.std()})
    pd.DataFrame(perilla).to_csv(SALIDA / "01_una_perilla.csv", index=False)

    # 2) Malla 5x5
    malla = {"learning_rate": [0.01, 0.03, 0.1, 0.3, 1.0], "max_leaf_nodes": [4, 8, 16, 32, 64]}
    t = time.time()
    gs = GridSearchCV(hgb(), malla, cv=cv, scoring="f1", n_jobs=N_JOBS).fit(Xtr, ytr, groups=gtr)
    pd.DataFrame(gs.cv_results_)[["param_learning_rate", "param_max_leaf_nodes", "mean_test_score",
                                   "std_test_score"]].to_csv(SALIDA / "02_malla.csv", index=False)
    filas.append(evaluar("Malla 5x5", gs.best_estimator_, Xte, yte, wte,
                         {"F1_CV": gs.best_score_, "evaluaciones": 25, "ajustes": 125,
                          "segundos": time.time() - t, "mejores": json.dumps(gs.best_params_)}))

    # 3) Búsqueda aleatoria (mismo presupuesto, espacio de 5 hiperparámetros)
    espacio = {"learning_rate": loguniform(0.01, 1), "max_leaf_nodes": randint(4, 128),
               "min_samples_leaf": randint(5, 300), "l2_regularization": loguniform(1e-4, 10),
               "max_features": uniform(0.3, 0.7)}
    t = time.time()
    rs = RandomizedSearchCV(hgb(), espacio, n_iter=PRESUPUESTO, cv=cv, scoring="f1",
                            n_jobs=N_JOBS, random_state=SEMILLA).fit(Xtr, ytr, groups=gtr)
    pd.DataFrame(rs.cv_results_)[[c for c in rs.cv_results_ if c.startswith("param_")] +
                                  ["mean_test_score"]].to_csv(SALIDA / "03_aleatoria.csv", index=False)
    filas.append(evaluar("Aleatoria (25)", rs.best_estimator_, Xte, yte, wte,
                         {"F1_CV": rs.best_score_, "evaluaciones": 25, "ajustes": 125,
                          "segundos": time.time() - t, "mejores": json.dumps(rs.best_params_, default=float)}))

    # 4) Optimización bayesiana (Optuna, TPE)
    def objetivo(trial):
        m = hgb(learning_rate=trial.suggest_float("learning_rate", 0.01, 1, log=True),
                max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 4, 128),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 300),
                l2_regularization=trial.suggest_float("l2_regularization", 1e-4, 10, log=True),
                max_features=trial.suggest_float("max_features", 0.3, 1.0))
        return cross_val_score(m, Xtr, ytr, groups=gtr, cv=cv, scoring="f1", n_jobs=N_JOBS).mean()
    t = time.time()
    est = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEMILLA))
    est.optimize(objetivo, n_trials=PRESUPUESTO)
    mb = hgb(**est.best_params).fit(Xtr, ytr)
    est.trials_dataframe()[["number", "value"]].to_csv(SALIDA / "04_optuna.csv", index=False)
    filas.append(evaluar("Bayesiana Optuna (25)", mb, Xte, yte, wte,
                         {"F1_CV": est.best_value, "evaluaciones": 25, "ajustes": 125,
                          "segundos": time.time() - t, "mejores": json.dumps(est.best_params)}))

    # 5) Reducción sucesiva
    t = time.time()
    hs = HalvingRandomSearchCV(hgb(), espacio, n_candidates=64, factor=3, resource="n_samples",
                               min_resources=1500, cv=cv, scoring="f1", n_jobs=N_JOBS,
                               random_state=SEMILLA).fit(Xtr, ytr, groups=gtr)
    filas.append(evaluar("Reducción sucesiva (64 candidatos)", hs.best_estimator_, Xte, yte, wte,
                         {"F1_CV": hs.best_score_, "evaluaciones": int(sum(hs.n_candidates_)),
                          "ajustes": int(sum(hs.n_candidates_)) * 5, "segundos": time.time() - t,
                          "mejores": json.dumps(hs.best_params_, default=float)}))

    # 6) Validación anidada (externo 5 por conglomerado, interno 3) para malla y aleatoria
    externo = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA + 1)
    interno = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEMILLA)
    anid = []
    for nombre, busq in [("Malla 5x5", GridSearchCV(hgb(), malla, cv=interno, scoring="f1", n_jobs=N_JOBS)),
                         ("Aleatoria (25)", RandomizedSearchCV(hgb(), espacio, n_iter=PRESUPUESTO, cv=interno,
                                                               scoring="f1", n_jobs=N_JOBS, random_state=SEMILLA))]:
        t = time.time()
        sc = []
        for a, b in externo.split(Xtr, ytr, groups=gtr):
            busq.fit(Xtr.iloc[a], ytr.iloc[a], groups=gtr.iloc[a])
            sc.append(f1_score(ytr.iloc[b], busq.predict(Xtr.iloc[b])))
        anid.append({"estrategia": nombre, "F1_anidada": np.mean(sc), "F1_anidada_de": np.std(sc),
                     "segundos": time.time() - t})
    pd.DataFrame(anid).to_csv(SALIDA / "06_anidada.csv", index=False)

    res = pd.DataFrame(filas)
    res.to_csv(SALIDA / "05_comparacion_estrategias.csv", index=False)

    # 8) Parte prescriptiva: presupuesto vs exclusión (prueba 2024) + Puno
    modelos = {"Logit PMT": lg.best_estimator_, "Por defecto": m0, "Bayesiana Optuna": mb}
    curvas = []
    for nombre, m in modelos.items():
        p = m.predict_proba(Xte)[:, 1]
        for cob in np.arange(0.05, 0.61, 0.05):
            e, i = focalizacion(yte, p, wte, cob)
            curvas.append({"modelo": nombre, "cobertura": round(cob, 2), "error_exclusion": e, "error_inclusion": i})
        puno = (pru["DEPARTAMENTO"] == 21).values
        e, i = focalizacion(yte[puno], p[puno], wte[puno], tasa(yte[puno], wte[puno]))
        curvas.append({"modelo": nombre + " | Puno", "cobertura": round(tasa(yte[puno], wte[puno]), 3),
                       "error_exclusion": e, "error_inclusion": i})
    pd.DataFrame(curvas).to_csv(SALIDA / "08_prescriptiva.csv", index=False)

    # 7) Robustez temporal: entrenar en 2019, aplicar en 2020 y 2024
    d19 = d[d["ANIO"] == 2019].reset_index(drop=True)
    X19, y19, g19, w19 = X_de(d19, num), d19["POBRE"], d19["CONGLOME"], d19["FACTOR07"]
    rs19 = RandomizedSearchCV(hgb(), espacio, n_iter=PRESUPUESTO, cv=cv, scoring="f1",
                              n_jobs=N_JOBS, random_state=SEMILLA).fit(X19, y19, groups=g19)
    lg19 = GridSearchCV(logit_pmt(num), {"m__C": [0.01, 0.1, 1, 10]}, cv=cv, scoring="f1",
                        n_jobs=N_JOBS).fit(X19, y19, groups=g19)
    temporal = []
    for nombre, m in {"Logit PMT": lg19.best_estimator_, "Por defecto": hgb().fit(X19, y19),
                      "Tuneado (aleatoria)": rs19.best_estimator_}.items():
        p19 = m.predict_proba(X19)[:, 1]
        # punto de corte fijado en 2019: marca la proporción de hogares pobres de 2019
        corte = np.quantile(p19, 1 - tasa(y19, w19))
        for anio in [2020, 2024]:
            da = d[d["ANIO"] == anio]
            Xa, ya, wa = X_de(da, num), da["POBRE"].values, da["FACTOR07"].values
            pa = m.predict_proba(Xa)[:, 1]
            sel = pa >= corte
            temporal.append({
                "modelo": nombre, "anio_prueba": anio, "AUC": roc_auc_score(ya, pa, sample_weight=wa),
                "tasa_pobreza_real": tasa(ya, wa), "tasa_marcada_con_corte_2019": tasa(sel.astype(int), wa),
                "exclusion_corte_2019": 1 - (wa * ya * sel).sum() / (wa * ya).sum(),
                "exclusion_cobertura_correcta": focalizacion(ya, pa, wa, tasa(ya, wa))[0]})
    pd.DataFrame(temporal).to_csv(SALIDA / "07_temporal.csv", index=False)

    info["minutos_totales"] = (time.time() - t0) / 60
    json.dump(info, open(SALIDA / "00_info.json", "w"), indent=2, default=float)
    print(json.dumps(info, indent=2, default=float))
    print(res.round(3).to_string(index=False))
    print(pd.DataFrame(anid).round(3).to_string(index=False))
    print(pd.DataFrame(temporal).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
