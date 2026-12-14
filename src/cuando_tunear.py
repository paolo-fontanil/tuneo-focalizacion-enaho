"""
¿Cuándo SÍ vale la pena tunear?  (ENAHO 2024)

Tres preguntas que pediría un revisor:
  A. Tamaño de muestra: se repite la búsqueda con 500, 1 000, 2 500, 5 000, 10 000 hogares y la muestra completa.
  B. Variabilidad: cada escenario se repite con 5 semillas (submuestra + búsqueda).
  C. Métrica: se tunea con F1 (umbral 0,5) y con la métrica de FOCALIZACIÓN
     (proporción de pobres alcanzados cuando el programa cubre tantos hogares como pobres hay).
Además, Puno por separado (modelo entrenado solo con hogares de Puno).

El conjunto de prueba es siempre el mismo 20 % de conglomerados de experimento.py.
"""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, make_scorer, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

import experimento as ex

warnings.filterwarnings("ignore")

TAMANOS = [500, 1000, 2500, 5000, 10000, None]   # None = muestra completa de entrenamiento
SEMILLAS = [1, 2, 3, 4, 5]
ESPACIO = {"learning_rate": ex.loguniform(0.01, 1), "max_leaf_nodes": ex.randint(4, 128),
           "min_samples_leaf": ex.randint(5, 300), "l2_regularization": ex.loguniform(1e-4, 10),
           "max_features": ex.uniform(0.3, 0.7)}


def alcance_pobres(y_true, p):
    """Proporción de pobres alcanzados si se cubren tantos hogares como pobres hay (= 1 - exclusión)."""
    y_true = np.asarray(y_true)
    k = max(int(round(y_true.mean() * len(y_true))), 1)
    top = np.argsort(-p)[:k]
    return y_true[top].sum() / max(y_true.sum(), 1)


METRICAS = {"F1": "f1",
            "Focalizacion": make_scorer(alcance_pobres, response_method="predict_proba")}


def submuestra_por_conglomerado(d, n, semilla):
    if n is None or n >= len(d):
        return d
    rng = np.random.default_rng(semilla)
    conglos = d["CONGLOME"].unique()
    rng.shuffle(conglos)
    tam = d.groupby("CONGLOME").size().loc[conglos].cumsum()
    elegidos = tam.index[: int(np.searchsorted(tam.values, n)) + 1]
    return d[d["CONGLOME"].isin(elegidos)]


def correr(ent, pru, num, etiqueta, n, semilla):
    Xtr, ytr, gtr = ex.X_de(ent, num), ent["POBRE"], ent["CONGLOME"]
    Xte, yte, wte = ex.X_de(pru, num), pru["POBRE"].values, pru["FACTOR07"].values
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semilla)
    filas = []

    def medir(nombre, modelo, cv_score=np.nan):
        p = modelo.predict_proba(Xte)[:, 1]
        filas.append({"escenario": etiqueta, "n_entrenamiento": len(ent), "semilla": semilla, "estrategia": nombre,
                      "CV_mejor": cv_score, "AUC": roc_auc_score(yte, p, sample_weight=wte),
                      "F1": f1_score(yte, (p >= 0.5).astype(int)),
                      "error_exclusion": ex.focalizacion(yte, p, wte, ex.tasa(yte, wte))[0]})

    medir("Por defecto", ex.hgb(random_state=semilla).fit(Xtr, ytr))
    for nombre_m, scoring in METRICAS.items():
        rs = RandomizedSearchCV(ex.hgb(random_state=semilla), ESPACIO, n_iter=ex.PRESUPUESTO, cv=cv,
                                scoring=scoring, n_jobs=ex.N_JOBS, random_state=semilla, error_score=np.nan)
        rs.fit(Xtr, ytr, groups=gtr)
        medir(f"Tuneado ({nombre_m})", rs.best_estimator_, rs.best_score_)
    return filas


def resumir(r):
    """Ganancia del tuneo frente al modelo por defecto (misma submuestra y semilla), por tamaño nominal."""
    nominal = np.array([500, 1000, 2500, 5000, 10000, 26945])
    r = r.copy()
    r["tamano"] = [nominal[np.abs(nominal - n).argmin()] if e == "Perú" else n
                   for n, e in zip(r.n_entrenamiento, r.escenario)]
    clave = ["escenario", "tamano", "semilla"]
    base = r[r.estrategia == "Por defecto"].set_index(clave)
    res = []
    for est in ["Tuneado (F1)", "Tuneado (Focalizacion)"]:
        t = r[r.estrategia == est].set_index(clave)
        prueba = t.F1 if est.endswith("(F1)") else 1 - t.error_exclusion
        g = pd.DataFrame({"ganancia_AUC": t.AUC - base.AUC,
                          "reduccion_exclusion_pp": (base.error_exclusion - t.error_exclusion) * 100,
                          "optimismo_CV": t.CV_mejor - prueba}).reset_index()
        g["estrategia"] = est
        res.append(g)
    res = pd.concat(res).groupby(["escenario", "estrategia", "tamano"]).agg(
        ganancia_AUC=("ganancia_AUC", "mean"), ganancia_AUC_de=("ganancia_AUC", "std"),
        reduccion_exclusion_pp=("reduccion_exclusion_pp", "mean"),
        reduccion_exclusion_pp_de=("reduccion_exclusion_pp", "std"),
        optimismo_CV=("optimismo_CV", "mean"), optimismo_CV_de=("optimismo_CV", "std"),
        semillas=("semilla", "count")).reset_index().rename(columns={"tamano": "n_entrenamiento"})
    res.to_csv(ex.SALIDA / "12_resumen_cuando_tunear.csv", index=False)
    print(res.round(4).to_string(index=False))
    return res


def main():
    t0 = time.time()
    d, num = ex.cargar()
    d24 = d[d["ANIO"] == 2024].reset_index(drop=True)
    ent, pru = ex.particion_por_conglomerado(d24)
    filas = []
    for n in TAMANOS:
        for s in SEMILLAS:
            sub = submuestra_por_conglomerado(ent, n, s)
            filas += correr(sub, pru, num, "Perú", n, s)
            print(f"n={len(sub):>6} semilla={s}  {(time.time()-t0)/60:.1f} min", flush=True)
            pd.DataFrame(filas).to_csv(ex.SALIDA / "11_cuando_tunear.csv", index=False)
    # Puno por separado
    ent_p, pru_p = ent[ent["DEPARTAMENTO"] == 21], pru[pru["DEPARTAMENTO"] == 21]
    for s in SEMILLAS:
        filas += correr(ent_p, pru_p, num, "Puno", None, s)
        print(f"Puno semilla={s}  {(time.time()-t0)/60:.1f} min", flush=True)
    r = pd.DataFrame(filas)
    r.to_csv(ex.SALIDA / "11_cuando_tunear.csv", index=False)

    resumir(r)
    print(f"Total: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
