# %% [markdown]
# # Búsqueda de hiperparámetros aplicada a la focalización de la pobreza (ENAHO 2024)
# Ejemplo para la exposición del curso Ciencia de Datos I (FINESI-UNA Puno).
# Se ejecuta por bloques en Positron (Ctrl+Enter en cada `# %%`). Tarda 5-8 minutos en total.
# Usa la base procesada (completa 2004-2025 o la de 2019/2020/2024 incluida en el repositorio).
# Ejecutar desde la carpeta raíz del repositorio con src/ en la ruta (Positron: abrir la carpeta del repo).

# %% 1. Datos: hogares de la ENAHO 2024
import time
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import (GridSearchCV, HalvingRandomSearchCV, RandomizedSearchCV,
                                     StratifiedGroupKFold, cross_val_score)
from sklearn.metrics import f1_score, roc_auc_score

import sys; sys.path.insert(0, "src")
import experimento as ex          # funciones del proyecto: carga, partición por conglomerado, errores

from pathlib import Path
ruta = ex.DATOS if ex.DATOS.exists() else Path("datos/procesados/enaho_hogares_pmt_2019_2020_2024.csv")
d = pd.read_csv(ruta, dtype={c: str for c in ex.CAT})
num = [c for c in d.columns if c not in ex.CAT + ex.DISENO + ex.OBJ]
d24 = d[d["ANIO"] == 2024].reset_index(drop=True)
print(f"Hogares 2024: {len(d24):,} | variables: {len(num) + len(ex.CAT)} | pobres: {d24.POBRE.mean():.1%}")

# %% 2. Partición 80/20 por conglomerado (un conglomerado nunca queda en los dos lados)
ent, pru = ex.particion_por_conglomerado(d24)
Xtr, ytr, gtr = ex.X_de(ent, num), ent["POBRE"], ent["CONGLOME"]
Xte, yte, wte = ex.X_de(pru, num), pru["POBRE"].values, pru["FACTOR07"].values
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2024)
print(f"Entrenamiento: {len(ent):,} hogares | Prueba: {len(pru):,} hogares")


def modelo(**kw):
    """Gradient boosting con categóricas nativas y pesos de clase balanceados."""
    return HistGradientBoostingClassifier(categorical_features="from_dtype", class_weight="balanced",
                                          max_iter=200, random_state=2024, **kw)


def evaluar(nombre, m, t=0.0):
    p = m.predict_proba(Xte)[:, 1]
    excl = ex.focalizacion(yte, p, wte, ex.tasa(yte, wte))[0]   # cobertura = tasa de pobreza
    return {"estrategia": nombre, "F1 prueba": f1_score(yte, p >= 0.5), "AUC prueba": roc_auc_score(yte, p, sample_weight=wte),
            "exclusión %": 100 * excl, "segundos": round(t)}


resultados = []

# %% 3. Una perilla cambia todo: la tasa de aprendizaje
for lr in [0.001, 0.01, 0.1, 0.5, 1.0]:
    s = cross_val_score(modelo(learning_rate=lr), Xtr, ytr, groups=gtr, cv=cv, scoring="f1", n_jobs=-1).mean()
    print(f"tasa de aprendizaje = {lr:<6}  F1 validación = {s:.3f}")

# %% 4. Modelo por defecto (sin búsqueda)
t = time.time(); m0 = modelo().fit(Xtr, ytr)
resultados.append(evaluar("Por defecto", m0, time.time() - t))

# %% 5. Búsqueda en malla 5 x 5 = 25 combinaciones x 5 pliegues = 125 ajustes
malla = {"learning_rate": [0.01, 0.03, 0.1, 0.3, 1.0], "max_leaf_nodes": [4, 8, 16, 32, 64]}
t = time.time()
gs = GridSearchCV(modelo(), malla, cv=cv, scoring="f1", n_jobs=-1).fit(Xtr, ytr, groups=gtr)
resultados.append(evaluar("Malla 5x5", gs.best_estimator_, time.time() - t))
print("Mejor malla:", gs.best_params_, f"F1 validación = {gs.best_score_:.3f}")

# %% 6. Búsqueda aleatoria: mismo presupuesto (25), pero 5 hiperparámetros y escala logarítmica
espacio = {"learning_rate": loguniform(0.01, 1), "max_leaf_nodes": randint(4, 128),
           "min_samples_leaf": randint(5, 300), "l2_regularization": loguniform(1e-4, 10),
           "max_features": uniform(0.3, 0.7)}
t = time.time()
rs = RandomizedSearchCV(modelo(), espacio, n_iter=25, cv=cv, scoring="f1", n_jobs=-1,
                        random_state=2024).fit(Xtr, ytr, groups=gtr)
resultados.append(evaluar("Aleatoria (25)", rs.best_estimator_, time.time() - t))
print("Mejor aleatoria:", {k: round(v, 3) for k, v in rs.best_params_.items()}, f"F1 validación = {rs.best_score_:.3f}")

# %% 7. Optimización bayesiana con Optuna (TPE), 25 ensayos
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objetivo(trial):
        kw = {"learning_rate": trial.suggest_float("learning_rate", 0.01, 1, log=True),
              "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 4, 127),
              "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 299),
              "l2_regularization": trial.suggest_float("l2_regularization", 1e-4, 10, log=True),
              "max_features": trial.suggest_float("max_features", 0.3, 1.0)}
        return cross_val_score(modelo(**kw), Xtr, ytr, groups=gtr, cv=cv, scoring="f1", n_jobs=-1).mean()

    t = time.time()
    estudio = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2024))
    estudio.optimize(objetivo, n_trials=25)
    mb = modelo(**estudio.best_params).fit(Xtr, ytr)
    resultados.append(evaluar("Bayesiana Optuna (25)", mb, time.time() - t))
except ImportError:
    print("Optuna no está instalado: pip install optuna")

# %% 8. Reducción sucesiva: descarta pronto las configuraciones malas
t = time.time()
hs = HalvingRandomSearchCV(modelo(), espacio, n_candidates=64, factor=3, resource="n_samples",
                           min_resources=1500, cv=cv, scoring="f1", n_jobs=-1,
                           random_state=2024).fit(Xtr, ytr, groups=gtr)
resultados.append(evaluar("Reducción sucesiva", hs.best_estimator_, time.time() - t))

# %% 9. Comparación en el conjunto de prueba (usado una sola vez)
tabla = pd.DataFrame(resultados).round(3)
print(tabla.to_string(index=False))

# %% 10. Optimismo del máximo: validación anidada (externa 3 x interna 3)
anidada = cross_val_score(GridSearchCV(modelo(), malla, cv=StratifiedGroupKFold(3, shuffle=True, random_state=1),
                                       scoring="f1", n_jobs=-1),
                          Xtr, ytr, groups=gtr, cv=StratifiedGroupKFold(3, shuffle=True, random_state=2),
                          scoring="f1", params={"groups": gtr})
print(f"Mejor puntaje de la malla: {gs.best_score_:.3f} | Validación anidada: {anidada.mean():.3f} ± {anidada.std():.3f}")

# %% 11. Interpretación: la cobertura del programa pesa más que el ajuste
p = rs.best_estimator_.predict_proba(Xte)[:, 1]
for c in [0.2, 0.3, 0.4, 0.5]:
    e, i = ex.focalizacion(yte, p, wte, c)
    print(f"Cubrir {c:.0%} de los hogares -> pobres excluidos {e:.1%} | no pobres incluidos {i:.1%}")
