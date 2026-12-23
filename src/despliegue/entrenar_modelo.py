"""
Despliegue, paso 1: entrenar el PMT con la ENAHO 2024 y guardar todo lo que el servicio necesita.

Genera en la carpeta modelos/:
  modelo_pmt_2024.joblib    el modelo entrenado (gradient boosting con los hiperparámetros de la búsqueda aleatoria)
  ficha_modelo.json         la "ficha" del modelo: datos, variables, métricas en prueba y punto de corte
  puntajes_referencia.csv   puntajes fuera de pliegue de entrenamiento (para recalibrar el corte después)
y en datos/: ejemplo_padron.csv, 300 hogares de prueba sin la variable de pobreza (un "padrón" de ejemplo).

Uso (desde la raíz del repositorio):  python src/despliegue/entrenar_modelo.py      (≈ 1 min)
"""
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

sys.path.insert(0, "src")
import experimento as ex  # noqa: E402

ANIO = 2024
# Mejor configuración de la búsqueda aleatoria (src/demo_video.py, bloque 6)
HIPERPARAMETROS = dict(learning_rate=0.044, max_leaf_nodes=72, min_samples_leaf=175,
                       l2_regularization=1.431, max_features=0.411)
SALIDA = Path("modelos")
SALIDA.mkdir(exist_ok=True)


def modelo():
    return HistGradientBoostingClassifier(categorical_features="from_dtype", class_weight="balanced",
                                          max_iter=200, random_state=ex.SEMILLA, **HIPERPARAMETROS)


def corte_por_cuota(p, w, cuota):
    """Puntaje a partir del cual se marca la proporción `cuota` (ponderada) de hogares con mayor puntaje."""
    orden = np.argsort(-p)
    acum = np.cumsum(w[orden]) / w.sum()
    return float(p[orden][np.searchsorted(acum, cuota)])


def main():
    ruta = ex.DATOS if ex.DATOS.exists() else Path("datos/procesados/enaho_hogares_pmt_2019_2020_2024.csv")
    d = pd.read_csv(ruta, dtype={c: str for c in ex.CAT})
    num = [c for c in d.columns if c not in ex.CAT + ex.DISENO + ex.OBJ]
    d = d[d["ANIO"] == ANIO].reset_index(drop=True)
    ent, pru = ex.particion_por_conglomerado(d)
    Xtr, ytr, wtr = ex.X_de(ent, num), ent["POBRE"].values, ent["FACTOR07"].values
    Xte, yte, wte = ex.X_de(pru, num), pru["POBRE"].values, pru["FACTOR07"].values

    # 1) Punto de corte: con puntajes fuera de pliegue, nunca con los del propio ajuste
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=ex.SEMILLA)
    p_oof = cross_val_predict(modelo(), Xtr, ytr, groups=ent["CONGLOME"], cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    tasa = ex.tasa(ytr, wtr)
    corte = corte_por_cuota(p_oof, wtr, tasa)

    # 2) Modelo final y evaluación en la prueba (hogares que el modelo nunca vio)
    m = modelo().fit(Xtr, ytr)
    p_te = m.predict_proba(Xte)[:, 1]
    marcado = p_te >= corte
    exclusion = 1 - (wte * yte * marcado).sum() / (wte * yte).sum()
    inclusion = (wte * (1 - yte) * marcado).sum() / (wte * marcado).sum()

    joblib.dump(m, SALIDA / "modelo_pmt_2024.joblib")
    pd.DataFrame({"puntaje": p_oof, "peso": wtr}).to_csv(SALIDA / "puntajes_referencia.csv", index=False)

    X_ref = ex.X_de(ent, num)
    ficha = {
        "nombre": "PMT ENAHO 2024 – focalización de hogares pobres",
        "fecha_entrenamiento": str(date.today()),
        "datos": f"ENAHO {ANIO} (INEI): {len(ent):,} hogares de entrenamiento y {len(pru):,} de prueba".replace(",", " ")
                 + ", partición por conglomerado",
        "algoritmo": "HistGradientBoostingClassifier (scikit-learn), pesos de clase balanceados",
        "hiperparametros": HIPERPARAMETROS,
        "variables_numericas": num,
        "variables_categoricas": ex.CAT,
        "valores_tipicos": {c: float(X_ref[c].median()) for c in num} | {c: str(X_ref[c].mode()[0]) for c in ex.CAT},
        "tasa_pobreza_hogares_entrenamiento": round(tasa, 4),
        "punto_de_corte": round(corte, 4),
        "regla": "el hogar se marca como elegible si su puntaje es mayor o igual al punto de corte",
        "metricas_prueba": {"AUC": round(roc_auc_score(yte, p_te, sample_weight=wte), 3),
                            "hogares_marcados_%": round(100 * np.average(marcado, weights=wte), 1),
                            "error_exclusion_%": round(100 * exclusion, 1),
                            "error_inclusion_%": round(100 * inclusion, 1)},
        "mantenimiento": "recalibrar el corte con la tasa de pobreza de cada nueva ENAHO; reentrenar cada pocos años",
    }
    (SALIDA / "ficha_modelo.json").write_text(json.dumps(ficha, ensure_ascii=False, indent=2), encoding="utf-8")

    padron = pru.sample(300, random_state=1).reset_index(drop=True)
    padron.insert(0, "ID_HOGAR", [f"H{i:04d}" for i in range(1, 301)])
    padron[["ID_HOGAR", "UBIGEO", "FACTOR07"] + num + ex.CAT].to_csv("datos/ejemplo_padron.csv", index=False)

    print(json.dumps(ficha["metricas_prueba"], ensure_ascii=False), "| corte =", ficha["punto_de_corte"])
    print("Guardado en modelos/ y datos/ejemplo_padron.csv")


if __name__ == "__main__":
    main()
