"""Deterioro temporal con la serie completa ENAHO 2004-2025.
Para cada año de entrenamiento t (2004-2024) se entrena el modelo por defecto (gradient boosting) y se fija el corte
con predicciones fuera de pliegue y cuantil ponderado (cuota = tasa de pobreza de t). Luego se aplica a cada año
posterior s y se mide: exclusión con el corte fijo, exclusión con el corte recalibrado a la tasa del año anterior
(s-1, factible) y a la tasa del propio año (oráculo), y el AUC. Así se obtiene el deterioro según los años transcurridos.
Uso: python src/serie_larga.py
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

import experimento as ex
from revision_util import cuantil_ponderado

warnings.filterwarnings("ignore")
d, num = ex.cargar()
anios = sorted(d["ANIO"].unique())
tasa = {a: ex.tasa(d.loc[d.ANIO == a, "POBRE"].values, d.loc[d.ANIO == a, "FACTOR07"].values) for a in anios}
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=ex.SEMILLA)
filas = []
for t in anios[:-1]:
    dt = d[d.ANIO == t].reset_index(drop=True)
    Xt, yt, wt = ex.X_de(dt, num), dt["POBRE"].values, dt["FACTOR07"].values
    poof = cross_val_predict(ex.hgb(), Xt, yt, groups=dt["CONGLOME"], cv=cv, method="predict_proba", n_jobs=2)[:, 1]
    m = ex.hgb().fit(Xt, yt)
    corte = cuantil_ponderado(poof, wt, 1 - tasa[t])
    base = ex.focalizacion(yt, poof, wt, tasa[t])[0]
    filas.append({"anio_entrenamiento": t, "anio_aplicacion": t, "anios_transcurridos": 0, "AUC": roc_auc_score(yt, poof, sample_weight=wt),
                  "pobreza": tasa[t] * 100, "marcados_corte_fijo": tasa[t] * 100, "exclusion_corte_fijo": base * 100,
                  "exclusion_tasa_anterior": base * 100, "exclusion_oraculo": base * 100})
    for s in [a for a in anios if a > t]:
        ds = d[d.ANIO == s]
        p, y, w = m.predict_proba(ex.X_de(ds, num))[:, 1], ds["POBRE"].values, ds["FACTOR07"].values
        sel = p >= corte
        previo = max(a for a in anios if a < s)
        filas.append({"anio_entrenamiento": t, "anio_aplicacion": s, "anios_transcurridos": s - t,
                      "AUC": roc_auc_score(y, p, sample_weight=w), "pobreza": tasa[s] * 100,
                      "marcados_corte_fijo": ex.tasa(sel.astype(int), w) * 100,
                      "exclusion_corte_fijo": (1 - (w * y * sel).sum() / (w * y).sum()) * 100,
                      "exclusion_tasa_anterior": ex.focalizacion(y, p, w, tasa[previo])[0] * 100,
                      "exclusion_oraculo": ex.focalizacion(y, p, w, tasa[s])[0] * 100})
    print(t, "listo", flush=True)
r = pd.DataFrame(filas)
r.to_csv(ex.SALIDA / "23_serie_larga_temporal.csv", index=False)
res = (r[r.anios_transcurridos > 0].assign(perdida_fijo=lambda x: x.exclusion_corte_fijo - x.groupby("anio_entrenamiento").exclusion_corte_fijo.transform("first"))
       .groupby("anios_transcurridos")[["AUC", "exclusion_corte_fijo", "exclusion_tasa_anterior", "exclusion_oraculo"]].agg(["mean", "min", "max", "count"]))
base0 = r[r.anios_transcurridos == 0][["AUC", "exclusion_corte_fijo"]].agg(["mean", "min", "max"])
res.to_csv(ex.SALIDA / "24_serie_larga_resumen.csv")
pd.DataFrame({"anio": list(tasa), "pobreza_hogares": [v * 100 for v in tasa.values()]}).to_csv(ex.SALIDA / "25_pobreza_hogares_por_anio.csv", index=False)
print(base0.round(3)); print(res.round(1).to_string())
