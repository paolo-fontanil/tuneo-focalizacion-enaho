"""¿Qué tan bien funcionan las actualizaciones realistas en 2025?
(a) modelo de 2019 con el corte recalibrado a la tasa del año ANTERIOR (2024), no del propio año;
(b) modelo re-entrenado en 2024 con su corte fuera de pliegue, aplicado a 2025."""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
import experimento as ex
from revision_util import cuantil_ponderado
d, num = ex.cargar()
cv = StratifiedGroupKFold(5, shuffle=True, random_state=ex.SEMILLA)
d25 = d[d.ANIO == 2025]; X25, y25, w25 = ex.X_de(d25, num), d25.POBRE.values, d25.FACTOR07.values
r24 = ex.tasa(d[d.ANIO == 2024].POBRE.values, d[d.ANIO == 2024].FACTOR07.values)
def excl(p, corte): s = p >= corte; return (1 - (w25 * y25 * s).sum() / (w25 * y25).sum()) * 100, ex.tasa(s.astype(int), w25) * 100
filas = []
for anio_ent in [2019, 2024]:
    de = d[d.ANIO == anio_ent].reset_index(drop=True)
    Xe, ye, ge, we = ex.X_de(de, num), de.POBRE.values, de.CONGLOME, de.FACTOR07.values
    m = ex.hgb().fit(Xe, ye); p25 = m.predict_proba(X25)[:, 1]
    poof = cross_val_predict(ex.hgb(), Xe, ye, groups=ge, cv=cv, method="predict_proba", n_jobs=2)[:, 1]
    corte_propio = cuantil_ponderado(poof, we, 1 - ex.tasa(ye, we))
    e, mk = excl(p25, corte_propio)
    filas.append({"modelo_entrenado": anio_ent, "corte": f"cuota de {anio_ent} (fuera de pliegue)", "AUC_2025": roc_auc_score(y25, p25, sample_weight=w25), "marcados": mk, "exclusion": e})
    if anio_ent == 2019:
        e, mk = excl(p25, cuantil_ponderado(p25, w25, 1 - r24))
        filas.append({"modelo_entrenado": 2019, "corte": "recalibrado con la tasa de 2024 (rezago)", "AUC_2025": roc_auc_score(y25, p25, sample_weight=w25), "marcados": mk, "exclusion": e})
    e, mk = excl(p25, cuantil_ponderado(p25, w25, 1 - ex.tasa(y25, w25)))
    filas.append({"modelo_entrenado": anio_ent, "corte": "recalibrado con la tasa real de 2025 (oráculo)", "AUC_2025": roc_auc_score(y25, p25, sample_weight=w25), "marcados": mk, "exclusion": e})
t = pd.DataFrame(filas); t.to_csv(ex.SALIDA / "22_actualizacion_2025.csv", index=False); print(t.round(2).to_string(index=False))
