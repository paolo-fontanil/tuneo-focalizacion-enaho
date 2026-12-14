import numpy as np
import experimento as ex
ESPACIO = {"learning_rate": ex.loguniform(0.01, 1), "max_leaf_nodes": ex.randint(4, 128),
           "min_samples_leaf": ex.randint(5, 300), "l2_regularization": ex.loguniform(1e-4, 10),
           "max_features": ex.uniform(0.3, 0.7)}
def cuantil_ponderado(p, w, q):
    o = np.argsort(p); cw = np.cumsum(w[o]) / w.sum()
    return p[o][min(np.searchsorted(cw, q), len(p) - 1)]
