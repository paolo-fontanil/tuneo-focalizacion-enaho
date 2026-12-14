"""Genera informe.ipynb (notebook reproducible para Positron/Jupyter) a partir de los resultados."""
import json

import nbformat as nbf
import numpy as np
import pandas as pd

R = "resultados/"
pc = lambda x: f"{x * 100:.0f} %"
c5 = pd.read_csv(R + "05_comparacion_estrategias.csv")
an5 = pd.read_csv(R + "06_anidada.csv")
pe = pd.read_csv(R + "01_una_perilla.csv")
pr8 = pd.read_csv(R + "08_prescriptiva.csv")
t7 = pd.read_csv(R + "07_temporal.csv")
t7c = pd.read_csv(R + "07c_temporal_internet_sin_armonizar.csv")
info = json.load(open(R + "00_info.json"))
tun = c5[~c5.estrategia.isin(["Logit PMT (referencia)", "Por defecto"])]
base_excl = c5.set_index("estrategia").loc["Por defecto", "error_exclusion"]
mejor_excl = tun.error_exclusion.min()
cov = info["tasa_pobreza_prueba_ponderada"]
cur = pr8[pr8.modelo == "Bayesiana Optuna"].set_index("cobertura").error_exclusion
puno = pr8[pr8.modelo.str.contains("Puno")]
tasa_puno = puno.cobertura.iloc[0]

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# ¿Vale la pena tunear? Búsqueda de hiperparámetros para focalizar la pobreza en el Perú
**ENAHO 2019, 2020 y 2024 (INEI)** · Ciencia de Datos I – FINESI, UNA Puno · Docente: Fred Torres Cruz
**Estudiante:** Carlos Paolo Fontanil Barrera (161578) · **Tema:** Búsqueda de hiperparámetros (Semana 14)

Flujo del curso: **problema y objetivo → formulación → algoritmo → validación → implementación (decisión)**.""")

md("""## 1. Problema y objetivo
Los programas sociales (Juntos, Pensión 65, SIS) eligen a sus beneficiarios con un puntaje que estima, con datos
fáciles de observar, si un hogar es pobre (*proxy means test*, PMT). Un error deja **pobres fuera** (exclusión)
o mete **no pobres** (inclusión).

**Objetivo:** medir cuánto cambian esos errores según cómo se eligen los hiperparámetros, y si la mejora se mantiene
ante un choque (COVID-19, 2020).""")

code("""import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
R, F = Path("resultados"), Path("figuras"); F.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
# Para rehacer todo desde cero (≈ 20 min):
#   python src/descargar_enaho.py ; python src/construir_base.py ; python src/experimento.py
#   python src/temporal_sensibilidad.py ; python src/interpretar.py
info = json.load(open(R / "00_info.json")); info""")

md("""## 2. Datos y formulación
- Unidad: **hogar**. Objetivo `POBRE` = 1 si el hogar es pobre (extremo o no extremo), según la Sumaria del INEI.
- 28 variables **observables**: vivienda (paredes, piso, techo, tenencia, habitaciones), servicios (agua, desagüe,
  electricidad, combustible para cocinar), activos (celular, internet, cable, teléfono fijo), demografía (miembros,
  menores, mayores, dependencia), jefe del hogar (edad, sexo, educación, analfabetismo) y región natural.
- **No** se usan ingreso ni gasto: la pobreza se calcula con el gasto, sería fuga de información.
- **Diseño muestral:** pliegues por **conglomerado** y métricas de focalización ponderadas con `FACTOR07`.""")

code("""d = pd.read_csv("datos/procesados/enaho_hogares_pmt_2019_2020_2024.csv", low_memory=False)
pers = d.groupby("ANIO").apply(lambda x: np.average(x.POBRE, weights=x.FACTOR07 * x.MIEPERHO))
puno = d[d.DEPARTAMENTO == 21].groupby("ANIO").apply(lambda x: np.average(x.POBRE, weights=x.FACTOR07 * x.MIEPERHO))
pd.DataFrame({"hogares": d.groupby("ANIO").size(), "pobreza_personas_%": (pers * 100).round(1),
              "oficial_INEI_%": [20.2, 30.1, 27.6], "Puno_%": (puno * 100).round(1)})""")

md("""La tasa reconstruida **coincide con la oficial del INEI**: la base está bien construida.""")

md("""## 3. Algoritmo: cada modelo tiene sus perillas
Modelo: *gradient boosting* por histogramas (`HistGradientBoostingClassifier`, con `class_weight="balanced"` por el
desbalance de ≈ 21 % de pobres). Referencia: **Logit**, el modelo de los estudios peruanos con ENAHO.

| Hiperparámetro | Qué controla | Escala |
|---|---|---|
| `learning_rate` | Cuánto corrige cada árbol | logarítmica |
| `max_leaf_nodes` | Complejidad de cada árbol | entera |
| `min_samples_leaf` | Hogares mínimos por hoja | entera |
| `l2_regularization` | Penalización | logarítmica |
| `max_features` | Fracción de variables por división | real |""")

md("### 3.1 Una perilla cambia todo")
code("""p = pd.read_csv(R / "01_una_perilla.csv")
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.errorbar(p.learning_rate, p.F1_CV, yerr=p.F1_CV_de, marker="o", color="#1f5f8b", capsize=3)
ax.set_xscale("log"); ax.set_xlabel("learning_rate (escala log)"); ax.set_ylabel("F1 de pobres (VC 5 pliegues)")
ax.set_title("Solo moviendo learning_rate, el F1 va de %.2f a %.2f" % (p.F1_CV.min(), p.F1_CV.max()))
plt.tight_layout(); plt.savefig(F / "01_una_perilla.png"); plt.show()""")

md("### 3.2 Búsqueda en malla 5 × 5 (25 combinaciones × 5 pliegues = 125 ajustes)")
code("""m = pd.read_csv(R / "02_malla.csv").pivot(index="param_max_leaf_nodes", columns="param_learning_rate", values="mean_test_score")
fig, ax = plt.subplots(figsize=(6.4, 4.2))
im = ax.imshow(m.values, cmap="viridis", origin="lower", aspect="auto")
ax.set_xticks(range(5), m.columns); ax.set_yticks(range(5), m.index)
ax.set_xlabel("learning_rate"); ax.set_ylabel("max_leaf_nodes"); ax.set_title("Mapa de F1 (validación cruzada)")
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{m.values[i, j]:.3f}", ha="center", va="center", color="w", fontsize=8)
fig.colorbar(im); plt.tight_layout(); plt.savefig(F / "02_malla.png"); plt.show()""")

md("### 3.3 Aleatoria y bayesiana: mismo presupuesto (25), más valores")
code("""a = pd.read_csv(R / "03_aleatoria.csv"); o = pd.read_csv(R / "04_optuna.csv")
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(range(1, 26), a.mean_test_score.cummax(), label="Aleatoria", marker=".")
ax.plot(range(1, 26), o.value.cummax(), label="Bayesiana (Optuna, TPE)", marker=".")
ax.axhline(pd.read_csv(R / "02_malla.csv").mean_test_score.max(), ls="--", c="gray", label="Mejor de la malla")
ax.set_xlabel("Evaluaciones"); ax.set_ylabel("Mejor F1 hasta el momento"); ax.legend()
plt.tight_layout(); plt.savefig(F / "03_convergencia.png"); plt.show()""")

md("## 4. Validación: comparación honesta en el conjunto de prueba (20 % de conglomerados, nunca vistos)")
code("""c = pd.read_csv(R / "05_comparacion_estrategias.csv")
t = c[["estrategia", "evaluaciones", "ajustes", "segundos", "F1_CV", "F1_prueba", "AUC_prueba", "error_exclusion"]].copy()
t["error_exclusion"] = (t.error_exclusion * 100).round(1)
t.round(3)""")

md(f"""**Lectura:** todas las estrategias quedan entre F1 {c5.F1_prueba.min():.3f} y {c5.F1_prueba.max():.3f} y AUC
{c5.AUC_prueba.min():.3f}–{c5.AUC_prueba.max():.3f}. El mejor tuneo baja el error de exclusión de {pc(base_excl)} a
{pc(mejor_excl)}: **{(base_excl - mejor_excl) * 100:.1f} puntos**. Con ≈ 27 000 hogares de entrenamiento y 28 variables,
los valores por defecto ya están en una buena zona.""")

md("### 4.1 Optimismo del máximo y validación anidada")
code("""an = pd.read_csv(R / "06_anidada.csv")
an["mejor_F1_de_la_busqueda"] = [c.set_index("estrategia").loc[e, "F1_CV"] for e in an.estrategia]
an["optimismo"] = an.mejor_F1_de_la_busqueda - an.F1_anidada
an.round(4)""")

md("""El optimismo es casi **cero**: con muchos datos, la varianza del estimador es pequeña. En el ejemplo de la clase
(569 tumores) la diferencia era 0,981 frente a 0,974. **El tamaño de muestra decide cuánto importa la validación anidada.**""")

md("## 5. Implementación: de la predicción a la decisión (parte prescriptiva)")
code("""pr = pd.read_csv(R / "08_prescriptiva.csv")
curv = pr[~pr.modelo.str.contains("Puno")]
fig, ax = plt.subplots(figsize=(7, 3.8))
for mod, g in curv.groupby("modelo"):
    ax.plot(g.cobertura * 100, g.error_exclusion * 100, marker="o", label=mod)
ax.axvline(info["tasa_pobreza_prueba_ponderada"] * 100, ls="--", c="gray")
ax.text(info["tasa_pobreza_prueba_ponderada"] * 100 + 1, 75, "cobertura = tasa de pobreza", color="gray")
ax.set_xlabel("Hogares cubiertos por el programa (%)"); ax.set_ylabel("Pobres que quedan fuera (%)")
ax.set_title("El presupuesto pesa más que el tuneo"); ax.legend()
plt.tight_layout(); plt.savefig(F / "05_prescriptiva.png"); plt.show()
pr[pr.modelo.str.contains("Puno")].round(3)""")

md(f"""**Decisión:** con el modelo tuneado, cubrir el 20 % de los hogares deja fuera al {pc(cur.loc[0.2])} de los pobres;
cubrir el 30 %, al {pc(cur.loc[0.3])}; cubrir el 50 %, al {pc(cur.loc[0.5])}. **La cobertura mueve la exclusión decenas
de puntos; el tuneo, uno o dos.** En **Puno** ({pc(tasa_puno)} de hogares pobres) se excluye entre {pc(puno.error_exclusion.min())}
y {pc(puno.error_exclusion.max())} de los pobres según el modelo.""")

md("## 6. Robustez temporal: entrenar en 2019 y aplicar en 2020 (COVID-19) y 2024")
code("""tb = pd.read_csv(R / "07_temporal.csv")
tb[["modelo", "anio_prueba", "AUC", "tasa_pobreza_real", "tasa_marcada_con_corte_2019",
    "exclusion_corte_2019", "exclusion_cobertura_correcta"]].round(3)""")
code("""fig, ax = plt.subplots(figsize=(7, 3.8))
for mod, g in tb.groupby("modelo"):
    ax.plot(g.anio_prueba.astype(str), g.exclusion_corte_2019 * 100, marker="o", label=f"{mod} (corte de 2019)")
g = tb[tb.modelo == "Tuneado (aleatoria)"]
ax.plot(g.anio_prueba.astype(str), g.exclusion_cobertura_correcta * 100, ls="--", c="k", label="Tuneado, corte recalibrado")
ax.set_ylabel("Pobres que quedan fuera (%)"); ax.set_title("El punto de corte de 2019 envejece mal"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(F / "06_temporal.png"); plt.show()""")

md(f"""**Lectura:** el AUC fuera de muestra se mantiene (≈ {t7.AUC.min():.2f}–{t7.AUC.max():.2f}), pero el **punto de corte**
fijado en 2019 marca solo al {pc(t7.tasa_marcada_con_corte_2019.min())}–{pc(t7.tasa_marcada_con_corte_2019.max())} de los
hogares cuando el {pc(t7.tasa_pobreza_real.min())}–{pc(t7.tasa_pobreza_real.max())} es pobre: deja fuera al
**{pc(t7.exclusion_corte_2019.min())}–{pc(t7.exclusion_corte_2019.max())}** de los pobres, frente a
{pc(t7.exclusion_cobertura_correcta.min())}–{pc(t7.exclusion_cobertura_correcta.max())} si se recalibra.
**El modelo tuneado no resiste mejor que el no tuneado.**

**Cambio de cuestionario (armonización):** en 2019–2020 la pregunta P1144 era "¿Conexión a Internet?"; en 2024 pasó a
"Conexión a Internet (fijo/móvil)" y marca al 90 % de los hogares (diccionarios del INEI). El análisis principal usa la
conexión **fija** (P1144 en 2019–2020, P114B1 en 2024). **Sin armonizar**, el modelo de 2019 excluye en 2024 al
{pc(t7c[t7c.anio_prueba == 2024].exclusion_corte_2019.min())}–{pc(t7c[t7c.anio_prueba == 2024].exclusion_corte_2019.max())}
de los pobres: un cambio de cuestionario puede romper un PMT.""")
code("""print("Sensibilidad: variable internet SIN armonizar")
pd.read_csv(R / "07c_temporal_internet_sin_armonizar.csv")[["modelo", "anio_prueba", "tasa_marcada_con_corte_2019", "exclusion_corte_2019"]].round(3)""")

md("## 7. Interpretación (Semana 18)")
code("""print(open(R / "09_logit_interpretacion.txt", encoding="utf-8").read())
imp = pd.read_csv(R / "10_importancia_permutacion.csv").head(10)
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.barh(imp.variable[::-1], imp.caida_AUC[::-1], xerr=imp.de[::-1], color="#1f5f8b")
ax.set_xlabel("Caída del AUC al permutar la variable"); ax.set_title("Modelo tuneado: variables más importantes")
plt.tight_layout(); plt.savefig(F / "07_importancia.png"); plt.show()""")

md("""## 8. ¿Cuándo SÍ vale la pena tunear?
Se repite la búsqueda aleatoria (25 evaluaciones) con submuestras de 500 a 26 945 hogares (por conglomerado), **5 semillas**
cada una, y con **dos métricas de tuneo**: F1 (umbral 0,5) y la métrica de **focalización** (pobres alcanzados cuando se
cubren tantos hogares como pobres hay). Se agrega **Puno** con un modelo propio. Prueba: el mismo 20 % de conglomerados.""")
code("""ct = pd.read_csv(R / "12_resumen_cuando_tunear.csv")
pe = ct[ct.escenario == "Perú"]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for est, g in pe.groupby("estrategia"):
    ax[0].errorbar(g.n_entrenamiento, g.reduccion_exclusion_pp, yerr=g.reduccion_exclusion_pp_de, marker="o", capsize=3, label=est)
    ax[1].plot(g.n_entrenamiento, g.optimismo_CV, marker="o", label=est)
for a in ax:
    a.set_xscale("log"); a.axhline(0, c="gray", lw=0.8); a.set_xlabel("Hogares de entrenamiento (escala log)")
ax[0].set_ylabel("Reducción de la exclusión (puntos)"); ax[0].set_title("Ganancia del tuneo frente al modelo por defecto")
ax[1].set_ylabel("Mejor puntaje CV − puntaje en prueba"); ax[1].set_title("Optimismo del máximo")
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(F / "08_cuando_tunear.png"); plt.show()
ct.round(3)""")
ct12 = pd.read_csv(R + "12_resumen_cuando_tunear.csv")
pf = ct12[(ct12.escenario == "Perú") & (ct12.estrategia == "Tuneado (Focalizacion)")].set_index("n_entrenamiento")
pF1 = ct12[(ct12.escenario == "Perú") & (ct12.estrategia == "Tuneado (F1)")].set_index("n_entrenamiento")
npico = pf.reduccion_exclusion_pp.idxmax()
r11 = pd.read_csv(R + "11_cuando_tunear.csv")
puno_local = r11[r11.escenario == "Puno"].error_exclusion
md(f"""**Lectura:** la ganancia del tuneo **depende del tamaño de muestra**. Con {npico:,} hogares, tunear reduce la exclusión
en **{pf.reduccion_exclusion_pp.max():.1f} puntos** (±{pf.loc[npico, 'reduccion_exclusion_pp_de']:.1f}); con la muestra completa,
solo {pf.loc[26945, 'reduccion_exclusion_pp']:.1f}. Tunear con la **métrica de focalización** gana más que tunear con F1
({pf.reduccion_exclusion_pp.mean():.1f} frente a {pF1.reduccion_exclusion_pp.mean():.1f} puntos en promedio). Con pocos datos el
optimismo de la búsqueda es muy variable (desviación de {pf.loc[500, 'optimismo_CV_de']:.2f} con 500 hogares frente a
{pf.loc[26945, 'optimismo_CV_de']:.2f} con la muestra completa). Puno solo ({int(ct12[ct12.escenario == 'Puno'].n_entrenamiento.iloc[0])}
hogares de entrenamiento) con un modelo propio excluye al {pc(puno_local.min())}–{pc(puno_local.max())} de sus pobres, más que el
modelo nacional aplicado a Puno ({pc(puno.error_exclusion.min())}–{pc(puno.error_exclusion.max())}): conviene usar el modelo nacional.""".replace(f"{npico:,}", f"{npico:,}".replace(",", " ")))

md(f"""## 9. Conclusiones
1. **Una perilla mal puesta sí daña** (F1 de {pe.F1_CV.min():.2f} a {pe.F1_CV.max():.2f} solo con `learning_rate`), pero con
   muchos datos los valores por defecto ya están cerca del óptimo.
2. Con el **mismo presupuesto** (25 evaluaciones), malla, aleatoria y bayesiana llegan al mismo lugar; con la muestra
   completa el mejor tuneo reduce la exclusión {(base_excl - mejor_excl) * 100:.1f} puntos.
3. **Tunear sí vale la pena con muestras de 1 000 a 5 000 hogares** (hasta {pf.reduccion_exclusion_pp.max():.1f} puntos menos
   de exclusión), por ejemplo en programas regionales; y conviene tunear con la **métrica de la decisión** (focalización), no con F1.
4. El **optimismo del máximo** casi desaparece con muestras grandes; la validación anidada es clave con pocos datos.
5. Lo que más cambia el resultado para las personas es la **decisión**: la cobertura del programa y **recalibrar el punto de
   corte** cada año. Un corte de 2019 aplicado en 2020 o 2024 deja fuera a {pc(t7.exclusion_corte_2019.min())}–{pc(t7.exclusion_corte_2019.max())} de los pobres.
6. Hay que **armonizar el cuestionario** antes de reutilizar un PMT (internet fijo/móvil en 2024).

**Límites:** un solo algoritmo (boosting) frente al Logit; búsqueda aleatoria en el experimento de tamaño; los factores de
expansión se usan en la evaluación, no en el entrenamiento.

**Datos y código:** ENAHO-INEI (acceso público). Código reproducible (semilla 2024) en el repositorio de GitHub.""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "informe.ipynb")
print("informe.ipynb creado")
