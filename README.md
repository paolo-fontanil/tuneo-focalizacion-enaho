# ¿Vale la pena tunear? Búsqueda de hiperparámetros para focalizar la pobreza en el Perú (ENAHO 2004–2025)

**Curso:** Ciencia de Datos I – FINESI, Universidad Nacional del Altiplano (Puno) · **Docente:** Fred Torres Cruz
**Estudiante:** Carlos Paolo Fontanil Barrera (código 161578) · **Tema asignado:** Búsqueda de hiperparámetros (Semana 14)
**Video de la exposición:** [https://youtu.be/AWZHJNkQBG0](https://youtu.be/AWZHJNkQBG0)

## Problema

Los programas sociales del Perú (Juntos, Pensión 65, SIS) deciden quién recibe ayuda con un puntaje que estima, a partir de
características fáciles de observar (vivienda, servicios, educación, tamaño del hogar), si un hogar es pobre. Es un
*proxy means test* (PMT). Si el modelo se equivoca, hay **hogares pobres que quedan fuera** (error de exclusión) y
**hogares no pobres que entran** (error de inclusión).

**Pregunta:** ¿cuánto cambian esos errores según *cómo* se eligen los hiperparámetros del modelo (malla, aleatoria,
bayesiana, reducción sucesiva), y se mantiene el desempeño cuando llega un choque como la COVID-19 en 2020 y la recuperación de 2025?

## Datos

ENAHO del INEI (microdatos públicos), módulos 01 (vivienda), 02 (miembros), 03 (educación) y 34 (sumaria), las 22 rondas anuales
2004–2025: **636 938 hogares** (2004–2007 en formato Stata, leídos con `src/lector_enaho.py`). Variable objetivo: `POBRE` (pobreza monetaria, extrema o no extrema).
Solo se usan variables **observables**; nunca el ingreso ni el gasto, porque la pobreza se calcula con el gasto (fuga de información).

Control de calidad: la tasa de pobreza reconstruida (ponderada por personas) coincide con la oficial del INEI:
exactamente en los 22 años (58,7 % en 2004 … 20,2 % en 2019, 30,1 % en 2020, 25,7 % en 2025). Desde 2025 los CSV del INEI usan `;` como separador y coma decimal; `construir_base.py` lo detecta solo.

Los microdatos no se incluyen en el repositorio (son del INEI); se descargan con `src/descargar_enaho.py`.

## Cómo reproducirlo (Windows, CMD)

```
git clone https://github.com/paolo-fontanil/tuneo-focalizacion-enaho.git
cd tuneo-focalizacion-enaho
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src\descargar_enaho.py
python src\construir_base.py --datos datos\todos
python src\experimento.py
python src\temporal_sensibilidad.py
python src\cuando_tunear.py
python src\interpretar.py
python src\revision.py datos\originales
python src\temporal_sensibilidad_corregida.py datos\originales
python src\actualizacion_2025.py
python src\serie_larga.py
python src\crear_informe.py
```

Después abre `informe.ipynb` en **Positron** y ejecútalo: lee los resultados de `resultados/` y
genera todas las tablas y figuras. Semilla fija: `2024`.

**Demo del video:** `src/demo_video.py` (bloques `# %%` para ejecutar en Positron desde la raíz del repositorio; tarda 5–8 min). Compara por defecto, malla, aleatoria, Optuna y reducción sucesiva, con validación anidada y curva de cobertura.

## Diseño

| Decisión | Por qué |
|---|---|
| Modelo: gradient boosting por histogramas (scikit-learn) con `class_weight="balanced"` | Rápido con 34 000 hogares y maneja variables categóricas |
| Referencia: Logit (PMT clásico) | Es el modelo de los estudios peruanos con ENAHO |
| Pliegues por **conglomerado** (`StratifiedGroupKFold`) | Los hogares de un mismo conglomerado se parecen; separarlos inflaría el puntaje (diseño muestral) |
| Métricas de focalización ponderadas con `FACTOR07` | Para que representen a la población, no a la muestra |
| Mismo presupuesto (25 evaluaciones) para malla, aleatoria y bayesiana | Comparación justa |
| Validación anidada | Mide el optimismo de reportar el mejor puntaje de la búsqueda |
| Entrenar en 2019 y aplicar en 2020, 2024 y 2025, con corte fijado fuera de pliegue y cuantil ponderado | Prueba de estrés temporal (COVID-19 y recuperación) |
| Recalibrar con la tasa del año anterior y reentrenar con 2024 | Actualizaciones factibles en la práctica (2025) |
| Intervalos por *bootstrap* por conglomerado (1 000 réplicas) | Incertidumbre de la comparación de estrategias |
| Submuestras de 500 a 26 945 hogares, 5 semillas, tuneo con F1 y con métrica de focalización | ¿Cuándo sí vale la pena tunear? |
| Internet armonizado: conexión fija (P1144 hasta 2022, P114B1 desde 2023) | Desde 2023 la pregunta cambió a "fijo/móvil" (diccionarios INEI) |

## Estructura

```
src/descargar_enaho.py     descarga los 88 archivos del INEI (4 módulos × 22 años)
src/construir_base.py      une los módulos y crea las variables (bitácora incluida)
src/experimento.py         todas las búsquedas y pruebas
src/cuando_tunear.py       tamaño de muestra, semillas y métrica de focalización
src/temporal_sensibilidad.py  sensibilidad de la prueba temporal
src/interpretar.py         razones de odds e importancia por permutación
src/revision.py            análisis tras la revisión: corte temporal corregido, bootstrap, equidad, Logit robusto, Tabla 1
src/temporal_sensibilidad_corregida.py  sensibilidad al cambio de cuestionario con el corte corregido
src/actualizacion_2025.py  recalibración con rezago y reentrenamiento (2025)
src/revision_util.py       funciones compartidas
src/lector_enaho.py        lectura uniforme de CSV y Stata de la ENAHO 2004-2025
src/serie_larga.py         deterioro del corte según los años transcurridos (2004-2025)
src/crear_informe.py       genera informe.ipynb
informe.ipynb              informe reproducible (Positron / Jupyter), también en informe.html
resultados/                tablas CSV de cada etapa
figuras/                   gráficos del informe
```

## Resultados principales

- Con la muestra completa, la búsqueda aleatoria reduce el error de exclusión de 47,3 % a 45,1 % (2,1 puntos; IC 95 %: 0,5–5,0); con cinco semillas, 1,1–1,3 puntos.
- El ajuste rinde más con 1 000 a 2 500 hogares de entrenamiento (hasta 5,5 puntos).
- En la serie 2004–2025, un corte que no se actualiza eleva la exclusión 1,5 puntos al año siguiente, 14,5 a los cinco años y 30 a los diez; recalibrar con la tasa del año anterior reduce esa pérdida casi a la mitad.
- Un corte fijado en 2019 excluye al 46–47 % de los pobres en 2019, al 57–58 % en 2020 y al 65–66 % en 2024 y 2025. Recalibrarlo con la tasa del año anterior lo baja a 47 % en 2025.

Nota: los archivos `07_*` corresponden a la primera versión del análisis temporal (corte dentro de muestra); la versión corregida es `18_temporal_corregido.csv` y `18b_temporal_sensibilidad_corregida.csv`.

## Despliegue del modelo

`src/despliegue/` lleva el PMT a un servicio que un programa social podría usar:

```bash
python src/despliegue/entrenar_modelo.py      # entrena con la ENAHO 2024 y guarda modelos/ (≈ 1 min)
pip install streamlit
streamlit run src/despliegue/app.py           # abre el servicio en el navegador
```

1. **Entrenar y guardar**: el modelo (`modelos/modelo_pmt_2024.joblib`), su ficha (`ficha_modelo.json`: datos, variables, hiperparámetros, métricas en prueba y punto de corte) y los puntajes fuera de pliegue que sirven para recalibrar el corte. El corte se fija con puntajes fuera de pliegue, nunca con los del propio ajuste.
2. **Servir**: la aplicación puntúa un hogar desde un formulario o un padrón completo en CSV (`datos/ejemplo_padron.csv`, 300 hogares de prueba), marca a los elegibles según la cobertura del programa y descarga los resultados.
3. **Mantener**: recalibra el corte con la tasa de pobreza de la ENAHO más reciente y recuerda cuándo reentrenar (caída del AUC, cambios de cuestionario, errores por subgrupo).

## Disponibilidad de datos y código

Datos: ENAHO, INEI (https://proyectos.inei.gob.pe/microdatos/), acceso público. Código: https://github.com/paolo-fontanil/tuneo-focalizacion-enaho (licencia MIT). Informe con todas las figuras: `informe.html`.

## Licencia

MIT
