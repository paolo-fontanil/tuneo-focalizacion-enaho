# ¿Vale la pena tunear? Búsqueda de hiperparámetros para focalizar la pobreza en el Perú (ENAHO 2019, 2020 y 2024)

**Curso:** Ciencia de Datos I – FINESI, Universidad Nacional del Altiplano (Puno) · **Docente:** Fred Torres Cruz
**Estudiante:** Carlos Paolo Fontanil Barrera (código 161578) · **Tema asignado:** Búsqueda de hiperparámetros (Semana 14)

## Problema

Los programas sociales del Perú (Juntos, Pensión 65, SIS) deciden quién recibe ayuda con un puntaje que estima, a partir de
características fáciles de observar (vivienda, servicios, educación, tamaño del hogar), si un hogar es pobre. Es un
*proxy means test* (PMT). Si el modelo se equivoca, hay **hogares pobres que quedan fuera** (error de exclusión) y
**hogares no pobres que entran** (error de inclusión).

**Pregunta:** ¿cuánto cambian esos errores según *cómo* se eligen los hiperparámetros del modelo (malla, aleatoria,
bayesiana, reducción sucesiva), y se mantiene la mejora cuando llega un choque como la COVID-19 en 2020?

## Datos

ENAHO del INEI (microdatos públicos), módulos 01 (vivienda), 02 (miembros), 03 (educación) y 34 (sumaria), años 2019,
2020 y 2024: **102 737 hogares**. Variable objetivo: `POBRE` (pobreza monetaria, extrema o no extrema).
Solo se usan variables **observables**; nunca el ingreso ni el gasto, porque la pobreza se calcula con el gasto (fuga de información).

Control de calidad: la tasa de pobreza reconstruida (ponderada por personas) coincide con la oficial del INEI:
20,2 % (2019), 30,1 % (2020) y 27,6 % (2024).

Los microdatos no se incluyen en el repositorio (son del INEI); se descargan con `src/descargar_enaho.py`.

## Cómo reproducirlo (Windows, CMD)

```
git clone https://github.com/paolo-fontanil/tuneo-focalizacion-enaho.git
cd tuneo-focalizacion-enaho
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src\descargar_enaho.py
python src\construir_base.py
python src\experimento.py
python src\temporal_sensibilidad.py
python src\cuando_tunear.py
python src\interpretar.py
python src\crear_informe.py
```

Después abre `informe.ipynb` en **Positron** y ejecútalo: lee los resultados de `resultados/` y
genera todas las tablas y figuras. Semilla fija: `2024`.

## Diseño

| Decisión | Por qué |
|---|---|
| Modelo: gradient boosting por histogramas (scikit-learn) con `class_weight="balanced"` | Rápido con 34 000 hogares y maneja variables categóricas |
| Referencia: Logit (PMT clásico) | Es el modelo de los estudios peruanos con ENAHO |
| Pliegues por **conglomerado** (`StratifiedGroupKFold`) | Los hogares de un mismo conglomerado se parecen; separarlos inflaría el puntaje (diseño muestral) |
| Métricas de focalización ponderadas con `FACTOR07` | Para que representen a la población, no a la muestra |
| Mismo presupuesto (25 evaluaciones) para malla, aleatoria y bayesiana | Comparación justa |
| Validación anidada | Mide el optimismo de reportar el mejor puntaje de la búsqueda |
| Entrenar en 2019 y aplicar en 2020 y 2024 | Prueba de estrés temporal (COVID-19) |
| Submuestras de 500 a 26 945 hogares, 5 semillas, tuneo con F1 y con métrica de focalización | ¿Cuándo sí vale la pena tunear? |
| Internet armonizado: conexión fija (P1144 en 2019-2020, P114B1 en 2024) | En 2024 la pregunta cambió a "fijo/móvil" (diccionarios INEI) |

## Estructura

```
src/descargar_enaho.py     descarga los 12 archivos del INEI
src/construir_base.py      une los módulos y crea las variables (bitácora incluida)
src/experimento.py         todas las búsquedas y pruebas
src/cuando_tunear.py       tamaño de muestra, semillas y métrica de focalización
src/temporal_sensibilidad.py  sensibilidad de la prueba temporal
src/interpretar.py         razones de odds e importancia por permutación
src/crear_informe.py       genera informe.ipynb
informe.ipynb              informe reproducible (Positron / Jupyter), también en informe.html
resultados/                tablas CSV de cada etapa
figuras/                   gráficos del informe
```

## Disponibilidad de datos y código

Datos: ENAHO, INEI (https://proyectos.inei.gob.pe/microdatos/), acceso público. Código: https://github.com/paolo-fontanil/tuneo-focalizacion-enaho (licencia MIT). Informe con todas las figuras: `informe.html`.

## Licencia

MIT
