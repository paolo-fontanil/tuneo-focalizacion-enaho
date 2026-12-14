@echo off
REM ============================================================
REM  Sube el proyecto a GitHub en 11 commits (uno por etapa).
REM  ANTES: crea en github.com un repositorio VACIO y PUBLICO llamado
REM         tuneo-focalizacion-enaho  (sin README, sin licencia).
REM  USO:   abre CMD en esta carpeta y escribe:  subir_a_github.bat TU_USUARIO
REM ============================================================
if "%1"=="" (echo Escribe tu usuario de GitHub:  subir_a_github.bat TU_USUARIO & exit /b 1)

git init
git config user.name "Carlos Paolo Fontanil Barrera"

git add README.md LICENSE .gitignore
git commit -m "1. Problema, objetivo y estructura del proyecto"

git add requirements.txt
git commit -m "2. Entorno reproducible: dependencias"

git add src/descargar_enaho.py
git commit -m "3. Descarga de microdatos ENAHO 2019, 2020 y 2024 (INEI)"

git add src/construir_base.py datos/procesados/bitacora_construccion.csv
git commit -m "4. Construccion de la base de hogares y validacion con cifras oficiales del INEI"

git add src/experimento.py
git commit -m "5. Busqueda de hiperparametros: perilla, malla, aleatoria, Optuna, reduccion sucesiva y validacion anidada"

git add resultados/00_info.json resultados/01_una_perilla.csv resultados/02_malla.csv resultados/03_aleatoria.csv resultados/04_optuna.csv resultados/05_comparacion_estrategias.csv resultados/06_anidada.csv
git commit -m "6. Resultados de la comparacion de estrategias en 2024"

git add resultados/07_temporal.csv resultados/08_prescriptiva.csv src/temporal_sensibilidad.py resultados/07b_temporal_sin_internet.csv resultados/07c_temporal_internet_sin_armonizar.csv
git commit -m "7. Robustez temporal (2019 a 2020 y 2024), sensibilidad y parte prescriptiva"

git add src/cuando_tunear.py resultados/11_cuando_tunear.csv resultados/12_resumen_cuando_tunear.csv
git commit -m "8. Cuando vale tunear: tamano de muestra, 5 semillas, metrica de focalizacion y Puno"

git add src/interpretar.py resultados/09_logit_odds.csv resultados/09_logit_interpretacion.txt resultados/10_importancia_permutacion.csv
git commit -m "9. Interpretacion: razones de odds del Logit e importancia por permutacion"

git add src/crear_informe.py informe.ipynb figuras
git commit -m "10. Informe reproducible para Positron con figuras"

git add informe.html subir_a_github.bat
git commit -m "11. Version HTML del informe e instrucciones de publicacion"

git branch -M main
git remote add origin https://github.com/%1/tuneo-focalizacion-enaho.git
git push -u origin main
echo.
echo Listo: https://github.com/%1/tuneo-focalizacion-enaho
