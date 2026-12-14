"""Descarga los módulos 01, 02, 03 y 34 de la ENAHO 2004-2025 del portal de microdatos del INEI.
2004-2007 solo se publican en formato Stata; 2008-2025, en CSV. Cada año queda en datos/todos/<año>/."""
import io
import urllib.request
import zipfile
from pathlib import Path

CODIGOS = {2004: 280, 2005: 281, 2006: 282, 2007: 283, 2008: 284, 2009: 285, 2010: 279, 2011: 291,
           2012: 324, 2013: 404, 2014: 440, 2015: 498, 2016: 546, 2017: 603, 2018: 634, 2019: 687,
           2020: 737, 2021: 759, 2022: 784, 2023: 906, 2024: 966, 2025: 1031}   # código de la encuesta en el INEI
MODULOS = ["01", "02", "03", "34"]
URL = "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/{fmt}/{c}-Modulo{m}.zip"

for anio, c in CODIGOS.items():
    fmt = "STATA" if anio <= 2007 else "CSV"
    destino = Path("datos/todos") / str(anio)
    destino.mkdir(parents=True, exist_ok=True)
    for m in MODULOS:
        print(f"Descargando {anio} módulo {m} ...")
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL.format(fmt=fmt, c=c, m=m)).read()))
        for n in z.namelist():
            base = Path(n).name
            if base.lower().endswith((".csv", ".dta")) and base.lower().startswith(("enaho01", "sumaria")) \
               and "12g" not in base.lower() and "300a" not in base.lower():
                (destino / base).write_bytes(z.read(n))
print("Listo. Archivos en datos/todos/")
