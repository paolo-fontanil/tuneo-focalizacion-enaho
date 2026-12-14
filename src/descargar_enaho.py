"""Descarga los módulos de la ENAHO usados en el proyecto desde el portal del INEI y extrae los CSV."""
import io
import urllib.request
import zipfile
from pathlib import Path

CODIGOS = {2019: 687, 2020: 737, 2024: 966, 2025: 1031}            # código de la encuesta en el INEI
MODULOS = ["01", "02", "03", "34"]
URL = "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/CSV/{c}-Modulo{m}.zip"
DESTINO = Path("datos/originales")
DESTINO.mkdir(parents=True, exist_ok=True)

for anio, c in CODIGOS.items():
    for m in MODULOS:
        print(f"Descargando {anio} módulo {m} ...")
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL.format(c=c, m=m)).read()))
        for n in z.namelist():
            base = Path(n).name
            if base.lower().endswith(".csv") and (base.lower().startswith(("enaho01", "sumaria-"))
                                                   and "12g" not in base.lower()):
                (DESTINO / base).write_bytes(z.read(n))
                print("   ", base)
print("Listo. Archivos en", DESTINO)
