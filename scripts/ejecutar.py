"""uv run --no-project scripts/ejecutar.py ACCION [--desde N] [--hasta N] [--equipo cpu|cuda|xpu]

datos        descarga el DENUE y reconstruye las bases de data/ (p01 a p03)
modelos      busca hiperparametros y entrena (p04 a p08)
resultados   compara modelos y genera los datos de la pagina y el reporte (p09 a p11)
todo         datos, modelos y resultados
pagina       pagina y API sin Docker en http://localhost:6051
pruebas      pytest
paquete      nn_scian.zip para copiar el proyecto, sin .venv ni bases
"""
import argparse
import ctypes.util
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
PASOS = {"datos": (1, 3), "modelos": (4, 8), "resultados": (9, 11), "todo": (1, 11)}
PYTHON = RAIZ / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def detectar():
    if shutil.which("nvidia-smi"):
        return "cuda"
    return "xpu" if ctypes.util.find_library("ze_loader") else "cpu"


def correr(*orden, **opciones):
    subprocess.run([str(o) for o in orden], cwd=RAIZ, check=True, env={**os.environ, "PYTHONUTF8": "1"}, **opciones)


def pasos(desde, hasta):
    for paso in sorted((RAIZ / "pipelines").glob("p[0-9][0-9]_*.py")):
        if desde <= int(paso.name[1:3]) <= hasta:
            print(f"== {paso.stem}", flush=True)
            t = time.time()
            correr(PYTHON, paso)
            print(f"== {paso.stem}: {(time.time() - t) / 60:.1f} min", flush=True)
    if hasta >= 11 and shutil.which("latexmk"):
        reporte = RAIZ / "assets" / "reporte"
        correr("latexmk", "-cd", "-pdf", "-interaction=batchmode", reporte / "resultados_nn_scian.tex")


def paquete():
    destino = RAIZ / "nn_scian.zip"
    omitir = {".venv", ".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", destino.name}
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        for carpeta, subcarpetas, archivos in os.walk(RAIZ):
            relativa = Path(carpeta).relative_to(RAIZ)
            subcarpetas[:] = [s for s in subcarpetas if s not in omitir and relativa / s != Path("data/procesado")]
            for a in archivos:
                if a in omitir or (relativa.parts[:2] == ("data", "crudo") and a != "manifiesto.json"):
                    continue
                pesado = Path(a).suffix in {".pt", ".safetensors", ".npy"}
                z.write(Path(carpeta) / a, Path(RAIZ.name) / relativa / a, zipfile.ZIP_STORED if pesado else None)
    print(f"{destino} {destino.stat().st_size / 1e9:.1f} GB")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("accion", choices=[*PASOS, "pagina", "pruebas", "paquete"])
    a.add_argument("--desde", type=int, default=0)
    a.add_argument("--hasta", type=int, default=99)
    a.add_argument("--equipo", choices=["cpu", "cuda", "xpu"], default=detectar())
    a = a.parse_args()
    if a.accion == "paquete":
        return paquete()
    print(f"== entorno para {a.equipo}", flush=True)
    correr("uv", "sync", "--frozen", "--extra", a.equipo)
    if a.accion == "pagina":
        correr(PYTHON, "scripts/servir_local.py")
    elif a.accion == "pruebas":
        correr(PYTHON, "-m", "pytest", "-q")
    else:
        desde, hasta = PASOS[a.accion]
        pasos(max(desde, a.desde), min(hasta, a.hasta))


if __name__ == "__main__":
    main()
