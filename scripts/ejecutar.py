"""uv run --no-project scripts/ejecutar.py ACCION [--desde N] [--hasta N] [--equipo cpu|cuda|xpu] [--nombres N|todos]

datos        descarga el DENUE y reconstruye las bases de data/ (p01 a p03)
modelos      busca hiperparametros y entrena (p04 a p08)
resultados   compara modelos y genera los datos de la pagina y el reporte (p09 a p11)
todo         datos, modelos y resultados
ampliar      Qwen y BETO con --nombres N o todos (p03, p05 a p09) en models/ampliado_N/; repetirla continua donde iba
usar         pone en models/ los Qwen y BETO de ampliado_N y rehace resultados; los que estaban pasan a models/anterior/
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
PASOS = {"datos": (1, 3), "modelos": (4, 8), "resultados": (9, 11), "todo": (1, 11), "ampliar": (3, 9), "usar": (9, 11)}
PYTHON = RAIZ / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def detectar():
    if shutil.which("nvidia-smi"):
        return "cuda"
    return "xpu" if ctypes.util.find_library("ze_loader") else "cpu"


def correr(*orden, **opciones):
    subprocess.run([str(o) for o in orden], cwd=RAIZ, check=True, env={**os.environ, "PYTHONUTF8": "1"}, **opciones)


def pasos(desde, hasta, omitir=()):
    for paso in sorted((RAIZ / "pipelines").glob("p[0-9][0-9]_*.py")):
        n = int(paso.name[1:3])
        if desde <= n <= hasta and n not in omitir:
            print(f"== {paso.stem}", flush=True)
            t = time.time()
            correr(PYTHON, paso)
            print(f"== {paso.stem}: {(time.time() - t) / 60:.1f} min", flush=True)
    if hasta >= 11 and shutil.which("latexmk"):
        reporte = RAIZ / "assets" / "reporte"
        correr("latexmk", "-cd", "-pdf", "-interaction=batchmode", reporte / "resultados_nn_scian.tex")


def usar(nombres):
    modelos = RAIZ / "models"
    corrida, anterior, nuevo = modelos / f"ampliado_{nombres}", modelos / "anterior", modelos / "nuevo"
    piezas = ["beto", "qwen_ajustado", "red"] + [
        f"logits/{m}_{p}_{k}.npy" for m in ("beto", "qwen") for p in ("validacion", "prueba") for k in (1, 2, 3)]
    if faltan := [p for p in ("metricas.json", *piezas) if not (corrida / p).exists()]:
        raise SystemExit(f"La corrida {corrida} no esta completa: falta {', '.join(faltan)}")
    if anterior.exists():
        raise SystemExit(f"Ya existe {anterior}: hay que moverla o borrarla antes de cambiar de modelos")
    # Primero la copia completa: si falla, los modelos en uso siguen intactos.
    shutil.rmtree(nuevo, ignore_errors=True)
    for p in piezas:
        (nuevo / p).parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if (corrida / p).is_dir() else shutil.copy2)(corrida / p, nuevo / p)
    # Las corridas anteriores guardaron model.safetensors sin permiso de lectura para la API de Docker.
    for f in nuevo.rglob("*"):
        f.chmod(f.stat().st_mode | (0o555 if f.is_dir() else 0o444))
    for p in piezas:
        (anterior / p).parent.mkdir(parents=True, exist_ok=True)
        if (modelos / p).exists():
            (modelos / p).rename(anterior / p)
        (nuevo / p).rename(modelos / p)
    shutil.rmtree(nuevo)
    print(f"== en uso: Qwen y BETO de {corrida.name}; los que estaban, en {anterior}", flush=True)


def paquete():
    destino = RAIZ / "nn_scian.zip"
    omitir = {".venv", ".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", "anterior", destino.name}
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
    a.add_argument("--nombres", help="solo con ampliar y usar: cuantos nombres de entrenamiento, o todos")
    a.add_argument("--desde", type=int, default=0)
    a.add_argument("--hasta", type=int, default=99)
    a.add_argument("--equipo", choices=["cpu", "cuda", "xpu"], default=detectar())
    analizador, a = a, a.parse_args()
    corrida = a.accion in ("ampliar", "usar")
    if corrida != (a.nombres is not None) or corrida and a.nombres != "todos" and not a.nombres.isdecimal():
        analizador.error("ampliar y usar necesitan --nombres N o --nombres todos; las demas acciones no lo usan")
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
        if a.accion == "ampliar":
            os.environ["NN_SCIAN_NOMBRES"] = a.nombres
        elif a.accion == "usar":
            usar(a.nombres)
        pasos(max(desde, a.desde), min(hasta, a.hasta), (4,) if a.accion == "ampliar" else ())


if __name__ == "__main__":
    main()
