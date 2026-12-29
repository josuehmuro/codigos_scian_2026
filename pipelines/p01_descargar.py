"""Descarga los zip del DENUE y el catalogo SCIAN; registra procedencia y sha256 en manifiesto.json."""
import hashlib
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import openpyxl
import requests

from nn_scian.configuracion import CFG, CRUDO, RAIZ

MANIFIESTO = CRUDO / "manifiesto.json"
# El sitio responde con una pagina HTML a los clientes sin User-Agent de navegador.
CABECERAS = {"User-Agent": "Mozilla/5.0"}


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while bloque := f.read(1 << 20):
            h.update(bloque)
    return h.hexdigest()


def descargar(url, previo):
    nombre = url.rsplit("/", 1)[-1]
    destino = CRUDO / nombre
    if previo and destino.exists() and sha256(destino) == previo["sha256"]:
        return previo
    parcial = destino.with_suffix(".parcial")
    with requests.get(url, headers=CABECERAS, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(parcial, "wb") as f:
            for bloque in r.iter_content(1 << 20):
                f.write(bloque)
        modificado = r.headers.get("Last-Modified")
    with zipfile.ZipFile(parcial) as z:
        if (malo := z.testzip()) is not None:
            raise ValueError(f"{nombre}: {malo} corrupto")
        contenido = z.namelist()
    if previo and sha256(parcial) != previo["sha256"]:
        parcial.unlink()
        raise SystemExit(f"{nombre}: el INEGI ya publico otro corte. Copia data/crudo del equipo original, o cambia "
                         "denue.corte en config.yaml y vuelve a entrenar.")
    parcial.replace(destino)
    print(f"{nombre}: {destino.stat().st_size / 1e6:.1f} MB", flush=True)
    return {"archivo": nombre, "url": url, "bytes": destino.stat().st_size, "sha256": sha256(destino),
            "publicado": modificado, "descargado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "contenido": contenido}


def catalogo_scian(libro, destino):
    """Nombres oficiales de sectores y subsectores (la T final marca los titulos comparables entre paises)."""
    nombres = {"1": CFG["scian"]["primer_digito"], "2": {}, "3": {}}
    hojas = openpyxl.load_workbook(libro, read_only=True)
    for hoja, k in (("SECTOR", 2), ("SUBSECTOR", 3)):
        for codigo, titulo, *_ in hojas[hoja].iter_rows(min_row=3, max_col=2, values_only=True):
            if not codigo or not titulo:
                continue
            ini, _, fin = str(codigo).strip().partition("-")
            for c in range(int(ini), int(fin or ini) + 1):
                nombres[str(k)][str(c)] = re.sub(r"T?\s*$", "", " ".join(titulo.split()))
    destino.write_text(json.dumps(nombres, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: len(v) for k, v in nombres.items()}, "nombres ->", destino)


def main():
    CRUDO.mkdir(parents=True, exist_ok=True)
    previos = {}
    if MANIFIESTO.exists():
        previos = {m["archivo"]: m for m in json.loads(MANIFIESTO.read_text(encoding="utf-8"))}
    urls = [f"{CFG['denue']['base_url']}/denue_00_{s}_csv.zip" for s in CFG["denue"]["sectores"]]
    urls.append(CFG["scian"]["url"])
    with ThreadPoolExecutor(5) as ex:
        filas = list(ex.map(lambda u: descargar(u, previos.get(u.rsplit("/", 1)[-1])), urls))
    MANIFIESTO.write_text(json.dumps(filas, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(filas)} archivos, {sum(f['bytes'] for f in filas) / 1e6:.0f} MB -> {CRUDO}")
    catalogo_scian(CRUDO / urls[-1].rsplit("/", 1)[-1], RAIZ / "data" / "scian.json")


if __name__ == "__main__":
    main()
