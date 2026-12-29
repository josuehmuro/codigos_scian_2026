"""Vectores de Qwen ajustado para las muestras. Guarda por partes: si se interrumpe, continua donde iba."""
import time

import numpy as np

from nn_scian.codificador import Codificador, aplicar, dispositivo
from nn_scian.configuracion import MODELOS, MUESTRAS, NOMBRES
from nn_scian.muestras import cargar

PARTE = 50000 if NOMBRES else 5000


def main():
    disp, salida = dispositivo(), MUESTRAS / "vectores"
    salida.mkdir(exist_ok=True)
    lote = 1024 if disp == "cuda" else 128
    m = Codificador(MODELOS / "qwen_ajustado", [], disp).eval()
    for particion in ("validacion", "prueba", "entrenamiento"):
        final = salida / f"{particion}.npy"
        if NOMBRES and final.exists():
            continue
        tokens = m.tokenizar(cargar(particion).nombres)
        partes = []
        for i in range(0, len(tokens), PARTE):
            ruta = salida / f"{particion}_{i:07d}.npy"
            if not ruta.exists():
                t = time.time()
                np.save(ruta, aplicar(m.vector, tokens[i:i + PARTE], disp, lote)[0].astype(np.float16))
                print(f"{particion} {i + PARTE:,}/{len(tokens):,} {PARTE / (time.time() - t):.0f} nombres/s", flush=True)
            partes.append(ruta)
        ancho = np.load(partes[0], mmap_mode="r").shape[1]
        todo = np.lib.format.open_memmap(final.with_suffix(".tmp"), "w+", np.float16, (len(tokens), ancho))
        for i, r in enumerate(partes):  # de una en una: juntas ocuparian el doble de disco y de memoria
            todo[i * PARTE:(i + 1) * PARTE] = np.load(r)
            r.unlink()
        todo.flush()
        del todo
        final.with_suffix(".tmp").replace(final)


if __name__ == "__main__":
    main()
