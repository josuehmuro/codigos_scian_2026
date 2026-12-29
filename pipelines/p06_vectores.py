"""Vectores de Qwen ajustado para las muestras. Guarda por partes: si se interrumpe, continua donde iba."""
import time

import numpy as np

from nn_scian.codificador import Codificador, aplicar, dispositivo
from nn_scian.configuracion import MODELOS, PROCESADO
from nn_scian.muestras import cargar

PARTE = 5000


def main():
    disp, salida = dispositivo(), PROCESADO / "vectores"
    salida.mkdir(exist_ok=True)
    m = Codificador(MODELOS / "qwen_ajustado", [], disp).eval()
    for particion in ("validacion", "prueba", "entrenamiento"):
        tokens = m.tokenizar(cargar(particion).nombres)
        partes = []
        for i in range(0, len(tokens), PARTE):
            ruta = salida / f"{particion}_{i:07d}.npy"
            if not ruta.exists():
                t = time.time()
                np.save(ruta, aplicar(m.vector, tokens[i:i + PARTE], disp)[0].astype(np.float16))
                print(f"{particion} {i + PARTE:,}/{len(tokens):,} {PARTE / (time.time() - t):.0f} nombres/s", flush=True)
            partes.append(ruta)
        np.save(salida / f"{particion}.npy", np.concatenate([np.load(r) for r in partes]))
        for r in partes:
            r.unlink()


if __name__ == "__main__":
    main()
