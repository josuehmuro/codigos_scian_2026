"""Precalcula los n-gramas de todos los nombres (rasgos_*.npy) y guarda las muestras de Qwen y BETO."""
import numpy as np
from joblib import Parallel, delayed

from nn_scian.configuracion import MUESTRAS, NOMBRES, PROCESADO
from nn_scian.datos import Base
from nn_scian.muestras import guardar
from nn_scian.ngramas import rasgos


def main():
    if NOMBRES and (MUESTRAS / "clases.json").exists():
        return print("la muestra ya existe")
    base = Base()
    guardar(base)
    if NOMBRES:  # los n-gramas no cambian
        return
    nombres = base.nombres
    paso = 100_000
    partes = Parallel(n_jobs=6)(delayed(rasgos)(nombres.slice(i, paso).to_pylist())
                                for i in range(0, len(nombres), paso))
    largo = np.concatenate([np.diff(p[1]) for p in partes])
    np.save(PROCESADO / "rasgos_inicios.npy", np.concatenate([[0], np.cumsum(largo)]))
    np.save(PROCESADO / "rasgos_indices.npy", np.concatenate([p[0] for p in partes]))
    print(f"{len(nombres):,} nombres, {largo.sum():,} n-gramas ({largo.mean():.0f} por nombre)")


if __name__ == "__main__":
    main()
