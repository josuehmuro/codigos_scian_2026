import json
from types import SimpleNamespace

import numpy as np

from nn_scian.configuracion import CFG, MUESTRAS, NIVELES, SEMILLA


def _cuotas(tam, total, minimo, potencia):
    """Reparte `total` renglones entre clases segun tam^potencia, con un minimo y sin pasar de lo disponible."""
    cuota = np.minimum(tam, minimo).astype(float)
    libre = tam > cuota
    while total - cuota.sum() > 1 and libre.any():
        extra = np.where(libre, tam.astype(float) ** potencia, 0)
        cuota = np.minimum(tam, cuota + (total - cuota.sum()) * extra / extra.sum())
        libre = tam > cuota + 1e-6
    return np.floor(cuota).astype(int)


def estratificada(base, particion, total, minimo, potencia, rng):
    """Muestra por codigo de 3 digitos. Devuelve renglones en orden aleatorio y su factor de expansion N/n."""
    filas = base.particion[particion]
    filas = filas[base.y[3][filas] >= 0]
    y = base.y[3][filas]
    orden = rng.permutation(len(filas))
    orden = orden[np.argsort(y[orden], kind="stable")]
    tam = np.bincount(y, minlength=len(base.clases[3]))
    cuota = _cuotas(tam, total, minimo, potencia)
    inicio = np.concatenate([[0], np.cumsum(tam)[:-1]])
    elegidas = np.concatenate([orden[i:i + q] for i, q in zip(inicio, cuota)])
    elegidas = rng.permutation(elegidas)
    factor = (tam / np.maximum(cuota, 1))[y[elegidas]]
    return filas[elegidas], factor.astype(np.float32)


def muestra(base, particion):
    """La muestra de config.yaml para una particion; siempre la misma (semilla fija)."""
    c = CFG["muestra"][particion]
    rng = np.random.default_rng([SEMILLA, list(CFG["muestra"]).index(particion)])
    return estratificada(base, particion, c["total"], c["minimo"], c["potencia"], rng)


def guardar(base):
    """Deja las muestras en disco para no cargar la base completa junto con los modelos grandes."""
    MUESTRAS.mkdir(parents=True, exist_ok=True)
    for p in CFG["muestra"]:
        filas, factor = muestra(base, p)
        # En bytes: el texto de numpy ocupa cuatro veces mas.
        nombres = np.array([s.encode() for s in base.nombres.take(base.fila[filas]).to_pylist()])
        np.savez(MUESTRAS / f"muestra_{p}.npz", nombres=nombres,
                 peso=(base.peso[filas] * factor).astype(np.float32), **{f"y{k}": base.y[k][filas] for k in NIVELES})
    (MUESTRAS / "clases.json").write_text(json.dumps(base.clases), encoding="utf-8")


def clases():
    return {int(k): v for k, v in json.loads((MUESTRAS / "clases.json").read_text(encoding="utf-8")).items()}


def cargar(particion, n=None):
    """Nombres, clases por nivel y peso (ya expandido a la poblacion) de una muestra guardada."""
    d = np.load(MUESTRAS / f"muestra_{particion}.npz")
    nombres = [s.decode() if isinstance(s, bytes) else s for s in d["nombres"][:n].tolist()]
    return SimpleNamespace(nombres=nombres, peso=d["peso"][:n], y={k: d[f"y{k}"][:n] for k in NIVELES})
