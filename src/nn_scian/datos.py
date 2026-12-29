import duckdb
import numpy as np

from nn_scian.configuracion import NIVELES, PROCESADO


class Base:
    """entrenamiento.parquet en arreglos: `nombres` distintos y, por renglon, su nombre, clases y peso."""

    def __init__(self):
        t = duckdb.sql(f"""
            SELECT nombre, d3, entrena_d3, n, n_sin_nombre, peso, particion
            FROM '{(PROCESADO / 'entrenamiento.parquet').as_posix()}' ORDER BY nombre, d3""").to_arrow_table()
        nombre = t["nombre"].combine_chunks().dictionary_encode()
        self.nombres = nombre.dictionary
        self.fila = nombre.indices.to_numpy()
        self.n = t["n"].to_numpy()
        self.sin_nombre = t["n_sin_nombre"].to_numpy() > 0
        self.peso = t["peso"].to_numpy().astype(np.float32)
        particion = t["particion"].to_numpy(zero_copy_only=False)
        self.particion = {p: np.flatnonzero(particion == p) for p in ("entrenamiento", "validacion", "prueba")}
        d3 = t["d3"].to_numpy(zero_copy_only=False).astype("U3")
        entrena = t["entrena_d3"].to_numpy(zero_copy_only=False).astype(bool)
        self.clases, self.y = {}, {}
        for k in NIVELES:
            codigo = d3.astype(f"U{k}")
            validas = np.unique(codigo[entrena]) if k == 3 else np.unique(codigo)
            y = np.searchsorted(validas, codigo).clip(max=len(validas) - 1)
            # -100: codigo sin suficientes nombres para su propia clase (cross_entropy lo ignora).
            self.y[k] = np.where(validas[y] == codigo, y, -100).astype(np.int64)
            self.clases[k] = validas.tolist()


def pesos_clase(y, peso, n_clases, beta):
    """Peso por clase proporcional a frecuencia^-beta, con media 1 sobre los datos."""
    m = y >= 0
    f = np.bincount(y[m], weights=peso[m], minlength=n_clases).clip(min=1)
    w = f ** -beta
    return (w * f.sum() / (w * f).sum()).astype(np.float32)
