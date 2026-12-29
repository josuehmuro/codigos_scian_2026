"""Compara los modelos en la misma muestra de prueba y elige uno por nivel segun validacion."""
import json

import numpy as np

from nn_scian.configuracion import LOGITS, LOGITS_EN_USO, MODELOS, NIVELES, NOMBRES, SEMILLA
from nn_scian.datos import Base
from nn_scian.metricas import resumen
from nn_scian.muestras import muestra

SERVIDOS = ("ngramas", "beto", "qwen") + (("beto_ampliado", "qwen_ampliado") if NOMBRES else ())
MODELOS_COMPARADOS = ("mayoria", "ngramas_muestra", *SERVIDOS)
REMUESTREOS = 200


def logits(base, modelo, k, particion, filas):
    """Logits de un modelo en las filas de la muestra."""
    if modelo == "mayoria":
        ent = base.particion["entrenamiento"]
        y = base.y[k][ent]
        f = np.bincount(y[y >= 0], weights=base.peso[ent][y >= 0], minlength=len(base.clases[k]))
        return np.tile(np.log(f / f.sum()), (len(filas), 1)).astype(np.float32)
    carpeta = LOGITS if modelo.endswith("_ampliado") else LOGITS_EN_USO
    z = np.load(carpeta / f"{modelo.removesuffix('_ampliado')}_{particion}_{k}.npy", mmap_mode="r")
    if modelo.startswith("ngramas"):
        z = z[np.searchsorted(base.particion[particion], filas)]
    return np.asarray(z, dtype=np.float32)


def intervalo(y, z, peso, rng):
    """IC de 95 % del macro-F1 por bootstrap de nombres."""
    v = []
    for _ in range(REMUESTREOS):
        i = rng.integers(0, len(y), len(y))
        v.append(resumen(y[i], z[i], peso[i])["macro_f1"])
    return [float(q) for q in np.quantile(v, [0.025, 0.975])]


def main():
    base = Base()
    datos = {p: muestra(base, p) for p in ("validacion", "prueba")}
    tabla, seleccion = [], {}
    for k in NIVELES:
        for modelo in MODELOS_COMPARADOS:
            fila = {"nivel": k, "modelo": modelo}
            for p, (filas, factor) in datos.items():
                y, w = base.y[k][filas], base.peso[filas] * factor
                z = logits(base, modelo, k, p, filas)
                fila[p] = resumen(y, z, w)
                if p == "prueba":
                    fila[p]["ic_macro_f1"] = intervalo(y, z, w, np.random.default_rng(SEMILLA))
            tabla.append(fila)
            print(k, f"{modelo:15}", {a: round(v, 3) for a, v in fila["prueba"].items() if a != "ic_macro_f1"},
                  [round(v, 3) for v in fila["prueba"]["ic_macro_f1"]], flush=True)
        seleccion[k] = max((f for f in tabla if f["nivel"] == k and f["modelo"] in SERVIDOS),
                           key=lambda f: f["validacion"]["macro_f1"])["modelo"]

    filas = base.particion["prueba"]
    completa = {k: resumen(base.y[k][filas], logits(base, "ngramas", k, "prueba", filas), base.peso[filas])
                for k in NIVELES}
    (MODELOS / "seleccion.json").write_text(json.dumps(seleccion, indent=1), encoding="utf-8")
    (MODELOS / "metricas.json").write_text(json.dumps(
        {"modelos": tabla, "ngramas_prueba_completa": completa}, indent=1), encoding="utf-8")
    print("elegidos:", seleccion)


if __name__ == "__main__":
    main()
