"""Hiperopt y entrenamiento final del modelo de n-gramas con todos los nombres de entrenamiento."""
import json
import shutil

import numpy as np
import torch
from hyperopt import hp

from nn_scian.busqueda import buscar
from nn_scian.configuracion import CFG, LOGITS, MODELOS, NIVELES, PROCESADO, SEMILLA
from nn_scian.datos import Base
from nn_scian.entrena_ngramas import Entrenador
from nn_scian.metricas import resumen
from nn_scian.muestras import muestra

ESPACIO = {
    "dim": hp.choice("dim", [32, 64, 128]),
    "lr": hp.loguniform("lr", np.log(0.03), np.log(0.5)),
    "beta": hp.uniform("beta", 0, 0.8),
    "dropout": hp.uniform("dropout", 0, 0.4),
    "suavizado": hp.uniform("suavizado", 0, 0.1),
    "epocas": hp.choice("epocas", [3, 4, 5]),
}


def guardar_logits(base, ent, modelo, nombre):
    LOGITS.mkdir(parents=True, exist_ok=True)
    for p in ("validacion", "prueba"):
        filas = base.particion[p]
        z = ent.logits(modelo, filas)
        for k in NIVELES:
            np.save(LOGITS / f"{nombre}_{p}_{k}.npy", z[k].astype(np.float16))
            m = resumen(base.y[k][filas], z[k], base.peso[filas])
            print(nombre, p, k, {a: round(v, 4) for a, v in m.items()}, flush=True)


def comparar_muestra(base, ent, hiper):
    """Los mismos n-gramas entrenados solo con la muestra que ven Qwen y BETO."""
    filas, factor = muestra(base, "entrenamiento")
    pasos_por_epoca = len(filas) // ent.lote
    h = {**hiper, "epocas": max(hiper["epocas"], round(150 / pasos_por_epoca))}
    guardar_logits(base, ent, ent.entrenar(filas, h, SEMILLA, factor), "ngramas_muestra")


def main():
    base, cfg, destino = Base(), CFG["ngramas"], MODELOS / "ngramas"
    ent = Entrenador(base, cfg["lote"])
    rng = np.random.default_rng(SEMILLA)
    b = cfg["busqueda"]
    filas = rng.choice(base.particion["entrenamiento"], b["nombres"], replace=False)
    val = rng.choice(base.particion["validacion"], b["validacion"], replace=False)

    def objetivo(h):
        z = ent.logits(ent.entrenar(filas, h, SEMILLA), val)
        m = {k: resumen(base.y[k][val], z[k], base.peso[val]) for k in NIVELES}
        return {"macro_f1": float(np.mean([m[k]["macro_f1"] for k in NIVELES])), "niveles": m}

    mejor = buscar(objetivo, ESPACIO, b["pruebas"], destino / "busqueda.json")
    modelo = ent.entrenar(base.particion["entrenamiento"], mejor, SEMILLA,
                          avisar=lambda e, p: print(f"epoca {e}: perdida {p:.3f}", flush=True))
    estado = {n: t.half() for n, t in modelo.state_dict().items()}
    torch.save(estado, destino / "modelo.pt")
    (destino / "hiperparametros.json").write_text(
        json.dumps({**mejor, "clases": base.clases}, indent=1), encoding="utf-8")

    guardar_logits(base, ent, modelo, "ngramas")
    comparar_muestra(base, ent, mejor)
    shutil.copy(PROCESADO / "huella.json", MODELOS / "huella.json")


if __name__ == "__main__":
    main()
