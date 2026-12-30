"""Ajuste fino completo de BETO (BERT en espanol) con las tres salidas del SCIAN."""
import json
import time

import numpy as np
import torch

from nn_scian.codificador import Codificador, ajustar, aplicar, dispositivo
from nn_scian.configuracion import CFG, LOGITS, MODELOS, NIVELES, NOMBRES, SEMILLA
from nn_scian.datos import pesos_clase
from nn_scian.metricas import resumen
from nn_scian.muestras import cargar, clases


def main():
    cfg, destino, cod = CFG["beto"], MODELOS / "beto", clases()
    if NOMBRES and (LOGITS / f"beto_prueba_{NIVELES[-1]}.npy").exists():
        return print("BETO ya esta entrenado")
    n_clases = [len(cod[k]) for k in NIVELES]
    torch.manual_seed(SEMILLA)
    disp = dispositivo()
    m = Codificador(cfg["modelo"], n_clases, disp)

    d = cargar("entrenamiento")
    peso = d.peso / d.peso.mean()
    ys = [d.y[k] for k in NIVELES]
    destino.mkdir(parents=True, exist_ok=True)
    punto = destino / "punto.pt" if NOMBRES else None
    inicio = time.time()

    def avisar(paso, pasos, hechos, perdida):
        if paso % 100 == 0:
            print(f"{paso}/{pasos} perdida {perdida:.3f} {hechos / (time.time() - inicio):.0f} nombres/s", flush=True)

    ajustar(m, m.tokenizar(d.nombres), ys, peso, [pesos_clase(y, peso, c, cfg["beta"]) for y, c in zip(ys, n_clases)], disp,
            cfg["epocas"], cfg["lote"], cfg["lr"], cfg["lr_salidas"], SEMILLA, avisar,
            punto, CFG["ampliado"]["punto_cada"])
    minutos = round((time.time() - inicio) / 60, 1)
    m.base.save_pretrained(destino)
    (destino / "model.safetensors").chmod(0o644)  # safetensors solo deja leerlo a quien lo creo; la API de Docker corre con otro usuario
    m.tokenizador.save_pretrained(destino)
    torch.save(m.salidas.state_dict(), destino / "salidas.pt")
    (destino / "ajuste.json").write_text(json.dumps(
        {**cfg, "nombres": len(d.nombres), "minutos": minutos, "dispositivo": disp, "clases": cod}, indent=1),
        encoding="utf-8")
    if punto:
        punto.unlink(missing_ok=True)

    LOGITS.mkdir(parents=True, exist_ok=True)
    for p in ("validacion", "prueba"):
        v = cargar(p)
        for k, z in zip(NIVELES, aplicar(m, m.tokenizar(v.nombres), disp)):
            np.save(LOGITS / f"beto_{p}_{k}.npy", z.astype(np.float16))
            print(p, k, {a: round(v, 4) for a, v in resumen(v.y[k], z, v.peso).items()},
                  flush=True)


if __name__ == "__main__":
    main()
