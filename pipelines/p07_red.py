"""Hiperopt y entrenamiento de la red neuronal sobre los vectores de Qwen, una por nivel del SCIAN."""
import json

import numpy as np
import torch
import torch.nn.functional as F
from hyperopt import hp

from nn_scian.busqueda import buscar
from nn_scian.configuracion import CFG, LOGITS, MODELOS, MUESTRAS, NIVELES, SEMILLA
from nn_scian.datos import pesos_clase
from nn_scian.metricas import resumen
from nn_scian.muestras import cargar, clases
from nn_scian.red import Red

DISP = "cuda" if torch.cuda.is_available() else "cpu"
ESPACIO = {
    "oculta": hp.choice("oculta", [256, 512, 1024]),
    "capas": hp.choice("capas", [1, 2]),
    "dropout": hp.uniform("dropout", 0, 0.5),
    "lr": hp.loguniform("lr", np.log(1e-4), np.log(5e-3)),
    "decaimiento": hp.loguniform("decaimiento", np.log(1e-6), np.log(1e-1)),
    "beta": hp.uniform("beta", 0, 0.9),
    "suavizado": hp.uniform("suavizado", 0, 0.1),
    "lote": hp.choice("lote", [256, 1024]),
}


def entrenar(h, ent, val, n_clases):
    """Conserva los pesos de la epoca con mejor macro-F1 en validacion."""
    (x, y, w), (xv, yv, wv) = ent, val
    torch.manual_seed(SEMILLA)
    rng = np.random.default_rng(SEMILLA)
    red = Red(n_clases, x.shape[1], h["oculta"], h["capas"], h["dropout"]).to(DISP)
    opt = torch.optim.AdamW(red.parameters(), lr=h["lr"], weight_decay=h["decaimiento"])
    clase = torch.from_numpy(pesos_clase(y, w, n_clases, h["beta"])).to(DISP)
    yt, wt = torch.from_numpy(y).to(DISP), torch.from_numpy(w / w.mean()).to(DISP)
    mejor, estado, sin_mejora = None, None, 0
    for epoca in range(CFG["red"]["epocas"]):
        red.train()
        for i in np.array_split(rng.permutation(len(y)), len(y) // h["lote"]):
            i = torch.from_numpy(i)
            z, i = red(x[i].to(DISP).float()), i.to(DISP)
            p = F.cross_entropy(z, yt[i], weight=clase, reduction="none", label_smoothing=h["suavizado"])
            opt.zero_grad()
            (p * wt[i]).mean().backward()
            opt.step()
        m = resumen(yv, logits(red, xv), wv)
        if mejor is None or m["macro_f1"] > mejor["macro_f1"]:
            mejor, sin_mejora = {**m, "epoca": epoca + 1}, 0
            estado = {n: t.clone() for n, t in red.state_dict().items()}
        elif (sin_mejora := sin_mejora + 1) >= CFG["red"]["paciencia"]:
            break
    red.load_state_dict(estado)
    return red.eval(), mejor


@torch.inference_mode()
def logits(red, x):
    red.eval()
    return torch.cat([red(b.to(DISP).float()).cpu() for b in x.split(8192)]).numpy()


def main():
    destino, cod = MODELOS / "red", clases()
    # En media precision, como estan guardados: con todos los nombres son 5 GB en lugar de 10.
    partes = [(torch.from_numpy(np.load(MUESTRAS / "vectores" / f"{p}.npy")), cargar(p))
              for p in ("entrenamiento", "validacion", "prueba")]
    LOGITS.mkdir(parents=True, exist_ok=True)
    for k in NIVELES:
        n = len(cod[k])
        ent, val, pru = ((v, d.y[k], d.peso) for v, d in partes)
        sub = np.arange(min(40000, len(ent[1])))
        chico = (ent[0][sub], ent[1][sub], ent[2][sub])
        print(f"nivel {k}: {n} clases", flush=True)
        h = buscar(lambda h: entrenar(h, chico, val, n)[1], ESPACIO, CFG["red"]["pruebas"],
                   destino / f"busqueda_{k}.json")
        red, m = entrenar(h, ent, val, n)
        print(f"final nivel {k}: {m}", flush=True)
        torch.save({a: t.cpu() for a, t in red.state_dict().items()}, destino / f"modelo_{k}.pt")
        (destino / f"hiperparametros_{k}.json").write_text(
            json.dumps({**h, "epoca": m["epoca"], "clases": cod[k]}, indent=1), encoding="utf-8")
        for p, d in (("validacion", val), ("prueba", pru)):
            np.save(LOGITS / f"qwen_{p}_{k}.npy", logits(red, d[0]).astype(np.float16))


if __name__ == "__main__":
    main()
