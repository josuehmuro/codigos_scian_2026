import numpy as np
import torch
import torch.nn.functional as F

from nn_scian.configuracion import NIVELES, PROCESADO
from nn_scian.datos import pesos_clase
from nn_scian.ngramas import NGramas, juntar


class Entrenador:
    def __init__(self, base, lote):
        self.b, self.lote = base, lote
        self.indices = np.load(PROCESADO / "rasgos_indices.npy", mmap_mode="r")
        self.inicios = np.load(PROCESADO / "rasgos_inicios.npy")
        self.n_clases = [len(base.clases[k]) for k in NIVELES]

    def _lote(self, filas):
        return juntar(self.indices, self.inicios, self.b.fila[filas])

    def entrenar(self, filas, hp, semilla, factor=None, avisar=None):
        torch.manual_seed(semilla)
        rng = np.random.default_rng(semilla)
        peso = self.b.peso[filas] * (1 if factor is None else factor)
        peso = (peso / peso.mean()).astype(np.float32)
        modelo = NGramas(hp["dim"], self.n_clases, hp["dropout"])
        densos = [p for n, p in modelo.named_parameters() if not n.startswith("emb.")]
        opt = [torch.optim.SparseAdam([modelo.emb.weight], lr=hp["lr"]), torch.optim.Adam(densos, lr=hp["lr"])]
        pesos = [torch.from_numpy(pesos_clase(self.b.y[k][filas], peso, n, hp["beta"]))
                 for k, n in zip(NIVELES, self.n_clases)]
        pasos = hp["epocas"] * (len(filas) // self.lote)
        paso = 0
        modelo.train()
        for epoca in range(hp["epocas"]):
            orden = rng.permutation(len(filas))
            for i in range(len(filas) // self.lote):
                g = orden[i * self.lote:(i + 1) * self.lote]
                f, w_lote = filas[g], torch.from_numpy(peso[g])
                salidas = modelo(*self._lote(f))
                perdida = 0
                for k, z, w in zip(NIVELES, salidas, pesos):
                    y = torch.from_numpy(self.b.y[k][f])
                    p = F.cross_entropy(z, y, weight=w, reduction="none", label_smoothing=hp["suavizado"])
                    perdida = perdida + (p * w_lote).mean()
                for o in opt:
                    o.param_groups[0]["lr"] = hp["lr"] * (1 - paso / pasos)
                    o.zero_grad()
                perdida.backward()
                for o in opt:
                    o.step()
                paso += 1
            if avisar:
                avisar(epoca + 1, float(perdida.detach()))
        return modelo.eval()

    @torch.inference_mode()
    def logits(self, modelo, filas, lote=16384):
        partes = [[z.numpy() for z in modelo(*self._lote(filas[i:i + lote]))] for i in range(0, len(filas), lote)]
        return {k: np.concatenate([p[j] for p in partes]) for j, k in enumerate(NIVELES)}
