import json
import threading

import numpy as np
import torch

from nn_scian.codificador import Codificador, a_tensor, dispositivo, lotes
from nn_scian.configuracion import MODELOS, NIVELES, RAIZ
from nn_scian.ngramas import NGramas, rasgos
from nn_scian.red import Red
from nn_scian.texto import normalizar


def _json(ruta):
    return json.loads(ruta.read_text(encoding="utf-8"))


class _NGramas:
    def __init__(self, carpeta):
        h = _json(carpeta / "hiperparametros.json")
        self.clases = {k: h["clases"][str(k)] for k in NIVELES}
        self.red = NGramas(h["dim"], [len(self.clases[k]) for k in NIVELES])
        self.red.load_state_dict(torch.load(carpeta / "modelo.pt", weights_only=True))
        self.red.eval()

    def logits(self, nombres, k):
        indices, inicios = rasgos(nombres)
        z = self.red(torch.from_numpy(indices.astype(np.int64)), torch.from_numpy(inicios[:-1]))
        return z[k - 1].numpy()


class _Transformador:
    """BETO con sus salidas lineales, o Qwen ajustado con una red por nivel."""

    def __init__(self, carpeta, red=None):
        self.disp = dispositivo()
        if red:
            self.clases, self.salidas = {}, {}
            for k in NIVELES:
                h = _json(red / f"hiperparametros_{k}.json")
                self.clases[k] = h["clases"]
                self.salidas[k] = Red(len(h["clases"]), oculta=h["oculta"], capas=h["capas"], dropout=h["dropout"])
                self.salidas[k].load_state_dict(torch.load(red / f"modelo_{k}.pt", weights_only=True))
                self.salidas[k].eval()
            self.m = Codificador(carpeta, [], self.disp)
        else:
            c = _json(carpeta / "ajuste.json")["clases"]
            self.clases = {k: c[str(k)] for k in NIVELES}
            self.m = Codificador(carpeta, [len(self.clases[k]) for k in NIVELES], self.disp)
            self.m.salidas.load_state_dict(torch.load(carpeta / "salidas.pt", weights_only=True, map_location="cpu"))
            self.salidas = {k: self.m.salidas[k - 1] for k in NIVELES}
        self.m.eval()

    def logits(self, nombres, k):
        tokens = self.m.tokenizar(nombres)
        z = np.empty((len(nombres), len(self.clases[k])), np.float32)
        for g in lotes(tokens, 32):
            v = self.m.vector(a_tensor(tokens, g, self.disp))
            z[g] = self.salidas[k](v.cpu() if isinstance(self.salidas[k], Red) else v).cpu().numpy()
        return z


CARGA = {
    "ngramas": (("ngramas/modelo.pt",), lambda: _NGramas(MODELOS / "ngramas")),
    "beto": (("beto/model.safetensors", "beto/salidas.pt"), lambda: _Transformador(MODELOS / "beto")),
    "qwen": (("qwen_ajustado/model.safetensors", "red/modelo_1.pt", "red/modelo_2.pt", "red/modelo_3.pt"),
             lambda: _Transformador(MODELOS / "qwen_ajustado", MODELOS / "red")),
}


class Clasificador:
    def __init__(self):
        self.nombres_scian = _json(RAIZ / "data" / "scian.json")
        ruta = MODELOS / "seleccion.json"
        self.seleccion = {int(k): v for k, v in _json(ruta).items()} if ruta.exists() else {}
        self._cargados, self._candado = {}, threading.Lock()

    def disponibles(self):
        return [m for m, (archivos, _) in CARGA.items() if all((MODELOS / a).exists() for a in archivos)]

    def elegir(self, k):
        """El mejor modelo del nivel segun validacion; si no esta en disco, el primero disponible."""
        disponibles = self.disponibles()
        return self.seleccion[k] if self.seleccion.get(k) in disponibles else next(iter(disponibles), None)

    def modelo(self, nombre):
        with self._candado:
            if nombre not in self._cargados:
                self._cargados[nombre] = CARGA[nombre][1]()
            return self._cargados[nombre]

    @torch.inference_mode()
    def predecir(self, nombres, k, modelo, top=3):
        """Los `top` codigos con mayor logit de cada nombre, con su probabilidad (softmax sobre todo el nivel)."""
        limpios = [normalizar(n) for n in nombres]
        con_texto = [i for i, s in enumerate(limpios) if s]
        m = self.modelo(modelo)
        salida = [{"nombre": n, "normalizado": s, "predicciones": []} for n, s in zip(nombres, limpios)]
        if con_texto:
            z = m.logits([limpios[i] for i in con_texto], k)
            p = np.exp(z - z.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            for fila, i in enumerate(con_texto):
                salida[i]["predicciones"] = [
                    {"codigo": m.clases[k][j], "titulo": self.nombres_scian[str(k)].get(m.clases[k][j], ""),
                     "logit": round(float(z[fila, j]), 4), "probabilidad": round(float(p[fila, j]), 4)}
                    for j in np.argsort(-z[fila])[:top]]
        return salida
