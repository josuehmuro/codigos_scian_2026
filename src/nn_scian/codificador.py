"""Codificador de texto (Qwen o BETO) con una salida lineal por nivel del SCIAN."""
import os

# Sin esto, transformers baja y ejecuta codigo compilado de terceros desde Hugging Face.
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("SYCL_CACHE_PERSISTENT", "1")

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer

MAX_TOKENS = 24


def dispositivo():
    if torch.cuda.is_available():
        return "cuda"
    return "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"


class Codificador(nn.Module):
    def __init__(self, ruta, n_clases, disp="cpu", dtype=torch.float32):
        super().__init__()
        self.tokenizador = AutoTokenizer.from_pretrained(ruta)
        # Directo al dispositivo: con .to() la copia en RAM no se libera en la GPU integrada.
        self.base = AutoModel.from_pretrained(ruta, dtype=dtype, device_map={"": disp})
        self.causal = self.base.config.model_type.startswith("qwen")
        self.salidas = nn.ModuleList([nn.Linear(self.base.config.hidden_size, n) for n in n_clases]).to(disp)

    def tokenizar(self, nombres):
        tokens = []
        for i in range(0, len(nombres), 50000):  # por partes: con millones de nombres no cabe en memoria
            tokens += self.tokenizador([n.lower() for n in nombres[i:i + 50000]], truncation=True,
                                       max_length=MAX_TOKENS)["input_ids"]
        return tokens

    def vector(self, ids):
        # Lotes del mismo largo: sin relleno no hace falta mascara. Qwen resume en el ultimo token, BETO en [CLS].
        h = self.base(input_ids=ids).last_hidden_state
        return (h[:, -1] if self.causal else h[:, 0]).float()

    def forward(self, ids):
        v = self.vector(ids)
        return [s(v) for s in self.salidas]


def lotes(tokens, tam, rng=None):
    """Indices agrupados por largo exacto, hasta `tam` nombres de 8 tokens por lote; con `rng`, en orden aleatorio."""
    largo = np.array([len(t) for t in tokens])
    orden = rng.permutation(len(tokens)) if rng else np.arange(len(tokens))
    grupos = []
    for n in np.unique(largo):
        g = orden[largo[orden] == n]
        paso = max(1, tam * 8 // max(n, 8))
        grupos += [g[i:i + paso] for i in range(0, len(g), paso)]
    return [grupos[i] for i in rng.permutation(len(grupos))] if rng else grupos


def a_tensor(tokens, indices, disp):
    return torch.tensor([tokens[i] for i in indices], dtype=torch.long).to(disp)


def ajustar(modelo, tokens, ys, peso, pesos_clases, disp, epocas, lote, lr, lr_salidas, semilla, avisar=None,
            punto=None, cada=1000):
    """Con `punto`, guarda el avance en ese archivo cada `cada` pasos; si ya existe, continua desde ahi."""
    rng = np.random.default_rng(semilla)
    modelo.train()
    base = [p for p in modelo.base.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": base, "lr": lr}, {"params": modelo.salidas.parameters(), "lr": lr_salidas}],
                            weight_decay=0.01)
    plan = [g for _ in range(epocas) for g in lotes(tokens, lote, rng)]
    calienta = max(1, len(plan) // 20)
    agenda = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / calienta, max(0.0, (len(plan) - i) / max(1, len(plan) - calienta))))
    wc = [torch.from_numpy(w).to(disp) for w in pesos_clases]
    ajustables = [p for grupo in opt.param_groups for p in grupo["params"]]
    media = disp == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    hechos, inicio = 0, 0
    if punto and punto.exists():
        e = torch.load(punto, map_location="cpu", weights_only=True)
        inicio = e["paso"]
        with torch.no_grad():
            for p, q in zip(ajustables, e["pesos"], strict=True):
                p.copy_(q)
        opt.load_state_dict(e["opt"])
        agenda.load_state_dict(e["agenda"])
        print(f"continua en el paso {inicio}/{len(plan)}", flush=True)
    for i, g in enumerate(plan[inicio:], inicio):
        w = torch.from_numpy(peso[g]).to(disp)
        perdida = 0
        with torch.autocast(disp, torch.bfloat16, enabled=media):
            salidas = modelo(a_tensor(tokens, g, disp))
        for z, y, c in zip(salidas, ys, wc):
            yy = torch.from_numpy(y[g]).to(disp)
            perdida = perdida + (F.cross_entropy(z.float(), yy, weight=c, reduction="none") * w).sum() / lote
        opt.zero_grad()
        perdida.backward()
        nn.utils.clip_grad_norm_(base, 1.0)
        opt.step()
        agenda.step()
        hechos += len(g)
        if disp == "xpu" and i % 20 == 0:
            torch.xpu.empty_cache()  # comparte la RAM: lo que retiene cada largo de lote le falta al sistema
        if avisar and (i + 1) % 25 == 0:
            avisar(i + 1, len(plan), hechos, float(perdida.detach()) * lote / len(g))
        if punto and (i + 1) % cada == 0:
            nuevo = punto.with_suffix(".tmp")
            torch.save({"paso": i + 1, "pesos": [p.detach().cpu() for p in ajustables], "opt": opt.state_dict(),
                        "agenda": agenda.state_dict()}, nuevo)
            nuevo.replace(punto)
    return modelo.eval()


@torch.inference_mode()
def aplicar(funcion, tokens, disp, lote=128, avisar=None):
    """Aplica `funcion` por lotes y regresa los resultados en el orden original."""
    salida = None
    grupos = lotes(tokens, lote)
    for i, g in enumerate(grupos):
        r = funcion(a_tensor(tokens, g, disp))
        r = [t.float().cpu().numpy() for t in (r if isinstance(r, list) else [r])]
        if salida is None:
            salida = [np.empty((len(tokens), t.shape[1]), np.float32) for t in r]
        for s, t in zip(salida, r):
            s[g] = t
        if avisar and (i + 1) % 50 == 0:
            avisar(i + 1, len(grupos))
    return salida
