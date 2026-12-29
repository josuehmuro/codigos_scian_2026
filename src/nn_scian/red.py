import torch
from torch import nn


class Red(nn.Module):
    """Perceptron multicapa sobre el vector (normalizado) de Qwen; una red por nivel del SCIAN."""

    def __init__(self, n_clases, entrada=1024, oculta=512, capas=1, dropout=0.2):
        super().__init__()
        bloques, d = [nn.LayerNorm(entrada)], entrada
        for _ in range(capas):
            bloques += [nn.Linear(d, oculta), nn.GELU(), nn.Dropout(dropout)]
            d = oculta
        self.capas = nn.Sequential(*bloques, nn.Linear(d, n_clases))

    def forward(self, v):
        return self.capas(torch.nn.functional.normalize(v, dim=-1))
