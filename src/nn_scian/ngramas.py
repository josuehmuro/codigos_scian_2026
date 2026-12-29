"""Clasificador lineal de rango bajo sobre n-gramas (estilo fastText), con una salida por nivel del SCIAN."""
import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from torch import nn

CUBETAS = 2 ** 20
_CARACTERES = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4), n_features=CUBETAS, norm=None,
                                alternate_sign=False, lowercase=False, dtype=np.float32)
_PALABRAS = HashingVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=r"\S+", n_features=CUBETAS,
                              norm=None, alternate_sign=False, lowercase=False, dtype=np.float32)


def rasgos(nombres):
    """(indices, inicios) de los n-gramas de cada nombre normalizado, en formato EmbeddingBag."""
    a, b = _CARACTERES.transform(nombres), _PALABRAS.transform(nombres)
    largo = np.diff(a.indptr) + np.diff(b.indptr)
    inicios = np.concatenate([[0], np.cumsum(largo)]).astype(np.int64)
    indices = np.empty(inicios[-1], np.int32)
    for m, corrimiento in ((a, inicios[:-1]), (b, inicios[:-1] + np.diff(a.indptr))):
        pos = np.arange(m.nnz) + np.repeat(corrimiento - m.indptr[:-1], np.diff(m.indptr))
        indices[pos] = m.indices
    return indices, inicios


def juntar(indices, inicios, filas):
    """Rasgos de un lote de filas a partir de los arreglos completos."""
    ini, largo = inicios[filas], inicios[filas + 1] - inicios[filas]
    fin = np.cumsum(largo)
    pos = np.arange(fin[-1]) + np.repeat(ini - (fin - largo), largo)
    return torch.from_numpy(indices[pos].astype(np.int64)), torch.from_numpy(fin - largo)


class NGramas(nn.Module):
    def __init__(self, dim, n_clases, dropout=0.0):
        super().__init__()
        self.emb = nn.EmbeddingBag(CUBETAS, dim, mode="mean", sparse=True)
        nn.init.uniform_(self.emb.weight, -1 / dim, 1 / dim)
        self.dropout = nn.Dropout(dropout)
        self.salidas = nn.ModuleList([nn.Linear(dim, n) for n in n_clases])

    def forward(self, indices, inicios):
        h = self.dropout(self.emb(indices, inicios))
        return [s(h) for s in self.salidas]
