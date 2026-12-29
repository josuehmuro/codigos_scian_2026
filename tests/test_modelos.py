import numpy as np
import torch

from nn_scian.codificador import lotes
from nn_scian.metricas import resumen
from nn_scian.muestras import _cuotas
from nn_scian.ngramas import NGramas, juntar, rasgos


def test_juntar_equivale_a_calcular_de_nuevo():
    nombres = ["TAQUERIA EL PRIMO", "X", "FARMACIA SAN JOSE"]
    indices, inicios = rasgos(nombres)
    i, o = juntar(indices, inicios, np.array([2, 0]))
    j, p = rasgos([nombres[2], nombres[0]])
    assert (i.numpy() == j).all() and (o.numpy() == p[:-1]).all()


def test_ngramas_una_salida_por_nivel():
    indices, inicios = rasgos(["TAQUERIA", "HOTEL"])
    m = NGramas(4, [9, 23, 88])
    z = m(torch.from_numpy(indices.astype(np.int64)), torch.from_numpy(inicios[:-1]))
    assert [tuple(t.shape) for t in z] == [(2, 9), (2, 23), (2, 88)]


def test_lotes_mismo_largo_y_completos():
    tokens = [[1] * n for n in (3, 5, 3, 3, 5)]
    g = lotes(tokens, 2, np.random.default_rng(0))
    assert all(len({len(tokens[i]) for i in b}) == 1 for b in g)
    assert sorted(np.concatenate(g)) == list(range(5))


def test_cuotas_respetan_minimo_y_disponible():
    tam = np.array([5, 100, 10000])
    q = _cuotas(tam, 1000, 50, 0.5)
    assert q[0] == 5 and q[1] >= 50 and (q <= tam).all() and abs(q.sum() - 1000) <= 3


def test_metricas_ignoran_codigos_excluidos():
    y = np.array([0, 1, -100])
    z = np.array([[2.0, 0, 0, 0], [0, 2.0, 0, 0], [0, 0, 2.0, 0]])
    m = resumen(y, z, np.ones(3))
    assert m["exactitud"] == 1 and m["macro_f1"] == 1 and m["top3"] == 1
