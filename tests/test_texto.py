import pytest

from nn_scian.texto import normalizar, reparar


@pytest.mark.parametrize("crudo, esperado", [
    ("Peluquería  «Ñoño»", "PELUQUERIA ÑOÑO"),
    ("TIENDA DE ABARROTES SIN NOMBRE", "TIENDA DE ABARROTES"),
    ("SIN. NOMBRE", ""),
    ("H&M, S.A. DE C.V.", "H&M S A DE C V"),
    ("PINGÜINO", "PINGUINO"),
    ("...", ""),
])
def test_normalizar(crudo, esperado):
    assert normalizar(crudo) == esperado


def test_normalizar_es_idempotente():
    s = normalizar("Año Nuevo S/N, sin nombre")
    assert normalizar(s) == s


def test_reparar_utf8_leido_como_latin1():
    assert reparar("Ã\x81LAMO") == "ÁLAMO"
    assert reparar("SÃO PAULO") == "SÃO PAULO"
