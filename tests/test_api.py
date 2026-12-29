import importlib
import json

import pytest
import torch
from fastapi.testclient import TestClient

from nn_scian import configuracion
from nn_scian.ngramas import NGramas

CLASES = {"1": ["4", "7", "8"], "2": ["46", "72", "81"], "3": ["461", "722", "811", "812"]}


@pytest.fixture(scope="module")
def cliente(tmp_path_factory):
    modelos = tmp_path_factory.mktemp("modelos")
    (modelos / "ngramas").mkdir()
    torch.manual_seed(0)
    torch.save(NGramas(4, [3, 3, 4]).half().state_dict(), modelos / "ngramas" / "modelo.pt")
    (modelos / "ngramas" / "hiperparametros.json").write_text(json.dumps({"dim": 4, "clases": CLASES}))
    (modelos / "seleccion.json").write_text(json.dumps({"1": "qwen", "2": "ngramas", "3": "ngramas"}))
    original, configuracion.MODELOS = configuracion.MODELOS, modelos
    from nn_scian import api, inferencia
    importlib.reload(inferencia)
    importlib.reload(api)
    with TestClient(api.app) as c:
        yield c
    configuracion.MODELOS = original


def test_salud_usa_lo_disponible(cliente):
    d = cliente.get("/salud").json()
    assert d == {"estado": "ok", "modelos": ["ngramas"], "seleccion": {"1": "ngramas", "2": "ngramas", "3": "ngramas"}}


@pytest.mark.parametrize("k", [1, 2, 3])
def test_tres_mayores_en_orden(cliente, k):
    r = cliente.post("/predecir", json={"nombres": ["Taquería El Primo", "Taller"], "digitos": k})
    assert r.status_code == 200
    for f in r.json()["resultados"]:
        p = f["predicciones"]
        assert len(p) == 3 and all(x["codigo"] in CLASES[str(k)] and x["titulo"] for x in p)
        assert [x["logit"] for x in p] == sorted((x["logit"] for x in p), reverse=True)
        assert 0 < sum(x["probabilidad"] for x in p) <= 1.001


def test_nombre_sin_texto(cliente):
    r = cliente.post("/predecir", json={"nombres": ["SIN NOMBRE", "TIENDA"]}).json()["resultados"]
    assert r[0]["predicciones"] == [] and len(r[1]["predicciones"]) == 3


@pytest.mark.parametrize("cuerpo, codigo", [
    ({"nombres": []}, 422), ({"nombres": ["A"], "digitos": 4}, 422), ({"nombres": ["A" * 301]}, 422),
    ({"nombres": ["A"], "modelo": "beto"}, 503)])
def test_errores(cliente, cuerpo, codigo):
    assert cliente.post("/predecir", json=cuerpo).status_code == codigo
