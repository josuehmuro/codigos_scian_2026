import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ejecutar

LOGITS = [f"logits/{m}_{p}_{k}.npy" for m in ("beto", "qwen") for p in ("validacion", "prueba") for k in (1, 2, 3)]


def llenar(carpeta, texto):
    for r in ("beto/salidas.pt", "qwen_ajustado/ajuste.json", "red/modelo_1.pt", *LOGITS):
        (carpeta / r).parent.mkdir(parents=True, exist_ok=True)
        (carpeta / r).write_text(texto)


@pytest.fixture
def modelos(tmp_path, monkeypatch):
    monkeypatch.setattr(ejecutar, "RAIZ", tmp_path)
    m = tmp_path / "models"
    llenar(m, "viejo")
    (m / "logits" / "ngramas_prueba_1.npy").write_text("ngramas")
    llenar(m / "ampliado_9", "grande")
    (m / "ampliado_9" / "metricas.json").write_text("{}")
    return m


def test_usar_cambia_los_modelos_y_guarda_los_anteriores(modelos):
    (modelos / "ampliado_9" / "beto" / "salidas.pt").chmod(0o600)
    ejecutar.usar("9")
    for r in ("beto/salidas.pt", "red/modelo_1.pt", *LOGITS):
        assert [(modelos / c / r).read_text() for c in ("", "anterior", "ampliado_9")] == ["grande", "viejo", "grande"]
    assert (modelos / "logits" / "ngramas_prueba_1.npy").read_text() == "ngramas" and not (modelos / "nuevo").exists()
    assert (modelos / "beto" / "salidas.pt").stat().st_mode & 0o444 == 0o444
    with pytest.raises(SystemExit, match="Ya existe"):
        ejecutar.usar("9")


def test_usar_no_toca_nada_si_la_corrida_esta_incompleta(modelos):
    (modelos / "ampliado_9" / LOGITS[-1]).unlink()
    with pytest.raises(SystemExit, match="no esta completa"):
        ejecutar.usar("9")
    assert (modelos / "beto" / "salidas.pt").read_text() == "viejo" and not (modelos / "anterior").exists()
