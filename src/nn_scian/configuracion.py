import os
from pathlib import Path

import yaml

RAIZ = Path(os.getenv("NN_SCIAN_RAIZ", Path(__file__).resolve().parents[2]))
CFG = yaml.safe_load((RAIZ / "config" / "config.yaml").read_text(encoding="utf-8"))

SEMILLA = CFG["semilla"]
CRUDO = RAIZ / "data" / "crudo" / f"denue_{CFG['denue']['corte']}"
PROCESADO = RAIZ / "data" / "procesado"
MODELOS = Path(os.getenv("NN_SCIAN_MODELOS", RAIZ / "models"))
MUESTRAS = PROCESADO
LOGITS = LOGITS_EN_USO = MODELOS / "logits"

# Corrida de Qwen y BETO con mas nombres (ejecutar.py ampliar): se guarda aparte, sin tocar los modelos en uso.
NOMBRES = os.getenv("NN_SCIAN_NOMBRES", "")
if NOMBRES:
    MODELOS, MUESTRAS = MODELOS / f"ampliado_{NOMBRES}", PROCESADO / f"ampliado_{NOMBRES}"
    LOGITS = MODELOS / "logits"
    total = 10 ** 9 if NOMBRES == "todos" else int(NOMBRES)
    CFG["muestra"]["entrenamiento"]["total"] = CFG["qwen"]["nombres"] = total
    CFG["qwen"]["lote"] = CFG["beto"]["lote"] = CFG["ampliado"]["lote"]

NIVELES = (1, 2, 3)
