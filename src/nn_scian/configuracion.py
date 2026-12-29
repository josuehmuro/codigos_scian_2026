import os
from pathlib import Path

import yaml

RAIZ = Path(os.getenv("NN_SCIAN_RAIZ", Path(__file__).resolve().parents[2]))
CFG = yaml.safe_load((RAIZ / "config" / "config.yaml").read_text(encoding="utf-8"))

SEMILLA = CFG["semilla"]
CRUDO = RAIZ / "data" / "crudo" / f"denue_{CFG['denue']['corte']}"
PROCESADO = RAIZ / "data" / "procesado"
MODELOS = Path(os.getenv("NN_SCIAN_MODELOS", RAIZ / "models"))
LOGITS = MODELOS / "logits"

NIVELES = (1, 2, 3)
