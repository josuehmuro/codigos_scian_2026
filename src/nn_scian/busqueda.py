import json

import numpy as np
from hyperopt import STATUS_OK, Trials, fmin, space_eval, tpe

from nn_scian.configuracion import SEMILLA


def buscar(objetivo, espacio, pruebas, destino):
    """Minimiza con TPE y guarda todas las pruebas en `destino`; devuelve los mejores hiperparametros."""
    historial = []

    def evaluar(hp):
        hp = {a: (v.item() if isinstance(v, np.generic) else v) for a, v in hp.items()}
        metricas = objetivo(hp)
        historial.append({"hiperparametros": hp, **metricas})
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(json.dumps(historial, indent=1), encoding="utf-8")
        print(f"{len(historial)}/{pruebas} macro-F1 {metricas['macro_f1']:.4f} {hp}", flush=True)
        return {"loss": -metricas["macro_f1"], "status": STATUS_OK}

    mejor = fmin(evaluar, espacio, algo=tpe.suggest, max_evals=pruebas, trials=Trials(),
                 rstate=np.random.default_rng(SEMILLA), show_progressbar=False)
    return space_eval(espacio, mejor)
