"""Ajuste fino (LoRA) de Qwen3-Embedding-0.6B con las tres salidas del SCIAN; guarda los pesos ya fusionados."""
import json
import time

import torch
from peft import LoraConfig, get_peft_model

from nn_scian.codificador import Codificador, ajustar, aplicar, dispositivo
from nn_scian.configuracion import CFG, MODELOS, NIVELES, NOMBRES, SEMILLA
from nn_scian.datos import pesos_clase
from nn_scian.metricas import resumen
from nn_scian.muestras import cargar, clases


def main():
    cfg, destino = CFG["qwen"], MODELOS / "qwen_ajustado"
    if NOMBRES and (destino / "ajuste.json").exists():
        return print("Qwen ya esta entrenado")
    d, cod = cargar("entrenamiento", cfg["nombres"]), clases()
    peso = d.peso / d.peso.mean()
    n_clases = [len(cod[k]) for k in NIVELES]
    ys = [d.y[k] for k in NIVELES]

    torch.manual_seed(SEMILLA)
    disp = dispositivo()
    m = Codificador(cfg["modelo"], n_clases, disp)
    n = len(m.base.layers)
    capas = "|".join(str(i) for i in range(n - cfg["capas"], n))
    m.base = get_peft_model(m.base, LoraConfig(
        r=cfg["rango"], lora_alpha=2 * cfg["rango"],
        target_modules=rf"layers\.({capas})\.self_attn\.[qkvo]_proj"))
    destino.mkdir(parents=True, exist_ok=True)
    punto = destino / "punto.pt" if NOMBRES else None
    inicio = time.time()

    def avisar(paso, pasos, hechos, perdida):
        print(f"{paso}/{pasos} perdida {perdida:.3f} {hechos / (time.time() - inicio):.0f} nombres/s", flush=True)

    ajustar(m, m.tokenizar(d.nombres), ys, peso,
            [pesos_clase(y, peso, c, cfg["beta"]) for y, c in zip(ys, n_clases)], disp, cfg["epocas"], cfg["lote"],
            cfg["lr"], cfg["lr_salidas"], SEMILLA, avisar, punto, CFG["ampliado"]["punto_cada"])

    minutos = round((time.time() - inicio) / 60, 1)

    val = cargar("validacion", 4000)
    revision = {k: resumen(val.y[k], z, val.peso)
                for k, z in zip(NIVELES, aplicar(m, m.tokenizar(val.nombres), disp))}
    print("validacion con salidas lineales:", {k: round(r["macro_f1"], 3) for k, r in revision.items()}, flush=True)

    m.base.save_pretrained(destino / "lora")  # pocos MB: resguardo por si falla el guardado completo
    m.base.merge_and_unload().half().save_pretrained(destino)
    (destino / "model.safetensors").chmod(0o644)  # safetensors solo deja leerlo a quien lo creo; la API de Docker corre con otro usuario
    m.tokenizador.save_pretrained(destino)
    (destino / "ajuste.json").write_text(json.dumps(
        {**cfg, "nombres": len(d.nombres), "minutos": minutos, "dispositivo": disp,
         "validacion_salidas_lineales": revision},
        indent=1), encoding="utf-8")
    if punto:
        punto.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
