import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from nn_scian.configuracion import NIVELES
from nn_scian.inferencia import Clasificador

clasificador = Clasificador()


@asynccontextmanager
async def vida(_):
    if os.getenv("PRECARGAR", "1") == "1":
        for m in {clasificador.elegir(k) for k in NIVELES} - {None}:
            clasificador.modelo(m)
    yield


app = FastAPI(title="nn_scian", lifespan=vida)


class Consulta(BaseModel):
    nombres: list[str] = Field(min_length=1, max_length=100)
    digitos: Literal[1, 2, 3] = 3
    modelo: Literal["auto", "ngramas", "beto", "qwen"] = "auto"


@app.get("/salud")
def salud():
    disponibles = clasificador.disponibles()
    return {"estado": "ok" if disponibles else "sin_modelos", "modelos": disponibles,
            "seleccion": {k: clasificador.elegir(k) for k in NIVELES}}


@app.post("/predecir")
def predecir(c: Consulta):
    modelo = clasificador.elegir(c.digitos) if c.modelo == "auto" else c.modelo
    if modelo not in clasificador.disponibles():
        raise HTTPException(503, f"El modelo {modelo or ''} no está en models/.")
    if any(len(n) > 300 for n in c.nombres):
        raise HTTPException(422, "Cada nombre admite hasta 300 caracteres.")
    return {"digitos": c.digitos, "modelo": modelo,
            "resultados": clasificador.predecir(c.nombres, c.digitos, modelo)}
