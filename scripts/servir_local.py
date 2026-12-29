"""Pagina y API sin Docker: uv run python scripts/servir_local.py [puerto]"""
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from nn_scian.api import app as api

app = FastAPI()


@app.get("/datos/entorno.json")
def entorno():
    return {"api": True}


app.mount("/api", api)
app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[1] / "frontend", html=True))

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=int(sys.argv[1]) if len(sys.argv) > 1 else 6051, log_level="warning")
