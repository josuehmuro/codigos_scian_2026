# nn_scian

Clasifica negocios del DENUE en el SCIAN (1, 2 y 3 dígitos) a partir de su nombre. Compara n-gramas, BETO y Qwen3-Embedding-0.6B ajustado con una red en PyTorch.

## Usar el clasificador

Requiere [Docker](https://docs.docker.com/get-started/get-docker/) encendido y git; no necesita GPU ni las bases.

```bash
git clone https://github.com/josuehmuro/codigos_scian_2026.git nn_scian
cd nn_scian
curl -fL -o models/ngramas/modelo.pt https://github.com/josuehmuro/codigos_scian_2026/releases/download/ngramas-1/modelo.pt
docker compose -f deployment/docker-compose.yml up -d --build --wait
```

Abrir http://localhost:6050. En PowerShell, usar `curl.exe` en lugar de `curl`. Para detenerlo: `docker compose -f deployment/docker-compose.yml down`.

La descarga (256 MB) trae los n-gramas, el modelo elegido. BETO y Qwen se entrenan o se copian a `models/`.

## Entrenar y reproducir

Requiere [uv](https://docs.astral.sh/uv/) (`pip install uv`). Funciona igual en Linux y Windows; instala PyTorch para NVIDIA, Intel o CPU según el equipo (`--equipo` para forzarlo).

```bash
uv run --no-project scripts/ejecutar.py datos       # reconstruye las bases de data/
uv run --no-project scripts/ejecutar.py modelos     # hiperparámetros y entrenamiento
uv run --no-project scripts/ejecutar.py resultados  # comparación, datos de la página y reporte
uv run --no-project scripts/ejecutar.py todo        # las tres anteriores
uv run --no-project scripts/ejecutar.py pagina      # página y API en http://localhost:6051
uv run --no-project scripts/ejecutar.py pruebas
```

`--desde N` y `--hasta N` limitan los pasos de `pipelines/`:

| Acción | Paso | Resultado |
|---|---|---|
| `datos` | `p01_descargar` | `data/crudo/`: zip originales y `manifiesto.json` (URL, fecha, sha256) |
| | `p02_construir_base` | `data/procesado/denue.parquet` y `entrenamiento.parquet` |
| | `p03_rasgos` | n-gramas y muestras de `data/procesado/` |
| `modelos` | `p04_ngramas` | `models/ngramas/` |
| | `p05_qwen`, `p06_vectores`, `p07_red` | `models/qwen_ajustado/`, `models/red/` |
| | `p08_beto` | `models/beto/` |
| `resultados` | `p09_evaluar` | `models/metricas.json`, `models/seleccion.json` |
| | `p10_resultados` | `frontend/datos/resultados.json` |
| | `p11_reporte` | figuras y tablas de `assets/reporte/`, y el PDF si hay `latexmk` |

Muestras, hiperparámetros y corte del DENUE: `config/config.yaml`.

### Qwen y BETO con más nombres

```bash
uv run --no-project scripts/ejecutar.py ampliar --nombres 500000   # o: --nombres todos
```

Para una GPU NVIDIA. Entrena Qwen y BETO, y los compara con los modelos en uso sin tocarlos. Si se interrumpe, la misma orden continúa donde iba. Para empezar de cero, borrar las carpetas `ampliado_N` de `models/` y `data/procesado/`. Lote y puntos de control: `ampliado` en `config/config.yaml`. Después, `resultados --desde 10` agrega las corridas terminadas a la página y al reporte.

```bash
uv run --no-project scripts/ejecutar.py usar --nombres 1000000
```

Pone en `models/` los Qwen y BETO de esa corrida, rehace los resultados y guarda los que estaban en `models/anterior/`. Con Docker, después: `docker compose -f deployment/docker-compose.yml up -d --build --force-recreate --wait`.

## Copiar a otro equipo

`uv run --no-project scripts/ejecutar.py paquete` genera `nn_scian.zip` con todo menos `.venv` y las bases. En el otro equipo, `datos` las reconstruye y comprueba que sean las que entrenaron los modelos. La página no necesita las bases.

## Página y API con Docker

Usa los modelos que encuentre en `models/`.

```bash
docker compose -f deployment/docker-compose.yml up -d --build --wait
python monitoring/revisar_salud.py
```

Página en http://localhost:6050 (otro puerto: variable `PUERTO`).

```bash
curl -X POST localhost:6050/api/predecir -H "Content-Type: application/json" \
  -d '{"nombres": ["TAQUERIA EL PRIMO"], "digitos": 3, "modelo": "auto"}'
```

`digitos`: 1, 2 o 3. `modelo`: `auto` (el elegido, `resultados.elegido` en `config/config.yaml`), `ngramas`, `beto` o `qwen`.

## GitHub Pages

`.github/workflows/pages.yml` publica `frontend/` (solo resultados) con cada push a `main`. En el repositorio: *Settings → Pages → Source: GitHub Actions*.
