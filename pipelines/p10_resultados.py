"""Resume los resultados en frontend/datos/resultados.json, que alimenta la pagina y el reporte (p11)."""
import json

import duckdb
import numpy as np

from nn_scian.configuracion import CFG, MODELOS, NIVELES, PROCESADO, RAIZ
from nn_scian.datos import Base
from nn_scian.metricas import confusion, por_clase
from nn_scian.muestras import muestra
from p09_evaluar import logits

ENT = f"'{(PROCESADO / 'entrenamiento.parquet').as_posix()}'"
MIN_N = CFG["resultados"]["min_establecimientos"]


def filas(consulta):
    r = duckdb.sql(consulta)
    return [dict(zip(r.columns, f)) for f in r.fetchall()]


def nombres_por_codigo(k):
    grupos = {}
    for f in filas(f"""
            WITH t AS (SELECT nombre, left(d3, {k}) AS codigo, sum(n)::INT AS n FROM {ENT} GROUP BY ALL),
                 u AS (SELECT *, sum(n) OVER (PARTITION BY nombre)::INT AS total FROM t)
            SELECT codigo, nombre, n, round(n / total, 4)::DOUBLE AS certeza FROM u WHERE total >= {MIN_N} AND n > 1
            QUALIFY row_number() OVER (PARTITION BY codigo ORDER BY n DESC, nombre) <= 8 ORDER BY codigo, n DESC, nombre"""):
        grupos.setdefault(f.pop("codigo"), []).append(f)
    return grupos


def nombres_globales():
    base = f"""
        SELECT nombre, sum(n)::INT AS n, max(peso)::DOUBLE AS certeza, count(*)::INT AS codigos,
               list({{'codigo': d3, 'parte': round(peso, 4)::DOUBLE}} ORDER BY n DESC, d3)[:3] AS principales
        FROM {ENT} GROUP BY 1"""
    comunes = filas(f"SELECT * FROM ({base}) ORDER BY n DESC, nombre LIMIT 25")
    ambiguos = filas(f"SELECT * FROM ({base}) WHERE n >= 500 ORDER BY certeza, nombre LIMIT 20")
    repeticion = filas(f"""
        WITH x AS ({base}),
             g AS (SELECT *, CASE WHEN n = 1 THEN 0 WHEN n < 5 THEN 1 WHEN n < 20 THEN 2 WHEN n < 100 THEN 3 ELSE 4 END
                   AS i FROM x)
        SELECT ['1', '2 a 4', '5 a 19', '20 a 99', '100 o más'][i + 1] AS establecimientos, count(*)::INT AS nombres,
               sum(n)::INT AS total, round(avg(certeza), 6)::DOUBLE AS certeza
        FROM g GROUP BY i ORDER BY i""")
    return {"comunes": comunes, "ambiguos": ambiguos, "repeticion": repeticion}


def certeza_modelo(base, titulos, k, modelo):
    """Metricas y certeza por codigo, matriz de confusion y curva de cobertura del modelo elegido."""
    f, factor = muestra(base, "prueba")
    y, w, z = base.y[k][f], base.peso[f] * factor, logits(base, modelo, k, "prueba", f)
    n = len(base.clases[k])
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    pred, conf = z.argmax(1), p.max(1)
    c = confusion(y, pred, w, n)
    precision, exh, f1, _ = por_clase(c)
    acierto = pred == y
    estab = dict(duckdb.sql(f"SELECT left(d3, {k}), sum(n)::INT FROM {ENT} GROUP BY 1").fetchall())
    nombres = dict(duckdb.sql(f"SELECT left(d3, {k}), count(DISTINCT nombre)::INT FROM {ENT} GROUP BY 1").fetchall())
    codigos = []
    for i, codigo in enumerate(base.clases[k]):
        m = pred == i
        fuera = c[i].copy()
        fuera[i] = 0
        codigos.append({
            "codigo": codigo, "titulo": titulos[str(k)].get(codigo, ""), "establecimientos": estab[codigo],
            "nombres": nombres[codigo], "muestra": int((y == i).sum()), "precision": round(float(precision[i]), 4),
            "exhaustividad": round(float(exh[i]), 4), "f1": round(float(f1[i]), 4),
            "certeza": round(float(np.average(conf[m], weights=w[m])), 4) if m.any() else None,
            "confunde": [{"codigo": base.clases[k][j], "parte": round(float(fuera[j] / c[i].sum()), 4)}
                         for j in np.argsort(-fuera)[:2] if fuera[j] > 0]})
    curva = []
    for u in np.arange(0, 1, 0.02):
        m = conf >= u
        if w[m].sum() / w.sum() < 0.005:
            break
        curva.append({"umbral": round(float(u), 2), "cobertura": round(float(w[m].sum() / w.sum()), 4),
                      "exactitud": round(float((w[m] * acierto[m]).sum() / w[m].sum()), 4)})
    return codigos, curva, np.round(c / c.sum(1, keepdims=True).clip(1e-9), 4).tolist()


def sin_nombre(base, k, modelo):
    """Exactitud segun si el nombre venia con la leyenda SIN NOMBRE."""
    f, factor = muestra(base, "prueba")
    y, w, z = base.y[k][f], base.peso[f] * factor, logits(base, modelo, k, "prueba", f)
    ok, s = z.argmax(1) == y, base.sin_nombre[f]
    return {n: round(float(np.average(ok[m], weights=w[m])), 4) for n, m in (("con_leyenda", s), ("sin_leyenda", ~s))}


def por_tamano(todos):
    """Desempeno en prueba de Qwen y BETO en cada corrida terminada de ejecutar.py ampliar."""
    r = []
    for ruta in MODELOS.glob("ampliado_*/metricas.json"):
        n = ruta.parent.name.removeprefix("ampliado_")
        r += [{"nombres": int(n) if n.isdecimal() else todos, "nivel": f["nivel"],
               "modelo": f["modelo"].removesuffix("_ampliado"), "validacion": f["validacion"], "prueba": f["prueba"]}
              for f in json.loads(ruta.read_text(encoding="utf-8"))["modelos"] if f["modelo"].endswith("_ampliado")]
    return sorted(r, key=lambda f: (f["nivel"], f["modelo"], f["nombres"]))


def entrenados(r):
    """Cuantos nombres de entrenamiento uso cada modelo."""
    ajuste = {m: json.loads((MODELOS / c / "ajuste.json").read_text(encoding="utf-8"))["nombres"]
              for m, c in (("beto", "beto"), ("qwen", "qwen_ajustado"))}
    return {"ngramas": r["particion"]["entrenamiento"], "ngramas_muestra": r["muestra"]["entrenamiento"], **ajuste}


def main():
    base = Base()
    titulos = json.loads((RAIZ / "data" / "scian.json").read_text(encoding="utf-8"))
    metricas = json.loads((MODELOS / "metricas.json").read_text(encoding="utf-8"))
    seleccion = json.loads((MODELOS / "seleccion.json").read_text(encoding="utf-8"))
    r = {
        "corte": CFG["denue"]["corte"].replace("_", "-"),
        "base": filas(f"""
            SELECT count(*)::INT AS establecimientos, count(DISTINCT nombre) FILTER (nombre <> '')::INT AS nombres,
                   count(*) FILTER (sin_nombre)::INT AS sin_nombre, count(DISTINCT left(codigo_act, 3))::INT AS codigos_3
            FROM '{(PROCESADO / 'denue.parquet').as_posix()}'""")[0],
        "particion": {p: int(len(np.unique(base.fila[f]))) for p, f in base.particion.items()},
        "muestra": {p: len(muestra(base, p)[0]) for p in CFG["muestra"]},
        "varios_codigos": filas(f"SELECT avg((k > 1)::INT) AS v FROM (SELECT count(*) k FROM {ENT} GROUP BY nombre)")[0]["v"],
        **metricas, "seleccion": seleccion, "nombres": nombres_globales(),
        "nombres_por_codigo": {k: nombres_por_codigo(k) for k in NIVELES},
        "codigos": {}, "curva": {}, "confusion": {}, "leyenda": {}, "excluidos": [],
    }
    r["entrenados"] = entrenados(r)
    r["tamanos"] = por_tamano(r["particion"]["entrenamiento"])
    r["excluidos"] = [f["d3"] for f in filas(f"SELECT DISTINCT d3 FROM {ENT} WHERE NOT entrena_d3 ORDER BY 1")]
    for k in NIVELES:
        modelo = seleccion[str(k)]
        r["codigos"][k], r["curva"][k], matriz = certeza_modelo(base, titulos, k, modelo)
        r["leyenda"][k] = sin_nombre(base, k, modelo)
        if k == 2:
            r["confusion"] = matriz
    destino = RAIZ / "frontend" / "datos" / "resultados.json"
    destino.write_text(json.dumps(r, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{destino} {destino.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
