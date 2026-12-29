"""De los zip crudos a las dos bases de data/procesado:

denue.parquet          un renglon por establecimiento, con su id del DENUE y el zip de origen
entrenamiento.parquet  un renglon por nombre normalizado y codigo de 3 digitos; se une a denue.parquet por `nombre`
"""
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import duckdb
import pyarrow as pa

from nn_scian.configuracion import CFG, CRUDO, MODELOS, PROCESADO, SEMILLA
from nn_scian.texto import limpiar, quitar_leyenda

COLUMNAS = ["ID", "CLEE", "NOM_ESTAB", "RAZ_SOCIAL", "CODIGO_ACT", "NOMBRE_ACT", "PER_OCU", "CVE_ENT", "FECHA_ALTA"]


def ejecutar(con, consulta):
    return con.execute(consulta).fetchall()


def convertir(con, zip_ruta, destino):
    """Extrae el CSV a un temporal y lo pasa a parquet; devuelve los renglones leidos."""
    with tempfile.TemporaryDirectory(dir=PROCESADO) as tmp:
        with zipfile.ZipFile(zip_ruta) as z:
            interno = next(n for n in z.namelist() if n.startswith("conjunto_de_datos/") and n.endswith(".csv"))
            csv = Path(tmp) / "datos.csv"
            with z.open(interno) as origen, open(csv, "wb") as f:
                while bloque := origen.read(1 << 22):
                    f.write(bloque.decode("latin-1").encode("utf-8"))
        cols = ", ".join(f"trim({c}) AS {c.lower()}" for c in COLUMNAS)
        ejecutar(con, f"""
            COPY (SELECT {cols}, '{zip_ruta.name}' AS archivo
                  FROM read_csv('{csv.as_posix()}', header=true, all_varchar=true,
                                delim=',', quote='"', escape='"'))
            TO '{destino.as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
    return ejecutar(con, f"SELECT count(*) FROM '{destino.as_posix()}'")[0][0]


def construir_entrenamiento(con, denue, destino):
    """La particion depende solo del md5 del nombre: un nombre repetido cae siempre en la misma."""
    p = CFG["base"]["particion"]
    corte_val, corte_pru = p["entrenamiento"], p["entrenamiento"] + p["validacion"]
    ejecutar(con, f"""
        COPY (
            WITH pares AS (
                SELECT nombre, left(codigo_act, 3) AS d3, count(*)::INT AS n,
                       count(*) FILTER (sin_nombre)::INT AS n_sin_nombre
                FROM '{denue}' WHERE nombre <> '' GROUP BY ALL),
            clases AS (SELECT d3, count(*) >= {CFG['base']['min_nombres_clase']} AS entrena_d3 FROM pares GROUP BY 1)
            SELECT nombre, left(d3, 1) AS d1, left(d3, 2) AS d2, d3, n, n_sin_nombre, entrena_d3,
                   n / sum(n) OVER (PARTITION BY nombre) AS peso,
                   ('0x' || left(md5(nombre || '{SEMILLA}'), 8))::UBIGINT % 100 AS cubeta,
                   CASE WHEN cubeta < {corte_val} THEN 'entrenamiento'
                        WHEN cubeta < {corte_pru} THEN 'validacion' ELSE 'prueba' END AS particion
            FROM pares JOIN clases USING (d3) ORDER BY nombre, d3)
        TO '{destino}' (FORMAT parquet, COMPRESSION zstd)""")


def comprobar_huella(con, entrenamiento, establecimientos):
    """Los modelos guardados solo valen con la base que los entreno (mismas clases y misma particion)."""
    renglones, huella = ejecutar(con, f"""
        SELECT count(*), bit_xor(('0x' || left(md5(concat_ws('|', nombre, d3, n, n_sin_nombre, entrena_d3, particion)), 15))::BIGINT)
        FROM '{entrenamiento}'""")[0]
    nueva = {"corte": CFG["denue"]["corte"], "establecimientos": establecimientos, "renglones": renglones,
             "huella": f"{huella:015x}"}
    (PROCESADO / "huella.json").write_text(json.dumps(nueva, indent=1), encoding="utf-8")
    previa = MODELOS / "huella.json"
    if previa.exists():
        igual = json.loads(previa.read_text(encoding="utf-8")) == nueva
        print("base identica a la que entreno los modelos" if igual else
              "AVISO: la base no es la que entreno los modelos de models/; vuelve a entrenarlos (accion modelos)")


def main():
    PROCESADO.mkdir(parents=True, exist_ok=True)
    partes = PROCESADO / "partes"
    partes.mkdir(exist_ok=True)
    con = duckdb.connect()
    ejecutar(con, "SET memory_limit='3GB'")
    ejecutar(con, f"SET temp_directory='{(PROCESADO / 'tmp_duckdb').as_posix()}'")

    manifiesto = json.loads((CRUDO / "manifiesto.json").read_text(encoding="utf-8"))
    renglones = {}
    for m in (m for m in manifiesto if m["archivo"].startswith("denue_")):
        renglones[m["archivo"]] = convertir(con, CRUDO / m["archivo"], partes / (Path(m["archivo"]).stem + ".parquet"))
        print(f"{m['archivo']}: {renglones[m['archivo']]:,}", flush=True)

    todo = f"read_parquet('{(partes / '*.parquet').as_posix()}')"
    unicos = con.sql(f"SELECT DISTINCT nom_estab FROM {todo} WHERE nom_estab IS NOT NULL").to_arrow_table()
    limpios = [limpiar(s) for s in unicos["nom_estab"].to_pylist()]
    nombres = [quitar_leyenda(s) for s in limpios]
    mapa = pa.table({"nom_estab": unicos["nom_estab"], "nombre": pa.array(nombres),
                     "sin_nombre": pa.array([a != b for a, b in zip(limpios, nombres)])})
    con.register("mapa", mapa)
    ejecutar(con, f"""
        COPY (SELECT t.*, m.nombre, m.sin_nombre FROM {todo} t LEFT JOIN mapa m USING (nom_estab))
        TO '{(PROCESADO / 'denue.parquet').as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
    construir_entrenamiento(con, (PROCESADO / "denue.parquet").as_posix(),
                            (PROCESADO / "entrenamiento.parquet").as_posix())
    comprobar_huella(con, (PROCESADO / "entrenamiento.parquet").as_posix(), sum(renglones.values()))
    con.close()
    shutil.rmtree(partes)
    shutil.rmtree(PROCESADO / "tmp_duckdb", ignore_errors=True)
    (PROCESADO / "renglones_por_archivo.json").write_text(json.dumps(renglones, indent=1), encoding="utf-8")
    print(f"{sum(renglones.values()):,} establecimientos -> {PROCESADO}")


if __name__ == "__main__":
    main()
