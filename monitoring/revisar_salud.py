"""Comprueba la pagina y la API: python monitoring/revisar_salud.py [http://localhost:6050]"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://localhost:6050"


def pedir(ruta, cuerpo=None):
    t = time.time()
    s = urllib.request.Request(BASE + ruta, json.dumps(cuerpo).encode() if cuerpo else None,
                               {"Content-Type": "application/json"})
    with urllib.request.urlopen(s, timeout=120) as r:
        d = json.loads(r.read())
    print(f"{ruta}: {r.status} en {time.time() - t:.2f} s")
    return d


pedir("/datos/resultados.json")
salud = pedir("/api/salud")
print(salud)
for opciones in [{"digitos": k} for k in (1, 2, 3)] + [{"modelo": m} for m in salud["modelos"]]:
    d = pedir("/api/predecir", {"nombres": ["TAQUERIA EL PRIMO"], **opciones})
    print(" ", d["modelo"], [(p["codigo"], p["probabilidad"]) for p in d["resultados"][0]["predicciones"]])
