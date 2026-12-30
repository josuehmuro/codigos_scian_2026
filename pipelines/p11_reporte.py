"""Figuras, tablas y cifras del reporte LaTeX a partir de frontend/datos/resultados.json."""
import json
import logging

import matplotlib
import numpy as np

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator

from nn_scian.configuracion import CFG, MODELOS, NIVELES, RAIZ

DESTINO = RAIZ / "assets" / "reporte"
NOMBRES = {"ngramas_muestra": "N-gramas (muestra)", "ngramas": "N-gramas",
           "beto": "BETO", "qwen": "Qwen ajustado + red"}
SERIES = ("#257de0", "#f47230", "#00b894")
AZULES = LinearSegmentedColormap.from_list("azules", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
# Latin Modern, la letra del reporte: la Computer Modern de matplotlib no trae acentos.
logging.getLogger("fontTools").setLevel(logging.ERROR)
font_manager.fontManager.addfont(DESTINO / "fuentes" / "lmroman10-regular.otf")
plt.rcParams.update({"font.family": "Latin Modern Roman", "mathtext.fontset": "cm", "font.size": 10,
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "axes.edgecolor": "#8a8f98",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "grid.color": "#dfe3e8", "grid.linewidth": 0.7, "pdf.fonttype": 3})


def tex(s):
    for a, b in (("\\", r"\textbackslash "), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def num(x):
    return f"{x:,}".replace(",", "{,}")


def pct(x, d=1):
    return "--" if x is None else f"{100 * x:.{d}f}\\,\\%"


def digitos(k):
    return "1 dígito" if k == 1 else f"{k} dígitos"


def tabla(nombre, columnas, cabeza, filas):
    cuerpo = "\n".join(f if isinstance(f, str) else " & ".join(f) + r" \\" for f in filas)
    (DESTINO / "tablas" / f"{nombre}.tex").write_text(
        f"\\begin{{tabular}}{{{columnas}}}\n\\toprule\n{' & '.join(cabeza)} \\\\\n\\midrule\n{cuerpo}\n"
        "\\bottomrule\n\\end{tabular}\n", encoding="utf-8", newline="\n")


def guardar(fig, nombre):
    fig.savefig(DESTINO / "figuras" / f"{nombre}.pdf", bbox_inches="tight")
    plt.close(fig)


def figura_desbalance(r):
    c = sorted(r["codigos"]["2"], key=lambda f: f["establecimientos"])
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    v = [f["establecimientos"] for f in c]
    ax.barh([f["codigo"] for f in c], v, height=0.68, color=SERIES[0])
    for i, x in enumerate(v):
        ax.text(x * 1.12, i, f"{x:,}", va="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(100, max(v) * 6)
    ax.set_xlabel("Establecimientos (escala logarítmica)")
    ax.set_ylabel("Código de 2 dígitos")
    ax.tick_params(axis="y", labelsize=8, length=0)
    ax.grid(axis="x")
    guardar(fig, "desbalance")


def figura_modelos(r):
    fig, ejes = plt.subplots(1, 3, figsize=(6.4, 2.5), sharey=True)
    orden = ["ngramas_muestra", "ngramas", "beto", "qwen"]
    for ax, k in zip(ejes, NIVELES):
        for i, m in enumerate(orden):
            f = next(f for f in r["modelos"] if f["nivel"] == k and f["modelo"] == m)["prueba"]
            a, b = f["ic_macro_f1"]
            elegido = r["seleccion"][str(k)] == m
            ax.plot([a, b], [i, i], color="#5c5f66", lw=1.5, zorder=2)
            ax.plot(f["macro_f1"], i, "o", ms=8, color=SERIES[0] if elegido else "#9aa2ac", mec="white", zorder=3)
            ax.text(max(b, f["macro_f1"]) + 0.05, i, f"{f['macro_f1']:.3f}", va="center", fontsize=8.5)
        ax.set_xlim(-0.03, 1.12)
        ax.set_ylim(-0.6, len(orden) - 0.4)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks(range(len(orden)), [f"{NOMBRES[m]}\n{r['entrenados'][m]:,} nombres" for m in orden], fontsize=9)
        ax.tick_params(axis="y", length=0)
        ax.set_title(digitos(k), fontsize=10)
        ax.grid(axis="x")
    ejes[1].set_xlabel("Macro-$F_1$")
    guardar(fig, "modelos")


def figura_tamanos(r):
    fig, ejes = plt.subplots(1, 3, figsize=(6.4, 2.1))
    for ax, k in zip(ejes, NIVELES):
        ng = next(f for f in r["modelos"] if f["nivel"] == k and f["modelo"] == "ngramas")["prueba"]["macro_f1"]
        ax.axhline(ng, color=SERIES[0], lw=1.5, ls=(0, (5, 3)), label="N-gramas (todos los nombres)")
        for m, color, d in (("beto", SERIES[1], -0.012), ("qwen", SERIES[2], 0.012)):
            f = [f for f in r["tamanos"] if f["nivel"] == k and f["modelo"] == m]
            x = [f["nombres"] / 1e6 + d for f in f]
            y = np.array([f["prueba"]["macro_f1"] for f in f])
            ic = np.array([f["prueba"]["ic_macro_f1"] for f in f])
            ax.errorbar(x, y, yerr=abs(ic.T - y), color=color, lw=2, elinewidth=1, marker="o", ms=5, mec="white",
                        label=NOMBRES[m])
        ax.set_xlim(0, 1.08)
        ax.set_xticks([0, 0.5, 1])
        ax.yaxis.set_major_locator(MultipleLocator(0.02))
        ax.yaxis.set_major_formatter("{x:.2f}")
        ax.set_title(digitos(k), fontsize=10)
        ax.grid()
    ejes[0].set_ylabel("Macro-$F_1$")
    ejes[1].set_xlabel("Nombres de entrenamiento (millones)")
    fig.tight_layout(w_pad=1)
    fig.legend(*ejes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    guardar(fig, "tamanos")


def figura_curva(r):
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for k, color in zip(NIVELES, SERIES):
        c = r["curva"][str(k)]
        ax.plot([p["cobertura"] for p in c], [p["exactitud"] for p in c], color=color, lw=2, label=digitos(k))
    ax.set_xlim(0, 1)
    ax.set_xlabel("Proporción de nombres clasificados")
    ax.set_ylabel("Exactitud")
    ax.grid()
    ax.legend(frameon=False)
    guardar(fig, "curva")


def figura_certeza(r):
    c = [f for f in r["codigos"]["3"] if f["certeza"] is not None and f["muestra"] >= 30]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color="#5c5f66", lw=1.2, ls=(0, (5, 3)))
    ax.scatter([f["certeza"] for f in c], [f["precision"] for f in c], s=34, color=SERIES[0], edgecolor="white", lw=0.8)
    for f in (f for f in c if f["certeza"] - f["precision"] > 0.1):
        ax.annotate(f["codigo"], (f["certeza"], f["precision"]), xytext=(6, -3), textcoords="offset points", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Certeza media del modelo")
    ax.set_ylabel("Precisión observada")
    ax.grid()
    guardar(fig, "certeza")


def figura_confusion(r):
    m, cod = np.array(r["confusion"]), [f["codigo"] for f in r["codigos"]["2"]]
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    im = ax.imshow(m, cmap=AZULES, vmin=0, vmax=1)
    ax.set_xticks(range(len(cod)), cod, fontsize=7.5, rotation=90)
    ax.set_yticks(range(len(cod)), cod, fontsize=7.5)
    ax.tick_params(length=0)
    ax.set_xlabel("Código predicho")
    ax.set_ylabel("Código real")
    ax.spines[:].set_visible(False)
    b = fig.colorbar(im, ax=ax, shrink=0.75)
    b.outline.set_visible(False)
    b.set_label("Proporción del código real")
    guardar(fig, "confusion")


def tablas(r):
    filas = []
    for k in NIVELES:
        filas += [r"\addlinespace"] if k > 1 else []
        filas.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{digitos(k)}}}}} \\")
        for m in ("ngramas_muestra", "ngramas", "beto", "qwen"):
            p = next(f for f in r["modelos"] if f["nivel"] == k and f["modelo"] == m)["prueba"]
            a, b = p["ic_macro_f1"]
            macro = f"{p['macro_f1']:.3f}"
            filas.append([NOMBRES[m], num(r["entrenados"][m]),
                          rf"\textbf{{{macro}}}" if r["seleccion"][str(k)] == m else macro,
                          f"[{a:.3f}, {b:.3f}]", f"{p['exactitud_balanceada']:.3f}", pct(p["exactitud"]), pct(p["top3"])])
    tabla("modelos", "lrrcrrr", ["Modelo", "Nombres", "Macro-$F_1$", "IC 95\\,\\%", "Ex. balanceada", "Exactitud", "Top 3"], filas)

    filas = []
    for k in NIVELES:
        filas += [r"\addlinespace"] if k > 1 else []
        filas.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{digitos(k)}}}}} \\")
        ng = next(f for f in r["modelos"] if f["nivel"] == k and f["modelo"] == "ngramas")
        for f in [f for f in r["tamanos"] if f["nivel"] == k] + [{**ng, "nombres": r["particion"]["entrenamiento"]}]:
            p = f["prueba"]
            a, b = p["ic_macro_f1"]
            filas.append([NOMBRES[f["modelo"]], num(f["nombres"]), f"{p['macro_f1']:.3f}", f"[{a:.3f}, {b:.3f}]",
                          f"{p['exactitud_balanceada']:.3f}", pct(p["exactitud"])])
    tabla("tamanos", "lrrcrr", ["Modelo", "Nombres", "Macro-$F_1$", "IC 95\\,\\%", "Ex. balanceada", "Exactitud"], filas)

    tabla("comunes", "P{8cm}rrr", ["Nombre", "Negocios", "Código", "Certeza"],
          [[tex(f["nombre"]), num(f["n"]), f["principales"][0]["codigo"], pct(f["certeza"])]
           for f in r["nombres"]["comunes"][:15]])
    tabla("ambiguos", "lrrl", ["Nombre", "Negocios", "Códigos", "Principales"],
          [[tex(f["nombre"]), num(f["n"]), str(f["codigos"]),
            ", ".join(f"{p['codigo']} ({pct(p['parte'], 0)})" for p in f["principales"])]
           for f in r["nombres"]["ambiguos"][:12]])
    tabla("repeticion", "lrrr", ["Establecimientos con el nombre", "Nombres", "Negocios", "Certeza media"],
          [[f["establecimientos"], num(f["nombres"]), num(f["total"]), pct(f["certeza"])]
           for f in r["nombres"]["repeticion"]])

    def fila(f):
        return [f["codigo"], tex(f["titulo"]), num(f["establecimientos"]),
                f"{f['f1']:.2f}", pct(f["precision"], 0), pct(f["certeza"], 0),
                "--" if not f["certeza"] or not f["precision"] else f"{f['certeza'] / f['precision']:.2f}"]
    cab = ["Código", "Nombre", "Negocios", "$F_1$", "Precisión", "Certeza", "Razón"]
    tabla("codigos_1", "lP{5.4cm}rrrrr", cab, [fila(f) for f in r["codigos"]["1"]])
    confiables = sorted((f for f in r["codigos"]["3"] if f["muestra"] >= 30), key=lambda f: -f["f1"])
    tabla("codigos_3", "lP{5.4cm}rrrrr", cab,
          [fila(f) for f in confiables[:8]] + [r"\midrule"] + [fila(f) for f in confiables[-8:]])
    vistos = sorted(r["codigos"]["2"], key=lambda f: -f["establecimientos"])
    por = r["nombres_por_codigo"]["2"]
    tabla("nombres_codigo", "lP{12.2cm}", ["Código", "Nombres más comunes"],
          [[f["codigo"], ", ".join(tex(n["nombre"]) for n in por[f["codigo"]][:4])] for f in vistos if por.get(f["codigo"])])

    ng = json.loads((MODELOS / "ngramas" / "hiperparametros.json").read_text(encoding="utf-8"))
    red = [json.loads((MODELOS / "red" / f"hiperparametros_{k}.json").read_text(encoding="utf-8")) for k in NIVELES]

    def v(x):
        return f"{x:.2g}" if isinstance(x, float) else str(x)
    tabla("hiper_ngramas", "lc", ["Hiperparámetro", "Valor"],
          [[rf"\texttt{{{tex(a)}}}", v(ng[a])] for a in ("dim", "lr", "beta", "dropout", "suavizado", "epocas")])
    tabla("hiper_red", "lccc", ["Hiperparámetro", *map(digitos, NIVELES)],
          [[rf"\texttt{{{tex(a)}}}", *(v(h[a]) for h in red)]
           for a in ("oculta", "capas", "dropout", "lr", "decaimiento", "beta", "suavizado", "lote", "epoca")])


def cifras(r):
    q = json.loads((MODELOS / "qwen_ajustado" / "ajuste.json").read_text(encoding="utf-8"))
    b = json.loads((MODELOS / "beto" / "ajuste.json").read_text(encoding="utf-8"))
    pares = {
        "Establecimientos": num(r["base"]["establecimientos"]), "Nombres": num(r["base"]["nombres"]),
        "SinNombre": num(r["base"]["sin_nombre"]),
        "PctSinNombre": pct(r["base"]["sin_nombre"] / r["base"]["establecimientos"]),
        "Entrenamiento": num(r["particion"]["entrenamiento"]), "Validacion": num(r["particion"]["validacion"]),
        "Prueba": num(r["particion"]["prueba"]), "PctVarios": pct(r["varios_codigos"]),
        "MuestraEnt": num(r["muestra"]["entrenamiento"]), "MuestraVal": num(r["muestra"]["validacion"]),
        "MuestraPru": num(r["muestra"]["prueba"]), "NombresQwen": num(q["nombres"]), "NombresBeto": num(b["nombres"]),
        "Excluidos": ", ".join(r["excluidos"]), "PruebasNgramas": str(CFG["ngramas"]["busqueda"]["pruebas"]),
        "PruebasRed": str(CFG["red"]["pruebas"]),
    }
    for k, n in zip(NIVELES, ("Uno", "Dos", "Tres")):
        m = next(f for f in r["modelos"] if f["nivel"] == k and f["modelo"] == r["seleccion"][str(k)])["prueba"]
        pares |= {f"Mejor{n}": NOMBRES[r["seleccion"][str(k)]], f"Macro{n}": f"{m['macro_f1']:.3f}",
                  f"Exactitud{n}": pct(m["exactitud"]), f"TopTres{n}": pct(m["top3"]),
                  f"ConLeyenda{n}": pct(r["leyenda"][str(k)]["con_leyenda"]),
                  f"SinLeyenda{n}": pct(r["leyenda"][str(k)]["sin_leyenda"]),
                  f"NgramasCompleta{n}": f"{r['ngramas_prueba_completa'][str(k)]['macro_f1']:.3f}"}
        muestra = next(f for f in r["modelos"] if f["nivel"] == k and f["modelo"] == "ngramas_muestra")["prueba"]
        pares |= {f"NgramasMuestra{n}": f"{muestra['macro_f1']:.3f}"}
        for modelo in ("beto", "qwen"):
            t = [f for f in r["tamanos"] if f["nivel"] == k and f["modelo"] == modelo]
            pares |= {f"{modelo.title()}{i}{n}": f"{f['prueba']['macro_f1']:.3f}"
                      for i, f in (("Menor", t[0]), ("Mayor", t[-1]))}
        for umbral, u in ((0.5, "Media"), (0.9, "Alta")):
            p = next((p for p in r["curva"][str(k)] if p["umbral"] == umbral), {"cobertura": 0, "exactitud": None})
            pares |= {f"Cobertura{u}{n}": pct(p["cobertura"]), f"Exactitud{u}{n}": pct(p["exactitud"])}
    (DESTINO / "cifras.tex").write_text(
        "".join(f"\\newcommand{{\\c{a}}}{{{v}}}\n" for a, v in pares.items()), encoding="utf-8", newline="\n")


def main():
    for d in ("figuras", "tablas"):
        (DESTINO / d).mkdir(parents=True, exist_ok=True)
    r = json.loads((RAIZ / "frontend" / "datos" / "resultados.json").read_text(encoding="utf-8"))
    for f in (figura_desbalance, figura_modelos, figura_tamanos, figura_curva, figura_certeza, figura_confusion,
              tablas, cifras):
        f(r)
    print("->", DESTINO)


if __name__ == "__main__":
    main()
