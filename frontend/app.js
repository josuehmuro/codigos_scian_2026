const $ = (s, r = document) => r.querySelector(s);
const NIVELES = [1, 2, 3];
const MODELOS = { qwen: "Qwen ajustado + red", beto: "BETO", ngramas: "N-gramas", ngramas_muestra: "N-gramas (muestra)" };
const SERIES = ["--serie-1", "--serie-2", "--serie-3"];
const num = (x) => x.toLocaleString("es-MX");
const pct = (x, d = 1) => (x == null ? "–" : `${(100 * x).toFixed(d)} %`);
const digitos = (k) => (k === 1 ? "1 dígito" : `${k} dígitos`);
const estado = { modelos: 3, codigos: 2, codigo: null, orden: ["establecimientos", -1], consulta: 3 };
let R, titulos = {};

function crear(etiqueta, atributos = {}, ...hijos) {
  const e = document.createElement(etiqueta);
  for (const [a, v] of Object.entries(atributos)) {
    if (a.startsWith("on")) e.addEventListener(a.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(a, v);
  }
  e.append(...hijos.filter((h) => h != null));
  return e;
}

function svg(etiqueta, atributos = {}, texto) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", etiqueta);
  for (const [a, v] of Object.entries(atributos)) e.setAttribute(a, v);
  if (texto != null) e.textContent = texto;
  return e;
}

function tabla(destino, columnas, filas, alCrear) {
  const cab = crear("tr", {}, ...columnas.map((c) => crear("th", { scope: "col", class: c.n && "n", "aria-sort": c.orden },
    c.alOrdenar ? crear("button", { onclick: c.alOrdenar }, c.t) : c.t)));
  const cuerpo = filas.map((f) => {
    const tr = crear("tr", {}, ...columnas.map((c) => crear("td", { class: c.n && "n" }, c.v(f))));
    alCrear?.(tr, f);
    return tr;
  });
  destino.replaceChildren(crear("table", {}, crear("thead", {}, cab), crear("tbody", {}, ...cuerpo)));
}

function botones(destino, actual, alElegir) {
  destino.setAttribute("role", "group");
  destino.replaceChildren(...NIVELES.map((k) => crear("button", {
    type: "button", "aria-pressed": k === actual, onclick: () => { alElegir(k); botones(destino, k, alElegir); },
  }, digitos(k))));
}

const globo = $("#globo");
function mostrarGlobo(ev, texto) {
  globo.textContent = texto;
  globo.hidden = false;
  const { width, height } = globo.getBoundingClientRect();
  globo.style.left = `${Math.min(ev.clientX + 14, innerWidth - width - 8)}px`;
  globo.style.top = `${Math.max(8, ev.clientY - height - 12)}px`;
}
function conGlobo(e, texto) {
  e.addEventListener("pointermove", (ev) => mostrarGlobo(ev, texto));
  e.addEventListener("pointerleave", () => { globo.hidden = true; });
}

function dibujarModelos() {
  const k = estado.modelos;
  const filas = R.modelos.filter((f) => f.nivel === k).sort((a, b) => b.prueba.macro_f1 - a.prueba.macro_f1);
  const angosto = innerWidth < 640, A = angosto ? 380 : 900, izq = angosto ? 0 : 190, alto = angosto ? 58 : 52;
  const x = (v) => izq + v * (A - izq - 60), H = filas.length * alto + 28;
  const g = svg("svg", { viewBox: `0 0 ${A} ${H}`, role: "img", "aria-label": `Macro-F1 por modelo a ${digitos(k)}` });
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    g.append(svg("line", { x1: x(t), x2: x(t), y1: 0, y2: H - 24, class: "reja" }),
      svg("text", { x: x(t), y: H - 6, "text-anchor": t ? "middle" : "start" }, t));
  }
  filas.forEach((f, i) => {
    const y = i * alto + (angosto ? 24 : 12), v = f.prueba.macro_f1, [a, b] = f.prueba.ic_macro_f1, w = Math.max(2, x(v) - x(0));
    const elegido = R.seleccion[k] === f.modelo;
    const nombres = `${num(R.entrenados[f.modelo])} nombres`, lado = { x: angosto ? 0 : izq - 12, "text-anchor": angosto ? "start" : "end" };
    g.append(svg("text", { ...lado, y: angosto ? y - 8 : y + 7, class: elegido ? "fuerte" : "" }, MODELOS[f.modelo] + (angosto ? `, ${nombres}` : "")));
    if (!angosto) g.append(svg("text", { ...lado, y: y + 24 }, nombres));
    const r = Math.min(4, w / 2);
    g.append(svg("path", { d: `M${x(0)} ${y}h${w - r}q${r} 0 ${r} ${r}v${20 - 2 * r}q0 ${r} ${-r} ${r}h${r - w}z`,
      fill: elegido ? "var(--serie-1)" : "var(--apagado)" }));
    if (b > a) g.append(svg("line", { x1: x(a), x2: x(b), y1: y + 10, y2: y + 10, stroke: "var(--tinta)", "stroke-width": 1.5 }));
    g.append(svg("text", { x: x(Math.max(v, b)) + 8, y: y + 15, class: "fuerte" }, v.toFixed(3)));
    const zona = svg("rect", { x: 0, y: i * alto, width: A, height: alto, fill: "transparent" });
    conGlobo(zona, `${MODELOS[f.modelo]}, ${nombres}: macro-F1 ${v.toFixed(3)} (${a.toFixed(3)} a ${b.toFixed(3)}), exactitud ${pct(f.prueba.exactitud)}, entre los tres primeros ${pct(f.prueba.top3)}`);
    g.append(zona);
  });
  $("#g_modelos").replaceChildren(g);
  const c = (t, a, f = pct) => ({ t, n: true, v: (r) => f(r.prueba[a]) });
  tabla($("#t_modelos"), [{ t: "Modelo", v: (r) => MODELOS[r.modelo] + (R.seleccion[k] === r.modelo ? " (elegido)" : "") },
    { t: "Nombres", n: true, v: (r) => num(R.entrenados[r.modelo]) },
    c("Macro-F1", "macro_f1", (v) => v.toFixed(3)), c("Exactitud", "exactitud"), c("Exactitud balanceada", "exactitud_balanceada"),
    c("F1 ponderado", "f1_ponderado", (v) => v.toFixed(3)), c("Entre los 3 primeros", "top3")], filas);
}

function dibujarTamanos() {
  const k = estado.modelos, todos = R.particion.entrenamiento;
  const filas = R.tamanos.filter((f) => f.nivel === k), ng = R.modelos.find((f) => f.nivel === k && f.modelo === "ngramas");
  const angosto = innerWidth < 640, A = angosto ? 380 : 900, H = angosto ? 300 : 340, m = { i: 48, d: 20, a: 12, b: 44 };
  const ics = filas.flatMap((f) => f.prueba.ic_macro_f1), tope = 1.05 * Math.max(...filas.map((f) => f.nombres));
  const min = Math.floor(Math.min(...ics) * 20) / 20, max = Math.ceil(Math.max(...ics) * 20) / 20;
  const x = (v) => m.i + v / tope * (A - m.i - m.d), y = (v) => H - m.b - (v - min) / (max - min) * (H - m.a - m.b);
  const g = svg("svg", { viewBox: `0 0 ${A} ${H}`, role: "img", "aria-label": `Macro-F1 según los nombres de entrenamiento a ${digitos(k)}` });
  for (let t = min; t < max + 0.001; t += 0.05) {
    g.append(svg("line", { x1: m.i, x2: A - m.d, y1: y(t), y2: y(t), class: "reja" }),
      svg("text", { x: m.i - 8, y: y(t) + 4, "text-anchor": "end" }, t.toFixed(2)));
  }
  for (const n of new Set(filas.map((f) => f.nombres))) g.append(svg("text", { x: x(n), y: H - m.b + 20, "text-anchor": "middle" }, num(n)));
  g.append(svg("text", { x: (m.i + A - m.d) / 2, y: H - 4, "text-anchor": "middle" }, "Nombres de entrenamiento"));
  const linea = svg("line", { x1: m.i, x2: A - m.d, y1: y(ng.prueba.macro_f1), y2: y(ng.prueba.macro_f1), stroke: "var(--serie-1)", "stroke-width": 2, "stroke-dasharray": "6 4" });
  g.append(linea);
  const texto = (f, n) => `${MODELOS[f.modelo]}, ${num(n)} nombres: macro-F1 ${f.prueba.macro_f1.toFixed(3)} (${f.prueba.ic_macro_f1.map((v) => v.toFixed(3)).join(" a ")}), exactitud ${pct(f.prueba.exactitud)}`;
  const zonas = [];
  ["beto", "qwen"].forEach((modelo, i) => {
    const color = `var(${SERIES[i + 1]})`, s = filas.filter((f) => f.modelo === modelo), px = (f) => x(f.nombres) + (i ? 5 : -5);
    for (const f of s) {
      const [a, b] = f.prueba.ic_macro_f1;
      g.append(svg("line", { x1: px(f), x2: px(f), y1: y(a), y2: y(b), stroke: color, "stroke-width": 1.5 }));
    }
    g.append(svg("path", { fill: "none", stroke: color, "stroke-width": 2, d: s.map((f, j) => `${j ? "L" : "M"}${px(f)} ${y(f.prueba.macro_f1)}`).join("") }));
    for (const f of s) {
      g.append(svg("circle", { cx: px(f), cy: y(f.prueba.macro_f1), r: 5, fill: color, stroke: "var(--fondo)", "stroke-width": 2 }));
      const zona = svg("rect", { x: px(f) - (i ? 5 : 19), y: 0, width: 24, height: H - m.b, fill: "transparent" });
      conGlobo(zona, texto(f, f.nombres));
      zonas.push(zona);
    }
  });
  g.append(...zonas);
  const leyenda = crear("div", { class: "leyenda" }, ...["ngramas", "beto", "qwen"].map((n, i) =>
    crear("span", {}, crear("i", { style: `background:var(${SERIES[i]})` }), MODELOS[n] + (i ? "" : " (todos los nombres)"))));
  $("#g_tamanos").replaceChildren(leyenda, g);
  const c = (t, v) => ({ t, n: true, v });
  tabla($("#t_tamanos"), [{ t: "Modelo", v: (f) => MODELOS[f.modelo] }, c("Nombres", (f) => num(f.nombres)),
    c("Macro-F1", (f) => f.prueba.macro_f1.toFixed(3)), c("Intervalo de 95 %", (f) => f.prueba.ic_macro_f1.map((v) => v.toFixed(3)).join(" a ")),
    c("Exactitud", (f) => pct(f.prueba.exactitud)), c("Exactitud balanceada", (f) => pct(f.prueba.exactitud_balanceada)),
    c("Entre los 3 primeros", (f) => pct(f.prueba.top3))], [...filas, { ...ng, nombres: todos }]);
}

function dibujarCurva() {
  const angosto = innerWidth < 640, A = angosto ? 380 : 900, H = angosto ? 300 : 360, m = { i: 48, d: 20, a: 12, b: 44 };
  const todos = NIVELES.flatMap((k) => R.curva[k].map((p) => p.exactitud));
  const min = Math.floor(Math.min(...todos) * 10) / 10;
  const x = (v) => m.i + v * (A - m.i - m.d), y = (v) => H - m.b - ((v - min) / (1 - min)) * (H - m.a - m.b);
  const g = svg("svg", { viewBox: `0 0 ${A} ${H}`, role: "img", "aria-label": "Exactitud según la proporción de nombres clasificados" });
  for (let t = min; t <= 1.001; t += 0.1) {
    g.append(svg("line", { x1: m.i, x2: A - m.d, y1: y(t), y2: y(t), class: "reja" }),
      svg("text", { x: m.i - 8, y: y(t) + 4, "text-anchor": "end" }, `${Math.round(100 * t)} %`));
  }
  for (const t of [0, 0.25, 0.5, 0.75, 1]) g.append(svg("text", { x: x(t), y: H - m.b + 20, "text-anchor": "middle" }, `${100 * t} %`));
  g.append(svg("text", { x: (m.i + A - m.d) / 2, y: H - 4, "text-anchor": "middle" }, "Nombres clasificados"),
    svg("text", { x: 0, y: m.a - 16 }, "Exactitud"));
  NIVELES.forEach((k, i) => g.append(svg("path", { fill: "none", stroke: `var(${SERIES[i]})`, "stroke-width": 2, "stroke-linejoin": "round",
    d: R.curva[k].map((p, j) => `${j ? "L" : "M"}${x(p.cobertura).toFixed(1)} ${y(p.exactitud).toFixed(1)}`).join("") })));
  const cruz = svg("line", { y1: m.a, y2: H - m.b, stroke: "var(--tinta-2)", visibility: "hidden" });
  const zona = svg("rect", { x: m.i, y: 0, width: A - m.i - m.d, height: H - m.b, fill: "transparent" });
  zona.addEventListener("pointermove", (ev) => {
    const r = g.getBoundingClientRect(), v = Math.min(1, Math.max(0, ((ev.clientX - r.left) / r.width * A - m.i) / (A - m.i - m.d)));
    cruz.setAttribute("x1", x(v)); cruz.setAttribute("x2", x(v)); cruz.setAttribute("visibility", "visible");
    const cerca = (k) => R.curva[k].reduce((a, b) => (Math.abs(b.cobertura - v) < Math.abs(a.cobertura - v) ? b : a));
    mostrarGlobo(ev, `Clasificando ${pct(v, 0)}: ` + NIVELES.map((k) => `${digitos(k)} ${pct(cerca(k).exactitud)}`).join(", "));
  });
  zona.addEventListener("pointerleave", () => { cruz.setAttribute("visibility", "hidden"); globo.hidden = true; });
  g.append(cruz, zona);
  const leyenda = crear("div", { class: "leyenda" }, ...NIVELES.map((k, i) =>
    crear("span", {}, crear("i", { style: `background:var(${SERIES[i]})` }), digitos(k))));
  $("#g_curva").replaceChildren(leyenda, g);
  const umbrales = [0, 0.3, 0.5, 0.7, 0.9], en = (k, u) => R.curva[k].find((p) => Math.abs(p.umbral - u) < 0.001);
  tabla($("#t_curva"), [{ t: "Certeza mínima", v: (u) => pct(u, 0) }, ...NIVELES.flatMap((k) => [
    { t: `${digitos(k)}: clasificados`, n: true, v: (u) => pct(en(k, u)?.cobertura) },
    { t: "Exactitud", n: true, v: (u) => pct(en(k, u)?.exactitud) }])], umbrales);
}

function dibujarCodigos() {
  const k = estado.codigos, [campo, signo] = estado.orden;
  const filas = [...R.codigos[k]].sort((a, b) => {
    const p = a[campo] ?? -1, q = b[campo] ?? -1;
    return signo * (typeof p === "string" ? p.localeCompare(q) : p - q);
  });
  if (!filas.some((f) => f.codigo === estado.codigo)) estado.codigo = filas[0].codigo;
  const col = (t, c, f) => ({ t, n: c !== "codigo", v: f, orden: campo === c && (signo > 0 ? "ascending" : "descending"),
    alOrdenar: () => { estado.orden = [c, campo === c ? -signo : c === "codigo" ? 1 : -1]; dibujarCodigos(); } });
  tabla($("#t_codigos"), [
    { ...col("Código", "codigo", (f) => crear("span", {}, crear("button", { class: "liga" }, f.codigo), ` ${f.titulo}`)), n: false },
    col("Negocios", "establecimientos", (f) => num(f.establecimientos)), col("F1", "f1", (f) => f.f1.toFixed(2)),
    col("Precisión", "precision", (f) => pct(f.precision, 0)), col("Certeza", "certeza", (f) => pct(f.certeza, 0)),
  ], filas, (tr, f) => {
    tr.className = "elegible";
    tr.setAttribute("aria-selected", f.codigo === estado.codigo);
    tr.addEventListener("click", () => {
      estado.codigo = f.codigo;
      for (const o of tr.parentNode.children) o.setAttribute("aria-selected", o === tr);
      dibujarFicha();
    });
  });
  dibujarFicha();
}

function dibujarFicha() {
  const k = estado.codigos, f = R.codigos[k].find((c) => c.codigo === estado.codigo), comunes = R.nombres_por_codigo[k][f.codigo] ?? [];
  const lista = (v) => crear("ul", {}, ...v.map(([a, b]) => crear("li", {}, crear("span", {}, a), crear("span", {}, b))));
  $("#ficha").replaceChildren(...[
    crear("p", { class: "cod" }, f.codigo), crear("p", {}, f.titulo),
    crear("p", { class: "nota" }, `${num(f.nombres)} nombres distintos. El modelo recupera ${pct(f.exhaustividad, 0)} de sus negocios${f.muestra < 30 ? `; dato poco preciso, solo hay ${f.muestra} nombres de prueba` : ""}.`),
    crear("h3", {}, "Nombres más comunes"),
    comunes.length ? lista(comunes.map((c) => [c.nombre, num(c.n)])) : crear("p", { class: "nota" }, "Ningún nombre se repite lo suficiente para publicarlo."),
    f.confunde.length ? crear("h3", {}, "Se confunde con") : null,
    f.confunde.length ? lista(f.confunde.map((c) => [`${c.codigo} ${titulos[k][c.codigo]}`, pct(c.parte, 0)])) : null,
  ].filter(Boolean));
}

function dibujarNombres() {
  const n = R.nombres, unico = n.repeticion[0], peor = n.ambiguos[0];
  $("#texto_nombres").textContent = `${pct(unico.nombres / R.base.nombres, 0)} de los nombres aparece una sola vez y ${pct(R.varios_codigos)} aparece en más de un código de 3 dígitos. Algunos no alcanzan para decidir: «${peor.nombre}» está repartido en ${peor.codigos} códigos.`;
  const principal = (f) => crear("span", { title: titulos[3][f.principales[0].codigo] ?? "" }, f.principales[0].codigo);
  const cols = [{ t: "Nombre", v: (f) => f.nombre }, { t: "Negocios", n: true, v: (f) => num(f.n) },
    { t: "Código principal", n: true, v: principal }, { t: "Con ese código", n: true, v: (f) => pct(f.certeza) }];
  tabla($("#t_comunes"), cols, n.comunes);
  tabla($("#t_ambiguos"), cols, n.ambiguos);
}

function dibujarMetodo() {
  const p = R.particion;
  const pasos = [
    ["Datos", `${num(R.base.establecimientos)} establecimientos del DENUE, ${num(R.base.nombres)} nombres distintos una vez quitados acentos, puntuación y la leyenda «SIN NOMBRE», que traen ${num(R.base.sin_nombre)} registros.`],
    ["Partición", `Por nombre: ${num(p.entrenamiento)} para entrenar, ${num(p.validacion)} para validar y ${num(p.prueba)} para probar. Un nombre repetido queda siempre en un solo grupo.`],
    ["N-gramas", "Clasificador lineal sobre fragmentos de 2 a 4 letras y palabras. Se entrena con todos los nombres de entrenamiento; «muestra» es el mismo modelo con menos nombres."],
    ["Qwen ajustado", `Qwen3-Embedding-0.6B con ajuste fino LoRA; una red neuronal en PyTorch por número de dígitos clasifica sus vectores. Usa una muestra de ${num(R.entrenados.qwen)} nombres.`],
    ["BETO", "BERT en español con ajuste fino completo, con la misma muestra que Qwen."],
    ["Desbalance", "La muestra da más lugar a los códigos raros, el entrenamiento les da más peso y la métrica principal es el macro-F1. Las métricas se expanden a la población."],
    ["Excluidos", `Los códigos ${R.excluidos.join(", ")} tienen menos de 50 nombres y no se predicen a 3 dígitos.`],
  ];
  $("#pasos").replaceChildren(...pasos.flatMap(([t, d]) => [crear("dt", {}, t), crear("dd", {}, d)]));
}

async function prepararConsulta() {
  const salud = await fetch("/api/salud").then((r) => r.json());
  $("#probar").hidden = false;
  botones($("#digitos"), estado.consulta, (k) => { estado.consulta = k; if ($("#nombre").value.trim()) enviar(); });
  $("#modelo").replaceChildren(crear("option", { value: "auto" }, "El elegido"),
    ...salud.modelos.map((m) => crear("option", { value: m }, MODELOS[m])));
  $("#modelo").addEventListener("change", () => $("#nombre").value.trim() && enviar());
  $("#consulta").addEventListener("submit", (ev) => { ev.preventDefault(); enviar(); });
}

let turno = 0;
async function enviar() {
  const mio = ++turno, boton = $("#consulta button[type=submit]"), caja = $("#respuesta");
  boton.disabled = true;
  try {
    const r = await fetch("/api/predecir", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ nombres: [$("#nombre").value], digitos: estado.consulta, modelo: $("#modelo").value }) });
    const d = await r.json();
    if (mio !== turno) return;
    if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : "Revisa el nombre e inténtalo de nuevo.");
    const { predicciones, normalizado } = d.resultados[0];
    if (!predicciones.length) throw new Error("El nombre no tiene letras ni números que clasificar.");
    caja.replaceChildren(crear("p", { class: "nota" }, `${MODELOS[d.modelo]} leyó «${normalizado}»`),
      crear("ol", {}, ...predicciones.map((p) => crear("li", {},
        crear("div", { class: "cab" }, crear("span", { class: "cod" }, p.codigo), crear("span", {}, p.titulo), crear("span", { class: "prob" }, pct(p.probabilidad))),
        crear("div", { class: "medidor" }, crear("i", { style: `width:${100 * p.probabilidad}%` })),
        crear("p", { class: "nota" }, `Logit ${p.logit.toFixed(2)}`)))));
  } catch (e) {
    if (mio === turno) caja.replaceChildren(crear("p", {}, e instanceof TypeError || e instanceof SyntaxError ? "La API no responde. Revisa que el contenedor api esté encendido." : e.message));
  } finally {
    if (mio === turno) boton.disabled = false;
  }
}

async function conectar() {
  try {
    await prepararConsulta();
    $("#consulta").hidden = false;
    $("#respuesta").replaceChildren();
  } catch {
    $("#probar").hidden = false;
    $("#consulta").hidden = true;
    $("#respuesta").replaceChildren(crear("p", {}, "La API está cargando los modelos. El formulario aparecerá aquí en cuanto responda."));
    setTimeout(conectar, 2000);
  }
}

async function iniciar() {
  const entorno = await fetch("datos/entorno.json").then((r) => r.json());
  if (entorno.api) conectar();
  R = await fetch("datos/resultados.json").then((r) => r.json());
  for (const k of NIVELES) titulos[k] = Object.fromEntries(R.codigos[k].map((c) => [c.codigo, c.titulo]));
  $("[data-cifra=establecimientos]").textContent = num(R.base.establecimientos);
  $("[data-cifra=corte]").textContent = new Date(`${R.corte}-15`).toLocaleDateString("es-MX", { month: "long", year: "numeric" });
  botones($("[data-nivel=modelos]"), estado.modelos, (k) => { estado.modelos = k; dibujarModelos(); dibujarTamanos(); });
  botones($("[data-nivel=codigos]"), estado.codigos, (k) => { estado.codigos = k; dibujarCodigos(); });
  dibujarModelos(); dibujarTamanos(); dibujarCurva(); dibujarCodigos(); dibujarNombres(); dibujarMetodo();
  let espera;
  addEventListener("resize", () => { clearTimeout(espera); espera = setTimeout(() => { dibujarModelos(); dibujarTamanos(); dibujarCurva(); }, 150); });
}
iniciar();
