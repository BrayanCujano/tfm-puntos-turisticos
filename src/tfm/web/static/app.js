"use strict";
// Interfaz del prototipo. Todo el texto dinámico se inserta con textContent (nunca innerHTML).

const $ = (sel) => document.querySelector(sel);
function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return el;
}
async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let detail = "";
    try { const j = await r.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (_) {}
    throw new Error(detail || r.statusText);
  }
  return r.json();
}

const state = { mode: "demo", categorias: new Set(), gustados: new Map(), loc: null };

// ------------------------------------------------------------------ mapa
// Inicializar Leaflet centrado en Madrid. Los archivos CSS, JavaScript e imágenes
// de Leaflet se sirven localmente desde /vendor/leaflet.
const map = L.map("map").setView([40.4168, -3.7038], 12);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19, attribution: "© colaboradores de OpenStreetMap",
}).addTo(map);

// Agrupar los puntos turísticos para poder limpiar todos los marcadores de una recomendación
// sin alterar la ubicación seleccionada ni el mapa base.
const capa = L.layerGroup().addTo(map);
let marcaUbicacion = null, circulo = null;

function pintarUbicacion() {
  if (marcaUbicacion) { map.removeLayer(marcaUbicacion); marcaUbicacion = null; }
  if (circulo) { map.removeLayer(circulo); circulo = null; }
  if (!$("#cerca").checked || !state.loc) return;
  marcaUbicacion = L.circleMarker([state.loc.lat, state.loc.lon], { radius: 7, color: "#c05621", fillOpacity: 0.9 }).addTo(map);
  circulo = L.circle([state.loc.lat, state.loc.lon], { radius: Number($("#radio").value) * 1000, color: "#c05621", weight: 1, fillOpacity: 0.05 }).addTo(map);
}
map.on("click", (e) => {
  if (!$("#cerca").checked) return;
  state.loc = { lat: e.latlng.lat, lon: e.latlng.lng };
  pintarUbicacion();
});
$("#cerca").addEventListener("change", () => {
  $("#radio-box").hidden = !$("#cerca").checked;
  if ($("#cerca").checked && !state.loc) { const c = map.getCenter(); state.loc = { lat: c.lat, lon: c.lng }; }
  pintarUbicacion();
});
$("#radio").addEventListener("input", () => { $("#radio-val").textContent = $("#radio").value; pintarUbicacion(); });

// ------------------------------------------------------------------ pestañas
function modo(m) {
  state.mode = m;
  for (const [id, panel] of [["demo", "#p-demo"], ["perfil", "#p-perfil"]]) {
    $("#tab-" + id).setAttribute("aria-selected", String(id === m));
    $(panel).hidden = id !== m;
  }
}
$("#tab-demo").addEventListener("click", () => modo("demo"));
$("#tab-perfil").addEventListener("click", () => modo("perfil"));

// ------------------------------------------------------------------ preferencias
function pintarGustados() {
  const cont = $("#gustados");
  cont.replaceChildren(...[...state.gustados].map(([poi, nombre]) =>
    h("span", { class: "chip" }, nombre,
      h("button", { type: "button", "aria-label": "Quitar " + nombre, onclick: () => { state.gustados.delete(poi); pintarGustados(); } }, "×"))));
}
let temporizador = null;
$("#buscar").addEventListener("input", () => {
  clearTimeout(temporizador);
  temporizador = setTimeout(async () => {
    const q = $("#buscar").value.trim();
    const ul = $("#sugeridos");
    if (q.length < 2) { ul.replaceChildren(); return; }
    try {
      const lista = await api("/api/pois?limit=6&q=" + encodeURIComponent(q));
      ul.replaceChildren(...lista.map((p) => h("li", {},
        h("button", { type: "button", onclick: () => {
          if (state.gustados.size < 10) state.gustados.set(p.poi, p.nombre);
          pintarGustados(); ul.replaceChildren(); $("#buscar").value = "";
        } }, `${p.nombre} · ${p.categoria}`))));
    } catch (e) { ul.replaceChildren(); }
  }, 250);
});

// ------------------------------------------------------------------ recomendación
function estado(texto, error = false) {
  const el = $("#estado");
  el.textContent = texto;
  el.classList.toggle("error", error);
}

function pintarResultados(data) {
  capa.clearLayers();
  const lista = $("#resultados");
  const puntos = [];
  const tarjetas = data.items.map((it, i) => {
    let marcador = null;
    if (it.lat != null && it.lon != null) {
      const popup = h("div", {}, h("strong", {}, it.nombre), h("br"), it.categoria, h("br"), it.direccion || "");
      // Usar un marcador personalizado evita depender de la imagen predeterminada de Leaflet.
      marcador = L.marker([it.lat, it.lon], {
        icon: L.divIcon({ className: "pin", html: `<span>${i + 1}</span>`, iconSize: [28, 28], iconAnchor: [14, 14] }),
      }).bindPopup(popup).addTo(capa);
      puntos.push([it.lat, it.lon]);
    }
    const meta = [`${it.n_resenas} reseñas`];
    if (it.distancia_km != null) meta.unshift(`${it.distancia_km} km`);
    if (marcador == null) meta.push("sin ubicación en el mapa");
    return h("li", { class: "card", tabindex: 0, onclick: () => {
        if (marcador) { map.setView(marcador.getLatLng(), 16); marcador.openPopup(); }
      } },
      h("div", { class: "rank" }, i + 1),
      h("div", {},
        h("h3", {}, it.nombre),
        h("span", { class: "badge" }, it.categoria),
        h("div", { class: "bar", title: "Afinidad relativa" }, h("span", { style: `width:${Math.round(it.afinidad * 100)}%` })),
        h("div", { class: "meta" }, `Afinidad ${Math.round(it.afinidad * 100)} % · ${meta.join(" · ")}`),
        h("div", { class: "why" }, it.razon)));
  });
  lista.replaceChildren(...tarjetas);
  if (puntos.length) map.fitBounds(puntos, { padding: [40, 40], maxZoom: 15 });
  if (!data.items.length) estado("No hay lugares con esos filtros. Prueba a ampliar el radio o quitar categorías.");
  else estado(`${data.items.length} sugerencias · ${data.usa_colaborativo ? "personalizadas con historial" : "según categorías y popularidad"} · ${data.candidatos} candidatos`);
}

/**
 * Solicita recomendaciones al API según el modo seleccionado y los filtros visibles.
 *
 * En el modo de demostración utiliza el historial de un usuario de ejemplo. En el modo
 * personalizado envía los lugares marcados como gustados y las categorías seleccionadas.
 * También puede limitar los resultados por proximidad geográfica y establecer si se incluyen
 * lugares poco conocidos. Finalmente, representa los resultados en la lista y en el mapa,
 * informa de errores y restaura el estado del botón.
 */
async function recomendar() {
  // Bloquear el botón evita solicitudes duplicadas mientras se espera la respuesta del servidor.
  const boton = $("#go");
  boton.disabled = true; estado("Calculando…");

  // Leer los filtros de cantidad, diversidad geográfica y lugares poco conocidos.
  const k = Number($("#k").value);
  const cola = $("#cola").checked;
  const loc = $("#cerca").checked ? state.loc : null;
  const radio = Number($("#radio").value);
  try {
    let data;

    // En el modo de demostración se solicita una recomendación para un usuario existente.
    if (state.mode === "demo") {
      const user = $("#demo").value;
      if (!user) throw new Error("No hay perfiles de ejemplo disponibles.");
      const qs = new URLSearchParams({ k, incluir_cola_larga: cola });
      if (loc) { qs.set("lat", loc.lat); qs.set("lon", loc.lon); qs.set("radio_km", radio); }
      data = await api(`/api/usuarios/${user}/recomendaciones?` + qs);
    } else {
      // En el modo personalizado se envían lugares valorados y categorías seleccionadas.
      const body = { liked_poi_ids: [...state.gustados.keys()], categorias: [...state.categorias], k, incluir_cola_larga: cola };
      if (loc) { body.lat = loc.lat; body.lon = loc.lon; body.radio_km = radio; }
      data = await api("/api/recomendaciones", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    }

    // Representar las recomendaciones en la lista y en el mapa.
    pintarResultados(data);
  } catch (e) {
    // Informar al usuario si falta un perfil, falla la API o el servidor rechaza la solicitud.
    estado("No se pudo obtener sugerencias: " + e.message, true);
  } finally {
    // Restaurar el botón siempre, aunque la operación termine con éxito o con error.
    boton.disabled = false;
  }
}
$("#go").addEventListener("click", recomendar);

// ------------------------------------------------------------------ arranque
async function iniciar() {
  try {
    const [cats, demo, modelo] = await Promise.all([api("/api/categorias"), api("/api/usuarios-demo"), api("/api/modelo")]);
    $("#categorias").replaceChildren(...cats.map((c) => h("label", { class: "chip" },
      h("input", { type: "checkbox", onchange: (ev) => { ev.target.checked ? state.categorias.add(c.categoria) : state.categorias.delete(c.categoria); } }),
      c.categoria, h("small", {}, c.n_pois))));
    $("#demo").replaceChildren(...demo.map((u, i) => h("option", { value: u.user },
      `Perfil ${i + 1} · ${u.n_interacciones} lugares · ${u.categorias_top.join(", ")}`)));

    const K = modelo.k, d = modelo.datos || {};
    const filas = Object.entries(modelo.metricas).map(([n, m]) => h("tr", {},
      h("td", {}, n), h("td", {}, m[`HR@${K}`].toFixed(3)), h("td", {}, m[`NDCG@${K}`].toFixed(3)), h("td", {}, m[`cobertura@${K}`].toFixed(2))));
    $("#modelo").replaceChildren(
      h("p", {}, `Datos: ${d.interacciones_core ?? "?"} interacciones, ${d.usuarios_core ?? "?"} usuarios y ${d.pois_core ?? "?"} POIs tras el filtro k-core. ` +
        "Evaluación leave-last-out temporal por usuario, ranking completo sobre el catálogo."),
      h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Modelo"), h("th", {}, `HR@${K}`), h("th", {}, `NDCG@${K}`), h("th", {}, `Cobertura@${K}`))),
        h("tbody", {}, filas)),
      h("p", {}, `Híbrido: ${Math.round(modelo.alpha_hibrido * 100)} % colaborativo (ALS) y ${100 - Math.round(modelo.alpha_hibrido * 100)} % contenido.`));
  } catch (e) {
    estado("No se pudo cargar el modelo: " + e.message, true);
  }
}
iniciar();
