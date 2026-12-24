import { isImage, postJSON, readAsDataURL } from "./api.js";
import { setupBatch } from "./batch.js";
import {
  cityName as localCityName, continentName, coordinates, getLanguage, LANGUAGES, percent, points,
  setLanguage, t,
} from "./i18n.js";
import {
  clickedPlace, drawBaseMap, drawLabel, drawRing, drawStar, hasPlace, LABEL_HEIGHT, P, project,
} from "./map.js";
import { drawPixelText } from "./pixels.js";
import { setupTeach } from "./teach.js";

const $ = (id) => document.getElementById(id);
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const MODEL_COLORS = { "vit": "--vit", "dino-frozen": "--dino-frozen", "dino-tuned": "--dino-tuned" };
const CUSTOM_COLORS = ["#e8743b", "#d94f8a", "#3fb5c0", "#b0b83a"]; // models you teach
const ELSEWHERE = "__elsewhere";

// `verdict` is what the verdict line shows, kept as data so it can be re-rendered
// in the other language: {type: "waiting" | "casting" | "result" | "error", key?}.
// `upload` is true for your own photos, whose real city you can mark.
const state = {
  info: null, request: 0, results: null, truth: null, verdict: { type: "waiting" },
  payload: null, upload: false, picking: false, view: "guess",
  explain: { on: false, model: null, cache: {}, busy: false },
};

function color(key) {
  if (MODEL_COLORS[key]) return getComputedStyle(document.documentElement).getPropertyValue(MODEL_COLORS[key]).trim();
  const custom = state.info.models.filter((m) => m.custom);
  return CUSTOM_COLORS[Math.max(0, custom.findIndex((m) => m.key === key)) % CUSTOM_COLORS.length];
}
const available = () => state.info.models.filter((m) => m.available);
const cityName = (city) => localCityName(city, state.info.cities[city]?.name ?? city);
const modelLabel = (model) => t("models")[model.key] || model.label;
// Where a photo was taken, in the current language: a city, a named place, or coordinates.
const placeName = (truth) =>
  truth.city ? cityName(truth.city) : truth.name ?? coordinates(truth.lat, truth.lon, 1);
const errorText = (error) => t("errors")[error.code] || error.message;

// What batch.js and teach.js use from here.
const app = {
  get info() { return state.info; },
  available, color, cityName, modelLabel, errorText,
  openInGuess: (file, truthCity) => {
    setView("guess");
    useFile(file, truthCity);
  },
  showView: (view) => setView(view),
  reloadInfo,
};
let batch;
let teach;

// --- Setup ------------------------------------------------------------------------
async function start() {
  setLanguage(getLanguage());
  drawTitles();
  bindLanguageSwitch();
  try {
    await loadInfo();
  } catch {
    $("error-text").textContent = t("offline");
    $("error-hint").innerHTML = t("offlineHint"); // a fixed string from i18n.js
    $("error-screen").hidden = false;
    return;
  }
  batch = setupBatch(app);
  teach = setupTeach(app);
  bindTabs();
  bindDropZone();
  bindPhotoTools();
  bindMap();
  render();
  $("main-screen").hidden = false;
  window.addEventListener("resize", () => drawHeat());
  // ?example=tokyo.jpg runs that example right away.
  const requested = new URLSearchParams(location.search).get("example");
  const example = state.info.examples.find((e) => e.file === requested);
  if (example) guess({ example: example.file }, exampleUrl(example), example.truth);
}

async function loadInfo() {
  const response = await fetch("/api/info");
  if (!response.ok) throw new Error(`server answered ${response.status}`);
  state.info = await response.json();
}

// After teaching or removing a model the models and cities change, so guess the
// current photo again to include (or drop) that model.
async function reloadInfo() {
  await loadInfo();
  if (state.results && state.payload) {
    guess(state.payload, $("preview").src, state.truth, { upload: state.upload });
  }
  render();
}

function drawTitles() {
  $("subtitle").dataset.text = t("subtitle");
  for (const canvas of document.querySelectorAll("canvas.pixel-title")) {
    drawPixelText(canvas, canvas.dataset.text, {
      scale: Number(canvas.dataset.scale || 4),
      color: canvas.dataset.color || undefined,
    });
  }
}

function bindLanguageSwitch() {
  const buttons = [...$("lang-switch").querySelectorAll("button")];
  const mark = () => buttons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === getLanguage())));
  mark();
  for (const button of buttons) {
    button.addEventListener("click", () => {
      if (!LANGUAGES.includes(button.dataset.lang) || button.dataset.lang === getLanguage()) return;
      setLanguage(button.dataset.lang);
      mark();
      drawTitles();
      if (state.info) render();
    });
  }
}

function bindTabs() {
  for (const tab of document.querySelectorAll("#tabs [role=tab]")) {
    tab.addEventListener("click", () => setView(tab.dataset.view));
  }
}

function setView(view) {
  state.view = view;
  for (const tab of document.querySelectorAll("#tabs [role=tab]")) {
    const selected = tab.dataset.view === view;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  for (const panel of document.querySelectorAll(".view")) panel.hidden = panel.id !== `view-${view}`;
  if (view === "guess") { drawMap(); drawHeat(); }
  if (view === "teach") teach.render();
}

// Everything that has text, in the current language. Safe to call again at any time.
function render() {
  $("lang-switch").setAttribute("aria-label", t("langSwitch"));
  $("titlebar-text").textContent = t("titlebar")(available().length, Object.keys(state.info.cities).length);
  $("device").textContent = t("device")(state.info.device === "cuda" ? "GPU" : "CPU");
  for (const tab of document.querySelectorAll("#tabs [role=tab]")) tab.textContent = t("tabs")[tab.dataset.view];
  $("drop-text").textContent = t("dropText");
  $("examples-label").textContent = t("examplesLabel");
  $("map").setAttribute("aria-label", t("mapAria"));
  showMapLabel();
  buildExamples();
  buildLegend();
  renderCards({ casting: state.verdict.type === "casting" });
  showVerdict();
  showTruth();
  renderPhotoTools();
  drawMap();
  batch.render();
  teach.render();
}

function showMapLabel() {
  $("map-label").textContent = state.picking ? t("pickPrompt") : t("mapLabel");
  $("map-label").classList.toggle("prompt", state.picking);
  $("map").classList.toggle("picking", state.picking);
}

function buildExamples() {
  const box = $("examples");
  box.replaceChildren();
  if (!state.info.examples.length) {
    $("examples-label").hidden = true;
    return;
  }
  for (const example of state.info.examples) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "example";
    const label = example.truth ? placeName(example.truth) : example.file.replace(/\.[^.]+$/, "");
    button.setAttribute("aria-label", t("exampleAria")(label));
    const img = document.createElement("img");
    img.src = exampleUrl(example);
    img.alt = "";
    const caption = document.createElement("span");
    caption.className = "example-caption";
    caption.textContent = label;
    if (example.truth && !example.truth.city) button.title = t("notOneOf28")(label);
    button.append(img, caption);
    button.addEventListener("click", () => guess({ example: example.file }, img.src, example.truth));
    box.append(button);
  }
}

const exampleUrl = (example) => `/examples/${encodeURIComponent(example.file)}`;

function buildLegend() {
  const legend = $("legend");
  legend.replaceChildren();
  for (const model of available()) {
    const item = document.createElement("li");
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = color(model.key);
    item.append(swatch, modelLabel(model));
    legend.append(item);
  }
}

function bindDropZone() {
  const zone = $("drop-zone");
  const input = $("file-input");
  input.addEventListener("change", () => input.files[0] && useFile(input.files[0]));
  zone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      input.click();
    }
  });
  zone.addEventListener("dragover", (event) => {
    event.preventDefault();
    zone.classList.add("dragging");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragging"));
  zone.addEventListener("drop", (event) => {
    event.preventDefault();
    zone.classList.remove("dragging");
    const file = event.dataTransfer.files[0];
    if (file) useFile(file);
  });
  // Pasting an image from the clipboard works too.
  window.addEventListener("paste", (event) => {
    if (state.view !== "guess") return;
    const file = [...event.clipboardData.files].find((f) => f.type.startsWith("image/"));
    if (file) useFile(file);
  });
}

// Your own photo. `truthCity` is set when the batch view already knows its city.
async function useFile(file, truthCity = null) {
  if (!isImage(file)) {
    setVerdict({ type: "error", key: "notAnImage" });
    return;
  }
  const truth = truthCity ? cityTruth(truthCity) : null;
  guess({ image: await readAsDataURL(file) }, URL.createObjectURL(file), truth, { upload: true });
}

function cityTruth(city) {
  const place = state.info.cities[city];
  return { city, name: place.name, lat: place.lat, lon: place.lon };
}

// --- Guessing -----------------------------------------------------------------------
// `truth` is where the photo was really taken, when known.
async function guess(payload, previewUrl, truth = null, { upload = false } = {}) {
  const request = ++state.request;
  state.truth = truth;
  state.payload = payload;
  state.upload = upload;
  state.picking = false;
  state.explain.cache = {};
  const preview = $("preview");
  preview.src = previewUrl;
  preview.hidden = false;
  state.results = null;
  setVerdict({ type: "casting" });
  showTruth();
  showMapLabel();
  renderCards({ casting: true, animate: true });
  renderPhotoTools();
  drawMap();

  let data;
  try {
    data = await postJSON("/api/predict", payload);
  } catch (error) {
    if (request !== state.request) return;
    renderCards();
    const key = { bad_image: "badImage", too_large: "tooLarge" }[error.code];
    setVerdict(key ? { type: "error", key } : { type: "error", message: error.message });
    return;
  }
  if (request !== state.request) return; // a newer photo was picked meanwhile
  state.results = data.results;
  setVerdict({ type: "result" });
  renderCards({ animate: true });
  renderPhotoTools();
  drawMap();
  if (state.explain.on) requestExplain();
}

function verdictText() {
  const v = state.verdict;
  if (v.type === "waiting") return t("waiting");
  if (v.type === "casting") return t("casting");
  if (v.type === "error") return v.key ? t(v.key) : v.message;
  const firsts = available().map((m) => state.results[m.key]?.[0]?.city).filter(Boolean);
  const votes = {};
  for (const city of firsts) votes[city] = (votes[city] || 0) + 1;
  const [city, count] = Object.entries(votes).sort((a, b) => b[1] - a[1])[0];
  const total = firsts.length;
  if (total === 1) return t("saysOne")(cityName(city));
  if (count === total) return t("saysAll")(total, cityName(city));
  if (count > 1) return t("saysSome")(count, total, cityName(city));
  return t("disagree");
}

function setVerdict(verdict) {
  state.verdict = verdict;
  showVerdict();
}

function showVerdict() {
  const el = $("verdict");
  el.textContent = verdictText();
  el.className = `verdict ${state.verdict.type === "result" || state.verdict.type === "waiting" ? "" : state.verdict.type}`;
}

// The yellow bar under the verdict: where the photo was really taken. For your own
// photos it holds a picker, since only you know (and "I don't know" is fine).
function showTruth() {
  const el = $("truth");
  const { truth } = state;
  el.replaceChildren();
  el.hidden = !truth && !state.upload;
  if (el.hidden) return;
  if (!state.upload) {
    el.textContent = truth.city ? t("actual")(placeName(truth)) : t("actualUnknown")(placeName(truth));
    return;
  }
  const label = document.createElement("label");
  label.className = "truth-picker";
  const text = document.createElement("span");
  text.textContent = t("actualLabel");
  const select = document.createElement("select");
  select.id = "truth-select";
  const option = (value, name) => Object.assign(document.createElement("option"), { value, textContent: name });
  select.append(option("", t("pickUnknown")));
  const byName = (ids) => ids.sort((a, b) => cityName(a).localeCompare(cityName(b), getLanguage()));
  const cities = Object.keys(state.info.cities);
  const groups = [
    [t("pickKnown"), byName(cities.filter((c) => !state.info.cities[c].custom))],
    [t("pickYours"), byName(cities.filter((c) => state.info.cities[c].custom))],
  ];
  for (const [name, ids] of groups) {
    if (!ids.length) continue;
    const group = Object.assign(document.createElement("optgroup"), { label: name });
    group.append(...ids.map((c) => option(c, cityName(c))));
    select.append(group);
  }
  select.append(option(ELSEWHERE, t("pickElsewhere")));
  select.value = state.picking || (truth && !truth.city) ? ELSEWHERE : truth?.city ?? "";
  select.addEventListener("change", () => {
    state.picking = select.value === ELSEWHERE;
    state.truth = select.value && !state.picking ? cityTruth(select.value) : null;
    showMapLabel();
    showTruth();
    renderCards();
    drawMap();
  });
  label.append(text, select);
  el.append(label);
  if (truth && !truth.city) {
    const where = document.createElement("span");
    where.className = "truth-coords";
    where.textContent = coordinates(truth.lat, truth.lon, 1);
    el.append(where);
  }
}

// How a model did on a photo whose city is known: right, 2nd, 3rd or missed.
function outcome(guesses) {
  if (!state.truth?.city || !guesses) return null;
  const rank = guesses.findIndex((g) => g.city === state.truth.city);
  if (rank === 0) return { text: t("right"), kind: "right" };
  if (rank > 0) return { text: t("close")(rank + 1), kind: "close" };
  return { text: t("missed"), kind: "missed" };
}

// --- Result cards --------------------------------------------------------------------
// `animate`: cards pop in and bars fill in steps, for new results only (not when
// the language or the actual city changes).
function renderCards({ casting = false, animate = false } = {}) {
  const cards = $("cards");
  cards.replaceChildren();
  cards.classList.toggle("many", state.info.models.length > 3);
  for (const model of state.info.models) {
    const card = document.createElement("article");
    card.className = animate ? "card enter" : "card";
    const head = document.createElement("div");
    head.className = "card-head";
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = color(model.key);
    const title = document.createElement("span");
    title.className = "card-title";
    title.textContent = modelLabel(model);
    const note = document.createElement("span");
    note.className = "card-note";
    note.textContent = model.custom
      ? t("customNote")(28 + model.newCities.length)
      : t("notes")[model.key] || "";
    head.append(swatch, title, note);
    card.append(head);

    if (!model.available) {
      card.classList.add("missing");
      card.append(t("missingWeights"));
      cards.append(card);
      continue;
    }
    const guesses = state.results?.[model.key];
    if (!guesses) card.classList.add(casting ? "casting" : "idle");
    for (let i = 0; i < 3; i++) {
      card.append(row(i, guesses?.[i], color(model.key), animate));
    }
    if (guesses) {
      const footer = document.createElement("div");
      footer.className = "card-foot";
      const continent = document.createElement("span");
      const where = state.info.cities[guesses[0].city]?.continent;
      continent.textContent = where ? t("continent")(continentName(where)) : t("newCity");
      footer.append(continent);
      const result = outcome(guesses);
      if (result) {
        const badge = document.createElement("span");
        badge.className = `badge ${result.kind}`;
        badge.textContent = result.text;
        footer.append(badge);
      }
      card.append(footer);
    }
    cards.append(card);
  }
}

function row(index, guess, fill, animate) {
  const el = document.createElement("div");
  el.className = index === 0 ? "row first" : "row";
  if (guess && guess.city === state.truth?.city) el.classList.add("is-truth");
  const rank = document.createElement("span");
  rank.className = "rank";
  rank.textContent = `${index + 1}.`;
  const city = document.createElement("span");
  city.className = "city";
  city.textContent = guess ? cityName(guess.city) : "?";
  const bar = document.createElement("span");
  bar.className = "bar";
  const level = document.createElement("span");
  level.style.background = fill;
  bar.append(level);
  const pct = document.createElement("span");
  pct.className = "pct";
  pct.textContent = guess ? percent(guess.p) : "";
  el.append(rank, city, bar, pct);
  if (guess) {
    const fillBar = () => { level.style.width = `${Math.max(guess.p * 100, 1)}%`; };
    // Otherwise set the width after insertion, so the bar fills in steps.
    if (reducedMotion || !animate) fillBar();
    else requestAnimationFrame(() => requestAnimationFrame(fillBar));
  }
  return el;
}

// --- Where it looked ------------------------------------------------------------------
function bindPhotoTools() {
  $("explain-toggle").addEventListener("click", () => {
    state.explain.on = !state.explain.on;
    if (state.explain.on && !available().some((m) => m.key === state.explain.model)) {
      state.explain.model = available().some((m) => m.key === "dino-frozen") ? "dino-frozen" : available()[0].key;
    }
    renderPhotoTools();
    if (state.explain.on) requestExplain();
  });
}

function renderPhotoTools() {
  $("photo-tools").hidden = !state.results;
  const toggle = $("explain-toggle");
  toggle.setAttribute("aria-pressed", String(state.explain.on));
  toggle.textContent = state.explain.busy ? t("explainBusy") : t("explainToggle");
  toggle.classList.toggle("busy", state.explain.busy);
  const chooser = $("explain-models");
  chooser.hidden = !state.explain.on;
  chooser.setAttribute("aria-label", t("explainFor"));
  chooser.replaceChildren();
  for (const model of available()) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "model-chip";
    button.style.background = color(model.key);
    button.title = modelLabel(model);
    button.setAttribute("aria-label", modelLabel(model));
    button.setAttribute("aria-pressed", String(model.key === state.explain.model));
    button.addEventListener("click", () => {
      state.explain.model = model.key;
      renderPhotoTools();
      requestExplain();
    });
    chooser.append(button);
  }
  drawHeat();
}

async function requestExplain() {
  const { model } = state.explain;
  const request = state.request;
  const key = `${request}:${model}`;
  if (state.explain.cache[key] || !state.payload || !state.results) return;
  state.explain.busy = true;
  renderPhotoTools();
  try {
    const heat = await postJSON("/api/explain", { ...state.payload, model });
    if (request === state.request) state.explain.cache[key] = heat;
  } catch (error) {
    if (request === state.request) setVerdict({ type: "error", message: errorText(error) });
  } finally {
    state.explain.busy = false;
    if (request === state.request) renderPhotoTools();
  }
}

// The occlusion grid as pixel blocks over the photo: lit where blurring hurt the
// answer most, dimmed elsewhere. The photo is shown with object-fit: contain, so the
// grid gets the same scale and offset.
function drawHeat() {
  const canvas = $("heat");
  const caption = $("heat-caption");
  const heat = state.explain.on && state.explain.cache[`${state.request}:${state.explain.model}`];
  canvas.hidden = caption.hidden = !heat || state.view !== "guess";
  if (canvas.hidden) return;
  const preview = $("preview");
  const box = $("drop-zone").getBoundingClientRect();
  canvas.width = Math.round(box.width);
  canvas.height = Math.round(box.height);
  const scale = Math.min(box.width / preview.naturalWidth, box.height / preview.naturalHeight);
  const width = preview.naturalWidth * scale;
  const height = preview.naturalHeight * scale;
  const left = (box.width - width) / 2;
  const top = (box.height - height) / 2;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  heat.grid.forEach((cells, r) => {
    cells.forEach((value, c) => {
      const x0 = Math.round(left + (c * width) / heat.cols);
      const x1 = Math.round(left + ((c + 1) * width) / heat.cols);
      const y0 = Math.round(top + (r * height) / heat.rows);
      const y1 = Math.round(top + ((r + 1) * height) / heat.rows);
      ctx.fillStyle = `rgba(27, 22, 48, ${(0.62 * (1 - value)).toFixed(3)})`;
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      if (value > 0.35) {
        ctx.fillStyle = `rgba(255, 210, 94, ${(0.5 * value).toFixed(3)})`;
        ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      }
    });
  });
  const model = state.info.models.find((m) => m.key === heat.model);
  caption.textContent = heat.drop >= 0.001
    ? t("explainCaption")(modelLabel(model), cityName(heat.city), points(heat.drop))
    : t("explainFlat")(modelLabel(model));
}

// --- Map ----------------------------------------------------------------------------
function bindMap() {
  $("map").addEventListener("click", (event) => {
    if (!state.picking) return;
    const place = clickedPlace($("map"), event);
    if (!place) return;
    state.picking = false;
    state.truth = { city: null, name: null, ...place };
    showMapLabel();
    showTruth();
    renderCards();
    drawMap();
  });
}

const projectPlace = (place) => project(place.lat, place.lon);

function drawMap() {
  const cities = state.info.cities;
  const ctx = drawBaseMap($("map"), cities);
  const { truth } = state;
  if (!state.results) {
    if (truth && hasPlace(truth)) drawStar(ctx, truth.lat, truth.lon);
    return;
  }
  const guessed = available()
    .map((model) => [model.key, state.results[model.key]?.[0]?.city])
    .filter(([, city]) => city && hasPlace(cities[city]));
  const labels = new Set(guessed.map(([, city]) => city));

  // Labels first, markers on top, so a label never hides another city's marker.
  // Guess labels go above their marker, the actual city's label below its marker.
  let lastY = -1000;
  for (const city of [...labels].sort((a, b) => cities[a].lat - cities[b].lat)) {
    if (city === truth?.city) continue;
    const [x, y] = projectPlace(cities[city]);
    let labelY = y - LABEL_HEIGHT - 12 * P;
    if (Math.abs(labelY - lastY) < LABEL_HEIGHT + 4 * P) labelY = lastY - LABEL_HEIGHT - 4 * P; // keep nearby labels apart
    lastY = labelY;
    drawLabel(ctx, cityName(city), x, labelY, "#fff7e0");
  }
  if (truth && hasPlace(truth)) {
    const [x, y] = projectPlace(truth);
    drawLabel(ctx, `${t("mapActual")}: ${placeName(truth)}`, x, y + 15 * P, "#ffd25e"); // below the largest ring
    drawStar(ctx, truth.lat, truth.lon);
  }

  // One ring per model around its first guess; rings nest when models agree.
  const ringsAt = {};
  for (const [key, city] of guessed) {
    const ring = (ringsAt[city] = (ringsAt[city] || 0) + 1);
    drawRing(ctx, cities[city].lat, cities[city].lon, ring, color(key));
  }
}

start();
