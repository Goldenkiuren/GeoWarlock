// "Teach a city": drop a folder with one subfolder of photos per new city. Each photo
// goes to the server, which keeps only its DINOv2 features; then a new head learns
// the new cities on top of the frozen model (see geowarlock/custom.py) and shows up
// as an extra model in "Guess a photo".
import { filesFromDrop, filesFromInput, isImage, postJSON, readAsDataURL, visible } from "./api.js";
import { coordinates, t } from "./i18n.js";
import { clickedPlace, drawBaseMap, drawLabel, drawStar, hasPlace, P, project } from "./map.js";

const NEW_CITY = "#ff9a4d";

export function setupTeach(app) {
  const $ = (id) => document.getElementById(id);
  const state = {
    run: 0, session: null, cities: [], total: 0, done: 0, phase: "idle", placing: null,
    result: null, error: null,
  };

  const minPhotos = () => app.info.teach.minPhotos;
  const usable = () => state.cities.filter((c) => !c.error && c.count > 0);
  const ready = () => state.phase === "ready" && usable().length > 0
    && usable().every((c) => c.count >= minPhotos());

  // Photos grouped by the folder they're in: "my_cities/amman/1.jpg" -> amman.
  function group(list) {
    const byFolder = new Map();
    for (const photo of list.filter(visible).filter(({ file }) => isImage(file))) {
      const parts = photo.path.split("/");
      const folder = parts.length > 1 ? parts[parts.length - 2] : "";
      if (!folder) continue;
      if (!byFolder.has(folder)) byFolder.set(folder, []);
      byFolder.get(folder).push(photo);
    }
    // The same order as geowarlock-add-cities (sorted by name), so both hold back the
    // same photos; a dropped folder's files come in no particular order.
    for (const photos of byFolder.values()) photos.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
    const folders = [...byFolder].sort(([a], [b]) => a.localeCompare(b));
    return folders.map(([folder, photos]) => ({
      folder, photos, id: null, name: folder, count: 0, gps: [], place: null, placedBy: null,
      error: null, thumbs: photos.slice(0, 6).map((p) => URL.createObjectURL(p.file)),
    }));
  }

  async function load(list) {
    const run = ++state.run;
    for (const city of state.cities) city.thumbs.forEach((url) => URL.revokeObjectURL(url));
    state.cities = group(list);
    state.session = crypto.randomUUID?.() ?? String(Math.random()).slice(2);
    state.total = state.cities.reduce((n, c) => n + c.photos.length, 0);
    state.done = 0;
    state.result = null;
    state.error = state.cities.length ? null : t("batchNoImages");
    state.phase = state.cities.length ? "reading" : "idle";
    state.placing = null;
    render();
    for (const city of state.cities) {
      for (const photo of city.photos) {
        if (run !== state.run) return;
        state.done++;
        if (city.error) continue;
        try {
          const data = await postJSON("/api/teach/photo", {
            session: state.session, city: city.folder, image: await readAsDataURL(photo.file),
          });
          Object.assign(city, { id: data.city, name: data.name, count: data.count });
          if (data.gps) city.gps.push(data.gps);
        } catch (error) {
          if (run !== state.run) return;
          if (error.code === "bad_image") continue; // skip a file that isn't a photo
          city.error = error.code === "known_city" ? `${city.name}: ${t("errors").known_city}` : app.errorText(error);
        }
        renderProgress();
      }
      if (city.gps.length) {
        const mean = (i) => city.gps.reduce((sum, p) => sum + p[i], 0) / city.gps.length;
        city.place = { lat: mean(0), lon: mean(1) };
        city.placedBy = "gps";
      }
      render();
    }
    if (run !== state.run) return;
    state.phase = "ready";
    render();
  }

  async function train() {
    if (!ready()) return;
    const run = state.run;
    state.phase = "training";
    render();
    const places = {};
    for (const city of usable()) if (city.place) places[city.id] = city.place;
    try {
      const result = await postJSON("/api/teach/train", {
        session: state.session, name: $("teach-name").value.trim(), places,
      });
      if (run !== state.run) return;
      state.result = { ...result, cities: usable().map((c) => ({ id: c.id, name: c.name })) };
      state.phase = "done";
      await app.reloadInfo();
    } catch (error) {
      if (run !== state.run) return;
      state.error = app.errorText(error);
      state.phase = "ready";
    }
    render();
  }

  async function remove(model) {
    if (!window.confirm(t("teachRemoveConfirm")(model.label))) return;
    try {
      await postJSON("/api/teach/remove", { model: model.key });
      if (state.result?.key === model.key) state.result = null;
      await app.reloadInfo();
    } catch (error) {
      state.error = app.errorText(error);
      render();
    }
  }

  function bind() {
    const zone = $("teach-drop");
    const input = $("teach-input");
    input.addEventListener("change", () => { load(filesFromInput(input)); input.value = ""; });
    zone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); input.click(); }
    });
    zone.addEventListener("dragover", (event) => { event.preventDefault(); zone.classList.add("dragging"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("dragging"));
    zone.addEventListener("drop", async (event) => {
      event.preventDefault();
      zone.classList.remove("dragging");
      if (!app.info.teach.blocked) load(await filesFromDrop(event.dataTransfer));
    });
    $("teach-train").addEventListener("click", train);
    $("teach-map").addEventListener("click", (event) => {
      if (state.placing === null) return;
      const place = clickedPlace($("teach-map"), event);
      if (!place) return;
      Object.assign(state.cities[state.placing], { place, placedBy: "map" });
      state.placing = null;
      render();
    });
  }

  // --- Drawing -----------------------------------------------------------------------
  function renderProgress() {
    const progress = $("teach-progress");
    const busy = state.phase === "reading" || state.phase === "training";
    progress.hidden = !busy;
    progress.querySelector("span").style.width = state.phase === "training" ? "100%"
      : `${state.total ? (100 * state.done) / state.total : 0}%`;
    progress.classList.toggle("pulsing", state.phase === "training");
    progress.querySelector("em").textContent = state.phase === "training" ? t("teachTraining")
      : busy ? t("teachReading")(Math.min(state.done, state.total), state.total) : "";
  }

  function cityRow(city, index) {
    const row = document.createElement("div");
    row.className = `teach-city${city.error ? " error" : ""}${state.placing === index ? " placing" : ""}`;
    const head = document.createElement("div");
    head.className = "teach-city-head";
    const name = document.createElement("strong");
    name.textContent = city.name;
    const count = document.createElement("span");
    count.className = "teach-count";
    count.textContent = t("teachPhotos")(city.count || city.photos.length);
    head.append(name, count);
    const thumbs = document.createElement("div");
    thumbs.className = "teach-thumbs";
    for (const url of city.thumbs) {
      const img = document.createElement("img");
      img.src = url;
      img.alt = "";
      thumbs.append(img);
    }
    const status = document.createElement("div");
    status.className = "teach-status";
    if (city.error) {
      status.textContent = city.error;
    } else {
      const where = document.createElement("span");
      where.textContent = city.placedBy === "gps" ? `${t("teachGps")} · ${coordinates(city.place.lat, city.place.lon)}`
        : city.placedBy === "map" ? `${t("teachPlaced")} · ${coordinates(city.place.lat, city.place.lon, 1)}`
        : state.placing === index ? t("teachPlacing") : t("teachUnplaced");
      status.append(where);
      if (state.phase === "ready" && city.count < minPhotos()) {
        const few = document.createElement("span");
        few.className = "teach-few";
        few.textContent = t("teachNeedsMore")(minPhotos());
        status.append(few);
      }
      if (state.phase === "ready" || state.phase === "reading") {
        const place = document.createElement("button");
        place.type = "button";
        place.className = "pixel-button small";
        place.textContent = t("teachPlace");
        place.setAttribute("aria-pressed", String(state.placing === index));
        place.addEventListener("click", () => {
          state.placing = state.placing === index ? null : index;
          render();
        });
        status.append(place);
      }
    }
    row.append(head, thumbs, status);
    return row;
  }

  function drawTeachMap() {
    const ctx = drawBaseMap($("teach-map"), app.info.cities);
    for (const city of state.cities) {
      if (city.error || !hasPlace(city.place)) continue;
      const [x, y] = project(city.place.lat, city.place.lon);
      drawLabel(ctx, city.name, x, y + 6 * P, NEW_CITY);
      drawStar(ctx, city.place.lat, city.place.lon, NEW_CITY);
    }
  }

  function renderResult() {
    const box = $("teach-result");
    box.hidden = !state.result;
    if (!state.result) return;
    const model = app.info.models.find((m) => m.key === state.result.key);
    const title = document.createElement("p");
    title.className = "teach-done";
    title.textContent = t("teachDone")(model?.label ?? state.result.key);
    const label = document.createElement("p");
    label.className = "label";
    label.textContent = t("teachHoldout");
    const list = document.createElement("ul");
    list.className = "holdout";
    for (const city of state.result.cities) {
      const [right, total] = state.result.holdout[city.id] ?? [0, 0];
      const item = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = city.name;
      const score = document.createElement("span");
      score.textContent = `${right}/${total}`;
      item.append(name, score);
      list.append(item);
    }
    const tryIt = document.createElement("button");
    tryIt.type = "button";
    tryIt.className = "pixel-button primary";
    tryIt.textContent = t("teachTry");
    tryIt.addEventListener("click", () => app.showView("guess"));
    box.replaceChildren(title, label, list, tryIt);
  }

  function renderYours() {
    const list = $("teach-yours");
    list.replaceChildren();
    const mine = app.info.models.filter((m) => m.custom);
    if (!mine.length) {
      const none = document.createElement("li");
      none.className = "none";
      none.textContent = t("teachNone");
      list.append(none);
    }
    for (const model of mine) {
      const item = document.createElement("li");
      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.background = app.color(model.key);
      const name = document.createElement("span");
      name.className = "your-name";
      name.textContent = model.label;
      const cities = document.createElement("span");
      cities.className = "your-cities";
      cities.textContent = model.newCities.map((c) => app.cityName(c)).join(", ");
      const remove_ = document.createElement("button");
      remove_.type = "button";
      remove_.className = "pixel-button small";
      remove_.textContent = t("teachRemove");
      remove_.addEventListener("click", () => remove(model));
      item.append(swatch, name, cities, remove_);
      list.append(item);
    }
  }

  function render() {
    const blocked = app.info.teach.blocked;
    $("teach-intro").textContent = t("teachIntro");
    $("teach-drop-text").textContent = t("teachDrop");
    $("teach-drop").classList.toggle("disabled", Boolean(blocked));
    $("teach-input").disabled = Boolean(blocked);
    $("teach-map-label").textContent = state.placing !== null ? t("teachPlacing") : t("teachMapLabel");
    $("teach-map-label").classList.toggle("prompt", state.placing !== null);
    $("teach-map").classList.toggle("picking", state.placing !== null);
    $("teach-name-label").textContent = t("teachName");
    $("teach-name").placeholder = usable().map((c) => c.name).join(" + ");
    $("teach-train").textContent = t("teachTrain");
    $("teach-train").disabled = !ready();
    $("teach-yours-label").textContent = t("teachYours");
    const message = blocked ? t("errors")[blocked] : state.error;
    $("teach-message").hidden = !message;
    $("teach-message").textContent = message || "";
    $("teach-cities").replaceChildren(...state.cities.map(cityRow));
    renderProgress();
    renderResult();
    renderYours();
    drawTeachMap();
  }

  bind();
  return { render };
}
