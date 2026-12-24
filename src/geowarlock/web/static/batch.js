// "Test a batch": drop many photos or a folder, and see how often each model is right.
// The server reads each photo's true city from its folder or file name
// (tokyo/IMG_1.jpg, sao_paulo_2.jpg, tk2.png); photos without one are guessed but
// not scored.
import { filesFromDrop, filesFromInput, isImage, postJSON, readAsDataURL, visible } from "./api.js";
import { percent, t } from "./i18n.js";

const MAX_PHOTOS = 500;

export function setupBatch(app) {
  const $ = (id) => document.getElementById(id);
  const state = { items: [], rows: [], run: 0, done: 0, capped: false, noImages: false };

  async function load(list) {
    const run = ++state.run;
    for (const item of state.items) URL.revokeObjectURL(item.url);
    const photos = list.filter(visible).filter(({ file }) => isImage(file));
    photos.sort((a, b) => a.path.localeCompare(b.path, undefined, { numeric: true }));
    state.noImages = !photos.length;
    state.capped = photos.length > MAX_PHOTOS;
    state.items = photos.slice(0, MAX_PHOTOS).map((photo) => ({
      ...photo, url: URL.createObjectURL(photo.file), truth: null, results: null, error: null,
    }));
    state.done = 0;
    buildRows();
    render();
    for (const [i, item] of state.items.entries()) {
      try {
        const data = await postJSON("/api/predict", { image: await readAsDataURL(item.file), name: item.path });
        if (run !== state.run) return;
        item.results = data.results;
        item.truth = data.truth;
      } catch (error) {
        if (run !== state.run) return;
        item.error = app.errorText(error);
      }
      state.done = i + 1;
      fillRow(i);
      renderSummary();
    }
  }

  function bind() {
    const zone = $("batch-drop");
    const input = $("batch-input");
    const folderInput = $("batch-folder-input");
    input.addEventListener("change", () => { load(filesFromInput(input)); input.value = ""; });
    folderInput.addEventListener("change", () => { load(filesFromInput(folderInput)); folderInput.value = ""; });
    $("batch-folder").addEventListener("click", () => folderInput.click());
    zone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); input.click(); }
    });
    zone.addEventListener("dragover", (event) => { event.preventDefault(); zone.classList.add("dragging"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("dragging"));
    zone.addEventListener("drop", async (event) => {
      event.preventDefault();
      zone.classList.remove("dragging");
      load(await filesFromDrop(event.dataTransfer));
    });
  }

  // --- The photo list ------------------------------------------------------------------
  function buildRows() {
    const list = $("batch-list");
    state.rows = state.items.map((item) => {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "photo-row pending";
      row.addEventListener("click", () => app.openInGuess(item.file, item.truth));
      return row;
    });
    list.replaceChildren(...state.rows);
    state.items.forEach((_, i) => fillRow(i));
  }

  function fillRow(i) {
    const item = state.items[i];
    const row = state.rows[i];
    row.title = t("batchOpen");
    row.classList.toggle("pending", !item.results && !item.error);
    const thumb = document.createElement("img");
    thumb.src = item.url;
    thumb.alt = "";
    thumb.loading = "lazy";
    const meta = document.createElement("span");
    meta.className = "photo-meta";
    const name = document.createElement("span");
    name.className = "photo-name";
    name.textContent = item.path.split("/").slice(-2).join("/");
    const truth = document.createElement("span");
    truth.className = "photo-truth";
    truth.textContent = item.truth ? `${t("actualLabel")} ${app.cityName(item.truth)}` : item.results ? "?" : "";
    meta.append(name, truth);
    const pills = document.createElement("span");
    pills.className = "pills";
    if (item.error) {
      pills.textContent = item.error;
      pills.classList.add("error");
    }
    for (const model of item.error ? [] : app.available()) {
      const guesses = item.results?.[model.key];
      const pill = document.createElement("span");
      pill.className = "pill";
      pill.style.borderLeftColor = app.color(model.key);
      pill.title = app.modelLabel(model);
      if (guesses) {
        pill.textContent = app.cityName(guesses[0].city);
        if (item.truth) {
          const rank = guesses.findIndex((g) => g.city === item.truth);
          pill.classList.add(rank === 0 ? "right" : rank > 0 ? "close" : "missed");
        }
      } else {
        pill.textContent = "…";
      }
      pills.append(pill);
    }
    row.replaceChildren(thumb, meta, pills);
  }

  // --- Scores ------------------------------------------------------------------------
  function renderSummary() {
    const total = state.items.length;
    const running = total && state.done < total;
    const progress = $("batch-progress");
    progress.hidden = !running;
    progress.querySelector("span").style.width = `${total ? (100 * state.done) / total : 0}%`;
    progress.querySelector("em").textContent = running ? t("batchProgress")(state.done + 1, total) : "";

    const scored = state.items.filter((item) => item.results && item.truth);
    const unscored = state.items.filter((item) => item.results && !item.truth).length;
    const verdict = $("batch-verdict");
    verdict.textContent = state.noImages ? t("batchNoImages")
      : !total ? t("batchIdle")
      : scored.length ? t("batchVerdict")(scored.length)
      : running ? t("batchProgress")(state.done + 1, total)
      : t("batchNoneScored");
    verdict.classList.toggle("error", state.noImages);
    const notes = [];
    if (unscored) notes.push(t("batchUnscored")(unscored));
    if (state.capped) notes.push(t("batchCapped")(MAX_PHOTOS));
    $("batch-notes").textContent = notes.join(" ");

    const box = $("batch-scores");
    box.replaceChildren();
    for (const model of app.available()) {
      let right = 0;
      let top3 = 0;
      for (const item of scored) {
        const rank = item.results[model.key]?.findIndex((g) => g.city === item.truth) ?? -1;
        if (rank === 0) right++;
        if (rank >= 0) top3++;
      }
      const card = document.createElement("article");
      card.className = `card score-card${scored.length ? "" : " idle"}`;
      const head = document.createElement("div");
      head.className = "card-head";
      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.background = app.color(model.key);
      const title = document.createElement("span");
      title.className = "card-title";
      title.textContent = app.modelLabel(model);
      const share = document.createElement("span");
      share.className = "score-pct";
      share.textContent = scored.length ? percent(right / scored.length) : "";
      head.append(swatch, title, share);
      const bar = document.createElement("span");
      bar.className = "bar";
      const level = document.createElement("span");
      level.style.background = app.color(model.key);
      level.style.width = `${scored.length ? (100 * right) / scored.length : 0}%`;
      bar.append(level);
      const foot = document.createElement("div");
      foot.className = "card-foot";
      const big = document.createElement("span");
      big.className = "score-right";
      big.textContent = t("batchRight")(right, scored.length);
      const small = document.createElement("span");
      small.textContent = t("batchTop3")(top3, scored.length);
      foot.append(big, small);
      card.append(head, bar, foot);
      box.append(card);
    }
  }

  function render() {
    $("batch-drop-text").textContent = t("batchDrop");
    $("batch-folder").textContent = t("batchFolder");
    $("batch-hint").textContent = t("batchHint");
    state.items.forEach((_, i) => fillRow(i));
    renderSummary();
  }

  bind();
  return { render };
}
