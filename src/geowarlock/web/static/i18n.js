// English and Portuguese text for the viewer. The language comes from ?lang=en|pt,
// then the last choice (saved in localStorage), then the browser's language.

const STRINGS = {
  en: {
    subtitle: "WHICH CITY IS THIS?",
    titlebar: (m, c) => `geowarlock: ${m} models, ${c} cities`,
    device: (d) => `runs locally on ${d}`,
    dropText: "Drop a street photo here\nor click to pick one",
    examplesLabel: "Or try one of these:",
    exampleAria: (place) => `Example photo taken in ${place}`,
    notOneOf28: (place) => `${place} isn't one of the 28 cities`,
    mapLabel: "Rings: each model's first guess. Gold star: where the photo was taken.",
    mapAria: "Map of the 28 cities with each model's first guess marked",
    waiting: "Waiting for a photo...",
    casting: "Casting",
    saysOne: (c) => `It says ${c}`,
    saysAll: (n, c) => `${{ 2: "Both", 3: "All three", 4: "All four" }[n] || `All ${n}`} say ${c}`,
    saysSome: (k, n, c) => `${k} of ${n} say ${c}`,
    disagree: "The models disagree",
    actual: (c) => `Actual city: ${c}`,
    actualUnknown: (c) => `Actual city: ${c} (not one of the 28)`,
    mapActual: "ACTUAL",
    right: "\u2713 right",
    close: (rank) => `~ ${rank === 2 ? "2nd" : "3rd"} guess`,
    missed: "\u2717 missed",
    continent: (c) => `continent: ${c}`,
    missingWeights: "Weights not found. See 'Install' in the README.",
    notAnImage: "That file isn't an image.",
    badImage: "Couldn't read that image.",
    tooLarge: "That image is too large (20 MB at most).",
    offline: "Can't reach the GeoWarlock server.",
    offlineHint: "Start it with <code>python -m geowarlock.web</code> and reload this page.",
    langSwitch: "Language",
    newCity: "new city",
    customNote: (n) => `your model · knows ${n} cities`,
    tabs: { guess: "Guess a photo", batch: "Test a batch", teach: "Teach a city" },
    // Marking where an uploaded photo was taken
    actualLabel: "Actual city:",
    pickUnknown: "I don't know",
    pickKnown: "The 28 cities",
    pickYours: "Your cities",
    pickElsewhere: "Somewhere else (click the map)",
    pickPrompt: "Click the map where the photo was taken.",
    // Where it looked
    explainToggle: "Where it looked",
    explainBusy: "Looking",
    explainFor: "Show it for",
    explainCaption: (m, c, pts) => `Blurring the lit-up part cuts ${m}'s confidence in ${c} by ${pts} points.`,
    explainFlat: (m) => `No single part matters much to ${m}: blurring any of it changes little.`,
    // Test a batch
    batchDrop: "Drop photos or a folder here\nor click to pick photos",
    batchFolder: "Pick a folder",
    batchHint: "Name photos or folders after their city to score them: tokyo/IMG_1.jpg, sao_paulo_2.jpg or tk2.png.",
    batchProgress: (i, n) => `Guessing ${i} of ${n}`,
    batchIdle: "Scores for each model appear here.",
    batchVerdict: (n) => `${n} photo${n === 1 ? "" : "s"} scored`,
    batchNoneScored: "None of these photos have a city in their name.",
    batchRight: (k, n) => `${k}/${n} right`,
    batchTop3: (k, n) => `in its top 3: ${k}/${n}`,
    batchUnscored: (n) => `${n} without a city in the name: guessed, not scored.`,
    batchNoImages: "No photos in what you dropped.",
    batchCapped: (n) => `Only the first ${n} photos are used.`,
    batchOpen: "Open this photo in Guess a photo",
    // Teach a city
    teachIntro: "Teach the frozen DINOv2 new cities from your own photos. It learns in seconds, and the 28 cities it knows stay as they are.",
    teachDrop: "Drop a folder with one subfolder per city\n(5+ photos each), or click to pick it",
    teachReading: (i, n) => `Reading photos ${i} of ${n}`,
    teachPhotos: (n) => `${n} photo${n === 1 ? "" : "s"}`,
    teachGps: "placed from the photos' GPS",
    teachPlaced: "placed on the map",
    teachUnplaced: "not on the map yet",
    teachPlace: "Place on map",
    teachPlacing: "Click the map where this city is",
    teachMapLabel: "Orange stars: your new cities. Click a city's \"Place on map\", then the map.",
    teachName: "Model name",
    teachTrain: "Teach it",
    teachTraining: "Training",
    teachDone: (name) => `${name} is ready. It's now a model in Guess a photo.`,
    teachHoldout: "Held-back photos it got right:",
    teachTry: "Try it",
    teachYours: "Your models",
    teachNone: "None yet.",
    teachRemove: "Remove",
    teachRemoveConfirm: (name) => `Remove ${name}? This deletes its file in custom_models/.`,
    teachNeedsMore: (n) => `needs ${n}+ photos`,
    errors: {
      known_city: "already one of the 28 cities",
      too_few_photos: "Each city needs at least 5 photos.",
      too_many_cities: "That's more cities than it can learn at once (12).",
      too_many_photos: "That's plenty of photos for one city (300).",
      no_photos: "Add some photos first.",
      bad_city: "Name each city's folder after the city.",
      no_bank: "Teaching needs best_models/msls_features.pth. See 'Install' in the README.",
      no_frozen: "Teaching needs the DINOv2 frozen weights. See 'Install' in the README.",
    },
    notes: {
      "vit": "baseline · 45.0% on Street View",
      "dino-frozen": "best on Street View · 73.6%",
      "dino-tuned": "best on validation · 94.6%",
    },
    models: { "vit": "ViT-B/16", "dino-frozen": "DINOv2 frozen", "dino-tuned": "DINOv2 fine-tuned" },
  },
  pt: {
    // The pixel title font has no accents, so this avoids "É".
    subtitle: "ADIVINHE A CIDADE!",
    titlebar: (m, c) => `geowarlock: ${m} modelos, ${c} cidades`,
    device: (d) => `roda localmente na ${d}`,
    dropText: "Solte uma foto de rua aqui\nou clique para escolher",
    examplesLabel: "Ou experimente uma destas:",
    exampleAria: (place) => `Foto de exemplo tirada em ${place}`,
    notOneOf28: (place) => `${place} não é uma das 28 cidades`,
    mapLabel: "Anéis: o primeiro palpite de cada modelo. Estrela dourada: onde a foto foi tirada.",
    mapAria: "Mapa das 28 cidades com o primeiro palpite de cada modelo marcado",
    waiting: "Esperando uma foto...",
    casting: "Conjurando",
    saysOne: (c) => `Ele diz ${c}`,
    saysAll: (n, c) => `${{ 2: "Os dois", 3: "Os três", 4: "Os quatro" }[n] || `Todos os ${n}`} dizem ${c}`,
    saysSome: (k, n, c) => `${k} de ${n} dizem ${c}`,
    disagree: "Os modelos discordam",
    actual: (c) => `Cidade real: ${c}`,
    actualUnknown: (c) => `Cidade real: ${c} (fora das 28)`,
    mapActual: "REAL",
    right: "\u2713 acertou",
    close: (rank) => `~ ${rank}º palpite`,
    missed: "\u2717 errou",
    continent: (c) => `continente: ${c}`,
    missingWeights: "Pesos não encontrados. Veja 'Install' no README.",
    notAnImage: "Esse arquivo não é uma imagem.",
    badImage: "Não foi possível ler essa imagem.",
    tooLarge: "Essa imagem é grande demais (no máximo 20 MB).",
    offline: "Não foi possível conectar ao servidor do GeoWarlock.",
    offlineHint: "Inicie com <code>python -m geowarlock.web</code> e recarregue a página.",
    langSwitch: "Idioma",
    newCity: "cidade nova",
    customNote: (n) => `seu modelo · conhece ${n} cidades`,
    tabs: { guess: "Adivinhar uma foto", batch: "Testar um lote", teach: "Ensinar uma cidade" },
    actualLabel: "Cidade real:",
    pickUnknown: "Não sei",
    pickKnown: "As 28 cidades",
    pickYours: "Suas cidades",
    pickElsewhere: "Outro lugar (clique no mapa)",
    pickPrompt: "Clique no mapa onde a foto foi tirada.",
    explainToggle: "Onde olhou",
    explainBusy: "Olhando",
    explainFor: "Mostrar para",
    explainCaption: (m, c, pts) => `Borrar a parte iluminada reduz em ${pts} pontos a confiança do ${m} em ${c}.`,
    explainFlat: (m) => `Nenhuma parte sozinha importa muito para o ${m}: borrar qualquer uma muda pouco.`,
    batchDrop: "Solte fotos ou uma pasta aqui\nou clique para escolher fotos",
    batchFolder: "Escolher uma pasta",
    batchHint: "Dê às fotos ou pastas o nome da cidade para pontuá-las: tokyo/IMG_1.jpg, sao_paulo_2.jpg ou tk2.png.",
    batchProgress: (i, n) => `Adivinhando ${i} de ${n}`,
    batchIdle: "A pontuação de cada modelo aparece aqui.",
    batchVerdict: (n) => `${n} foto${n === 1 ? "" : "s"} pontuada${n === 1 ? "" : "s"}`,
    batchNoneScored: "Nenhuma dessas fotos tem uma cidade no nome.",
    batchRight: (k, n) => `${k}/${n} certas`,
    batchTop3: (k, n) => `no top 3: ${k}/${n}`,
    batchUnscored: (n) => `${n} sem cidade no nome: adivinhadas, sem pontuação.`,
    batchNoImages: "Nenhuma foto no que você soltou.",
    batchCapped: (n) => `Só as primeiras ${n} fotos são usadas.`,
    batchOpen: "Abrir esta foto em Adivinhar uma foto",
    teachIntro: "Ensine novas cidades ao DINOv2 congelado com suas próprias fotos. Ele aprende em segundos, e as 28 cidades que já conhece continuam iguais.",
    teachDrop: "Solte uma pasta com uma subpasta por cidade\n(5+ fotos cada), ou clique para escolher",
    teachReading: (i, n) => `Lendo fotos ${i} de ${n}`,
    teachPhotos: (n) => `${n} foto${n === 1 ? "" : "s"}`,
    teachGps: "posicionada pelo GPS das fotos",
    teachPlaced: "marcada no mapa",
    teachUnplaced: "ainda fora do mapa",
    teachPlace: "Marcar no mapa",
    teachPlacing: "Clique no mapa onde fica esta cidade",
    teachMapLabel: "Estrelas laranja: suas cidades novas. Clique em \"Marcar no mapa\" de uma cidade, depois no mapa.",
    teachName: "Nome do modelo",
    teachTrain: "Ensinar",
    teachTraining: "Treinando",
    teachDone: (name) => `${name} está pronto. Agora é um modelo em Adivinhar uma foto.`,
    teachHoldout: "Fotos separadas para teste que ele acertou:",
    teachTry: "Experimentar",
    teachYours: "Seus modelos",
    teachNone: "Nenhum ainda.",
    teachRemove: "Remover",
    teachRemoveConfirm: (name) => `Remover ${name}? Isso apaga o arquivo dele em custom_models/.`,
    teachNeedsMore: (n) => `precisa de ${n}+ fotos`,
    errors: {
      known_city: "já é uma das 28 cidades",
      too_few_photos: "Cada cidade precisa de pelo menos 5 fotos.",
      too_many_cities: "São mais cidades do que ele aprende de uma vez (12).",
      too_many_photos: "Já são fotos de sobra para uma cidade (300).",
      no_photos: "Adicione algumas fotos primeiro.",
      bad_city: "Dê a cada pasta o nome da cidade.",
      no_bank: "Ensinar precisa de best_models/msls_features.pth. Veja 'Install' no README.",
      no_frozen: "Ensinar precisa dos pesos do DINOv2 congelado. Veja 'Install' no README.",
    },
    notes: {
      "vit": "referência · 45,0% no Street View",
      "dino-frozen": "melhor no Street View · 73,6%",
      "dino-tuned": "melhor na validação · 94,6%",
    },
    models: { "vit": "ViT-B/16", "dino-frozen": "DINOv2 congelado", "dino-tuned": "DINOv2 fine-tuned" },
  },
};

const CITY_NAMES_PT = {
  amsterdam: "Amsterdã", athens: "Atenas", berlin: "Berlim", budapest: "Budapeste",
  cph: "Copenhague", helsinki: "Helsinque", london: "Londres", moscow: "Moscou",
  sf: "São Francisco", stockholm: "Estocolmo", tokyo: "Tóquio", zurich: "Zurique",
};

const CONTINENTS_PT = {
  "Africa": "África", "Asia": "Ásia", "Europe": "Europa", "North America": "América do Norte",
  "Oceania": "Oceania", "South America": "América do Sul",
};

export const LANGUAGES = ["en", "pt"];
const STORAGE_KEY = "geowarlock-lang";

function initialLanguage() {
  const fromUrl = new URLSearchParams(location.search).get("lang");
  if (LANGUAGES.includes(fromUrl)) return fromUrl;
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (LANGUAGES.includes(saved)) return saved;
  } catch { /* storage can be blocked; fall through */ }
  return navigator.language?.toLowerCase().startsWith("pt") ? "pt" : "en";
}

let lang = initialLanguage();

export const getLanguage = () => lang;

export function setLanguage(next) {
  lang = next;
  try { localStorage.setItem(STORAGE_KEY, next); } catch { /* not saved, still switches */ }
  document.documentElement.lang = next === "pt" ? "pt-BR" : "en";
}

export const t = (key) => STRINGS[lang][key];

// `city` is a class id; `fallback` is the English display name from the server.
export const cityName = (city, fallback) => (lang === "pt" && CITY_NAMES_PT[city]) || fallback;
export const continentName = (name) => (lang === "pt" && CONTINENTS_PT[name]) || name;
// A place given by coordinates: "30.03°S 51.23°W" (O for oeste in Portuguese).
// `digits`: 2 for GPS, 1 for a click on the pixel map (one screen pixel is ~0.5°).
export const coordinates = (lat, lon, digits = 2) => {
  const num = (v) => Math.abs(v).toFixed(digits).replace(".", lang === "pt" ? "," : ".");
  const ew = lon < 0 ? (lang === "pt" ? "O" : "W") : (lang === "pt" ? "L" : "E");
  return `${num(lat)}°${lat < 0 ? "S" : "N"} ${num(lon)}°${ew}`;
};
export const points = (p) => {
  const text = (p * 100).toFixed(p * 100 >= 10 ? 0 : 1);
  return lang === "pt" ? text.replace(".", ",") : text;
};
export const percent = (p) => {
  const text = `${(p * 100).toFixed(1)}%`;
  return lang === "pt" ? text.replace(".", ",") : text;
};
