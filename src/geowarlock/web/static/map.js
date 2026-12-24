// A pixel world map: Natural Earth land rasterized into tiles (see land.js). P is the
// size of one "pixel" on the canvas; markers and labels are drawn in whole P-sized
// pixels so they stay crisp and readable when the canvas is scaled down to fit.
import { LAND, LAND_ROWS } from "./land.js";
import { drawPixelTextAt, pixelTextWidth } from "./pixels.js";

export const P = 2;
const L = 2 * P; // label text pixel: twice the map's, so city names stay readable when scaled down
const TILE = 4 * P;
export const MAP = { width: LAND.cols * TILE, height: LAND.rows * TILE };
const SEA = "#1b1630";
const LAND_COLOR = "#3d2d66";
const LAND_EDGE = "#4f3b82";
export const GOLD = "#ffd25e";

const hasPlace = (place) => place && place.lat != null && place.lon != null;

export function project(lat, lon) {
  const x = ((lon - LAND.west) / (LAND.east - LAND.west)) * MAP.width;
  const y = ((LAND.north - lat) / (LAND.north - LAND.south)) * MAP.height;
  return [Math.round(x / P) * P, Math.round(y / P) * P];
}

// Where a click on the (scaled, letterboxed) canvas lands, as {lat, lon}, or null
// if it's outside the map.
export function clickedPlace(canvas, event) {
  const box = canvas.getBoundingClientRect();
  const scale = Math.min(box.width / MAP.width, box.height / MAP.height);
  const left = box.left + (box.width - MAP.width * scale) / 2;
  const top = box.top + (box.height - MAP.height * scale) / 2;
  const x = (event.clientX - left) / scale;
  const y = (event.clientY - top) / scale;
  if (x < 0 || y < 0 || x > MAP.width || y > MAP.height) return null;
  return {
    lat: Math.round((LAND.north - (y / MAP.height) * (LAND.north - LAND.south)) * 100) / 100,
    lon: Math.round((LAND.west + (x / MAP.width) * (LAND.east - LAND.west)) * 100) / 100,
  };
}

// Land, sea and a dot for every city; returns the drawing context for markers.
export function drawBaseMap(canvas, cities) {
  canvas.width = MAP.width;
  canvas.height = MAP.height;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = SEA;
  ctx.fillRect(0, 0, MAP.width, MAP.height);
  // Land tiles, with a lighter top edge where the tile above is sea, like a sprite.
  LAND_ROWS.forEach((cells, row) => {
    [...cells].forEach((cell, col) => {
      if (cell !== "#") return;
      ctx.fillStyle = LAND_COLOR;
      ctx.fillRect(col * TILE, row * TILE, TILE, TILE);
      if (row === 0 || LAND_ROWS[row - 1][col] !== "#") {
        ctx.fillStyle = LAND_EDGE;
        ctx.fillRect(col * TILE, row * TILE, TILE, P);
      }
    });
  });
  for (const city of Object.values(cities)) {
    if (!hasPlace(city)) continue;
    // No dark backing: on a coastal city it would read as sea and make the dot look offshore.
    const [x, y] = project(city.lat, city.lon);
    ctx.fillStyle = city.custom ? "#ffb26b" : "#cbbfe6";
    ctx.fillRect(x - P, y - P, 3 * P, 3 * P);
  }
  return ctx;
}

export function drawLabel(ctx, text, x, y, color) {
  const name = text.toUpperCase();
  const width = pixelTextWidth(name, L);
  const snap = (v) => Math.round(v / P) * P;
  const labelX = snap(Math.min(Math.max(x - width / 2, 3 * P), MAP.width - width - 3 * P));
  const labelY = snap(Math.min(Math.max(y, 3 * P), MAP.height - 8 * L - 3 * P));
  ctx.fillStyle = "rgba(27, 22, 48, 0.7)"; // translucent backing: readable, but land still shows
  ctx.fillRect(labelX - 2 * P, labelY - 2 * P, width + 2 * P, 8 * L + 4 * P);
  drawPixelTextAt(ctx, name, labelX, labelY, { color, scale: L });
}

export const LABEL_HEIGHT = 8 * L;

// A gold pixel star. No dark outline: around a coastal city it would read as sea.
export function drawStar(ctx, lat, lon, color = GOLD) {
  const [x, y] = project(lat, lon);
  const star = ["...#...", "...#...", ".#####.", "#######", ".#####.", "..#.#..", ".#...#."];
  ctx.fillStyle = color;
  star.forEach((line, dy) => {
    [...line].forEach((cell, dx) => {
      if (cell === "#") ctx.fillRect(x + (dx - 3) * P, y + (dy - 3) * P, P, P);
    });
  });
}

// A square ring; `size` 1, 2, 3... nests rings around the same city.
export function drawRing(ctx, lat, lon, size, color) {
  const [x, y] = project(lat, lon);
  const r = (3 + size * 3) * P;
  ctx.strokeStyle = color;
  ctx.lineWidth = 2 * P;
  ctx.strokeRect(x - r, y - r, 2 * r + P, 2 * r + P);
}

export { hasPlace };
