"""GeoWarlock in the browser: drop a street photo and see what all three models guess.

    python -m geowarlock.web          # or: geowarlock-web

Loads the models, then opens http://127.0.0.1:7861. Predictions use the same
five-crop inference as geowarlock-predict and geowarlock-eval, so the numbers
match. The page can also test a batch of photos, show where a model looked, and
teach the frozen DINOv2 new cities (models saved in custom_models/ load at start).
The server only listens on this machine.
"""

import argparse
import base64
import binascii
import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from geowarlock import custom
from geowarlock.cities import CITIES, CONTINENTS, COORDINATES, display_name
from geowarlock.explain import occlusion_map
from geowarlock.models import MODEL_SPECS, load_model
from geowarlock.photos import IMAGE_EXTENSIONS, city_from_path, open_image, slug
from geowarlock.predict import city_probabilities, default_device, top_k

STATIC_DIR = (Path(__file__).parent / "static").resolve()
# Example photos live in the repository, next to src/.
DEFAULT_EXAMPLES_DIR = Path(__file__).resolve().parents[3] / "assets" / "examples"
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}
MAX_BODY_BYTES = 30_000_000  # a base64-encoded photo of up to ~20 MB
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
MAX_TEACH_PHOTOS = 300  # per city, per teaching session
POST_ROUTES = {"/api/predict", "/api/explain", "/api/teach/photo", "/api/teach/train",
               "/api/teach/remove"}


class BadRequest(Exception):
    """A request the page can explain. `code` lets the page show the message in its own language."""

    def __init__(self, message: str, code: str = "bad_request"):
        super().__init__(message)
        self.code = code


class Oracle:
    """Holds the loaded models and runs one job at a time (there is one GPU)."""

    def __init__(self, examples_dir: Path, custom_dir: Path = custom.CUSTOM_DIR):
        self.device = default_device()
        self.examples_dir = examples_dir.resolve()
        self.custom_dir = custom_dir
        # key -> {"model", "classes", "label", "custom": description or None}
        self.models, self.missing = {}, {}
        for name, spec in MODEL_SPECS.items():
            print(f"Loading {spec.label}...")
            try:
                model = load_model(name, len(CITIES), device=self.device)
            except FileNotFoundError as error:
                self.missing[name] = str(error)
                print(f"  skipped: {error}")
                continue
            self.models[name] = {"model": model, "classes": CITIES, "label": spec.label,
                                 "custom": None}
        for path in custom.list_custom(custom_dir):
            try:
                self._add_custom(path)
                print(f"Loaded your model {self.models[custom.custom_key(path)]['label']}")
            except (ValueError, KeyError, RuntimeError, OSError) as error:
                print(f"  skipped {path.name}: {error}")
        self.bank = None
        self.sessions: dict[str, dict] = {}  # teaching sessions: photos waiting to train
        self.lock = threading.Lock()

    # --- Models ---------------------------------------------------------------------
    def _backbone(self):
        frozen = self.models.get("dino-frozen")
        return frozen and frozen["model"].backbone

    def _add_custom(self, path: Path) -> str:
        backbone = self._backbone()
        if backbone is None:
            raise ValueError("needs the DINOv2 frozen weights")
        model, info = custom.load_custom(path, backbone)
        self.models[info["key"]] = {"model": model, "classes": info["classes"],
                                    "label": info["name"], "custom": info}
        return info["key"]

    def new_city_names(self) -> dict[str, str]:
        names = {}
        for entry in self.models.values():
            if entry["custom"]:
                for city, place in entry["custom"]["new_cities"].items():
                    names[city] = place["name"]
        return names

    def can_teach(self) -> str | None:
        """None if teaching works, otherwise why not (an error code for the page)."""
        if self._backbone() is None:
            return "no_frozen"
        if not custom.FEATURE_BANK.is_file():
            return "no_bank"
        return None

    # --- Examples -------------------------------------------------------------------
    def example_files(self) -> list[str]:
        if not self.examples_dir.is_dir():
            return []
        return sorted(p.name for p in self.examples_dir.iterdir()
                      if p.suffix.lower() in IMAGE_EXTENSIONS)

    def examples(self) -> list[dict]:
        """Example photos with where they really are, from examples.json next to them.

        An entry is either {"city": <one of CITIES>} or, for a place the models
        don't know, {"name": ..., "lat": ..., "lon": ...}.
        """
        answers_file = self.examples_dir / "examples.json"
        answers = json.loads(answers_file.read_text()) if answers_file.is_file() else {}
        examples = []
        for name in self.example_files():
            answer = answers.get(name, {})
            city = answer.get("city")
            if city in CITIES:
                lat, lon = COORDINATES[city]
                truth = {"city": city, "name": display_name(city), "lat": lat, "lon": lon}
            elif {"name", "lat", "lon"} <= answer.keys():
                truth = {"city": None, "name": answer["name"],
                         "lat": answer["lat"], "lon": answer["lon"]}
            else:
                truth = None
            examples.append({"file": name, "truth": truth})
        return examples

    # --- What the page asks for -----------------------------------------------------
    def info(self) -> dict:
        models = [
            {"key": name, "label": spec.label, "available": name in self.models,
             "error": self.missing.get(name)}
            for name, spec in MODEL_SPECS.items()
        ]
        cities = {
            city: {"name": display_name(city), "continent": CONTINENTS[city],
                   "lat": COORDINATES[city][0], "lon": COORDINATES[city][1]}
            for city in CITIES
        }
        for key, entry in self.models.items():
            info = entry["custom"]
            if not info:
                continue
            models.append({"key": key, "label": entry["label"], "available": True,
                           "custom": True, "newCities": list(info["new_cities"]),
                           "holdout": info["holdout"]})
            for city, place in info["new_cities"].items():
                cities[city] = {"name": place["name"], "continent": None,
                                "lat": place["lat"], "lon": place["lon"], "custom": True}
        return {
            "device": self.device.type,
            "models": models,
            "cities": cities,
            "examples": self.examples(),
            "teach": {"blocked": self.can_teach(), "minPhotos": custom.MIN_PHOTOS,
                      "maxCities": custom.MAX_NEW_CITIES},
        }

    def predict(self, image: Image.Image, name: str | None = None) -> dict:
        """Top 3 of every model, plus the true city if the file name says it."""
        results = {}
        with self.lock:
            for key, entry in self.models.items():
                probs = city_probabilities(entry["model"], image, self.device)
                results[key] = [{"city": city, "p": round(p, 4)}
                                for city, p in top_k(probs, 3, entry["classes"])]
        truth = city_from_path(name, self.new_city_names()) if name else None
        return {"results": results, "truth": truth}

    def explain(self, image: Image.Image, key: str) -> dict:
        entry = self.models.get(key)
        if not entry:
            raise BadRequest(f"unknown model {key!r}")
        with self.lock:
            probs = city_probabilities(entry["model"], image, self.device)
            index = int(probs.argmax())
            heat = occlusion_map(entry["model"], image, index, self.device)
        return {**heat, "model": key, "city": entry["classes"][index]}

    # --- Teaching new cities ----------------------------------------------------------
    def teach_photo(self, session: str, folder: str, image: Image.Image) -> dict:
        blocked = self.can_teach()
        if blocked:
            raise BadRequest("teaching needs the DINOv2 frozen weights and the feature bank",
                             blocked)
        city, name = slug(folder), custom.pretty_name(folder)
        if not city:
            raise BadRequest("name each city's folder after the city", "bad_city")
        try:
            custom.check_new_city(city, name)
        except ValueError as error:
            raise BadRequest(str(error), "known_city") from None
        if len(self.sessions) > 8 and session not in self.sessions:
            self.sessions.pop(next(iter(self.sessions)))  # forget the oldest
        cities = self.sessions.setdefault(session, {})
        if city not in cities and len(cities) >= custom.MAX_NEW_CITIES:
            raise BadRequest("too many new cities at once", "too_many_cities")
        entry = cities.setdefault(city, {"name": name, "features": [], "gps": []})
        if len(entry["features"]) >= MAX_TEACH_PHOTOS:
            raise BadRequest("that's plenty of photos for one city", "too_many_photos")
        with self.lock:
            entry["features"].append(custom.photo_features(self._backbone(), image, self.device))
        gps = image.info.get("gps")
        if gps:
            entry["gps"].append(gps)
        return {"city": city, "name": name, "count": len(entry["features"]), "gps": gps}

    def teach_train(self, session: str, model_name: str, places: dict) -> dict:
        cities = self.sessions.get(session)
        if not cities:
            raise BadRequest("add some photos first", "no_photos")
        few = [c["name"] for c in cities.values() if len(c["features"]) < custom.MIN_PHOTOS]
        if few:
            raise BadRequest(f"need at least {custom.MIN_PHOTOS} photos of {', '.join(few)}",
                             "too_few_photos")
        model_name = (model_name or "").strip()[:40] or " + ".join(
            c["name"] for c in cities.values())
        new_cities = {}
        for city, entry in cities.items():
            place = places.get(city) if isinstance(places, dict) else None
            location = ((float(place["lat"]), float(place["lon"]))
                        if isinstance(place, dict) and {"lat", "lon"} <= place.keys()
                        else custom.mean_location(entry["gps"]))
            new_cities[city] = {"name": entry["name"], "lat": location and location[0],
                                "lon": location and location[1]}
        with self.lock:
            if self.bank is None:
                self.bank = custom.load_bank()
            base_head = self.models["dino-frozen"]["model"].head.state_dict()
            head_state, holdout = custom.train_new_cities(
                base_head, self.bank, {c: e["features"] for c, e in cities.items()})
            path = custom.save_custom(model_name, new_cities, head_state, holdout,
                                      self.custom_dir)
            key = self._add_custom(path)
        del self.sessions[session]
        return {"key": key, "holdout": holdout}

    def remove_custom(self, key: str) -> dict:
        entry = self.models.get(key)
        if not entry or not entry["custom"]:
            raise BadRequest(f"unknown model {key!r}")
        with self.lock:
            path = entry["custom"]["path"]
            del self.models[key]
            path.unlink(missing_ok=True)
        return {"removed": key}


def decode_image(data: dict, oracle: Oracle) -> Image.Image:
    """The request names an example photo or carries an uploaded one as a data URL."""
    if "example" in data:
        name = data["example"]
        if name not in oracle.example_files():
            raise BadRequest(f"unknown example {name!r}")
        return Image.open(oracle.examples_dir / name).convert("RGB")
    image = data.get("image")
    if not isinstance(image, str) or "," not in image:
        raise BadRequest("send an image as a data URL")
    try:
        raw = base64.b64decode(image.split(",", 1)[1], validate=True)
        return open_image(raw)  # upright, even for phone photos taken in portrait
    except (binascii.Error, UnidentifiedImageError, OSError) as error:
        raise BadRequest("that file isn't an image this viewer can read", "bad_image") from error


def _text(data: dict, key: str, limit: int = 300) -> str:
    value = data.get(key, "")
    if not isinstance(value, str):
        raise BadRequest(f"{key} must be text")
    return value[:limit]


def handle_post(oracle: Oracle, path: str, data: dict) -> dict:
    """Run one POST request's job and return the JSON answer."""
    if path == "/api/predict":
        return oracle.predict(decode_image(data, oracle), _text(data, "name") or None)
    if path == "/api/explain":
        return oracle.explain(decode_image(data, oracle), _text(data, "model"))
    if path == "/api/teach/photo":
        return oracle.teach_photo(_text(data, "session", 64), _text(data, "city", 80),
                                  decode_image(data, oracle))
    if path == "/api/teach/train":
        return oracle.teach_train(_text(data, "session", 64), _text(data, "name", 80),
                                  data.get("places") or {})
    if path == "/api/teach/remove":
        return oracle.remove_custom(_text(data, "model"))
    raise BadRequest("unknown endpoint")


def make_handler(oracle: Oracle, port: int):
    allowed_hosts = {f"{host}:{port}" for host in LOCAL_HOSTS} | LOCAL_HOSTS

    class Handler(BaseHTTPRequestHandler):
        server_version = "GeoWarlock"

        def log_message(self, format, *args):  # keep the terminal quiet
            pass

        def _host_ok(self) -> bool:
            # Rejects requests that reach this port under another host name (DNS rebinding).
            return self.headers.get("Host", "") in allowed_hosts

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: dict) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self._send(status, body, "application/json")

        def _file(self, root: Path, relative: str) -> None:
            file = (root / relative).resolve()
            if (not file.is_relative_to(root) or not file.is_file()
                    or file.suffix.lower() not in CONTENT_TYPES):
                return self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            self._send(HTTPStatus.OK, file.read_bytes(), CONTENT_TYPES[file.suffix.lower()])

        def do_GET(self):
            if not self._host_ok():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden host"})
            path = self.path.split("?", 1)[0]
            if path == "/api/info":
                return self._json(HTTPStatus.OK, oracle.info())
            if path.startswith("/examples/"):
                return self._file(oracle.examples_dir, path.removeprefix("/examples/"))
            self._file(STATIC_DIR, "index.html" if path == "/" else path.lstrip("/"))

        def do_POST(self):
            if not self._host_ok():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden host"})
            # Requiring JSON makes other web pages go through a CORS preflight,
            # which this server never allows.
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                return self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                                  {"error": "expected application/json"})
            path = self.path.split("?", 1)[0]
            if path not in POST_ROUTES:
                return self._json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                return self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                                  {"error": "that image is too large (20 MB at most)",
                                   "code": "too_large"})
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(data, dict):
                    raise BadRequest("expected a JSON object")
                result = handle_post(oracle, path, data)
            except BadRequest as error:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(error), "code": error.code})
            except json.JSONDecodeError as error:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            except Exception as error:  # inference failed: show it on the page
                return self._json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                  {"error": f"{type(error).__name__}: {error}"})
            self._json(HTTPStatus.OK, result)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--examples", type=Path, default=DEFAULT_EXAMPLES_DIR,
                        help="folder of example photos to offer on the page")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open the browser automatically")
    args = parser.parse_args()

    oracle = Oracle(args.examples)
    if not oracle.models:
        raise SystemExit("No model weights found. See 'Install' in the README.")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(oracle, args.port))
    url = f"http://127.0.0.1:{args.port}"
    print(f"\nGeoWarlock is ready at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nBye!")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
