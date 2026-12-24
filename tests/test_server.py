"""The web server's request handling, with a stand-in for the models."""

import base64
import io
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
from PIL import Image

from geowarlock.web import server


class FakeOracle:
    """Answers like the real Oracle, without loading any model."""

    def __init__(self, examples_dir):
        self.examples_dir = examples_dir
        self.seen = []

    def example_files(self):
        return ["tokyo.jpg"]

    def info(self):
        return {"device": "cpu", "models": [], "cities": {}, "examples": []}

    def predict(self, image, name=None):
        self.seen.append((image.size, name))
        return {"results": {"fake": [{"city": "tokyo", "p": 1.0}]},
                "truth": server.city_from_path(name) if name else None}


@pytest.fixture()
def api(tmp_path):
    Image.new("RGB", (32, 16)).save(tmp_path / "tokyo.jpg")
    oracle = FakeOracle(tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(oracle, 0))
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = server.make_handler(oracle, port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}", oracle
    httpd.shutdown()
    httpd.server_close()


def call(url, data=None, headers=None, method=None):
    body = json.dumps(data).encode() if isinstance(data, dict) else data
    headers = {"Content-Type": "application/json", **(headers or {})}
    request = urllib.request.Request(url, body, headers, method=method)
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def data_url(size=(20, 10)):
    buffer = io.BytesIO()
    Image.new("RGB", size, "blue").save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def test_info_and_static_page(api):
    base, _ = api
    status, body = call(f"{base}/api/info", method="GET")
    assert status == 200 and json.loads(body)["device"] == "cpu"
    status, body = call(f"{base}/", method="GET")
    assert status == 200 and b"GeoWarlock" in body


def test_predict_upload_with_name(api):
    base, oracle = api
    status, body = call(f"{base}/api/predict", {"image": data_url(), "name": "trip/tokyo/1.jpg"})
    assert status == 200
    assert json.loads(body)["truth"] == "tokyo"
    assert oracle.seen == [((20, 10), "trip/tokyo/1.jpg")]


def test_predict_example(api):
    base, oracle = api
    status, _ = call(f"{base}/api/predict", {"example": "tokyo.jpg"})
    assert status == 200 and oracle.seen[0][0] == (32, 16)


def test_errors_carry_codes(api):
    base, _ = api
    status, body = call(f"{base}/api/predict", {"image": "data:image/png;base64,bm90IGFuIGltYWdl"})
    assert status == 400 and json.loads(body)["code"] == "bad_image"
    status, body = call(f"{base}/api/predict", {"example": "../secret.jpg"})
    assert status == 400


def test_rejects_other_hosts_non_json_and_unknown_routes(api):
    base, _ = api
    status, _ = call(f"{base}/api/info", method="GET", headers={"Host": "evil.example:80"})
    assert status == 403
    status, _ = call(f"{base}/api/predict", b"{}", headers={"Content-Type": "text/plain"})
    assert status == 415
    status, _ = call(f"{base}/api/shutdown", {})
    assert status == 404


def test_path_traversal_is_blocked(api):
    base, _ = api
    for path in ["/../pyproject.toml", "/%2e%2e/server.py", "/examples/../../x"]:
        status, _ = call(f"{base}{path}", method="GET")
        assert status == 404


def test_too_large(api):
    base, _ = api
    request = urllib.request.Request(f"{base}/api/predict", b"{}", method="POST", headers={
        "Content-Type": "application/json", "Content-Length": str(server.MAX_BODY_BYTES + 1)})
    try:
        urllib.request.urlopen(request)
        status, body = 200, b""
    except urllib.error.HTTPError as error:
        status, body = error.code, error.read()
    assert status == 413 and json.loads(body)["code"] == "too_large"
