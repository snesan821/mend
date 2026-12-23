"""Nothing a server answers reaches the screen or a report. A small server on this machine plays the public bucket."""
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import requests

from mend import example
from mend.__main__ import main
from mend.access import Scan
from mend.targets import BLOSC_ZSTD, targets
from recto import surface
from recto.volume import HOST, Volume
from tests.test_fill import scan, sheet

SECRET = "CHECK_REPLY"
BODIES = {"application/json": json.dumps(dict(error="Invalid token", token=SECRET)),
          "text/plain": f"token {SECRET} is not valid",
          "text/html": f"token {SECRET} is not valid<br><a href='/'>Back</a>"}
NAME = next(k for k, v in targets().items() if "-" not in k and k not in BLOSC_ZSTD and v["exclude_z"] is None)


def refusal(kind, status=403):
    """An error answer that repeats the secret in its status line, a header and its body."""
    body = BODIES[kind].encode()
    return (f"HTTP/1.1 {status} no {SECRET}\r\nContent-Type: {kind}\r\nX-Token: {SECRET}\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode()+body


class Bucket(BaseHTTPRequestHandler):
    answers = {}      # part of a path: the raw answer
    ct = None

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.close_connection = True
        for part, raw in self.answers.items():
            if part in self.path:
                self.wfile.write(raw)
                return
        if self.path.endswith("/.zarray"):
            data = json.dumps(dict(shape=targets()[NAME]["shape_zyx"], chunks=[128]*3, compressor=None, order="C", fill_value=0,
                                   zarr_format=2, dimension_separator="/", dtype="|u1", filters=None)).encode()
        else:
            z, y, x = (int(k)*128 for k in self.path.split("/")[-3:])
            data = self.ct[z:z+128, y:y+128, x:x+128].tobytes()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Replies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        ct = np.zeros((256, 384, 384), "u1")
        small = scan()
        ct[:small.shape[0], :small.shape[1], :small.shape[2]] = small
        Bucket.ct = ct
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Bucket)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)
        address = f"http://127.0.0.1:{cls.server.server_port}/"

        class Session(requests.Session):
            def request(self, method, url, **kwargs):
                return super().request(method, url.replace(HOST, address), **kwargs)
        cls.Session = Session

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for change in (patch("requests.Session", self.Session), patch("recto.volume.time.sleep")):
            change.start()
            self.addCleanup(change.stop)
        self.addCleanup(Bucket.answers.clear)

    def segment(self, holes):
        """The last hole is the only one that needs blocks whose y number is 2."""
        s = sheet()
        for r in (20, 45)[-holes:]:
            s.xyz[r:r+6, r:r+6] = -1
        name = self.root/f"in{holes}"
        if not name.exists():
            surface.write(name, s)
        return name

    def fill(self, holes, answers):
        """Exit code, everything printed, and the report if there is one."""
        Bucket.answers.clear()
        Bucket.answers.update(answers)
        out = Path(tempfile.mkdtemp(dir=self.root))/"out"
        text = io.StringIO()
        with redirect_stdout(text), redirect_stderr(text):
            try:
                code = main([str(self.segment(holes)), str(out), "--scan", NAME])
            except SystemExit as stop:
                code = stop.code
        for file in out.glob("*.json"):
            self.assertNotIn(SECRET, file.read_text(), file.name)
        self.assertNotIn(SECRET, text.getvalue())
        return code, text.getvalue(), out

    def test_the_server_works(self):
        code, text, out = self.fill(2, {})
        self.assertEqual(code, 0, text)
        self.assertEqual([r["written"] for r in json.loads((out/"repair.json").read_text())["decisions"]], [36, 36])

    def test_a_refused_block(self):
        for holes in (1, 2):
            for kind in BODIES:
                with self.subTest(holes=holes, kind=kind):
                    code, text, out = self.fill(holes, {"/0/2/": refusal(kind)})
                    self.assertEqual(code, 2, text)
                    self.assertRegex(text, r"/0/0/2/\d: HTTP 403\n$")
                    self.assertEqual(text.count("\n"), 1)
                    self.assertFalse(out.exists())

    def test_a_block_with_a_strange_length(self):
        for holes in (1, 2):
            for kind, body in BODIES.items():
                with self.subTest(holes=holes, kind=kind):
                    raw = f"HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {SECRET}\r\nConnection: close\r\n\r\n{body}".encode()
                    code, text, _ = self.fill(holes, {"/0/2/": raw})
                    self.assertEqual(code, 2, text)

    def test_a_missing_block_whose_listing_is_refused_or_no_listing(self):
        for kind in BODIES:
            for status in (403, 200):
                with self.subTest(kind=kind, status=status):
                    code, text, _ = self.fill(1, {"list-type": refusal(kind, status), "/0/2/": refusal(kind, 404)})
                    self.assertEqual(code, 2, text)
                    self.assertEqual("HTTP 403" in text, status == 403)

    def test_the_header(self):
        for holes in (1, 2):
            for kind, body in BODIES.items():
                with self.subTest(holes=holes, kind=kind):
                    code, text, _ = self.fill(holes, {"/.zarray": refusal(kind)})
                    self.assertEqual(code, 2, text)
                    self.assertIn(".zarr/0: HTTP 403", text)
                    code, _, out = self.fill(holes, {"/.zarray": refusal(kind, 200)})
                    if kind == "application/json":      # a header, but not the one of this scan: no hole is filled
                        self.assertEqual([r["written"] for r in json.loads((out/"repair.json").read_text())["decisions"]], [0]*holes)
                    else:
                        self.assertEqual(code, 2)
                    self.assertEqual(self.fill(holes, {"/.zarray": (body+"\r\n\r\n").encode()})[0], 2)     # no HTTP at all

    def test_the_readers_and_the_example(self):
        for kind, body in BODIES.items():
            for raw in (refusal(kind), refusal(kind, 200), (body+"\r\n\r\n").encode()):
                Bucket.answers.clear()
                Bucket.answers.update({"/.zarray": raw, "/meta.json": raw})
                for read in (lambda: Volume(scan=NAME).read([128]*3, [130]*3), lambda: Scan(NAME).read([128]*3, [130]*3),
                             lambda: example.prepare(self.root/"example")):
                    with self.subTest(kind=kind, raw=raw), self.assertRaises((OSError, ValueError)) as caught:
                        read()
                    self.assertNotIn(SECRET, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
