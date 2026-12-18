"""Serve the Campus Desk demo locally."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HOST = "127.0.0.1"
PORT = 8000


class CampusHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        if urlsplit(self.path).path == "/":
            self.send_response(302)
            self.send_header("Location", "/login.html")
            self.end_headers()
            return None
        return super().send_head()


def main():
    frontend = Path(__file__).resolve().parent / "frontend"
    for page in ("login.html", "register.html", "index.html"):
        if not (frontend / page).is_file():
            raise SystemExit(f"Missing page: {frontend / page}")

    handler = partial(CampusHandler, directory=str(frontend))
    with ThreadingHTTPServer((HOST, PORT), handler) as server:
        print(f"Open http://{HOST}:{PORT} in your browser. Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
