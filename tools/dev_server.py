#!/usr/bin/env python3
"""Serve web/ for local viewing, with caching off so a rebuild shows up on reload.

  tools/dev_server.py [--port 8173] [--open]

Standard library only. Binds to 127.0.0.1.
"""
import argparse, functools, http.server, os, sys, threading, webbrowser

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8173)
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    a = ap.parse_args()
    url = f"http://localhost:{a.port}/"
    try:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(Handler, directory=WEB))
    except OSError:
        print(f"port {a.port} is already in use; opening {url}" if a.open else f"port {a.port} is already in use")
        if a.open:
            webbrowser.open(url)
        sys.exit(0 if a.open else 1)
    print(f"serving web/ at {url}  (ctrl-c to stop)")
    if a.open:
        threading.Timer(0.3, webbrowser.open, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
