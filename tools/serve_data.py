#!/usr/bin/env python3
"""Serve a folder of NIfTI scans to a viewer running on another machine.

Lists every 3D .nii / .nii.gz under ROOT as a `scans.json` the viewer reads with
`?data=<url>`, and serves the files with CORS. Pair it with an SSH tunnel:

  remote$ python3 tools/serve_data.py data/isles24 --port 8174
  local$  ssh -N -L 8174:localhost:8174 user@remote-host
  local$  open "http://localhost:8173/?data=http://localhost:8174/"

On a cluster compute node, bind the node's address and tunnel through the login
node instead (see README). A non-loopback bind serves everything under a random
path token, so other users on the network cannot browse the data; the URL to give
the viewer is printed at start-up.

Only files ending in .nii/.nii.gz are served; there is no directory listing.
Standard library only (Python 3.9+).
"""
import argparse, gzip, json, os, secrets, socket, struct, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

EXTS = (".nii.gz", ".nii")


def nifti_dims(path):
    """dim[] of a NIfTI-1/2 header, or None if unreadable."""
    try:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rb") as f:
            h = f.read(540)
    except (OSError, EOFError):
        return None
    for fmt, size, off in (("<", 348, 40), (">", 348, 40)):
        if len(h) >= size and struct.unpack(fmt + "i", h[:4])[0] == 348:
            return struct.unpack(fmt + "8h", h[off:off + 16])
    for fmt in ("<", ">"):
        if len(h) >= 540 and struct.unpack(fmt + "i", h[:4])[0] == 540:
            return struct.unpack(fmt + "8q", h[16:80])
    return None


def scan_name(rel):
    # sub-stroke0001/ses-01/sub-stroke0001_ses-01_space-ncct_cta.nii.gz -> "0001 ses-01 space-ncct cta (derivatives)"
    parts = rel.split("/")
    base = parts[-1]
    for e in EXTS:
        if base.endswith(e):
            base = base[: -len(e)]
    bits = [b.replace("sub-stroke", "").replace("sub-", "") for b in base.split("_")]
    tag = next((p for p in parts[:-1] if p in ("raw_data", "derivatives")), None)
    return " ".join(bits) + (f" ({tag})" if tag and tag != "raw_data" else "")


def index(root, include_4d):
    scans, skipped = [], 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for fn in sorted(filenames):
            if not fn.endswith(EXTS):
                continue
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            d = nifti_dims(p)
            if d is None:
                skipped += 1
                continue
            ndim = d[0]
            if not include_4d and ndim > 3 and any(n > 1 for n in d[4:ndim + 1]):
                skipped += 1
                continue
            scans.append({"name": scan_name(rel), "file": rel,
                          "dims": list(d[1:4]), "bytes": os.path.getsize(p)})
    return scans, skipped


def make_handler(root, prefix, catalog):
    root = os.path.realpath(root)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "serve_data"

        def cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Expose-Headers", "Content-Length")

        def fail(self, code):
            self.send_response(code); self.cors()
            self.send_header("Content-Length", "0"); self.end_headers()

        def do_OPTIONS(self):
            self.send_response(204); self.cors()
            self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Content-Length", "0"); self.end_headers()

        def do_HEAD(self):
            self.do_GET(head=True)

        def do_GET(self, head=False):
            path = unquote(urlsplit(self.path).path)
            if not path.startswith(prefix):
                return self.fail(404)
            rel = path[len(prefix):]
            if rel == "scans.json":
                body = catalog["json"]
                self.send_response(200); self.cors()
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body))); self.end_headers()
                if not head:
                    self.wfile.write(body)
                return
            full = os.path.realpath(os.path.join(root, rel))
            if not rel.endswith(EXTS) or not full.startswith(root + os.sep) or not os.path.isfile(full):
                return self.fail(404)
            size = os.path.getsize(full)
            self.send_response(200); self.cors()
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size)); self.end_headers()
            if head:
                return
            with open(full, "rb") as f:
                while chunk := f.read(1 << 20):
                    self.wfile.write(chunk)

        def log_message(self, fmt, *args):
            sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="folder to serve, e.g. data/isles24")
    ap.add_argument("--port", type=int, default=8174)
    ap.add_argument("--bind", default="127.0.0.1",
                    help="address to listen on; 0.0.0.0 or a node address for tunnelling through a login node")
    ap.add_argument("--token", help="path token (default: random when not bound to loopback)")
    ap.add_argument("--include-4d", action="store_true", help="also list 4D series (perfusion); large and slow")
    a = ap.parse_args()

    if not os.path.isdir(a.root):
        sys.exit(f"not a folder: {a.root}")
    loopback = a.bind in ("127.0.0.1", "localhost", "::1")
    token = a.token if a.token is not None else ("" if loopback else secrets.token_urlsafe(12))
    prefix = f"/{token}/" if token else "/"

    print(f"indexing {os.path.abspath(a.root)} ...", flush=True)
    scans, skipped = index(a.root, a.include_4d)
    catalog = {"json": json.dumps(scans).encode()}
    print(f"{len(scans)} scans listed, {skipped} skipped (4D or unreadable)", flush=True)

    srv = ThreadingHTTPServer((a.bind, a.port), make_handler(a.root, prefix, catalog))
    host = socket.gethostname()
    print(f"serving on {a.bind}:{a.port} (host {host})", flush=True)
    print(f"tunnel:  ssh -N -L {a.port}:{'localhost' if loopback else host}:{a.port} <login-host>", flush=True)
    print(f"viewer:  http://localhost:8173/?data=http://localhost:{a.port}{prefix}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
