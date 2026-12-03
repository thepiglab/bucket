#!/usr/bin/env python3
"""Download the full ISLES'24 training set straight into a BIDS folder.

train.7z (99 GB on Zenodo) is 26 solid LZMA2 blocks. Each block is fetched with a
few long HTTP range requests that write into a node-local spool file, decoded in
order as the bytes arrive, and split into its files. The archive itself is never
stored. Blocks are independent, so run one Slurm array task per block.

  isles24_download.py --plan                   # blocks, sizes, what is done
  isles24_download.py --blocks 0-25            # everything (one process)
  isles24_download.py --blocks $SLURM_ARRAY_TASK_ID --conns 4
  isles24_download.py --verify                 # re-check finished blocks

Output (default data/isles24):

  data/isles24/
  ├── train/                       BIDS tree, as in the archive
  │   ├── raw_data/sub-strokeXXXX/ses-0N/...
  │   ├── derivatives/sub-strokeXXXX/ses-0N/...
  │   ├── phenotype/...
  │   └── clinical_data-description.xlsx
  ├── MANIFEST.tsv                 path, bytes, block (all 2982 files)
  └── .state/block-NN.json         written when block NN is complete and verified

Zenodo allows 133 requests/min per IP, shared by every job behind the same NAT, so
the request count is kept tiny: `--conns` long requests per block, plus retries.
Standard library only (Python 3.9+).
"""
import argparse, bisect, concurrent.futures, json, lzma, os, sys, tempfile, threading, time, zlib
import http.client, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HERE, "isles24_index.json")
UA = "bucket-isles24-download/1.0 (+https://github.com/thepiglab/bucket)"
RW = 4 << 20  # read / write granularity


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def parse_blocks(spec, n):
    out = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    bad = [b for b in out if not 0 <= b < n]
    if bad:
        sys.exit(f"no such block: {bad} (0..{n - 1})")
    return sorted(out)


class Index:
    def __init__(self, path=INDEX):
        d = json.load(open(path))
        self.url = d["url"]
        self.dict_size = d["lzma2_dict"]
        self.packsizes = d["packsizes"]
        starts, s = [], d["pack_start"]
        for p in self.packsizes:
            starts.append(s)
            s += p
        self.packstarts = starts
        self.crc32 = d.get("crc32", {})  # path -> CRC32 from the 7z header (tools/sevenzip_header.py)
        self.files = {}  # block -> [(offset, size, path)]
        for name, size, folder, off in d["files"]:
            self.files.setdefault(folder, []).append((off, size, name))
        for v in self.files.values():
            v.sort()

    def unpacked(self, b):
        return sum(s for _, s, _ in self.files.get(b, []))


# ---------------------------------------------------------------- fetching ---

class Spool:
    """One block's packed bytes in a node-local file, filled by `conns` concurrent
    range requests (one contiguous segment each) and read back in order."""

    def __init__(self, url, start, size, conns, tmpdir, stats):
        self.url, self.start, self.size = url, start, size
        self.stats = stats
        fd, self.path = tempfile.mkstemp(prefix="isles24-", suffix=".spool", dir=tmpdir)
        os.ftruncate(fd, size)
        self.fd = fd
        cut = [size * i // conns for i in range(conns + 1)]
        self.segs = [[cut[i], cut[i + 1], cut[i]] for i in range(conns)]  # lo, hi, filled-to
        self.cv = threading.Condition()
        self.error = None
        self.threads = [threading.Thread(target=self._fetch, args=(s,), daemon=True) for s in self.segs]
        for t in self.threads:
            t.start()

    def _conn(self, url):
        u = urllib.parse.urlsplit(url)
        cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        return cls(u.netloc, timeout=120), u.path + ("?" + u.query if u.query else "")

    def _fetch(self, seg):
        lo, hi, _ = seg
        attempt, url = 0, self.url
        while True:
            with self.cv:
                pos = seg[2]
            if pos >= hi:
                return
            try:
                c, path = self._conn(url)
                c.request("GET", path, headers={
                    "Range": f"bytes={self.start + pos}-{self.start + hi - 1}", "User-Agent": UA})
                r = c.getresponse()
                if r.status in (301, 302, 303, 307, 308):
                    url = r.getheader("location"); r.read(); c.close()
                    continue
                if r.status == 429 or r.status >= 500:
                    wait = float(r.getheader("retry-after") or 15)
                    r.read(); c.close()
                    self.stats.add("retries", 1)
                    log(f"  HTTP {r.status}, waiting {wait:.0f}s")
                    time.sleep(min(wait, 120) + 1)
                    continue
                if r.status != 206:
                    raise IOError(f"HTTP {r.status} for range request")
                while pos < hi:
                    buf = r.read(min(RW, hi - pos))
                    if not buf:
                        raise IOError("connection closed early")
                    os.pwrite(self.fd, buf, pos)
                    pos += len(buf)
                    self.stats.add("fetched", len(buf))
                    with self.cv:
                        seg[2] = pos
                        self.cv.notify_all()
                c.close()
                attempt = 0
            except (OSError, http.client.HTTPException) as e:
                attempt += 1
                self.stats.add("retries", 1)
                if attempt > 12:
                    with self.cv:
                        self.error = e
                        self.cv.notify_all()
                    return
                log(f"  segment @{lo}: {e!r}; retry {attempt} from {pos}")
                time.sleep(min(2 ** attempt, 60))

    def wait(self, tick=None):
        """Block until every byte is on disk; call tick() every few seconds."""
        with self.cv:
            while self.error is None and any(s[2] < s[1] for s in self.segs):
                self.cv.wait(5)
                if tick:
                    tick()
            if self.error is not None:
                raise IOError(f"download failed: {self.error!r}")

    def read(self, pos, n):
        return os.pread(self.fd, n, pos)

    def close(self):
        os.close(self.fd)
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.v = {"fetched": 0, "decoded": 0, "retries": 0}

    def add(self, k, n):
        with self.lock:
            self.v[k] += n

    def get(self):
        with self.lock:
            return dict(self.v)


# ---------------------------------------------------------------- decoding ---

def lzma2_units(read, size):
    """Walk the chunk headers of a raw LZMA2 stream and split it at dictionary resets.

    7-Zip's multithreaded encoder resets the dictionary every few dozen MB, so each
    piece decodes on its own. Returns [(packed_lo, packed_hi, unpacked_lo, unpacked_len)]."""
    units, p, u, p0, u0 = [], 0, 0, 0, 0
    while p < size:
        h = read(p, 6)
        c = h[0]
        if c == 0:
            break  # end marker
        if c in (1, 2):  # stored chunk; 1 = with dictionary reset
            n = ((h[1] << 8) | h[2]) + 1
            reset, step, un = c == 1, 3 + n, n
        elif c >= 0x80:  # LZMA chunk; 0xE0+ = with dictionary reset
            un = ((c & 0x1F) << 16) + ((h[1] << 8) | h[2]) + 1
            reset, step = c >= 0xE0, 5 + (c >= 0xC0) + ((h[3] << 8) | h[4]) + 1
        else:
            raise IOError(f"bad LZMA2 control byte {c:#x} at packed offset {p}")
        if reset and p > p0:
            units.append((p0, p, u0, u - u0))
            p0, u0 = p, u
        p += step
        u += un
    units.append((p0, p, u0, u - u0))
    return units, u


def workers_default():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 4


def run_block(idx, b, out, conns, workers, tmpdir, gzip_check):
    items = idx.files.get(b, [])
    packed, total = idx.packsizes[b], idx.unpacked(b)
    stats = Stats()
    t0 = time.time()
    log(f"block {b:2d}: {len(items)} files, {packed / 1e9:.2f} GB packed, {total / 1e9:.2f} GB unpacked, "
        f"{conns} connections, {workers} decode threads")

    # 1. fetch: `conns` long range requests into a local spool file
    spool = Spool(idx.url, idx.packstarts[b], packed, conns, tmpdir, stats)
    last = [0, time.time()]

    def tick():
        if time.time() - last[1] >= 15:
            now = stats.get()
            log(f"block {b:2d}: fetched {now['fetched'] / 1e9:6.2f}/{packed / 1e9:.2f} GB "
                f"({(now['fetched'] - last[0]) / (time.time() - last[1]) / 1e6:6.1f} MB/s)  retries {now['retries']}")
            last[:] = [now["fetched"], time.time()]

    parts = []
    try:
        spool.wait(tick)
        t1 = time.time()

        # 2. split at dictionary resets
        units, unpacked = lzma2_units(spool.read, packed)
        if unpacked != total:
            raise IOError(f"LZMA2 stream holds {unpacked} bytes, index says {total}")

        # 3. decode units in parallel, pwrite each into the .part files it covers
        offs = [o for o, _, _ in items]
        fds = []
        for _, size, name in items:
            path = os.path.join(out, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fd = os.open(path + ".part", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o666)
            os.ftruncate(fd, size)
            fds.append(fd)
            parts.append(path + ".part")
        filters = [{"id": lzma.FILTER_LZMA2, "dict_size": idx.dict_size}]

        def decode(unit):
            plo, phi, ulo, ulen = unit
            data = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=filters).decompress(spool.read(plo, phi - plo))
            if len(data) != ulen:
                raise IOError(f"unit @{plo}: decoded {len(data)} bytes, expected {ulen}")
            mv, end = memoryview(data), ulo + ulen
            i = max(bisect.bisect_right(offs, ulo) - 1, 0)
            while i < len(items) and items[i][0] < end:
                off, size, _ = items[i]
                lo, hi = max(off, ulo), min(off + size, end)
                if hi > lo:
                    os.pwrite(fds[i], mv[lo - ulo:hi - ulo], lo - off)
                i += 1
            stats.add("decoded", ulen)

        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            futs = [pool.submit(decode, u) for u in units]
            done_n = 0
            for f in concurrent.futures.as_completed(futs):
                f.result()
                done_n += 1
                if done_n % 16 == 0 or done_n == len(units):
                    log(f"block {b:2d}: decoded {done_n}/{len(units)} units "
                        f"({stats.get()['decoded'] / max(time.time() - t1, 1e-9) / 1e6:.0f} MB/s)")
        for fd in fds:
            os.close(fd)
        fds = []
        t2 = time.time()

        # 4. check size + CRC32 of every file, then rename
        def check(item):
            _, size, name = item
            path = os.path.join(out, name)
            if not check_file(path + ".part", size, idx.crc32.get(name), gzip_check):
                raise IOError(f"CRC32 / size check failed: {name}")
            os.replace(path + ".part", path)
            return name

        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            done = list(pool.map(check, items))
    except BaseException:
        for p in parts:
            try:
                os.unlink(p)
            except FileNotFoundError:
                pass
        raise
    finally:
        spool.close()
    t3 = time.time()
    dt = t3 - t0
    os.makedirs(os.path.join(out, ".state"), exist_ok=True)
    st = {"block": b, "files": done, "packed_bytes": packed, "unpacked_bytes": total, "units": len(units),
          "seconds": {"fetch": round(t1 - t0, 1), "decode": round(t2 - t1, 1), "check": round(t3 - t2, 1)},
          "conns": conns, "workers": workers, "crc32_checked": bool(idx.crc32), "gzip_checked": gzip_check,
          "retries": stats.get()["retries"], "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tmp = state_path(out, b) + ".tmp"
    json.dump(st, open(tmp, "w"), indent=1)
    os.replace(tmp, state_path(out, b))
    log(f"block {b:2d}: done in {dt / 60:.1f} min (fetch {t1 - t0:.0f}s, decode {t2 - t1:.0f}s in "
        f"{len(units)} units, check {t3 - t2:.0f}s), {packed / dt / 1e6:.1f} MB/s packed")


def state_path(out, b):
    return os.path.join(out, ".state", f"block-{b:02d}.json")


def block_done(out, idx, b):
    sp = state_path(out, b)
    if not os.path.exists(sp):
        return False
    st = json.load(open(sp))
    return all(os.path.exists(os.path.join(out, n)) for n in st["files"])


def write_manifest(out, idx):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "MANIFEST.tsv"), "w") as f:
        f.write("path\tbytes\tblock\n")
        for b in sorted(idx.files):
            for _, size, name in idx.files[b]:
                f.write(f"{name}\t{size}\t{b}\n")


def check_file(path, size, crc, gzip_check=False):
    """True if the file has the right size and CRC32 (and, with gzip_check or without a
    CRC, is a complete gzip member)."""
    if not os.path.exists(path) or os.path.getsize(path) != size:
        return False
    gz = (zlib.decompressobj(31) if (gzip_check or crc is None) and path.endswith((".gz", ".gz.part"))
          else None)
    c = 0
    with open(path, "rb") as fh:
        while chunk := fh.read(RW):
            c = zlib.crc32(chunk, c)
            if gz is not None:
                gz.decompress(chunk, 1 << 24)
                while gz.unconsumed_tail:
                    gz.decompress(gz.unconsumed_tail, 1 << 24)
    return (crc is None or c == crc) and (gz is None or gz.eof)


def verify(out, idx, blocks, gzip_check=False):
    bad = 0
    for b in blocks:
        if not os.path.exists(state_path(out, b)):
            continue
        for _, size, name in idx.files.get(b, []):
            if not check_file(os.path.join(out, name), size, idx.crc32.get(name), gzip_check):
                bad += 1
                print(f"BAD block {b}: {name}")
        print(f"block {b:2d}: checked")
    print("all good" if not bad else f"{bad} bad files")
    return bad == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data", "isles24"))
    ap.add_argument("--blocks", default="0-25", help="e.g. 0-25, 3, 1,4,9")
    ap.add_argument("--conns", type=int, default=16, help="range requests per block (default 16)")
    ap.add_argument("--workers", type=int, default=workers_default(),
                    help="decode / check threads (default: CPUs available)")
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR") or tempfile.gettempdir(),
                    help="node-local spool folder (needs room for one packed block, ~4 GB)")
    ap.add_argument("--gzip-check", action="store_true",
                    help="also inflate every .gz while writing (slower; the 7z CRC32 already covers it)")
    ap.add_argument("--plan", action="store_true", help="show blocks and status, download nothing")
    ap.add_argument("--verify", action="store_true", help="re-check finished blocks on disk")
    ap.add_argument("--force", action="store_true", help="redo blocks already marked done")
    ap.add_argument("--index", default=INDEX, help=argparse.SUPPRESS)
    a = ap.parse_args()

    idx = Index(a.index)
    out = os.path.abspath(a.out)
    blocks = parse_blocks(a.blocks, len(idx.packsizes))

    if a.plan:
        tot = done = 0
        for b in blocks:
            d = block_done(out, idx, b)
            tot += idx.packsizes[b]
            done += idx.packsizes[b] if d else 0
            print(f"block {b:2d}: {idx.packsizes[b] / 1e9:5.2f} GB packed, "
                  f"{len(idx.files.get(b, [])):4d} files  {'done' if d else '-'}")
        print(f"{done / 1e9:.1f} of {tot / 1e9:.1f} GB done")
        return
    if a.verify:
        sys.exit(0 if verify(out, idx, blocks, a.gzip_check) else 1)

    write_manifest(out, idx)
    for b in blocks:
        if not a.force and block_done(out, idx, b):
            log(f"block {b:2d}: already done")
            continue
        run_block(idx, b, out, a.conns, a.workers, a.tmp, a.gzip_check or not idx.crc32)


if __name__ == "__main__":
    main()
