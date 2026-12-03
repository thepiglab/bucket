"""Seekable read-only file object backed by HTTP range requests."""
import io
import time
import urllib.request
import urllib.error


class HttpFile(io.RawIOBase):
    def __init__(self, url, block=4 << 20, max_blocks=8, verbose=False):
        self.url = url
        self.block = block
        self.max_blocks = max_blocks
        self.verbose = verbose
        self.pos = 0
        self.cache = {}
        self.order = []
        self.fetched = 0
        self.size = self._head()

    def _open(self, start, end):
        for attempt in range(8):
            req = urllib.request.Request(self.url, headers={
                "Range": f"bytes={start}-{end}", "User-Agent": "range-reader/1.0"})
            try:
                return urllib.request.urlopen(req, timeout=120)
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504):
                    wait = float(e.headers.get("retry-after") or 10)
                    time.sleep(min(wait, 60) + 1)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError):
                time.sleep(3 + attempt * 2)
        raise IOError("range request failed")

    def _head(self):
        with self._open(0, 0) as r:
            return int(r.headers["Content-Range"].split("/")[1])

    def _get(self, idx):
        if idx in self.cache:
            return self.cache[idx]
        start = idx * self.block
        end = min(start + self.block, self.size) - 1
        for attempt in range(6):
            try:
                with self._open(start, end) as r:
                    data = r.read()
                if len(data) == end - start + 1:
                    break
            except (OSError, TimeoutError):
                pass
            time.sleep(2 + attempt * 2)
        else:
            raise IOError(f"short read at block {idx}")
        self.fetched += len(data)
        if self.verbose:
            print(f"  fetched {self.fetched / 1e6:9.1f} MB  (offset {start / 1e9:.3f} GB)", flush=True)
        self.cache[idx] = data
        self.order.append(idx)
        while len(self.order) > self.max_blocks:
            self.cache.pop(self.order.pop(0), None)
        return data

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        if whence == 0: self.pos = off
        elif whence == 1: self.pos += off
        else: self.pos = self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            idx, off = divmod(self.pos, self.block)
            chunk = self._get(idx)[off:off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)
