#!/usr/bin/env python3
"""Pull individual scans out of the 99 GB ISLES'24 train.7z without downloading it.

The archive is 26 solid LZMA2 blocks. A file can only be reached by decoding its
block from the start, so the cost of a file is its offset inside the block.

  fetch_isles.py --list 188 189          # show cost, download nothing
  fetch_isles.py 188 189                 # raw ncct + cta for two subjects
  fetch_isles.py 188 --kinds ncct,cta,ctp
"""
import argparse, json, lzma, os, sys, zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from httpfile import HttpFile

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subjects", nargs="+", type=int)
    ap.add_argument("--kinds", default="ncct,cta")
    ap.add_argument("--space", default="raw_data", choices=["raw_data", "derivatives"])
    ap.add_argument("--out", default=os.path.join(HERE, "..", "web", "data"))
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    idx = json.load(open(os.path.join(HERE, "isles24_index.json")))
    kinds = tuple(f"_{k}.nii.gz" for k in a.kinds.split(","))
    subs = tuple(f"sub-stroke{s:04d}" for s in a.subjects)
    want = {}
    for name, size, folder, off in idx["files"]:
        base = name.rsplit("/", 1)[-1]
        if f"/{a.space}/" in name and base.startswith(subs) and base.endswith(kinds):
            want.setdefault(folder, []).append((off, size, base))

    total = 0
    for folder, items in sorted(want.items()):
        need = max(o + s for o, s, _ in items)
        total += need
        print(f"block {folder:2d}: decode first {need / 1e6:8.1f} MB")
        for o, s, b in sorted(items):
            print(f"    {b}  {s / 1e6:.1f} MB")
    print(f"total download ~{total / 1e6:.0f} MB")
    if a.list or not want:
        return

    os.makedirs(a.out, exist_ok=True)
    f = HttpFile(idx["url"], block=8 << 20, max_blocks=2)
    for folder, items in sorted(want.items()):
        items.sort()
        need = max(o + s for o, s, _ in items)
        start = idx["pack_start"] + sum(idx["packsizes"][:folder])
        remaining = idx["packsizes"][folder]
        f.seek(start)
        dec = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=[
            {"id": lzma.FILTER_LZMA2, "dict_size": idx["lzma2_dict"]}])
        pos, cur, fh = 0, 0, None
        while pos < need and remaining > 0:
            raw = f.read(min(1 << 20, remaining))
            remaining -= len(raw)
            buf = dec.decompress(raw)
            p = 0
            while p < len(buf) and cur < len(items):
                o, s, b = items[cur]
                g = pos + p
                if g < o:
                    p += min(o - g, len(buf) - p)
                    continue
                if fh is None:
                    fh = open(os.path.join(a.out, b), "wb")
                n = min(o + s - g, len(buf) - p)
                fh.write(buf[p:p + n])
                p += n
                if g + n == o + s:
                    fh.close(); fh = None; cur += 1
                    print(f"  wrote {b}", flush=True)
            pos += len(buf)
            print(f"\r  block {folder}: {pos / 1e6:7.1f} / {need / 1e6:.1f} MB", end="", flush=True)
        print()

    for items in want.values():
        for _, s, b in items:
            p = os.path.join(a.out, b)
            d = zlib.decompressobj(31)
            with open(p, "rb") as fh:
                while chunk := fh.read(1 << 20):
                    d.decompress(chunk)
            assert d.eof and os.path.getsize(p) == s, f"corrupt: {b}"
    print("verified gzip integrity")


if __name__ == "__main__":
    main()
