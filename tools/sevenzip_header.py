#!/usr/bin/env python3
"""Read a remote .7z archive's header over HTTP and add per-file CRC32s to an index.

  sevenzip_header.py tools/isles24_index.json        # fetches ~1 MB from the end

Adds `"crc32": {path: crc}` to the index (the files' CRCs as recorded by 7-Zip), so
isles24_download.py can check every file it writes, not only gzip members.
Handles the plain and the LZMA-encoded header; enough of the 7z format for this
archive (no encryption, no multi-volume). Standard library only.
"""
import io, json, lzma, os, struct, sys, zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from httpfile import HttpFile

K_END, K_HEADER, K_ARCHIVE_PROPS, K_ADD_STREAMS, K_MAIN_STREAMS, K_FILES = 0, 1, 2, 3, 4, 5
K_PACK_INFO, K_UNPACK_INFO, K_SUBSTREAMS, K_SIZE, K_CRC, K_FOLDER = 6, 7, 8, 9, 10, 11
K_CODERS_UNPACK_SIZE, K_NUM_UNPACK_STREAM, K_EMPTY_STREAM, K_NAME, K_ENCODED_HEADER = 12, 13, 14, 17, 23


class R:
    def __init__(self, b):
        self.b, self.p = b, 0

    def byte(self):
        v = self.b[self.p]; self.p += 1
        return v

    def bytes(self, n):
        v = self.b[self.p:self.p + n]; self.p += n
        return v

    def num(self):
        first = self.byte()
        mask, n = 0x80, 0
        while n < 8 and first & mask:
            n += 1; mask >>= 1
        low = first & (mask - 1) if n < 8 else 0
        v = int.from_bytes(self.bytes(n), "little")
        return v | (low << (8 * n))

    def u32(self):
        return struct.unpack("<I", self.bytes(4))[0]

    def bits(self, n):
        out, cur, mask = [], 0, 0
        for _ in range(n):
            if mask == 0:
                cur, mask = self.byte(), 0x80
            out.append(bool(cur & mask)); mask >>= 1
        return out

    def digests(self, n):
        defined = [True] * n if self.byte() else self.bits(n)
        return [self.u32() if d else None for d in defined]


def read_pack_info(r):
    pos, n = r.num(), r.num()
    sizes = []
    while True:
        t = r.byte()
        if t == K_END:
            return pos, sizes
        if t == K_SIZE:
            sizes = [r.num() for _ in range(n)]
        elif t == K_CRC:
            r.digests(n)


def read_folder(r):
    coders, total_out, total_in = [], 0, 0
    for _ in range(r.num()):
        flag = r.byte()
        cid = r.bytes(flag & 0x0F)
        nin, nout = (r.num(), r.num()) if flag & 0x10 else (1, 1)
        props = r.bytes(r.num()) if flag & 0x20 else b""
        coders.append((cid, props))
        total_in += nin; total_out += nout
    for _ in range(total_out - 1):
        r.num(); r.num()
    npacked = total_in - (total_out - 1)
    if npacked > 1:
        for _ in range(npacked):
            r.num()
    return {"coders": coders, "nout": total_out}


def read_unpack_info(r):
    assert r.byte() == K_FOLDER
    n = r.num()
    assert r.byte() == 0, "external folders not supported"
    folders = [read_folder(r) for _ in range(n)]
    assert r.byte() == K_CODERS_UNPACK_SIZE
    for f in folders:
        f["sizes"] = [r.num() for _ in range(f["nout"])]
    while True:
        t = r.byte()
        if t == K_END:
            return folders
        if t == K_CRC:
            for f, d in zip(folders, r.digests(len(folders))):
                f["crc"] = d


def read_substreams(r, folders):
    counts = [1] * len(folders)
    t = r.byte()
    if t == K_NUM_UNPACK_STREAM:
        counts = [r.num() for _ in folders]; t = r.byte()
    sizes = []
    if t == K_SIZE:
        for f, c in zip(folders, counts):
            if c == 0:
                continue
            s = [r.num() for _ in range(c - 1)]
            sizes += s + [max(f["sizes"]) - sum(s)]
        t = r.byte()
    else:
        sizes = [max(f["sizes"]) for f, c in zip(folders, counts) if c]
    need = sum(c for f, c in zip(folders, counts) if not (c == 1 and f.get("crc") is not None))
    crcs = []
    if t == K_CRC:
        got = iter(r.digests(need))
        for f, c in zip(folders, counts):
            if c == 1 and f.get("crc") is not None:
                crcs.append(f["crc"])
            else:
                crcs += [next(got) for _ in range(c)]
        t = r.byte()
    assert t == K_END
    return sizes, crcs


def read_streams(r):
    pack = folders = None
    subs = ([], [])
    while True:
        t = r.byte()
        if t == K_END:
            break
        if t == K_PACK_INFO:
            pack = read_pack_info(r)
        elif t == K_UNPACK_INFO:
            folders = read_unpack_info(r)
        elif t == K_SUBSTREAMS:
            subs = read_substreams(r, folders)
    return pack, folders, subs


def lzma_filters(cid, props):
    if cid == b"\x03\x01\x01":  # LZMA
        d = props[0]
        lc, lp, pb = d % 9, (d // 9) % 5, d // 45
        return [{"id": lzma.FILTER_LZMA1, "lc": lc, "lp": lp, "pb": pb,
                 "dict_size": struct.unpack("<I", props[1:5])[0]}]
    if cid == b"\x21":  # LZMA2
        return [{"id": lzma.FILTER_LZMA2}]
    raise ValueError(f"unsupported header coder {cid.hex()}")


def read_files(r):
    n = r.num()
    empty = [False] * n
    names = []
    while True:
        t = r.byte()
        if t == K_END:
            break
        size = r.num()
        body = R(r.bytes(size))
        if t == K_EMPTY_STREAM:
            empty = body.bits(n)
        elif t == K_NAME:
            assert body.byte() == 0, "external names not supported"
            names = body.b[1:].decode("utf-16-le").split("\0")[:n]
    return names, empty


def header(f):
    f.seek(0)
    sig = f.read(32)
    assert sig[:6] == b"7z\xbc\xaf\x27\x1c", "not a 7z archive"
    off, size, crc = struct.unpack("<QQI", sig[12:32])
    f.seek(32 + off)
    raw = f.read(size)
    assert zlib.crc32(raw) == crc, "header CRC mismatch"
    r = R(raw)
    t = r.byte()
    while t == K_ENCODED_HEADER:
        (pos, psizes), folders, _ = read_streams(r)
        fo = folders[0]
        f.seek(32 + pos)
        packed = f.read(psizes[0])
        cid, props = fo["coders"][0]
        raw = lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=lzma_filters(cid, props)).decompress(packed)
        raw = raw[:fo["sizes"][0]]
        if fo.get("crc") is not None:
            assert zlib.crc32(raw) == fo["crc"], "encoded header CRC mismatch"
        r = R(raw)
        t = r.byte()
    assert t == K_HEADER
    t = r.byte()
    if t == K_ARCHIVE_PROPS:
        raise ValueError("archive properties not supported")
    if t == K_ADD_STREAMS:
        read_streams(r); t = r.byte()
    sizes = crcs = []
    if t == K_MAIN_STREAMS:
        _, _, (sizes, crcs) = read_streams(r); t = r.byte()
    names, empty = read_files(r) if t == K_FILES else ([], [])
    out, k = {}, 0
    for name, e in zip(names, empty):
        if e:
            continue
        out[name] = (sizes[k], crcs[k] if k < len(crcs) else None)
        k += 1
    return out


def main():
    path = sys.argv[1]
    idx = json.load(open(path))
    f = HttpFile(idx["url"], block=1 << 20, max_blocks=4)
    entries = header(f)
    crc, missing = {}, []
    for name, size, _, _ in idx["files"]:
        e = entries.get(name)
        if e is None or e[0] != size or e[1] is None:
            missing.append(name)
            continue
        crc[name] = e[1]
    print(f"{len(entries)} streams in header, {len(crc)} CRCs matched, {len(missing)} missing")
    if missing:
        print("missing, e.g.:", missing[:3])
        sys.exit(1)
    idx["crc32"] = crc
    tmp = path + ".tmp"
    json.dump(idx, open(tmp, "w"), separators=(",", ":"))
    os.replace(tmp, path)
    print(f"wrote crc32 for {len(crc)} files to {path} ({f.fetched / 1e6:.1f} MB fetched)")


if __name__ == "__main__":
    main()
