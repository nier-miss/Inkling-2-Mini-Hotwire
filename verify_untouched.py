"""Prove the transplant touched nothing outside the patched extents.

Compares every byte of the original and patched files, skipping only the 20
patched tensor ranges. This makes no assumption about tensor types or sizes
beyond the patched slots, so it is stronger than per-tensor hashing: if every
byte outside those ranges matches, no other tensor can have changed.
"""
import hashlib, json, os, struct, sys

ORIG, PATCHED, PLAN = sys.argv[1], sys.argv[2], sys.argv[3]
CHUNK = 64 << 20


def parse(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    f.read(4)
    n, nkv = struct.unpack("<QQ", f.read(16))

    def rs():
        k, = struct.unpack("<Q", f.read(8))
        return f.read(k).decode("utf-8", "replace")

    def rv(t):
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sz:
            return f.read(sz[t])
        if t == 8:
            return rs()
        if t == 9:
            at, = struct.unpack("<I", f.read(4))
            nn, = struct.unpack("<Q", f.read(8))
            return [rv(at) for _ in range(nn)]
        raise ValueError(t)

    for _ in range(nkv):
        rs()
        t, = struct.unpack("<I", f.read(4))
        rv(t)
    tens = {}
    for _ in range(n):
        name = rs()
        nd, = struct.unpack("<I", f.read(4))
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        qt, = struct.unpack("<I", f.read(4))
        off, = struct.unpack("<Q", f.read(8))
        tens[name] = (qt, dims, off)
    ds = (f.tell() + 31) // 32 * 32
    f.close()
    return tens, ds


BLOCK = {12: 144, 13: 176, 14: 210, 23: 136, 8: 34}
BSIZE = {12: 256, 13: 256, 14: 256, 23: 256, 8: 32}

to, dso = parse(ORIG)
tp, dsp = parse(PATCHED)
assert dso == dsp, "data_start moved"

plan = json.load(open(PLAN, encoding="utf-8"))
spans = []
for L in sorted(plan, key=int):
    name = plan[L]["name"]
    qt, dims, off = tp[name]
    n_el = dims[0] * dims[1]
    size = (n_el // BSIZE[qt]) * BLOCK[qt]
    spans.append((dsp + off, dsp + off + size, int(L)))
spans.sort()
print("patched extents: %d, total %d bytes" % (len(spans), sum(e - s for s, e, _ in spans)))

size_o, size_p = os.path.getsize(ORIG), os.path.getsize(PATCHED)
assert size_o == size_p, ("size differs", size_o, size_p)

fa = open(ORIG, "rb")
fb = open(PATCHED, "rb")
pos = 0
checked = 0
mismatch = []
for start, end, layer in spans + [(size_o, size_o, -1)]:
    # compare [pos, start)
    while pos < start:
        n = min(CHUNK, start - pos)
        fa.seek(pos)
        fb.seek(pos)
        a, b = fa.read(n), fb.read(n)
        if a != b:
            for i in range(0, n, 4096):
                if a[i:i + 4096] != b[i:i + 4096]:
                    mismatch.append(pos + i)
                    break
        checked += n
        pos += n
    pos = max(pos, end)
fa.close()
fb.close()

outside = size_o - sum(e - s for s, e, _ in spans)
print("bytes compared outside patched extents: %d of %d (%.4f%% of file)"
      % (checked, size_o, 100.0 * checked / size_o))
print("mismatching regions:", len(mismatch))
assert checked + sum(e - s for s, e, _ in spans) >= size_o, "did not cover the whole file"
if mismatch:
    print("FAIL - first mismatch at byte", mismatch[0])
    sys.exit(1)
print("PASS - every byte outside the %d patched extents is identical" % len(spans))
