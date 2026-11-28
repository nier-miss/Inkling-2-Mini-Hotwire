"""Integrity check for a patched transplant: control block unchanged, values landed."""
import struct, sys, json, hashlib
import numpy as np
from gguf import quants, GGMLQuantizationType as QT

ORIG, PATCHED, BLOCKS, PLAN = sys.argv[1:5]


def parse(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    f.read(4)
    n, nkv = struct.unpack("<QQ", f.read(16))
    def rs():
        k, = struct.unpack("<Q", f.read(8)); return f.read(k).decode("utf-8", "replace")
    def rv(t):
        sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
        if t in sz: return f.read(sz[t])
        if t == 8: return rs()
        if t == 9:
            at, = struct.unpack("<I", f.read(4)); nn, = struct.unpack("<Q", f.read(8))
            return [rv(at) for _ in range(nn)]
        raise ValueError(t)
    for _ in range(nkv):
        rs(); t, = struct.unpack("<I", f.read(4)); rv(t)
    tens = {}
    for _ in range(n):
        name = rs(); nd, = struct.unpack("<I", f.read(4))
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        qt, = struct.unpack("<I", f.read(4)); off, = struct.unpack("<Q", f.read(8))
        tens[name] = (qt, dims, off)
    ds = (f.tell() + 31)//32*32
    f.close()
    return tens, ds


def size_of(raw_qt, dims):
    qt = QT(raw_qt)
    n_el = 1
    for d in dims:
        n_el *= d
    bs, ts = quants.GGML_QUANT_SIZES[qt]
    return (n_el // bs) * ts, qt


to, dso = parse(ORIG)
tp, dsp = parse(PATCHED)
assert dso == dsp, "data start moved"
print("data_start", dsp, "(identical in both files)")

plan = json.load(open(PLAN, encoding="utf-8"))
layers = sorted(plan, key=int)
src = open(BLOCKS, "rb").read()
BS = 5806080

# control: a tensor we never touch
ctrl = "blk.0.attn_output.weight"
sz_c, qt_c = size_of(*[to[ctrl][0], to[ctrl][1]])
with open(ORIG, "rb") as f:
    f.seek(dso + to[ctrl][2]); h_orig = hashlib.sha256(f.read(sz_c)).hexdigest()
with open(PATCHED, "rb") as f:
    f.seek(dsp + tp[ctrl][2]); h_pat = hashlib.sha256(f.read(sz_c)).hexdigest()
print("control %s  orig %s  patched %s  %s" % (ctrl, h_orig[:16], h_pat[:16], "SAME" if h_orig == h_pat else "CHANGED!"))
assert h_orig == h_pat

worst = 0.0
with open(PATCHED, "rb") as f:
    for i, L in enumerate(layers):
        name = plan[L]["name"]
        sz, qt = size_of(tp[name][0], tp[name][1])
        f.seek(dsp + tp[name][2])
        new = np.asarray(quants.dequantize(np.frombuffer(f.read(sz), dtype=np.uint8), qt),
                         dtype=np.float32).reshape(-1, 256)
        old = np.asarray(quants.dequantize(np.frombuffer(src[i*BS:(i+1)*BS], dtype=np.uint8), QT.Q6_K),
                         dtype=np.float32).reshape(-1, 256)
        rel = float(np.sqrt(((new-old)**2).mean()) / np.sqrt((old**2).mean()))
        worst = max(worst, rel)
        print("blk.%s %-6s rel-diff %.4f" % (L, qt.name, rel))
print("worst %.4f" % worst)
assert worst < 0.15
print("VERIFIED")
