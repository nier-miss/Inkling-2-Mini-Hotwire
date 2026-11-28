"""Direct fidelity: how close is each stored ablated tensor to SC117's own?

The delta metric cos(W_abl - W_aligned, W_sc117 - W_base) is limited by the ALIGNED
source's quantisation, because the aligned tensor is one half of the difference. For
slots ISTA stored at Q4_K that reference is ~8% noisy, which swamps a ~8% edit.

This measures instead
    cos(W_hotwire, W_sc117)      and      max|W_hotwire - W_sc117| / rms(W_sc117)
per layer, which is a direct statement about what we stored and is not contaminated by
ISTA's allocation.
"""
import json
import os
import struct
import sys

import numpy as np
from gguf import quants, GGMLQuantizationType as QT

D = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(D, "sc117_plan.json")
BUILDS = [
    ("IQ3_S",   "Inkling-2-Mini-Hotwire-IQ3_S.gguf"),
    ("Q2_K_XL", "Inkling-2-Mini-Hotwire-Q2_K_XL.gguf"),
    ("IQ3_XXS", "Inkling-2-Mini-Hotwire-IQ3_XXS.gguf"),
    ("IQ2_S",   "Inkling-2-Mini-Hotwire-IQ2_S.gguf"),
]
SC117 = os.path.join(D, "sc117-q6k.gguf")

T = {8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 23: "IQ4_XS"}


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


def read(path, tens, ds, name):
    qt, dims, off = tens[name]
    q = QT(qt)
    bs, ts = quants.GGML_QUANT_SIZES[q]
    n_el = dims[0] * dims[1]
    with open(path, "rb") as f:
        f.seek(ds + off)
        raw = f.read((n_el // bs) * ts)
    return np.asarray(quants.dequantize(np.frombuffer(raw, dtype=np.uint8), q),
                      dtype=np.float32).reshape(dims[1], dims[0]), q.name


meta = {"sc117": parse(SC117)}
for label, fn in BUILDS:
    meta[label] = parse(os.path.join(D, fn))

plan = json.load(open(PLAN, encoding="utf-8"))
rows = {label: [] for label, _ in BUILDS}
for L in sorted(plan, key=int):
    name = plan[L]["name"]
    w_ref, _ = read(SC117, *meta["sc117"], name)
    for label, _ in BUILDS:
        w, tname = read(os.path.join(D, dict(BUILDS)[label]), *meta[label], name)
        cos = float((w * w_ref).sum() / (np.linalg.norm(w) * np.linalg.norm(w_ref)))
        rel = float(np.sqrt(((w - w_ref) ** 2).mean()) / np.sqrt((w_ref ** 2).mean()))
        rows[label].append((L, tname, cos, rel))

print("%-12s %8s %8s %8s %s" % ("build", "mean cos", "min cos", "worst", "mean rel err"))
for label, _ in BUILDS:
    v = rows[label]
    cs = [c for _, _, c, _ in v]
    errs = [e for _, _, _, e in v]
    worst = min(v, key=lambda r: r[2])
    print("%-12s %8.5f %8.5f %8s %10.4f%%"
          % (label, float(np.mean(cs)), float(np.min(cs)), "blk.%s(%s)" % (worst[0], worst[1]),
             100 * float(np.mean(errs))))
print("\nper-layer, IQ2_S (the lowest-precision source):")
for L, tname, c, e in rows["IQ2_S"]:
    print("  blk.%-3s %-7s cos %.5f   rel err %.4f%%" % (L, tname, c, 100 * e))
