"""Measure edit fidelity for every Hotwire build against its own aligned source.

For each build:
    D_ours   = W(hotwire)    - W(the ISTA build it came from)
    D_theirs = W(sc117_q6k)  - W(base_bf16)
Reports per-layer cosine and the ratio of Frobenius norms - NOT the spectral norm. For spectral
sigma1 and the rank-1-ness check, use ablate_strength.py and weightspace_null.py. Cosine is the figure that
matters here: 1.0 means the stored edit points the same way as SC117's.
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
    ("IQ3_S",   "ista-iq3s.gguf",    "Inkling-2-Mini-Hotwire-IQ3_S.gguf"),
    ("Q2_K_XL", "ista-q2kxl.gguf",   "Inkling-2-Mini-Hotwire-Q2_K_XL.gguf"),
    ("IQ3_XXS", "ista-iq3_xxs.gguf", "Inkling-2-Mini-Hotwire-IQ3_XXS.gguf"),
    ("IQ2_S",   "ista-iq2_s.gguf",   "Inkling-2-Mini-Hotwire-IQ2_S.gguf"),
]
BASE = os.path.join(D, "base-bf16.gguf")
SC117 = os.path.join(D, "sc117-q6k.gguf")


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
                      dtype=np.float32).reshape(dims[1], dims[0])


meta = {"base": parse(BASE), "sc117": parse(SC117)}
for label, al, ho in BUILDS:
    meta[label + "_al"] = parse(os.path.join(D, al))
    meta[label + "_ho"] = parse(os.path.join(D, ho))

plan = json.load(open(PLAN, encoding="utf-8"))
layers = sorted(plan, key=int)
results = {label: [] for label, _, _ in BUILDS}

for L in layers:
    name = plan[L]["name"]
    wb = read(BASE, *meta["base"], name)
    ws = read(SC117, *meta["sc117"], name)
    d_theirs = ws - wb
    n_theirs = float(np.linalg.norm(d_theirs))
    for label, _, _ in BUILDS:
        wa = read(os.path.join(D, BUILDS[[b[0] for b in BUILDS].index(label)][1]), *meta[label + "_al"], name)
        wh = read(os.path.join(D, BUILDS[[b[0] for b in BUILDS].index(label)][2]), *meta[label + "_ho"], name)
        d_ours = wh - wa
        n_ours = float(np.linalg.norm(d_ours))
        cos = float((d_ours * d_theirs).sum() / (n_ours * n_theirs)) if n_ours and n_theirs else 0.0
        results[label].append(cos)
    print("layer %-3s done" % L, flush=True)

print("\n%-10s %8s %8s %8s %8s" % ("build", "mean", "median", "min", "layers<0.8"))
for label in results:
    v = results[label]
    low = [i + 4 for i, c in enumerate(v) if c < 0.8]
    print("%-10s %8.3f %8.3f %8.3f %8d  %s"
          % (label, float(np.mean(v)), float(np.median(v)), float(np.min(v)), len(low),
             ("blk." + ", blk.".join(map(str, low))) if low else ""))
