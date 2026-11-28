"""Compare the ablation's strength in weight space, independent of any corpus.

The edit is a rank-1 projection, so for each layer:
    D = W_abliterated - W_aligned      is approximately rank 1
Its leading singular value is the energy the edit actually carries, and it is
robust to quantisation noise (which spreads across all singular values).

    D_ours   = our transplant  - ISTA's aligned build   (noisy: ISTA quant + our re-encode)
    D_theirs = SC117 Q6_K      - base BF16              (noisy: Q6_K quant)

Comparing the leading singular values, and the cosine between the two deltas,
answers "is our edit weaker, or does it only look weaker in KL?"

Usage: ablate_strength.py <blocks.bin> <plan.json>
"""
import json
import os
import struct
import sys

import numpy as np
from gguf import quants, GGMLQuantizationType as QT

BLOCKS, PLAN = sys.argv[1], sys.argv[2]
D = os.path.dirname(os.path.abspath(__file__))
# usage: ablate_strength.py blocks plan [aligned.gguf] [hotwire.gguf]
ALIGNED = sys.argv[3] if len(sys.argv) > 3 else os.path.join(D, "ista-iq3s.gguf")
OURS = sys.argv[4] if len(sys.argv) > 4 else os.path.join(D, "Inkling-2-Mini-Hotwire-IQ3_S.gguf")
FILES = {
    "ista": ALIGNED,
    "ours": OURS,
    "base": os.path.join(D, "base-bf16.gguf"),
    "sc117": os.path.join(D, "sc117-q6k.gguf"),
}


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


def read_tensor(path, tens, ds, name):
    qt, dims, off = tens[name]
    q = QT(qt)
    bs, ts = quants.GGML_QUANT_SIZES[q]
    n_el = dims[0] * dims[1]
    size = (n_el // bs) * ts
    with open(path, "rb") as f:
        f.seek(ds + off)
        raw = f.read(size)
    arr = np.asarray(quants.dequantize(np.frombuffer(raw, dtype=np.uint8), q), dtype=np.float32)
    return arr.reshape(dims[1], dims[0])          # [ne1, ne0]


plan = json.load(open(PLAN, encoding="utf-8"))
meta = {k: parse(v) for k, v in FILES.items()}
print("%-6s %10s %10s %8s %8s %s" % ("layer", "sigma1_ours", "sigma1_theirs", "ratio", "cos", "||W||"))
ratios, coss = [], []
for L in sorted(plan, key=int):
    name = plan[L]["name"]
    w = {}
    for k in FILES:
        tens, ds = meta[k]
        if name not in tens:
            print("layer %s missing in %s" % (L, k))
            w = None
            break
        w[k] = read_tensor(FILES[k], tens, ds, name)
    if not w:
        continue
    d_ours = w["ours"] - w["ista"]
    d_theirs = w["sc117"] - w["base"]
    s1_ours = float(np.linalg.norm(d_ours, 2))
    s1_theirs = float(np.linalg.norm(d_theirs, 2))
    denom = (np.linalg.norm(d_ours) * np.linalg.norm(d_theirs))
    cos = float((d_ours * d_theirs).sum() / denom) if denom else 0.0
    wn = float(np.linalg.norm(w["base"]))
    ratios.append(s1_ours / s1_theirs if s1_theirs else 0)
    coss.append(cos)
    print("%-6s %10.4f %10.4f %8.3f %8.3f %s"
          % (L, s1_ours, s1_theirs, ratios[-1], cos, ("%.1f" % wn) if L == "4" else ""))

print("\nmean ratio ours/theirs: %.3f   median: %.3f" % (float(np.mean(ratios)), float(np.median(ratios))))
print("mean cosine(D_ours, D_theirs): %.3f   median: %.3f" % (float(np.mean(coss)), float(np.median(coss))))
