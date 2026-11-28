"""Is the weight-space 1.000 meaningful? Compare the edit's energy to the noise floor.

The transplant claim rests on sigma1(D_ours) / sigma1(D_theirs) = 1.000. That is only
evidence about the edit if the edit's leading singular value is large compared with what
quantisation alone produces on an unedited tensor.

Null controls, on tensors NOT in the ablated set (blk.0, blk.1, blk.2, blk.3):

    quant noise (ISTA)  = W(ista_iq3s) - W(base_bf16)
    quant noise (SC117) = W(sc117_q6k) - W(base_bf16)

and, for contrast, the edit itself on an ablated tensor (blk.4):

    edit = W(hotwire) - W(ista)

Reports per tensor: sigma1, sigma2, sigma2/sigma1 (rank-1-ness), and the ratio of edit
energy to the larger of the two noise floors.
"""
import json
import os
import struct
import sys

import numpy as np
from gguf import quants, GGMLQuantizationType as QT

D = os.path.dirname(os.path.abspath(__file__))
BLOCKS, PLAN = sys.argv[1], sys.argv[2]
ALIGNED = sys.argv[3] if len(sys.argv) > 3 else os.path.join(D, "ista-iq3s.gguf")
OURS = sys.argv[4] if len(sys.argv) > 4 else os.path.join(D, "Inkling-2-Mini-Hotwire-IQ3_S.gguf")

FILES = {
    "base": os.path.join(D, "base-bf16.gguf"),
    "ista": ALIGNED,
    "ours": OURS,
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


meta = {k: parse(p) for k, p in FILES.items()}
plan = json.load(open(PLAN, encoding="utf-8"))


def svals(mat, k=2):
    s = np.linalg.svd(mat, compute_uv=False)
    return float(s[0]), float(s[1]) if len(s) > 1 else 0.0


print("%-26s %10s %10s %8s" % ("tensor", "sigma1", "sigma2", "s2/s1"))
print("-- NULL: quantisation noise on unedited tensors --------------------")
noise = []
for L in (0, 1, 2, 3):
    name = "blk.%d.attn_output.weight" % L
    wb = read(FILES["base"], *meta["base"], name)
    wi = read(FILES["ista"], *meta["ista"], name)
    ws = read(FILES["sc117"], *meta["sc117"], name)
    s1i, s2i = svals(wi - wb)
    s1s, s2s = svals(ws - wb)
    print("%-26s %10.4f %10.4f %8.4f  (ISTA quant noise)" % (name, s1i, s2i, s2i / s1i))
    print("%-26s %10.4f %10.4f %8.4f  (SC117 Q6_K noise)" % ("", s1s, s2s, s2s / s1s))
    noise += [s1i, s1s]
print("noise floor sigma1: mean %.4f  max %.4f" % (float(np.mean(noise)), float(np.max(noise))))

print("\n-- SIGNAL: the edit on ablated tensors -----------------------------")
edits = []
for L in sorted(plan, key=int)[:4]:
    name = plan[L]["name"]
    wi = read(FILES["ista"], *meta["ista"], name)
    wo = read(FILES["ours"], *meta["ours"], name)
    s1, s2 = svals(wo - wi)
    edits.append(s1)
    print("%-26s %10.4f %10.4f %8.4f  (edit, blk.%s)" % (name, s1, s2, s2 / s1, L))
print("edit sigma1: mean %.4f" % float(np.mean(edits)))
print("\nSIGNAL / NOISE floor = %.1fx" % (float(np.mean(edits)) / float(np.max(noise))))
