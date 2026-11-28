import json
import os
import struct

import numpy as np
from gguf import quants, GGMLQuantizationType as QT

D = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(D, "sc117-q6k.gguf")


def parse(path):
    f = open(path, 'rb')
    assert f.read(4) == b'GGUF'
    f.read(4)
    n, nkv = struct.unpack('<QQ', f.read(16))

    def rs():
        k, = struct.unpack('<Q', f.read(8))
        return f.read(k).decode('utf-8', 'replace')

    def rv(t):
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sz:
            return f.read(sz[t])
        if t == 8:
            return rs()
        if t == 9:
            at, = struct.unpack('<I', f.read(4))
            nn, = struct.unpack('<Q', f.read(8))
            return [rv(at) for _ in range(nn)]
        raise ValueError(t)
    for _ in range(nkv):
        rs()
        t, = struct.unpack('<I', f.read(4))
        rv(t)
    tens = {}
    for _ in range(n):
        nm = rs()
        nd, = struct.unpack('<I', f.read(4))
        dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
        qt, = struct.unpack('<I', f.read(4))
        off, = struct.unpack('<Q', f.read(8))
        tens[nm] = (qt, dims, off)
    ds = (f.tell() + 31) // 32 * 32
    f.close()
    return tens, ds


def read(path, tens, ds, name):
    qt, dims, off = tens[name]
    q = QT(qt)
    bs, ts = quants.GGML_QUANT_SIZES[q]
    nel = dims[0] * dims[1]
    with open(path, 'rb') as f:
        f.seek(ds + off)
        raw = f.read((nel // bs) * ts)
    return np.asarray(quants.dequantize(np.frombuffer(raw, dtype=np.uint8), q),
                      dtype=np.float32).reshape(dims[1], dims[0]), q.name


ref_t, ref_ds = parse(REF)
plan = json.load(open(os.path.join(D, "sc117_plan.json"), encoding="utf-8"))
cache = {}
for L in sorted(plan, key=int):
    nm = plan[L]["name"]
    cache[L] = read(REF, ref_t, ref_ds, nm)[0]

for label, fn in (("BEFORE (in-place, ISTA types)", "backup-Hotwire-IQ3_S-inplace.gguf"),
                  ("AFTER  (rebuilt, >= Q6_K)", "Inkling-2-Mini-Hotwire-IQ3_S.gguf")):
    tens, ds = parse(os.path.join(D, fn))
    errs, worst = [], None
    for L in sorted(plan, key=int):
        nm = plan[L]["name"]
        w_ref = cache[L]
        w, t = read(os.path.join(D, fn), tens, ds, nm)
        rel = float(np.sqrt(((w - w_ref) ** 2).mean()) / np.sqrt((w_ref ** 2).mean()))
        errs.append(rel)
        if worst is None or rel > worst[2]:
            worst = (L, t, rel)
    print("%-32s mean rel err %.3f%%   worst blk.%s (%s) %.3f%%"
          % (label, 100 * np.mean(errs), worst[0], worst[1], 100 * worst[2]))
