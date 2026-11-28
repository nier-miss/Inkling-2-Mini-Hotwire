import struct, sys, json, hashlib
import numpy as np
from gguf import quants, GGMLQuantizationType as QT

ISTA, BLOCKS, PLAN = sys.argv[1], sys.argv[2], sys.argv[3]
TYPEMAP = {8: QT.Q8_0, 12: QT.Q4_K, 13: QT.Q5_K, 14: QT.Q6_K}
NOSIE = {QT.Q6_K: 210, QT.Q5_K: 176, QT.Q4_K: 144, QT.Q8_0: 272}

f = open(ISTA, "rb")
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
print("tensors", n, "data_start", ds)

plan = json.load(open(PLAN, encoding="utf-8"))
src = open(BLOCKS, "rb").read()
BS = 5806080
worst = 0.0
for i, L in enumerate(sorted(plan, key=int)):
    name = plan[L]["name"]
    qt = TYPEMAP[tens[name][0]]
    sz = 27648 * NOSIE[qt]
    f.seek(ds + tens[name][2])
    new = np.asarray(quants.dequantize(np.frombuffer(f.read(sz), dtype=np.uint8), qt), dtype=np.float32).reshape(-1, 256)
    old = np.asarray(quants.dequantize(np.frombuffer(src[i*BS:(i+1)*BS], dtype=np.uint8), QT.Q6_K), dtype=np.float32).reshape(-1, 256)
    rel = float(np.sqrt(((new-old)**2).mean()) / np.sqrt((old**2).mean()))
    worst = max(worst, rel)
    print("blk.%s %-5s rel-diff vs SC117 source: %.4f" % (L, qt.name, rel))
f.close()
print("worst %.4f (a mis-placed write would be >1.0)" % worst)
assert worst < 0.12
print("VERIFIED: all 20 slots carry the abliterated values at their original types")
