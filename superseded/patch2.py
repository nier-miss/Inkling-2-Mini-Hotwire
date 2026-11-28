"""In-place transplant of SC117's 20 abliterated attn_output blocks into ISTA IQ3_S.

Every other tensor is untouched. Target slots use Q4_K/Q5_K/Q6_K/Q8_0, so each
source block is dequantised from Q6_K and re-encoded at whatever type the slot
already holds -- the byte size per slot therefore never changes, so offsets and
file length never move.
"""
import struct, sys, json, hashlib, os
import numpy as np
from gguf import quants, GGMLQuantizationType as QT
import kquants

ISTA, BLOCKS, PLAN = sys.argv[1], sys.argv[2], sys.argv[3]
SELFTEST = "--selftest" in sys.argv

ENC = {QT.Q6_K: kquants.encode_q6_K, QT.Q5_K: kquants.encode_q5_K, QT.Q4_K: kquants.encode_q4_K}
TYPEMAP = {8: QT.Q8_0, 12: QT.Q4_K, 13: QT.Q5_K, 14: QT.Q6_K}
# bytes per 256 source elements (Q8_0 blocks are 32 elements, so 8 blocks)
NOSIE = {QT.Q6_K: 210, QT.Q5_K: 176, QT.Q4_K: 144, QT.Q8_0: 272}


def parse_header(path):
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


def enc_block(arr, qt):
    """arr: (n_blocks, 256) float32 -> raw bytes at qt"""
    if qt == QT.Q8_0:
        return kquants.encode_q8_0(arr)
    return ENC[qt](arr)


tens, ds = parse_header(ISTA)
print("ISTA data_start", ds)

# ---- self-test: round-trip one real block of each type we will write
plan = json.load(open(PLAN, encoding="utf-8"))
layers = sorted(plan, key=int)
seen = {}
for L in layers:
    qt = TYPEMAP[tens[plan[L]["name"]][0]]
    seen.setdefault(qt, L)
with open(ISTA, "rb") as f:
    for qt, L in seen.items():
        name = plan[L]["name"]
        off = tens[name][2]
        sz = 27648 * NOSIE[qt]
        f.seek(ds + off)
        raw = f.read(sz)
        arr = np.asarray(quants.dequantize(np.frombuffer(raw, dtype=np.uint8), qt), dtype=np.float32).reshape(-1, 256)
        re_raw = enc_block(arr, qt)
        assert len(re_raw) == sz, (qt.name, len(re_raw), sz)
        back = np.asarray(quants.dequantize(np.frombuffer(re_raw, dtype=np.uint8), qt), dtype=np.float32).reshape(-1, 256)
        rel = float(np.sqrt(((arr - back) ** 2).mean()) / np.sqrt((arr ** 2).mean()))
        print("selftest %-5s blk.%s: rel RMSE %.4f (expect %s)" % (
            qt.name, L, rel, "~0.02" if qt == QT.Q6_K else ("~0.04" if qt == QT.Q5_K else "~0.08")))
        assert rel < (0.06 if qt == QT.Q6_K else (0.10 if qt == QT.Q5_K else 0.16)), "encoder layout suspect"
print("selftest passed for all target types")
if SELFTEST:
    sys.exit(0)

with open(BLOCKS, "rb") as bf:
    src = bf.read()
BS = 5806080
assert len(src) == 20 * BS

report = []
with open(ISTA, "r+b") as f:
    for i, L in enumerate(layers):
        name = plan[L]["name"]
        qt_raw, dims, off = tens[name]
        qt = TYPEMAP[qt_raw]
        arr = np.asarray(quants.dequantize(np.frombuffer(src[i * BS:(i + 1) * BS], dtype=np.uint8), QT.Q6_K),
                         dtype=np.float32).reshape(-1, 256)
        new_raw = enc_block(arr, qt)
        sz = 27648 * NOSIE[qt]
        assert len(new_raw) == sz, (name, len(new_raw), sz)
        f.seek(ds + off)
        old = f.read(sz)
        f.seek(ds + off)
        f.write(new_raw)
        report.append({"layer": int(L), "type": qt.name, "bytes": sz,
                       "old_sha": hashlib.sha256(old).hexdigest()[:16],
                       "new_sha": hashlib.sha256(new_raw).hexdigest()[:16]})
        print("patched blk.%s -> %s (%d bytes)" % (L, qt.name, sz), flush=True)

with open(ISTA, "rb") as f:
    f.seek(ds + tens["blk.0.attn_output.weight"][2])
    ctrl = hashlib.sha256(f.read(5806080)).hexdigest()[:16]
print("control blk.0 sha (must equal 9a2b1c2d.. style constant across runs):", ctrl)
json.dump({"control_blk0_sha16": ctrl, "patched": report},
          open(os.path.join(os.path.dirname(BLOCKS), "transplant_report.json"), "w"), indent=1)
print("done:", sum(r["bytes"] for r in report), "bytes patched across", len(report), "tensors")
