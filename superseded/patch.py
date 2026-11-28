"""Transplant the 20 abliterated attention-output blocks from SC117's Q6_K GGUF
into ISTA's GSQ-RCO IQ3_S, in place, preserving every other tensor byte-for-byte.

Source blocks were fetched over HTTP Range (116 MB) instead of the 21.9 GB file.
Target slots in ISTA use four different types, so each block is dequantized from
Q6_K and requantized at whatever type ISTA already stores in that slot. Sizes are
identical per slot, so offsets and the file length never move.
"""
import struct, sys, json, hashlib, os
import numpy as np
from gguf import quants, GGMLQuantizationType as QT

ISTA = sys.argv[1]
BLOCKS = sys.argv[2]
PLAN = sys.argv[3]
SELFTEST_ONLY = len(sys.argv) > 4 and sys.argv[4] == "--selftest"

TYPEMAP = {8: QT.Q8_0, 12: QT.Q4_K, 13: QT.Q5_K, 14: QT.Q6_K}
DIMS0, DIMS1 = 3072, 2304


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


def qsize(qt, n_el):
    bs = quants.GGML_QUANT_SIZES[qt][0]
    tsz = quants.GGML_QUANT_SIZES[qt][1]
    return (n_el // bs) * tsz


def to_matrix(raw, qt):
    arr = quants.dequantize(np.frombuffer(raw, dtype=np.uint8), qt)
    return np.asarray(arr, dtype=np.float32).reshape(DIMS1, DIMS0)


tens, ds = parse_header(ISTA)
print("ISTA data_start", ds)

# ---- self-test: round-trip a control block that we are NOT patching
ctrl_name = "blk.0.attn_output.weight"
qt_c, dims_c, off_c = tens[ctrl_name]
sz_c = qsize(TYPEMAP[qt_c], DIMS0 * DIMS1)
with open(ISTA, "rb") as f:
    f.seek(ds + off_c)
    raw_ctrl = f.read(sz_c)
mat = to_matrix(raw_ctrl, TYPEMAP[qt_c])
back = quants.quantize(mat, TYPEMAP[qt_c])
print("selftest: orig %d bytes, re-encoded %d bytes, type %s" % (len(raw_ctrl), len(back), TYPEMAP[qt_c].name))
assert len(back) == len(raw_ctrl), "size mismatch -> encoder unusable"
rt = to_matrix(back, TYPEMAP[qt_c])
rmse = float(np.sqrt(np.mean((mat - rt) ** 2)))
scale = float(np.sqrt(np.mean(mat ** 2)))
print("selftest: roundtrip RMSE %.6f (%.3f%% of RMS %.4f)" % (rmse, 100 * rmse / scale, scale))
if rmse / scale > 0.02:
    print("FAIL: encoder round-trip error too large")
    sys.exit(1)
if SELFTEST_ONLY:
    print("selftest only - no writes")
    sys.exit(0)

# ---- patch
plan = json.load(open(PLAN, encoding="utf-8"))
with open(BLOCKS, "rb") as bf:
    src = bf.read()
assert len(src) == 20 * 5806080

report = []
with open(ISTA, "r+b") as f:
    for i, layer in enumerate(sorted(plan, key=int)):
        name = plan[layer]["name"]
        qt, dims, off = tens[name]
        target_t = TYPEMAP[qt]
        src_raw = src[i * 5806080:(i + 1) * 5806080]
        mat = to_matrix(src_raw, QT.Q6_K)
        new_raw = quants.quantize(mat, target_t)
        sz = qsize(target_t, DIMS0 * DIMS1)
        assert len(new_raw) == sz, (name, len(new_raw), sz)
        f.seek(ds + off)
        old = f.read(sz)
        f.seek(ds + off)
        f.write(new_raw)
        report.append({"layer": layer, "type": target_t.name, "bytes": sz,
                       "old_sha": hashlib.sha256(old).hexdigest()[:16],
                       "new_sha": hashlib.sha256(new_raw).hexdigest()[:16],
                       "changed": old != new_raw})
        print("patched blk.%d at %s, %s, %d bytes, changed=%s" % (layer, target_t.name, name, sz, old != new_raw), flush=True)

# ---- verify the control block is untouched
with open(ISTA, "rb") as f:
    f.seek(ds + off_c)
    assert f.read(sz_c) == raw_ctrl, "control block changed - abort"
print("control block blk.0 unchanged: OK")
json.dump(report, open(os.path.join(os.path.dirname(PLAN), "transplant_report.json"), "w"), indent=1)
print("total patched bytes", sum(r["bytes"] for r in report), "| all changed:", all(r["changed"] for r in report))
