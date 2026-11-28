"""In-place abliterated-tensor transplant for ISTA GSQ-RCO GGUFs of Inkling 2 Mini.

Usage: patchgen.py TARGET.gguf sc117_blocks.bin plan.json [--dry-run]

Safety properties, in order of execution:
  * tensor sizes come from gguf's own GGML_QUANT_SIZES - never a hand-written table
  * layout is validated by tensor-extent OVERLAP across the whole file, not by the
    gap to the next tensor (files may group tensors by type, making gaps meaningless)
  * every target slot must have an encoder, or the run aborts before any write
  * one real block per target type is round-tripped and must land on its noise floor
  * --dry-run performs all of the above and exits without writing
"""
import struct, sys, json, hashlib, os
import numpy as np
from gguf import quants, GGMLQuantizationType as QT
import kquants

TARGET, BLOCKS, PLAN = sys.argv[1], sys.argv[2], sys.argv[3]
DRY = "--dry-run" in sys.argv

# Round-trip limits: measured noise floor for each type, with headroom but well
# below the >1.0 a broken block layout produces.
SELFTEST_LIMIT = {
    QT.Q8_0: 0.01,
    QT.Q6_K: 0.03,
    QT.Q5_K: 0.06,
    QT.Q4_K: 0.11,
    QT.IQ4_XS: 0.13,
}

ENC = {
    QT.Q6_K: kquants.encode_q6_K,
    QT.Q5_K: kquants.encode_q5_K,
    QT.Q4_K: kquants.encode_q4_K,
    QT.Q3_K: None,
    QT.Q2_K: None,
    QT.IQ4_XS: kquants.encode_iq4_xs,
    QT.Q8_0: kquants.encode_q8_0,
}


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
        tens[name] = (qt, dims, off)   # raw int: unknown types elsewhere must not crash
    ds = (f.tell() + 31) // 32 * 32
    f.close()
    return tens, ds


def as_qt(raw):
    try:
        return QT(raw)
    except ValueError:
        return None


def tensor_bytes(qt, dims):
    """Authoritative size from gguf's own block table."""
    n_el = 1
    for d in dims:
        n_el *= d
    bs, ts = quants.GGML_QUANT_SIZES[qt]
    assert n_el % bs == 0, (qt.name, n_el, bs)
    return (n_el // bs) * ts


tens, ds = parse_header(TARGET)
plan = json.load(open(PLAN, encoding="utf-8"))
layers = sorted(plan, key=int)
# structural invariant: tensor extents must not overlap anywhere in the file.
# (Q2_K_XL groups tensors by quant type, so neighbour gaps are NOT tensor sizes.)
extents = []
for nm, (raw_qt, dims, off) in tens.items():
    q = as_qt(raw_qt)
    if q is None:
        continue
    try:
        extents.append((off, off + tensor_bytes(q, dims), nm))
    except AssertionError:
        continue
extents.sort()
overlaps = [(extents[i][2], extents[i + 1][2]) for i in range(len(extents) - 1)
            if extents[i][1] > extents[i + 1][0]]
if overlaps:
    print("ABORT - overlapping tensor extents:", overlaps[:3])
    sys.exit(2)
print("layout: %d typed tensors, no overlaps, %d untyped skipped"
      % (len(extents), len(tens) - len(extents)))

print("%-28s %-7s %10s %s" % ("tensor", "type", "size", "encoder"))
problems = []
total = 0
for L in layers:
    name = plan[L]["name"]
    raw_qt, dims, off = tens[name]
    qt = as_qt(raw_qt)
    size = tensor_bytes(qt, dims) if qt else -1
    enc = ENC.get(qt) if qt else None
    print("%-28s %-7s %10d %s" % (name, qt.name if qt else raw_qt, size, "ok" if enc else "MISSING"))
    total += size
    if enc is None:
        problems.append("no encoder for type %s (%s)" % (qt.name if qt else raw_qt, name))

print("plan: %d tensors, %d bytes (%.2f MB)" % (len(layers), total, total / 1e6))
if problems:
    print("ABORT - plan invalid, nothing written:")
    for p in problems:
        print("  ", p)
    sys.exit(2)
print("plan validated: every slot has an encoder and no extent overlaps")

# ---- self-test on one real block per target type present (runs for --dry-run too)
seen = {}
for L in layers:
    qt = as_qt(tens[plan[L]["name"]][0])
    seen.setdefault(qt, L)
with open(TARGET, "rb") as f:
    for qt, L in seen.items():
        name = plan[L]["name"]
        size = tensor_bytes(qt, tens[name][1])
        f.seek(ds + tens[name][2])
        raw = f.read(size)
        arr = np.asarray(quants.dequantize(np.frombuffer(raw, dtype=np.uint8), qt), dtype=np.float32).reshape(-1, 256)
        back_raw = ENC[qt](arr)
        assert len(back_raw) == size, (qt.name, len(back_raw), size)
        back = np.asarray(quants.dequantize(np.frombuffer(back_raw, dtype=np.uint8), qt), dtype=np.float32).reshape(-1, 256)
        rel = float(np.sqrt(((arr - back) ** 2).mean()) / np.sqrt((arr ** 2).mean()))
        limit = SELFTEST_LIMIT[qt]
        print("selftest %-6s blk.%s rel RMSE %.4f (limit %.3f)" % (qt.name, L, rel, limit))
        assert rel < limit, "encoder suspect for %s: %.4f >= %.3f" % (qt.name, rel, limit)

if DRY:
    print("--dry-run: all checks passed, nothing written")
    sys.exit(0)

# ---- patch
src = open(BLOCKS, "rb").read()
BS = 5806080
assert len(src) == 20 * BS, len(src)
report = []
with open(TARGET, "r+b") as f:
    for i, L in enumerate(layers):
        name = plan[L]["name"]
        raw_qt, dims, off = tens[name]
        qt = as_qt(raw_qt)
        size = tensor_bytes(qt, dims)
        arr = np.asarray(quants.dequantize(np.frombuffer(src[i * BS:(i + 1) * BS], dtype=np.uint8), QT.Q6_K),
                         dtype=np.float32).reshape(-1, 256)
        new_raw = ENC[qt](arr)
        assert len(new_raw) == size, (name, len(new_raw), size)
        f.seek(ds + off)
        old = f.read(size)
        f.seek(ds + off)
        f.write(new_raw)
        report.append({"layer": int(L), "type": qt.name, "bytes": size,
                       "old": hashlib.sha256(old).hexdigest()[:16],
                       "new": hashlib.sha256(new_raw).hexdigest()[:16]})
        print("patched blk.%s %s (%d bytes)" % (L, qt.name, size), flush=True)

with open(TARGET, "rb") as f:
    ctrl_name = "blk.0.attn_output.weight"
    f.seek(ds + tens[ctrl_name][2])
    cq = as_qt(tens[ctrl_name][0])
    ctrl = hashlib.sha256(f.read(tensor_bytes(cq, tens[ctrl_name][1])) if cq else b"na").hexdigest()[:16]
print("control %s sha16 %s" % (ctrl_name, ctrl))
json.dump({"target": os.path.basename(TARGET), "control_sha16": ctrl, "patched": report},
          open(os.path.join(os.path.dirname(TARGET), "transplant_report.json"), "w"), indent=1)
print("done: %d bytes across %d tensors" % (sum(r["bytes"] for r in report), len(report)))
