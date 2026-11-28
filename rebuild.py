"""Rebuild a GGUF with some tensors replaced by larger/smaller ones.

`patchgen.py` patches in place and therefore requires each replacement to be the exact
same byte size as what it replaces. That fails when the target type must change (e.g.
upgrading a Q4_K slot to Q6_K grows it by 1.8 MB), because every later offset moves.

This tool rewrites the container instead:

  * the key/value metadata block is copied byte-for-byte
  * tensor infos keep their order, names, dims and types, except where a type override
    is given; offsets are recomputed with the file's own alignment
  * every tensor not listed in the plan is copied as raw bytes - it is never
    dequantised or re-quantised, so its content is bit-identical
  * listed tensors are written from the SC117 source blocks at the chosen type

Usage:
  rebuild.py <pristine.gguf> <out.gguf> <blocks.bin> <plan.json> [--type 21=Q6_K ...]

Everything is verified before the tool claims success: per-tensor byte comparison for
untouched tensors, and a size check for the replaced ones.
"""
import hashlib
import json
import os
import struct
import sys

import numpy as np
from gguf import quants, GGMLQuantizationType as QT
import kquants

SRC, OUT, BLOCKS, PLAN = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
OVERRIDES = {}
for a in sys.argv[5:]:
    if a.startswith("--type"):
        continue
    if "=" in a and a.split("=")[0].isdigit():
        k, v = a.split("=", 1)
        OVERRIDES[k] = v

ENC = {
    QT.Q6_K: kquants.encode_q6_K,
    QT.Q5_K: kquants.encode_q5_K,
    QT.Q4_K: kquants.encode_q4_K,
    QT.IQ4_XS: kquants.encode_iq4_xs,
    QT.Q8_0: kquants.encode_q8_0,
}
NAME2QT = {q.name: q for q in ENC}


def parse(path):
    """Return everything needed to rewrite: metadata bytes, tensor infos, data_start."""
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    ver = struct.unpack("<I", f.read(4))[0]
    n, nkv = struct.unpack("<QQ", f.read(16))
    kv_start = f.tell()

    def rs():
        k, = struct.unpack("<Q", f.read(8))
        return f.read(k)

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
        raise ValueError("kv type %d" % t)

    align = 32
    for _ in range(nkv):
        key, = (rs(),)
        if key == b"general.alignment":
            t, = struct.unpack("<I", f.read(4))
            raw = rv(t)
            try:
                align = struct.unpack("<I", raw)[0]
            except Exception:
                pass
            continue
        t, = struct.unpack("<I", f.read(4))
        rv(t)
    kv_end = f.tell()
    f.seek(kv_start)
    kv_bytes = f.read(kv_end - kv_start)
    infos = []
    for _ in range(n):
        name = rs().decode("utf-8")
        nd, = struct.unpack("<I", f.read(4))
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        qt, = struct.unpack("<I", f.read(4))
        off, = struct.unpack("<Q", f.read(8))
        infos.append({"name": name, "dims": dims, "type": qt, "offset": off})
    header_end = f.tell()
    data_start = (header_end + align - 1) // align * align
    f.close()
    return ver, n, nkv, kv_bytes, infos, data_start, align, os.path.getsize(path)


def tsize(qt, dims):
    n_el = 1
    for d in dims:
        n_el *= d
    bs, ts = quants.GGML_QUANT_SIZES[qt]
    assert n_el % bs == 0, (qt.name, n_el, bs)
    return (n_el // bs) * ts


ver, n, nkv, kv_bytes, infos, data_start, align, src_size = parse(SRC)
plan = json.load(open(PLAN, encoding="utf-8"))
targets = {plan[k]["name"]: k for k in plan}

# resolve each target's output type
out_type = {}
for name, layer in targets.items():
    info = next(i for i in infos if i["name"] == name)
    qt = QT(info["type"])
    if layer in OVERRIDES:
        qt = NAME2QT[OVERRIDES[layer]]
    out_type[name] = qt
print("alignment", align, "| tensors", n, "| targets", len(targets), "| overrides", OVERRIDES or "none")

blocks_raw = open(BLOCKS, "rb").read()
BS = 5806080
assert len(blocks_raw) == 20 * BS, len(blocks_raw)
order = sorted(plan, key=int)

# build replacement bytes
replacement = {}
for i, layer in enumerate(order):
    name = plan[layer]["name"]
    qt = out_type[name]
    src_arr = np.asarray(quants.dequantize(np.frombuffer(blocks_raw[i * BS:(i + 1) * BS], dtype=np.uint8),
                                           QT.Q6_K), dtype=np.float32).reshape(-1, 256)
    replacement[name] = ENC[qt](src_arr)
    print("  %-28s -> %-6s %9d bytes" % (name, qt.name, len(replacement[name])))

# Slot size: for tensors we replace we know the type, so use the block table. For
# everything else (including formats newer than gguf-py, e.g. type 42) take the span
# from the file's own offsets - that is exactly as many bytes as the source stores.
by_off = sorted(infos, key=lambda i: i["offset"])
for k, info in enumerate(by_off):
    end = by_off[k + 1]["offset"] if k + 1 < len(by_off) else (src_size - data_start)
    info["slot"] = end - info["offset"]

# recompute offsets in the source's tensor order
offset = 0
for info in infos:
    if info["name"] in out_type:
        info["new_type"] = out_type[info["name"]]
        info["size"] = tsize(info["new_type"], info["dims"])
        info["span"] = (info["size"] + align - 1) // align * align
    else:
        info["new_type"] = info["type"]          # keep the raw int; may be unknown to gguf-py
        info["size"] = info["slot"]
        info["span"] = info["slot"]
    info["new_offset"] = offset
    offset += info["span"]
total_data = offset
print("output size ~ %d bytes (source %d, delta %+d)"
      % (data_start + total_data, os.path.getsize(SRC), data_start + total_data - os.path.getsize(SRC)))

# write
with open(SRC, "rb") as fin, open(OUT, "wb") as fout:
    fout.write(b"GGUF")
    fout.write(struct.pack("<I", ver))
    fout.write(struct.pack("<QQ", n, nkv))
    fout.write(kv_bytes)
    for info in infos:
        nb = info["name"].encode()
        fout.write(struct.pack("<Q", len(nb)))
        fout.write(nb)
        fout.write(struct.pack("<I", len(info["dims"])))
        for d in info["dims"]:
            fout.write(struct.pack("<Q", d))
        fout.write(struct.pack("<I", int(info["new_type"])))
        fout.write(struct.pack("<Q", info["new_offset"]))
    pad = data_start - fout.tell()
    fout.write(b"\x00" * pad)

    pos = data_start
    for info in infos:
        want = info["new_offset"]
        if want > pos - data_start:
            fout.write(b"\x00" * (want - (pos - data_start)))
            pos = data_start + want
        if info["name"] in replacement:
            data = replacement[info["name"]]
            changed = True
            assert len(data) == info["size"], (info["name"], len(data), info["size"])
        else:
            fin.seek(data_start + info["offset"])
            data = fin.read(info["slot"])
            changed = False
            assert len(data) == info["slot"], (info["name"], len(data), info["slot"])
        fout.write(data)
        pos += len(data)
        info["replaced"] = changed
    pad = (align - (pos % align)) % align
    fout.write(b"\x00" * pad)

print("written", OUT, os.path.getsize(OUT), "bytes")

# ---- verify: every untouched tensor must be byte-identical to the source
bad = 0
with open(SRC, "rb") as fa, open(OUT, "rb") as fb:
    for info in infos:
        if info["replaced"]:
            continue
        fa.seek(data_start + info["offset"])
        fb.seek(data_start + info["new_offset"])
        a = hashlib.sha256(fa.read(info["span"])).digest()
        b = hashlib.sha256(fb.read(info["span"])).digest()
        if a != b:
            bad += 1
            print("MISMATCH", info["name"])
print("untouched tensors verified identical: %d, mismatches: %d"
      % (sum(1 for i in infos if not i["replaced"]), bad))
assert bad == 0
print("REBUILD OK")
