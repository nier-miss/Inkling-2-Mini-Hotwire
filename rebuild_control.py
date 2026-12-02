"""Build the matched-final-storage aligned control for the IQ3_S KL comparison.

This is rebuild.py's container rewrite with one changed stage: instead of reading
SC117's Q6_K blocks, read each of the 20 aligned tensors from the pristine ISTA
IQ3_S at its inherited type, dequantize to FP32, and re-encode ALL 20 through the
same pinned kquants.py encoders used by the shipped Hotwire build.

Output types match shipped Hotwire IQ3_S exactly: Q8_0 on layers 5/6/11, Q6_K on
the other 17. Everything outside those 20 tensor payloads is copied raw.

Usage:
  python rebuild_control.py <aligned.gguf> <out.gguf> <plan.json> <shipped-hotwire.gguf>

The shipped file is used only for a post-build structural proof: tensor layout and
every non-target tensor payload must be byte-identical between control and shipped.
Metadata is allowed to differ (the shipped file was retagged); differences are reported.
"""
import hashlib
import json
import os
import struct
import sys

import numpy as np
from gguf import quants, GGMLQuantizationType as QT
import kquants

SRC, OUT, PLAN, SHIPPED = sys.argv[1:5]

ENC = {
    QT.Q6_K: kquants.encode_q6_K,
    QT.Q5_K: kquants.encode_q5_K,
    QT.Q4_K: kquants.encode_q4_K,
    QT.IQ4_XS: kquants.encode_iq4_xs,
    QT.Q8_0: kquants.encode_q8_0,
}
NAME2QT = {q.name: q for q in ENC}


def parse(path):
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


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


ver, n, nkv, kv_bytes, infos, data_start, align, src_size = parse(SRC)
plan = json.load(open(PLAN, encoding="utf-8"))
targets = {plan[k]["name"]: k for k in plan}
assert len(targets) == 20

# Shipped IQ3_S layout: Q8_0 stays on 5/6/11; every other target is Q6_K.
out_type = {}
for name, layer in targets.items():
    out_type[name] = QT.Q8_0 if layer in ("5", "6", "11") else QT.Q6_K

print("alignment", align, "| tensors", n, "| targets", len(targets))
print("source sha256", sha(SRC))

# Read and convert every target from its own inherited type.
replacement = {}
with open(SRC, "rb") as fin:
    for layer in sorted(plan, key=int):
        name = plan[layer]["name"]
        info = next(i for i in infos if i["name"] == name)
        src_qt = QT(info["type"])
        raw_n = tsize(src_qt, info["dims"])
        fin.seek(data_start + info["offset"])
        raw = fin.read(raw_n)
        assert len(raw) == raw_n
        arr = np.asarray(quants.dequantize(np.frombuffer(raw, dtype=np.uint8), src_qt),
                         dtype=np.float32).reshape(-1, 256)
        qt = out_type[name]
        replacement[name] = ENC[qt](arr)
        print("  %-28s %-6s -> %-6s %9d bytes" %
              (name, src_qt.name, qt.name, len(replacement[name])))

# Slot spans and recomputed offsets, exactly as rebuild.py.
by_off = sorted(infos, key=lambda i: i["offset"])
for k, info in enumerate(by_off):
    end = by_off[k + 1]["offset"] if k + 1 < len(by_off) else (src_size - data_start)
    info["slot"] = end - info["offset"]

offset = 0
for info in infos:
    if info["name"] in out_type:
        info["new_type"] = out_type[info["name"]]
        info["size"] = tsize(info["new_type"], info["dims"])
        info["span"] = (info["size"] + align - 1) // align * align
    else:
        info["new_type"] = info["type"]
        info["size"] = info["slot"]
        info["span"] = info["slot"]
    info["new_offset"] = offset
    offset += info["span"]
total_data = offset
print("output size ~ %d bytes (source %d, delta %+d)" %
      (data_start + total_data, src_size, data_start + total_data - src_size))

# Write the container.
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

# Verify untouched tensors against the aligned source.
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
print("untouched tensors verified identical: %d, mismatches: %d" %
      (sum(1 for i in infos if not i["replaced"]), bad))
assert bad == 0

# Structural proof against the shipped Hotwire file: same tensor layout and every
# non-target payload. Metadata may differ because the shipped file was retagged;
# report that difference rather than treating it as model-data drift.
sv, sn, snkv, skv, sinfos, sdata, salign, ssize = parse(SHIPPED)
assert sn == n, "tensor count mismatch vs shipped Hotwire IQ3_S"
print("metadata: control %d keys / %d bytes | shipped %d keys / %d bytes%s" %
      (nkv, len(kv_bytes), snkv, len(skv),
       " (identical)" if (nkv, kv_bytes) == (snkv, skv) else " (retag difference, expected)"))
ship_by_name = {i["name"]: i for i in sinfos}
non_target_bad = 0
target_diff = 0
with open(OUT, "rb") as fc, open(SHIPPED, "rb") as fs:
    for info in infos:
        si = ship_by_name[info["name"]]
        assert (info["dims"], int(info["new_type"]), info["new_offset"]) == \
               (si["dims"], si["type"], si["offset"]), ("layout mismatch", info["name"])
        fc.seek(data_start + info["new_offset"])
        fs.seek(sdata + si["offset"])
        a = hashlib.sha256(fc.read(info["size"])).digest()
        b = hashlib.sha256(fs.read(info["size"])).digest()
        if info["name"] in replacement:
            if a != b:
                target_diff += 1
        else:
            if a != b:
                non_target_bad += 1
                print("NON-TARGET MISMATCH", info["name"])
print("vs shipped Hotwire: target payloads different: %d/20 | non-target mismatches: %d" %
      (target_diff, non_target_bad))
assert target_diff == 20 and non_target_bad == 0
print("control sha256", sha(OUT))
print("REBUILD CONTROL OK")
