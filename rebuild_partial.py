"""Partial controls for the within-17 split of the C-A storage+conversion term.

GROUP=upgrades7 : A with ONLY the 7 type upgrades (blk.4/18/19/20/22/23 Q5_K, blk.21
                  Q4_K -> Q6_K) applied; the 10 same-type Q6_K targets and the 3 Q8_0
                  targets stay A's original bytes.
GROUP=reencodes10: A with ONLY the 10 same-type Q6_K re-encodes (blk.7/8/9/10/12/13/
                  14/15/16/17) applied; the 7 upgrade targets and the 3 Q8_0 stay A's.

Everything else is rebuild_control.py's pipeline: same parse, same encoders, A's metadata
preserved byte-exact. The re-encoded payloads must match the full control C byte-for-byte
(same source, same encoder path), which ties each partial to the audited control.

Usage: python rebuild_partial.py <aligned.gguf> <out.gguf> <plan.json> <control.gguf> <upgrades7|reencodes10|layer#>
  The last argument is a named group or a bare layer number (single-tensor mode:
  A + only that tensor's control payload; everything else A's original bytes).
"""
import hashlib
import json
import os
import struct
import sys

import numpy as np
from gguf import quants, GGMLQuantizationType as QT
import kquants

SRC, OUT, PLAN, CONTROL, GROUP = sys.argv[1:6]
UPG7 = {"4", "18", "19", "20", "21", "22", "23"}
RE10 = {"7", "8", "9", "10", "12", "13", "14", "15", "16", "17"}
if GROUP in ("upgrades7", "reencodes10"):
    GROUP_LAYERS = UPG7 if GROUP == "upgrades7" else RE10
else:
    n = str(int(GROUP))
    GROUP_LAYERS = {n}
    GROUP = "tensor%s" % n

ENC = {QT.Q6_K: kquants.encode_q6_K}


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
print("group", GROUP, "layers", sorted(GROUP_LAYERS, key=int))
print("alignment", align, "| tensors", n, "| targets", len(targets))
print("source sha256", sha(SRC))

replacement = {}
with open(SRC, "rb") as fin:
    for layer in sorted(plan, key=int):
        name = plan[layer]["name"]
        info = next(i for i in infos if i["name"] == name)
        if layer not in GROUP_LAYERS:
            continue
        src_qt = QT(info["type"])
        raw_n = tsize(src_qt, info["dims"])
        fin.seek(data_start + info["offset"])
        raw = fin.read(raw_n)
        assert len(raw) == raw_n
        arr = np.asarray(quants.dequantize(np.frombuffer(raw, dtype=np.uint8), src_qt),
                         dtype=np.float32).reshape(-1, 256)
        replacement[name] = ENC[QT.Q6_K](arr)
        print("  %-28s %-6s -> Q6_K   %9d bytes" % (name, src_qt.name, len(replacement[name])))

by_off = sorted(infos, key=lambda i: i["offset"])
for k, info in enumerate(by_off):
    end = by_off[k + 1]["offset"] if k + 1 < len(by_off) else (src_size - data_start)
    info["slot"] = end - info["offset"]

offset = 0
for info in infos:
    if info["name"] in replacement:
        info["new_type"] = QT.Q6_K
        info["size"] = tsize(QT.Q6_K, info["dims"])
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
            assert len(data) == info["size"], (info["name"], len(data), info["size"])
        else:
            fin.seek(data_start + info["offset"])
            data = fin.read(info["slot"])
            assert len(data) == info["slot"], (info["name"], len(data), info["slot"])
        fout.write(data)
        pos += len(data)
        info["replaced"] = info["name"] in replacement
    pad = (align - (pos % align)) % align
    fout.write(b"\x00" * pad)

print("written", OUT, os.path.getsize(OUT), "bytes")

# Verify against A: everything not in the group must be byte-identical.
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
            print("MISMATCH vs A", info["name"])
untouched = sum(1 for i in infos if not i["replaced"])
print("non-group payloads verified identical vs A: %d, mismatches: %d" % (untouched, bad))
assert bad == 0

# Cross-check against the full control C: the group's re-encoded payloads must be
# byte-identical to the control's own re-encodes (same source, same encoder path).
cv, cn, cnkv, ckv, cinfos, cdata, calign, csize = parse(CONTROL)
assert (n, nkv, kv_bytes) == (cn, cnkv, ckv), "control metadata differs"
c_by_name = {i["name"]: i for i in cinfos}
xgood = xbad = 0
with open(OUT, "rb") as fp, open(CONTROL, "rb") as fc:
    for info in infos:
        if not info["replaced"]:
            continue
        ci = c_by_name[info["name"]]
        fp.seek(data_start + info["new_offset"])
        fc.seek(cdata + ci["offset"])
        p = hashlib.sha256(fp.read(info["size"])).digest()
        c = hashlib.sha256(fc.read(tsize(int(ci["type"]), ci["dims"]))).digest()
        if p == c:
            xgood += 1
        else:
            xbad += 1
            print("CROSS-CHECK MISMATCH vs control", info["name"])
print("group payloads byte-identical to control C: %d, mismatches: %d" % (xgood, xbad))
assert xgood == len(replacement) and xbad == 0
print("partial sha256", sha(OUT))
print("PARTIAL %s OK" % GROUP)
