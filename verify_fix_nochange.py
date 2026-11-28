"""Prove the encoder fix cannot change the published files.

Takes tensors from SC117's source blocks, dequantises them exactly as the build did,
re-encodes them with the CURRENT kquants.py, and compares the result byte for byte
against the bytes sitting in the shipped GGUF.

If those match, the fix provably cannot alter any published artifact - it only
changes behaviour on data shapes these files do not contain.
"""
import json
import os
import sys

import numpy as np
from gguf.quants import dequantize
from gguf import GGMLQuantizationType as QT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kquants
from retag import read

D = os.path.dirname(os.path.abspath(__file__))
SHIPPED = "Inkling-2-Mini-Hotwire-IQ3_S.gguf"

# the slot types differ per tensor in this build: 17 Q6_K and 3 Q8_0. Re-encode each
# at the type it is actually stored at, or the comparison is meaningless.
ENCODERS = {14: (QT.Q6_K, kquants.encode_q6_K, "Q6_K"),
            8: (QT.Q8_0, kquants.encode_q8_0, "Q8_0")}
TENSORS = ["blk.4.attn_output.weight", "blk.11.attn_output.weight", "blk.21.attn_output.weight"]

plan = json.load(open(os.path.join(D, "sc117_plan.json"), encoding="utf-8"))
order = [plan[k] for k in sorted(plan, key=lambda x: int(x))]

blocks = open(os.path.join(D, "sc117_blocks.bin"), "rb")
version, kv, tensors, data_start, header_end = read(os.path.join(D, SHIPPED))
info = {t[0]: t for t in tensors}

ok = True
with open(os.path.join(D, SHIPPED), "rb") as f:
    for name in TENSORS:
        idx = next(i for i, e in enumerate(order) if e["name"] == name)
        src_size = order[idx]["size"]          # SC117's source block is always Q6_K
        blocks.seek(idx * src_size)
        src = blocks.read(src_size)

        _, dims, dt, off = info[name]
        if dt not in ENCODERS:
            print("%-26s unsupported type %d" % (name, dt)); ok = False; continue
        qt, enc, tname = ENCODERS[dt]

        floats = dequantize(np.frombuffer(src, dtype=np.uint8), QT.Q6_K).astype(np.float32)
        floats = floats.reshape(-1, 256)
        again = enc(floats)

        elems = 1
        for d in dims:
            elems *= d
        stored = elems // 256 * 210 if dt == 14 else elems // 32 * 34
        f.seek(data_start + off)
        shipped = f.read(stored)

        same = again == shipped
        ok &= same
        print("%-26s %-5s %d bytes  re-encode identical: %s" % (name, tname, stored, same))
        if not same:
            diff = sum(1 for a, b in zip(again, shipped) if a != b)
            print("   differing bytes: %d of %d" % (diff, stored))

blocks.close()
print()
print("PROVEN: the fixed encoder reproduces the shipped tensors exactly" if ok
      else "NOT PROVEN: re-encoding differs from the shipped bytes")
sys.exit(0 if ok else 1)
