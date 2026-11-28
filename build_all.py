"""Rebuild every Hotwire variant with the edit stored at source precision.

Rule: of the 20 edited tensors, any slot ISTA stored below Q6_K is re-emitted at Q6_K.
Q6_K and Q8_0 slots are left alone (Q8_0 is higher precision than the source).
Everything else in the file keeps ISTA's allocation, byte-for-byte.

Measured reason (README section 8): storing the 20 edited tensors at ISTA's
original Q4_K/Q5_K/IQ4_XS slots added up to 8.10% relative error against SC117's
source tensors (2.41% mean). Storing at Q6_K or better brings every slot down to
Q6_K's ~1.5% noise floor (1.37% mean on IQ3_S, 1.52% on the other three, 1.53%
worst slot) at a cost of 7-30 MB per build.

Usage: build_all.py [--dry]
"""
import json
import os
import subprocess
import sys

D = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get("PYTHON", sys.executable)
DRY = "--dry" in sys.argv

BITS = {"IQ4_XS": 4.25, "Q4_K": 4.5, "Q5_K": 5.5, "Q6_K": 6.5625, "Q8_0": 8.5}

# (label, pristine input, output name)
BUILDS = [
    ("IQ3_S",    "ista-iq3s.gguf",    "Inkling-2-Mini-Hotwire-IQ3_S.gguf"),
    ("Q2_K_XL",  "ista-q2kxl.gguf",   "Inkling-2-Mini-Hotwire-Q2_K_XL.gguf"),
    ("IQ3_XXS",  "ista-iq3_xxs.gguf", "Inkling-2-Mini-Hotwire-IQ3_XXS.gguf"),
    ("IQ2_S",    "ista-iq2_s.gguf",   "Inkling-2-Mini-Hotwire-IQ2_S.gguf"),
]

# get slot types from slottypes-style parse
sys.path.insert(0, D)
import struct
from collections import Counter


def parse_slots(path):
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
    T = {8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 23: "IQ4_XS"}
    out = {}
    for _ in range(n):
        name = rs()
        nd, = struct.unpack("<I", f.read(4))
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        qt, = struct.unpack("<I", f.read(4))
        struct.unpack("<Q", f.read(8))
        if name.startswith("blk.") and "attn_output" in name:
            layer = int(name.split(".")[1])
            if 4 <= layer <= 23:
                out[str(layer)] = T.get(qt, str(qt))
    f.close()
    return out


plan = os.path.join(D, "sc117_plan.json")
failures = 0
for label, src, outname in BUILDS:
    srcp = os.path.join(D, src)
    if not os.path.exists(srcp):
        print("MISSING %s - expected input file %s" % (label, src))
        failures += 1
        continue
    slots = parse_slots(srcp)
    up = {L: t for L, t in slots.items() if BITS.get(t, 0) < BITS["Q6_K"]}
    print("=== %s: %d slots, %d below Q6_K -> %s" % (label, len(slots), len(up),
                                                     ", ".join("%s=%s" % (k, v) for k, v in sorted(up.items()))))
    args = [PY, os.path.join(D, "rebuild.py"), srcp, os.path.join(D, outname), os.path.join(D, "sc117_blocks.bin"), plan]
    args += ["%s=Q6_K" % L for L in sorted(up)]
    if DRY:
        print("   would run:", " ".join(args[1:]))
        continue
    r = subprocess.run(args, capture_output=True, text=True)
    tail = [l for l in r.stdout.splitlines() if ("output size" in l or "REBUILD OK" in l or "untouched" in l)]
    print("   " + " | ".join(tail) if tail else r.stdout[-400:] + r.stderr[-400:])
    if r.returncode != 0:
        print("   FAILED rc=%d" % r.returncode)
        print(r.stdout[-600:], r.stderr[-600:])
        failures += 1

if failures:
    print("build_all.py: %d build(s) missing or failed" % failures)
    sys.exit(1)
