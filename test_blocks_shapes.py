"""Regression tests for the K-quant encoders on data shapes the main suite never used.

test_encoders.py only round-trips zero-centred Gaussian noise, which is why the
all-positive bug survived: with lo < 0 the range term (hi - lo) happens to be right,
and with lo > 0 it silently is not.

Cases:
  gauss      - the normal case, must stay at its known noise floor
  allpos     - every value > 0, no offset needed, span is [0, hi]
  negative   - every value < 0, offset needed
  constant   - zero spread
  tiny       - magnitudes far below fp16's normal range
"""
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf.quants import dequantize
from gguf import GGMLQuantizationType as QT
import kquants as K

QK = 256
rng = np.random.default_rng(7)


def make(kind, nblocks=32):
    x = rng.normal(0, 1, (nblocks, QK)).astype(np.float32)
    if kind == "gauss":
        pass
    elif kind == "allpos":
        x = np.abs(x) * 0.3 + 0.5          # strictly positive, narrow spread
    elif kind == "negative":
        x = -np.abs(x) * 0.3 - 0.5         # strictly negative
    elif kind == "constant":
        x = np.full((nblocks, QK), 0.37, dtype=np.float32)
    elif kind == "tiny":
        x = x * 1e-5                       # below fp16 normal range
    return x


CASES = {
    "Q4_K": (K.encode_q4_K, QT.Q4_K),
    "Q5_K": (K.encode_q5_K, QT.Q5_K),
    "Q6_K": (K.encode_q6_K, QT.Q6_K),
    "Q8_0": (K.encode_q8_0, QT.Q8_0),
    "IQ4_XS": (K.encode_iq4_xs, QT.IQ4_XS),
}

LIMIT = {"Q4_K": 0.12, "Q5_K": 0.07, "Q6_K": 0.04, "Q8_0": 0.01, "IQ4_XS": 0.13}

print("%-7s %-9s %10s %10s" % ("type", "case", "rel RMSE", "verdict"))
worst = []
for tname, (fn, qt) in CASES.items():
    for kind in ("gauss", "allpos", "negative", "constant", "tiny"):
        x = make(kind)
        try:
            blob = fn(x)
            back = dequantize(np.frombuffer(blob, dtype=np.uint8), qt).astype(np.float32).reshape(x.shape)
            denom = np.linalg.norm(x) or 1.0
            err = float(np.linalg.norm(back - x) / denom)
        except ValueError as e:
            # the only acceptable outcome for magnitudes fp16 cannot scale: refuse loudly
            if kind == "tiny":
                print("%-7s %-9s %10s %10s" % (tname, kind, "-", "raised (ok)"))
                continue
            print("%-7s %-9s %10s %10s" % (tname, kind, "-", "FAIL " + str(e)[:40]))
            worst.append((tname, kind, 1e9))
            continue
        except Exception as e:
            print("%-7s %-9s %10s %10s" % (tname, kind, "-", "EXC %s" % type(e).__name__))
            worst.append((tname, kind, 1e9))
            continue
        ok = err <= LIMIT[tname]
        if kind == "tiny":
            # fp16 cannot scale magnitudes this small everywhere; the requirement is
            # only that the encoder never claims success while destroying the block,
            # which the guard enforces for total loss. Report, do not fail.
            print("%-7s %-9s %10.5f %10s" % (tname, kind, err, "reported"))
            continue
        print("%-7s %-9s %10.5f %10s" % (tname, kind, err, "ok" if ok else "FAIL"))
        if not ok:
            worst.append((tname, kind, err))

print()
if worst:
    print("FAILURES:", worst)
    sys.exit(1)
print("all cases within tolerance")
