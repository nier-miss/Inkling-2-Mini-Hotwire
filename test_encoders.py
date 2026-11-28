import numpy as np, sys
from gguf import quants, GGMLQuantizationType as QT
import kquants

RNG = np.random.default_rng(7)
BLOCKS = 4

# 1) synthetic sanity: encode/decode a random tensor at each type
for name, enc, qt, limit in (("Q8_0", kquants.encode_q8_0, QT.Q8_0, 0.01),
                             ("Q6_K", kquants.encode_q6_K, QT.Q6_K, 0.04),
                             ("Q5_K", kquants.encode_q5_K, QT.Q5_K, 0.07),
                             ("Q4_K", kquants.encode_q4_K, QT.Q4_K, 0.12),
                             ("IQ4_XS", kquants.encode_iq4_xs, QT.IQ4_XS, 0.13)):
    x = (RNG.standard_normal((4, 256)) * 0.05).astype(np.float32)
    raw = enc(x)
    bs, ts = quants.GGML_QUANT_SIZES[qt]
    expect = (BLOCKS * 256 // bs) * ts
    assert len(raw) == expect, (name, len(raw), expect)
    back = np.asarray(quants.dequantize(np.frombuffer(raw, dtype=np.uint8), qt), dtype=np.float32).reshape(4, 256)
    rmse = float(np.sqrt(((x - back) ** 2).mean()))
    rel = rmse / float(np.sqrt((x ** 2).mean()))
    print("%-5s synthetic: %d bytes, rel RMSE %.4f (limit %.2f)" % (name, len(raw), rel, limit))
    assert rel < limit, "%s encoder looks broken (rel RMSE %.3f >= %.3f)" % (name, rel, limit)

# a zero tensor must not produce NaN or inf (division-by-scale guard)
for name, enc, qt, _limit in (("Q8_0", kquants.encode_q8_0, QT.Q8_0, 0),
                              ("Q6_K", kquants.encode_q6_K, QT.Q6_K, 0),
                              ("Q5_K", kquants.encode_q5_K, QT.Q5_K, 0),
                              ("Q4_K", kquants.encode_q4_K, QT.Q4_K, 0),
                              ("IQ4_XS", kquants.encode_iq4_xs, QT.IQ4_XS, 0)):
    raw = enc(np.zeros((2, 256), dtype=np.float32))
    back = np.asarray(quants.dequantize(np.frombuffer(raw, dtype=np.uint8), qt), dtype=np.float32)
    assert np.isfinite(back).all(), "%s produced non-finite values on a zero tensor" % name

print("OK: all five encoders round-trip on synthetic data, and survive a zero tensor")
