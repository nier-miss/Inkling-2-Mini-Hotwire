"""Encoders for Q4_K, Q5_K, Q6_K, IQ4_XS and Q8_0, derived as exact inverses of gguf-py's decoders.

gguf-py (0.19.0) can decode all of these but encodes only Q8_0, Q5_0 and Q4_0, so the
K-quants and IQ4_XS are implemented here.

Layouts were read from gguf.quants dequantize_blocks, not from a specification. Every
encoder is expected to round-trip at a known noise floor (see README section 6 and
test_encoders.py); an error an order of magnitude above the floor means a bad layout.

Attribution: the block layouts and the IQ4_XS grid come from gguf-py and the GGML
reference implementation, both shipped under the MIT licence as part of llama.cpp
(Copyright (c) 2023-2025 The ggml authors). Only the encoder direction - quantise
rather than dequantise, including the IQ4_XS grid search - is original work here,
written because gguf-py cannot write these formats.

ASSUMPTION - these encoders treat each 32-element sub-block as zero-centred: the minimum is taken as
max(-min, 0) and the scale from (max - min). That is right for attention and projection weights, which is
what they were written for, and it is what every block in these builds contains. It is WRONG for data that is
strictly positive or has a large offset - [0.50, 0.55] would clamp and decode to ~0.05, and a constant block
would collapse to zero. If you point these at embeddings or activations, fix that first.

A second edge: d and dmin are computed in float32 and cast to fp16 afterwards, so a block whose maximum
magnitude is below ~1.2e-4 underflows to d = 0 and loses everything, and very large values overflow to inf.

Block geometry these assume:
    Q6_K    256 elements / 210 bytes   ql[128] qh[64] scales[16] d(fp16)
    Q5_K    256 elements / 176 bytes   d dmin scales[12] qh[32] qs[128]
    Q4_K    256 elements / 144 bytes   d dmin scales[12] qs[128]
    IQ4_XS  256 elements / 136 bytes   d(fp16) scales_h(u16) scales_l[4] qs[128]
    Q8_0     32 elements /  34 bytes   d(fp16) qs[32]
"""
import numpy as np

QK_K = 256


def _q6_index():
    """position p -> (ql byte, ql nibble, qh byte, qh bit)"""
    p = np.arange(QK_K)
    h = p // 128
    s = (p // 64) % 2
    i = p % 64
    ql_byte = h * 64 + i
    ql_nib = s
    h2 = p // 128
    s2 = (p // 32) % 4
    j2 = p % 32
    qh_byte = h2 * 32 + j2
    qh_bit = s2
    return ql_byte.astype(np.int32), ql_nib, qh_byte.astype(np.int32), qh_bit


def _q5_index():
    p = np.arange(QK_K)
    h = p // 64
    s = (p // 32) % 2
    j = p % 32
    qs_byte = h * 32 + j
    qs_nib = s
    qh_byte = j
    qh_bit = p // 32
    return qs_byte.astype(np.int32), qs_nib, qh_byte.astype(np.int32), qh_bit.astype(np.int32)


QL6, QN6, QH6, QB6 = _q6_index()
QS5, QSN5, QH5, QB5 = _q5_index()


def _pack_scale_min(sc, mn):
    """sc, mn: (n, 8) ints 0..63 -> (n, 12) uint8  (inverse of Q4_K.get_scale_min)"""
    n = sc.shape[0]
    out = np.zeros((n, 12), dtype=np.uint8)
    for j in range(4):
        out[:, j] = (sc[:, j] & 0x3F) | (((sc[:, j + 4] >> 4) & 0x03) << 6)
        out[:, 4 + j] = (mn[:, j] & 0x3F) | (((mn[:, j + 4] >> 4) & 0x03) << 6)
        out[:, 8 + j] = (sc[:, j + 4] & 0x0F) | ((mn[:, j + 4] & 0x0F) << 4)
    return out


def _f16_scale(d, x, what):
    """Cast a block scale to float16, refusing to write a silent zero.

    float16's smallest positive value is about 6e-8. A block whose magnitudes need
    a scale below that packs as d = 0 and then decodes to nothing - every value
    gone, with no error raised anywhere. Measured on a 1e-5-magnitude block: relative
    error 1.0, i.e. total loss. A loud failure is the only acceptable outcome.
    """
    d = np.asarray(d, dtype=np.float32)
    xa = np.asarray(x, dtype=np.float32)
    gmax = np.max(np.abs(xa.reshape(xa.shape[0], -1)), axis=1)
    # d may carry one scale per block (n,1) or one per sub-block (n,k,1): reduce it to
    # one flag per block. Only a block whose scales ALL collapse is a total loss, which
    # is the case worth refusing; a single dead sub-block is not.
    d16 = d.astype(np.float16).astype(np.float32)
    per = d16.reshape(d16.shape[0], -1) if d16.ndim > 1 else d16.reshape(-1, 1)
    under = (per == 0).all(axis=1) & (gmax > 0)
    if under.any():
        raise ValueError(
            "%s: %d block(s) need a float16 scale that underflows (largest magnitude %.3g). "
            "They would decode to zero. Store this tensor at F32/F16, or rescale it."
            % (what, int(under.sum()), float(gmax.max())))
    return d.astype(np.float16)


def encode_q6_K(x):
    """x: (n_blocks, 256) float32 -> bytes, 210 per block"""
    n = x.shape[0]
    xb = x.reshape(n, 16, 16)
    amax = np.max(np.abs(xb), axis=2)                      # (n,16)
    gmax = np.max(amax, axis=1, keepdims=True)
    d = np.where(gmax > 0, gmax / (127.0 * 31.0), 0.0)
    _den = np.where(d > 0, d * 31.0, 1.0)
    sc = np.round(np.where(d > 0, amax / _den, 0.0)).clip(-128, 127).astype(np.int8)
    denom = d * sc.astype(np.float32)
    denom = np.where(denom == 0, 1.0, denom)
    q = np.round(xb / denom[:, :, None]).clip(-32, 31)
    q = (q.astype(np.int16) + 32).reshape(n, QK_K)          # 0..63

    lo = (q.astype(np.uint8) & 0x0F)
    hi = ((q.astype(np.uint8) >> 4) & 0x03)
    ql = np.zeros((n, 128), dtype=np.uint8)
    qh = np.zeros((n, 64), dtype=np.uint8)
    for nib in (0, 1):
        m = QN6 == nib
        bytes_idx = QL6[m]
        ql[:, bytes_idx] |= (lo[:, m] & 0x0F) << (4 * nib)
    for bit in range(4):
        m = QB6 == bit
        qh[:, QH6[m]] |= (hi[:, m] & 0x03) << (2 * bit)

    out = np.zeros((n, 210), dtype=np.uint8)
    out[:, 0:128] = ql
    out[:, 128:192] = qh
    out[:, 192:208] = sc.view(np.uint8)
    out[:, 208:210] = _f16_scale(d, x, "Q6_K").view(np.uint8)
    return out.tobytes()


def encode_q5_K(x):
    """x: (n_blocks, 256) float32 -> bytes, 176 per block"""
    n = x.shape[0]
    xb = x.reshape(n, 8, 32)
    lo = xb.min(axis=2)
    hi = xb.max(axis=2)
    # A sub-block whose values are all positive needs no offset: m = 0 and the
    # representable span is [0, hi], not [lo, hi]. Sizing the scale from (hi - lo)
    # there describes the spread of the values instead of their magnitude, so every
    # element above (hi - lo) clips - a block of [0.50, 0.55] would decode to ~0.05.
    lo_eff = np.minimum(lo, 0.0)
    rng = hi - lo_eff
    lo_pos = np.maximum(-lo, 0.0)
    g_rng = np.max(rng, axis=1, keepdims=True)
    g_lo = np.max(lo_pos, axis=1, keepdims=True)
    d = np.where(g_rng > 0, g_rng / (63.0 * 31.0), 0.0)
    dmin = np.where(g_lo > 0, g_lo / 63.0, 0.0)
    _den = np.where(d > 0, d * 31.0, 1.0)
    _dmn = np.where(dmin > 0, dmin, 1.0)
    sc = np.round(np.where(d > 0, rng / _den, 0.0)).clip(0, 63).astype(np.int64)
    mn = np.round(np.where(dmin > 0, lo_pos / _dmn, 0.0)).clip(0, 63).astype(np.int64)
    den = d * sc.astype(np.float32)
    den = np.where(den == 0, 1.0, den)
    # value = d*sc*q - dmin*m  => q = (x + dmin*m) / (d*sc)
    off = dmin * mn.astype(np.float32)
    q = np.round((xb + off[:, :, None]) / den[:, :, None]).clip(0, 31).astype(np.uint8).reshape(n, QK_K)
    subs = np.repeat(np.arange(8), 32)

    qs = np.zeros((n, 128), dtype=np.uint8)
    for nib in (0, 1):
        m = QSN5 == nib
        qs[:, QS5[m]] |= ((q[:, m] & 0x0F) << (4 * nib))
    qh = np.zeros((n, 32), dtype=np.uint8)
    for bit in range(8):
        m = QB5 == bit
        qh[:, QH5[m]] |= (((q[:, m] >> 4) & 0x01) << bit)

    out = np.zeros((n, 176), dtype=np.uint8)
    out[:, 0:2] = _f16_scale(d, x, "Q5_K").view(np.uint8)
    out[:, 2:4] = dmin.astype(np.float16).view(np.uint8)
    out[:, 4:16] = _pack_scale_min(sc, mn)
    out[:, 16:48] = qh
    out[:, 48:176] = qs
    return out.tobytes()


def encode_q4_K(x):
    """x: (n_blocks, 256) float32 -> bytes, 144 per block"""
    n = x.shape[0]
    xb = x.reshape(n, 8, 32)
    lo = xb.min(axis=2)
    hi = xb.max(axis=2)
    # A sub-block whose values are all positive needs no offset: m = 0 and the
    # representable span is [0, hi], not [lo, hi]. Sizing the scale from (hi - lo)
    # there describes the spread of the values instead of their magnitude, so every
    # element above (hi - lo) clips - a block of [0.50, 0.55] would decode to ~0.05.
    lo_eff = np.minimum(lo, 0.0)
    rng = hi - lo_eff
    lo_pos = np.maximum(-lo, 0.0)
    g_rng = np.max(rng, axis=1, keepdims=True)
    g_lo = np.max(lo_pos, axis=1, keepdims=True)
    d = np.where(g_rng > 0, g_rng / (63.0 * 15.0), 0.0)
    dmin = np.where(g_lo > 0, g_lo / 63.0, 0.0)
    _den = np.where(d > 0, d * 15.0, 1.0)
    _dmn = np.where(dmin > 0, dmin, 1.0)
    sc = np.round(np.where(d > 0, rng / _den, 0.0)).clip(0, 63).astype(np.int64)
    mn = np.round(np.where(dmin > 0, lo_pos / _dmn, 0.0)).clip(0, 63).astype(np.int64)
    den = d * sc.astype(np.float32)
    den = np.where(den == 0, 1.0, den)
    off = dmin * mn.astype(np.float32)
    q = np.round((xb + off[:, :, None]) / den[:, :, None]).clip(0, 15).astype(np.uint8).reshape(n, QK_K)

    qs = np.zeros((n, 128), dtype=np.uint8)
    for nib in (0, 1):
        m = QSN5 == nib
        qs[:, QS5[m]] |= ((q[:, m] & 0x0F) << (4 * nib))

    out = np.zeros((n, 144), dtype=np.uint8)
    out[:, 0:2] = _f16_scale(d, x, "Q4_K").view(np.uint8)
    out[:, 2:4] = dmin.astype(np.float16).view(np.uint8)
    out[:, 4:16] = _pack_scale_min(sc, mn)
    out[:, 16:144] = qs
    return out.tobytes()


def encode_q8_0(x):
    """x: (n_blocks, 256) float32 -> bytes, 34 per 32-element block (Q8_0)."""
    n = x.shape[0]
    xr = x.reshape(n, 8, 32)
    amax = np.max(np.abs(xr), axis=2, keepdims=True)
    d = np.where(amax > 0, amax / 127.0, 0.0)
    den = np.where(d > 0, d, 1.0)
    q = np.round(xr / den).clip(-127, 127).astype(np.int8)
    out = np.zeros((n, 8, 34), dtype=np.uint8)
    out[:, :, 0:2] = _f16_scale(d, x, "Q8_0").view(np.uint8)
    out[:, :, 2:34] = q.view(np.uint8)
    return out.reshape(n, 8 * 34).tobytes()


IQ4_NL_KVALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
                          dtype=np.float32)


def encode_iq4_xs(x):
    """x: (n_blocks, 256) float32 -> bytes, 136 per block (IQ4_XS).

    Block: d(fp16) | scales_h(u16) | scales_l[4] | qs[128]
    8 sub-blocks of 32; each sub-block i covers qs bytes i*16..i*16+15,
    element j uses byte (j%16) and nibble (j//16).
    """
    n = x.shape[0]
    xb = x.reshape(n, 8, 32)
    target = np.max(np.abs(xb), axis=2) / 127.0          # desired dl per sub-block
    d = (np.max(target, axis=1) / 31.0)                  # super-scale
    d = np.where(d > 0, d, 0.0)
    safe = np.where(d > 0, d, 1.0)
    ls = np.round(target / safe[:, None]).clip(-32, 31).astype(np.int64)
    ls = np.where(ls == 0, 1, ls)                        # never a zero scale
    dl = (d[:, None] * ls.astype(np.float32))
    dl = np.where(dl == 0, 1e-8, dl)

    q = xb / dl[:, :, None]                              # (n,8,32)
    # nearest entry of the IQ4 non-linear grid
    idx = np.abs(q[:, :, :, None] - IQ4_NL_KVALUES[None, None, None, :]).argmin(axis=3).astype(np.uint8)
    sc = (ls + 32).astype(np.uint8)                      # 0..63

    qs = np.zeros((n, 128), dtype=np.uint8)
    for sub in range(8):
        for nib in (0, 1):
            idx_part = idx[:, sub, nib * 16:(nib + 1) * 16]      # 16 elements
            qs[:, sub * 16:(sub + 1) * 16] |= (idx_part & 0x0F) << (4 * nib)

    scales_l = np.zeros((n, 4), dtype=np.uint8)
    scales_h = np.zeros(n, dtype=np.uint16)
    for sub in range(8):
        scales_l[:, sub // 2] |= ((sc[:, sub] & 0x0F) << (4 * (sub % 2)))
        scales_h |= ((sc[:, sub].astype(np.uint16) >> 4) & 0x03) << (2 * sub)

    out = np.zeros((n, 136), dtype=np.uint8)
    out[:, 0:2] = _f16_scale(d, x, "IQ4_XS").view(np.uint8).reshape(n, 2)
    out[:, 2:4] = scales_h.view(np.uint8).reshape(n, 2)
    out[:, 4:8] = scales_l
    out[:, 8:136] = qs
    return out.tobytes()
