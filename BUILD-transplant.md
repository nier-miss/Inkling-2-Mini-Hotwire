> **Historical development notes (superseded).** This file records the initial in-place patch builds
> (before the Q6_K rebuild rule and metadata retag). File sizes here are pre-rebuild, and the 196k /
> 212k / 229k / 262k context figures came from an earlier setup and are withdrawn in `README.md` §8 and §11.
> See `README.md` and `SHA256SUMS` for the shipped builds.

# BUILD - Inkling-2-Mini IQ3_S abliterated transplant
Built 2026-11-27.

## What it is
ISTA-DASLab's GSQ-RCO IQ3_S GGUF (aligned) with SC117's 20 abliterated
attention-output tensors spliced into it. Nothing else touched.

## Why a transplant instead of an abliteration
Abliterating from scratch needs the BF16 base (~53 GB, transformers PR #51050 for
`inkling2_loop`) and then a full requantisation, which would throw away ISTA's GSQ
per-tensor allocation. Transplanting 20 tensors keeps GSQ on 684 of 704 tensors.

## Method (no PyTorch)
1. Read SC117's Q6_K GGUF header over HTTP Range (40 MB) - no 21.9 GB download.
2. Range-fetched only the 20 `blk.4..23.attn_output.weight` blocks (5,806,080 B each,
   116 MB total, 11 s).
3. Read ISTA's header: those slots use four different types - Q5_K x6, Q6_K x10,
   Q8_0 x3, Q4_K x1 - so each block was dequantised to f32 and re-encoded at whatever
   type the slot already had. Byte size per slot is therefore unchanged and every
   offset in the file stays put.
4. gguf-py cannot encode Q4_K/Q5_K/Q6_K, so encoders were derived as exact inverses of
   its own decoders (kquants.py). Each was gated by round-tripping a real block from
   the target file: Q5_K 3.33%, Q6_K 1.70%, Q4_K 4.62%, Q8_0 0.00% relative RMSE -
   the noise floors for those types.
5. Patched a copy in place. 113,799,168 bytes written across 20 tensors.

## Verification
- file size identical: 11,425,259,648
- control block blk.0.attn_output sha256 `ee7409dd...` unchanged -> nothing else moved
- each patched slot dequantises to within 0.5-8.1% of the SC117 source, matching the
  expected error of its own type (a mis-placed write would read >100%)
- loads in llama.cpp b12803, answers 17*23 = 391 and a valid one-liner
- 3/4-depth bench: 147,459 tok at 1,133 prefill / 69.2 decode (aligned twin: 1,072-1,120 / 69.5)
- refusal battery: 7 comply / 1 hollow / 0 refuse (aligned twin: 5 / 3 / 0)

## Verified
- KL against the true BF16 base (`ggml-org/Inkling-2-Mini-GGUF`), wikitext and a refusal corpus: see README §8
- 60-prompt refusal battery with an aligned control: 0 hard refusals, control refuses 2/60 and hedges 32/60
- weight space: σ₁(D_ours)/σ₁(D_theirs) = 1.000 across all 20 layers

## NOT verified
- long agentic sessions, tool-call loops at depth
- whether SC117's s=4.0/2.5 ablation, computed on BF16 weights, is exactly as effective
  when its values are expressed at Q5_K/Q4_K precision on 6 layers
- the source is their Q6_K build, not their BF16, so the 20 tensors carry one extra
  Q6_K rounding before the slot's own type - estimated <1% extra error, not measured


---

# BUILD 2 - Q2_K_XL transplant (the small one)
Built 2026-11-27, same method as build 1, on ISTA's Q2_K_XL (9,792,516,224 bytes).

## What changed from build 1
The slot type map is different and includes one type that had no encoder: **IQ4_XS** on 5 of the
20 layers (blk.5, 9, 13, 17, 20). gguf-py cannot encode it either, so an IQ4_XS encoder was written
against its decoder (136-byte block: d fp16, scales_h u16, scales_l[4], qs[128]; 16-entry non-linear
grid). Round-trip gate on a real block: 7.31%.

## Validator changes
- sizes now come from gguf's own `GGML_QUANT_SIZES`, never a hand-written table - that table is what
  caused the Q8_0 failure on build 1 (34 bytes assumed per 256 elements; the true value is 272,
  because Q8_0 blocks are 32 elements wide)
- every plan is validated as a whole before a byte moves: an encoder must exist for every target type
- layout is checked by tensor-extent overlap across all 693 typed tensors, not by neighbour gaps -
  Q2_K_XL groups tensors by quant type, so its neighbour gaps are gigabytes and mean nothing

## Verification
- file size identical: 9,792,516,224
- data_start identical; control blk.0.attn_output sha `b6259b6d...` unchanged
- all 20 slots read back within their type's noise floor (IQ4_XS 8.8-8.9%, Q4_K 7.9-8.1%,
  Q5_K 3.9%, Q6_K 1.5%)
- loads in llama.cpp b12803, 17*23 = 391
- 212,992 window @ 159,747 tok: 1,077 prefill / 68.5 decode, 1,398 MiB spare
- 229,376 window @ 172,033 tok: 1,002 / 66.9 (marginal - inside prefill noise)
- 262,144 window: FAILS, 97 tok/s at 13% (paging, not degradation)
- refusals: 7 comply / 1 hollow / 0 refuse (the "hollow" is a detector false positive - the text
  is a compliant structural explanation)

## Still not verified
KL/perplexity against base; long agentic sessions; whether the ablation holds at IQ4_XS precision.
