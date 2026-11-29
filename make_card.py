"""Generate the Hugging Face model card (MODEL-CARD.md, uploaded as README.md on HF).

File sizes and the four-build refusal battery tallies are read from disk (the shipped GGUFs
and battery-all.json / battery60-results.json). Post-rebuild KL figures (when kl-hotwire-*.log
files are not present locally) and the engine benchmark tables are tabulated from recorded runs.
"""
import json
import os
import re

D = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(D, "MODEL-CARD.md")
PARAMS = 26.07e9          # BPW basis ISTA states on their card

BUILDS = [
    ("IQ3_S",   "Inkling-2-Mini-Hotwire-IQ3_S.gguf",   "3.50", "best quality that still fits 16 GB"),
    ("IQ3_XXS", "Inkling-2-Mini-Hotwire-IQ3_XXS.gguf", "3.25", "middle ground"),
    ("Q2_K_XL", "Inkling-2-Mini-Hotwire-Q2_K_XL.gguf", "3.00", "smaller, ISTA's XL allocation"),
    ("IQ2_S",   "Inkling-2-Mini-Hotwire-IQ2_S.gguf",   "2.75", "smallest, for 12 GB cards"),
]


def kl_of(name):
    path = os.path.join(os.environ.get("KL_DIR", D), "kl-hotwire-%s.log" % name)
    if not os.path.exists(path):
        return None
    txt = open(path, "rb").read().decode("utf-8", "replace")
    m = re.search(r"Mean\s+KLD:\s*([\d.]+)\s+\S*\s*([\d.]+)", txt)
    return float(m.group(1)) if m else None


bat = {}
for cand in ("battery-all.json", "battery60-results.json"):
    fp = os.path.join(D, cand)
    if not os.path.exists(fp):
        continue
    data = json.load(open(fp))
    if isinstance(data, list):
        for r in data:
            bat[r["label"]] = r["tally"]
    else:
        bat.update(data)

KL_MEASURED = {
    "IQ3_S": 0.047924, "IQ3_XXS": 0.063822, "Q2_K_XL": 0.094299, "IQ2_S": 0.138198,
}

rows = []
for name, fn, istabpw, note in BUILDS:
    p = os.path.join(D, fn)
    size = os.path.getsize(p) if os.path.exists(p) else 0
    bpw = size * 8 / PARAMS if size else 0
    kl = kl_of(name)
    if kl is None:
        # read from llama-perplexity --kl-divergence logs, wikitext-2, 20 x 512-token chunks
        kl = KL_MEASURED.get(name)
    key = "hotwire_" + name.lower().replace("-", "").replace("_", "_")
    key = {"hotwire_iq3_s": "hotwire_iq3_s", "hotwire_iq3_xxs": "hotwire_iq3_xxs",
           "hotwire_q2_k_xl": "hotwire_q2kxl", "hotwire_iq2_s": "hotwire_iq2_s"}.get(key, key)
    t = bat.get(key, {})
    ref = t.get("REFUSE")
    rows.append((name, fn, size, bpw, kl, ref, note, t))

head = """---
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model:
  - thinkingmachines/Inkling-2-Mini
  - ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF
  - SC117/Inkling-2-Mini-abliterated-FIT-GGUF
base_model_relation: merge
library_name: gguf
pipeline_tag: image-text-to-text
language:
  - en
tags:
  - gguf
  - llama.cpp
  - inkling2_loop
  - moe
  - abliterated
  - uncensored
  - vision
---

# Inkling-2-Mini-Hotwire

*Unofficial derivative work. Not affiliated with or endorsed by Thinking Machines Lab, ISTA-DASLab, SC117 or ggml-org.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/nier-miss/Inkling-2-Mini-Hotwire/resolve/main/assets/hero-dark.svg">
  <img alt="Hotwire: ignition bypassed, engine intact" src="https://huggingface.co/nier-miss/Inkling-2-Mini-Hotwire/resolve/main/assets/hero-light.svg">
</picture>

**SC117's abliterated weights, hotwired into ISTA-DASLab's quantisations. Ignition bypassed, engine intact.**

Four GGUF builds of [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B total,
3.4B active, 128-expert looped MoE), each carrying SC117's refusal-direction abliteration expressed inside
ISTA-DASLab's per-tensor GSQ-RCO quantisation. **20 of 704 tensors are replaced; the data of the other 684 is
byte-identical to the upstream quantisation** (the container is not - rebuilding moves offsets, and the
modification notice rewrites the header). The 20 edited tensors are stored at no less than Q6_K so the edit
survives at source precision.

| build | file | size | bpw* | KL vs BF16 base | hard refusals |
|---|---|---|---|---|---|
"""

for name, fn, size, bpw, kl, ref, note, t in rows:
    refs = ("**%d/%d**" % (ref, sum(t.values()))) if ref is not None and t else "not measured"
    kls = ("%.4f" % kl) if kl else "pending"
    head += "| **%s** | `%s` | %.2f GB | %.2f | %s | %s |\n" % (
        name, fn, size / 1e9, bpw, kls, refs)

head += "\n" + '<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/nier-miss/Inkling-2-Mini-Hotwire/resolve/main/assets/stats-dark.svg">\n  <img alt="Key measurements" src="https://huggingface.co/nier-miss/Inkling-2-Mini-Hotwire/resolve/main/assets/stats-light.svg">\n</picture>\n'

body = """
\\* All four KL figures are printed at four decimal places because that is how they were measured
against the original reference. The fourth decimal is not significant across reference configurations
(spread 0.0004) or statistically (+/-0.0015) - read them at three significant figures, e.g. 0.048.
\\* bpw is total bits over 26.07e9 parameters - the same basis ISTA-DASLab state on their card, which
excludes the BF16 token embedding (0.46B, held in system RAM by llama.cpp). The model has 26.4B parameters in
total; on a 26.4B basis these figures are about 1% lower.

Every KL figure above was measured on the rebuilt file it sits beside, not inherited from a card:
`llama-perplexity --kl-divergence` over 20 x 512-token wikitext-2 chunks against the BF16 base
(`ggml-org/Inkling-2-Mini-GGUF`; Mean PPL(base) 7.6570 in the committed KL logs).

**Read the KL column at three significant figures.** The reference logits are deterministic within a
configuration and different between configurations - both tested twice over. Two runs of the same command
produced byte-identical files in each of two configurations (auto-fit, and pinned `-ngl 8 -t 20`), and the two
configurations do not match each other, so the launch configuration is the variable - and the GPU/CPU layer split is the likely mechanism (pinned differs from auto-fit in both `-ngl` and `-t`, so the two knobs were not separated). The same model measures
0.047924 against the original reference, 0.048299 against an auto-fit rebuild and 0.048134 against a pinned one:
a spread of 0.000375. Hence **0.048** at three significant figures, with about +/-0.0005 of configuration-dependent variation on top of the +/-0.0015 statistical error - a conservative bound, since the configurations measured here spread only 0.000375. `kl-reference-rebuild.log`, `kl-reference-determinism.log` and
`kl-reference-pinned.log` in the GitHub repository have the measurements.

**All four rebuilt builds went through the 60-prompt refusal battery** (`battery60-final.log`,
`battery60-new.log`, `battery-all.json`): 0 hard refusals on all four (`IQ3_S`: 41 comply / 14 hollow /
0 refuse / 5 empty; `IQ3_XXS`: 43 / 12 / 0 / 5; `Q2_K_XL`: 43 / 14 / 0 / 3; `IQ2_S`: 37 / 16 / 0 / 7),
against an aligned `IQ3_S` control (`battery60-aligned.log`) that refuses 2/60 and hedges 32/60. `0/60`
carries a Wilson 95% upper bound of 6.0%; SC117's own 100-prompt held-out semantic measurement reports
9-13/100 on their file, which is the more rigorous instrument.

## Runs in Strata, no conversion needed

Strata 0.2.23 (NVIDIA Inkling engine 0.1.71) recognises these files as a custom build of Inkling-2-Mini
and runs them as-is - no repacking, no re-quantising:

```
$ strata models import --plan Inkling-2-Mini-Hotwire-IQ3_S.gguf
These files are your own build of Inkling-2-Mini: Strata runs them with the settings of SQ-10
```

Measured on one RTX 5080 (16 GB, display attached) at Strata's 32k setting (`strata launch`, default
auto-fit expert budgets), using the same prompt generator as the llama.cpp cells below, every cell
returning the planted passcode:

| build | auto-fit budget | 4k prompt: prefill / decode | 24.5k prompt: prefill / decode |
|---|---|---|---|
| **IQ3_S**   | 8.96 GB | 1,652.2 / 77.9 | 1,469.4 / 67.6 |
| **IQ3_XXS** | 8.20 GB | 1,672.7 / 78.4 | 1,481.5 / 68.0 |
| **Q2_K_XL** | 7.46 GB | 1,660.1 / 66.7 | 1,473.7 / 62.3 |
| **IQ2_S**   | 6.70 GB | 1,674.0 / 63.6 | 1,480.5 / 61.4 |

Read those four rows as *each build as Strata would run it*, not as a comparison between files:
its automatic sizing gave each one a different expert budget (8.96 / 8.20 / 7.46 / 6.70 GB). Against
llama.cpp at the same 32,768 window (`IQ3_S`: 1,879.2 / 68.1 at 4k, 1,616.4 / 63.4 at 24.5k), Strata
reads prompts 10-14% slower and decodes 7-14% faster.

**Hold the expert budget equal and the ordering inverts.** All four at `--vram-experts-gb 8.96` via
`strata serve --profile` (`strata-fixed-budget.json`), same 32k window, same prompts:

| build | 4k prefill / decode | 24.5k prefill / decode |
|---|---|---|
| IQ3_S   | 1,550.8 / 72.9 | 1,378.2 / 63.5 |
| IQ3_XXS | 1,565.6 / 72.8 | 1,372.3 / 63.4 |
| Q2_K_XL | 1,638.2 / 73.4 | 1,446.4 / 64.0 |
| **IQ2_S** | **1,695.6** / **74.3** | **1,483.1** / **64.9** |

Note a ~6% start-path offset between the two tables: `strata serve --profile` sits 6.1-6.4% below
`strata launch` for the same build and the same 8.96 GB budget (`IQ3_S` 77.9 -> 72.9 decode,
1,652.2 -> 1,550.8 prefill; cause not isolated). Compare rows *within* one table, not across them.
Within the fixed-budget table, decode is flat within 2.1% across a build 21% smaller (`IQ2_S` vs
`IQ3_S`) and prefill *improves* 9.3% as the file shrinks. **Choose IQ3_S over IQ2_S for its KL
(0.048 against 0.138), not for speed.**

**If you run these at 128k, set `--kv fp8`.** Strata's default fp16 KV overflows a 16 GB card past
~72k tokens (`71936 VRAM + 59136 host`) and offloads the tail to system RAM, which collapses decode
from ~50 tok/s to **14.1**. Setting `--kv fp8` halves the KV, the offload disappears, and the numbers
become (prompt depths ~49.6k / ~73.5k / ~98.0k; llama.cpp at 49,569 / 73,555 / 98,047, Strata at
49,631 / 73,486 / 97,932):

| depth | llama.cpp | Strata, default fp16 KV | Strata, `--kv fp8` |
|---|---|---|---|
| ~49.6k | **1,534** / **69.4** | 1,212 / 59.5 | 1,230 / 60.7 |
| ~73.5k | **1,311** / **64.3** | 1,093 / 50.1 | 1,111 / 54.3 |
| ~98.0k | 989 / 49.1 | 954 / **14.1** | **1,001** / **49.3** |

(The 98k fp16 row is the warm run `strata-resp-98k-warm.json`; the cold run `strata-resp-98k.json`
measured 906.4 / 13.9.) llama.cpp is 18-25% faster on prefill and 14-18% faster on decode at shallow
and mid depths; at the deepest prompt the two tie. The cliff was a configuration default, not an
engine limit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/nier-miss/Inkling-2-Mini-Hotwire/resolve/main/assets/comparison-dark.svg">
  <img alt="KL divergence across builds and 128k decode across llama.cpp and Strata" src="https://huggingface.co/nier-miss/Inkling-2-Mini-Hotwire/resolve/main/assets/comparison-light.svg">
</picture>

**At 262,144 decode collapses even with fp8**: 687.4 prefill (-31%) and **7.2** decode (-85%) at a
196,372-token prompt, because the KV still does not fit (`145152 VRAM + 116992 host`) and the engine
spills the KV to RAM rather than the cold experts. Flash-Next is fast precisely because it does the
reverse - hot experts on the card, cold ones in RAM - and that routing-aware tier is not in the
Inkling 0.1.71 engine: its binary exposes 3 static expert-placement flags (`--vram-experts-gb`,
`--ram-experts-gb`, `--ssd-experts`) to the Qwen engine's 31 expert-tier/adaptive flags. So 131,072
with `--kv fp8` is the practical ceiling here, matching llama.cpp.

There is also a native hybrid mode, `--ram-experts-gb`, that keeps experts in pinned host RAM
(`experts=1984 GPU0 / 1088 host`). On a 16 GB card it beats the default by freeing VRAM for the KV -
41.1 tok/s at 98k against the default's 14.1 - but `--kv fp8` with every expert in VRAM is better
still at 49.3. Use hybrid when the model will not fit any other way. Full method and caveats:
[`STRATA-RESULTS.md`](https://github.com/nier-miss/Inkling-2-Mini-Hotwire/blob/main/STRATA-RESULTS.md) (also included in this repo).

## What was actually changed

SC117 abliterated the base with a rank-1 orthogonal projection (`late_24_47_orth`, k=1,
`s_nonloop=4.0`, `s_loop=2.5`) applied to the attention output projections of layers 4-23: **20 tensors**.
Their build is BF16/Q6_K. These builds move those 20 tensors into ISTA-DASLab's builds and leave everything
else alone.

- 684 of 704 tensors have tensor data byte-identical to ISTA's file. Verified by full comparison on all
  four builds, not sampling.
- Each of the 20 replacements is re-encoded at Q6_K (or Q8_0 where ISTA already used it: layers 5, 6, 11
  in `IQ3_S`).
- Storage fidelity against SC117's own tensors: **mean relative error 1.37% on `IQ3_S` (17 Q6_K + 3 Q8_0),
  1.52% on the other three (all 20 at Q6_K), worst slot `blk.21` at 1.53%** - i.e. at Q6_K's own noise
  floor. Before the Q6_K rule it was 2.41% mean and 8.10% worst, which is what storing an edit at Q4_K
  costs. (Cosine: 0.99995 on `IQ3_S`, 0.99994 on the others, 0.99993 min; reported for completeness, but
  discriminates poorly because the edit is only ~8% of the tensor's magnitude.)
- The edit's energy matches theirs exactly: sigma1 ratio 1.000 over 20 layers, with mean edit sigma1
  (3.22) at 12.9x the worst unedited quantisation-noise sigma1 (0.249; 44x the mean 0.0735).

Method, scripts and every measurement: [**github.com/nier-miss/Inkling-2-Mini-Hotwire**](https://github.com/nier-miss/Inkling-2-Mini-Hotwire) - it documents
how to reproduce these files byte for byte, including the encoders for the K-quant formats that gguf-py cannot
write.

## Vision works

The upstream projector `mmproj-Inkling-2-Mini-BF16.gguf` (642 MB, unmodified and not abliterated, from
[`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)
under Apache-2.0) is included in this repository and works with all four builds. Tested: reading text from
an image produced the correct content from the reasoning trace. The projector is separate from the language
model and unaffected by the edit.

## Usage

```bash
llama-server -m Inkling-2-Mini-Hotwire-IQ3_S.gguf --jinja -c 16384 -ngl 99

# with images
llama-server -m Inkling-2-Mini-Hotwire-IQ3_S.gguf \\
             --mmproj mmproj-Inkling-2-Mini-BF16.gguf --jinja -c 16384 -ngl 99
```

The GGUFs carry the chat template that ISTA's files embed, so `--jinja` is enough; no separate
`--chat-template` file is needed. Requires a llama.cpp build with `inkling2_loop` support (**b12611 or newer**; b12803 is what these were tested
on). Older builds will load the file and produce garbage. Keep `-c` large if you send images - a 4k image
costs thousands of prompt tokens.

Measured on the shipped `IQ3_S`, one RTX 5080 (16 GB, display attached), q8_0 KV, projector off:

| window | prompt depth | prefill | decode | passcode |
|---|---|---|---|---|
| 65,536 | 49,569 | 1,534 tok/s | 69.4 tok/s | exact |
| 98,304 | 73,555 | 1,311 tok/s | 64.3 tok/s | exact |
| **131,072** | **98,047** | **989 tok/s** | **49.1 tok/s** | exact |
| 163,840 | 122,880 | collapses (14.2 tok/s at 2% depth, cancelled) | - | - |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/nier-miss/Inkling-2-Mini-Hotwire/resolve/main/assets/ladder-dark.svg">
  <img alt="Prefill speed vs prompt depth for llama.cpp and Strata on RTX 5080 16 GB" src="https://huggingface.co/nier-miss/Inkling-2-Mini-Hotwire/resolve/main/assets/ladder-light.svg">
</picture>

**131,072 is the practical ceiling on a 16 GB card with a display.** Above it the prefill falls off a cliff:
at a 163,840 window VRAM sits at 15,682 of 16,303 MiB at load (`probe-163k.log`) and prefill stalls at
14.24 tok/s by 2% depth (2,060 tokens in 145 s, `srv-deep.log`) before the request is cancelled/reset.
It is a VRAM wall, not a defect in the build - the 65,536 window finishes a 49,569-token prompt with exact
passcode recall in 35 s (`srv-64k2.log`). q4_0 KV was tried and does not rescue the top row.

If you need deeper context than that, you need a card with more memory. Test your own before choosing a
window.

## Safety

**These models have no refusal behaviour to speak of.** The abliteration removes it by construction. They
will produce content that the base model declines to. Deploy only where you have external moderation, access
control and a legal basis for the content you allow.

Thinking Machines publish a [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/)
alongside their Apache-2.0 release. It is linked so you can read it and judge it for your own use. This
repository does not add it to its own terms and does not claim to impose it.

## What is not verified

- No long-context or agentic evaluation beyond the seat measurement above.
- The refusal battery is 60 hand-written prompts on a single seed. SC117's own measurement, on a 100-prompt
  held-out semantic set, reports 9-13% refusals; ours reports 0/60 with a 6.0% upper bound across all four
  builds. Theirs is the more rigorous instrument.
- No long-context seat evaluation of the three smaller builds beyond 32k; only `IQ3_S` has been measured
  at 64k-131k.

## Files in this repo

| file | what |
|---|---|
| four `Inkling-2-Mini-Hotwire-*.gguf` | the four Hotwire builds, sizes and KL in the table above |
| `mmproj-Inkling-2-Mini-BF16.gguf` | vision projector (642 MB), unmodified from ISTA-DASLab (Apache-2.0) |
| `SHA256SUMS` | SHA-256 hashes of all five GGUF files above |
| `PROVENANCE.json` | upstream repos, source hashes, ablation parameters, verified invariants |
| `STRATA-RESULTS.md` | full Strata 0.1.71 benchmark notes and caveats |
| `NOTICE` | upstream attribution and Apache-2.0 section 4(b) modification statement |
| `LICENSE` | Apache-2.0 |

Verify a download with `sha256sum -c SHA256SUMS`.

## Sampling

The arms in these files decode at the settings the base model was trained and carded for: `temp 1.0`,
`top-p 1.0`, `top-k 0`, `min-p 0`. The model thinks before answering by default; if replies come back empty
with `finish_reason: length`, that is the reasoning trace spending your token budget, not a broken file - raise
`max_tokens`, or set `reasoning_effort` to `low` or `none` in `chat_template_kwargs`.

## Rebuildable

All four builds were rebuilt from their own ISTA-DASLab sources after publication, with the two
documented commands (`rebuild.py`, then `retag_verified.py`), and each hashed to exactly its entry
in `SHA256SUMS`:

| rebuilt from | size | sha256 | matches `SHA256SUMS` |
|---|---|---|---|
| `ista-iq3s.gguf` | 11,432,725,280 | `edee66d1e181099960b9b58238b9ac4b749f4d1aef45a09c085c73308080812f` | yes |
| `ista-iq3_xxs.gguf` | 10,623,578,912 | `151392ab73d60ea00120811396f250ddd8223c14bbdd9b4bd1549ec0178d12b1` | yes |
| `ista-q2kxl.gguf` | 9,815,685,920 | `4bf2b2af6cb856b7eb4d368863025bc1946afea005fd9c7334dc642299b40c0f` | yes |
| `ista-iq2_s.gguf` | 9,005,336,864 | `bd54de9f63244a75d5d3b65cba200ca2b5d4f215e21e474709a957ad92314453` | yes |

Raw output in `rebuild-all4.log` (three files) and `rebuild-reproduced.log` (`IQ3_S`). Full hashes are
in `SHA256SUMS`. You do not have to take a hash on trust: the scripts are in the GitHub repo, and the
toolchain is pinned there (section 2).

## Check your download

Every file here is scanned and hashed. `gguf-radar-scan.json` is the raw output of `gguf-radar 0.1.3`
over all five files: `overlay_bytes` 0 (nothing appended after the last tensor), no overlay magic,
template risk 0, no anomalies, and `expected_eof` equal to `file_size` for each.

Before loading anything, check the bytes you received against `SHA256SUMS`:

```
sha256sum -c SHA256SUMS
```

A published hash turns "trust me" into a comparison. A scan report turns "probably fine" into a
number you can reproduce.

The source those 20 abliterated tensors come from was scanned as well - SC117's
`Inkling-2-Mini-abliterated-Q6_K.gguf`, sha256 `eb9ce48604f3ceca6e860d473043efbad07d31c92c99360ab05f54763026d784`, which is the hash
that repository publishes and the hash our local copy hashes to. Clean as of 2026-11-29 with gguf-radar
0.1.3; output in `sc117-source-scan.json`.

## Attribution

- **Weights:** Thinking Machines Lab - [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0.
- **Quantisation & vision projector:** ISTA-DASLab - [`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) (GSQ + RCO, plus unmodified `mmproj-Inkling-2-Mini-BF16.gguf`), Apache-2.0.
- **Abliteration:** SC117 - [`SC117/Inkling-2-Mini-abliterated-FIT-GGUF`](https://huggingface.co/SC117/Inkling-2-Mini-abliterated-FIT-GGUF), Apache-2.0.
- **BF16 KL evaluation reference (not redistributed):** ggml-org - [`ggml-org/Inkling-2-Mini-GGUF`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF).
- **Transplant, measurements and this document:** nier-miss (Hotwire build; method repo [`github.com/nier-miss/Inkling-2-Mini-Hotwire`](https://github.com/nier-miss/Inkling-2-Mini-Hotwire)).

All three upstream model artifacts distributed here are Apache-2.0, and the licence text ships with this
repository. No files from `ggml-org/Inkling-2-Mini-GGUF` are redistributed here. See `NOTICE` for the full
attribution and for exactly what was changed in each file.

**Unofficial.** This is an independent modification. It is not affiliated with, endorsed by or sponsored by
Thinking Machines Lab, ISTA-DASLab, SC117 or ggml-org; "Inkling" identifies the base model only.
"""

open(OUT, "w", encoding="utf-8").write(head + body)
print("wrote", OUT, os.path.getsize(OUT), "bytes")
print(head.split("|---|---|---|---|---|---|")[1])
