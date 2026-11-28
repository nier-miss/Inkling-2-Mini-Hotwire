# Strata results

Measured with **Strata 0.2.23 / control 0.1.70 / inkling engine 0.1.71** (windows-x86_64,
cuda13, arch sm_120) on rig 1: i7-14700KF, 64 GB DDR5, RTX 5080 16 GB with the display attached.

Strata loads these files natively. It recognises each one as a custom build of Inkling-2-Mini
without being told, and runs it "with the settings of SQ-10":

```
$ strata models import --plan ...\Inkling-2-Mini-Hotwire-IQ3_S.gguf
These files are your own build of Inkling-2-Mini: Strata runs them with the settings of SQ-10
Adoption: requires_architecture_quantization_tokenizer_and_engine_checks
```

Adoption itself goes through `strata launch --model-path <file> --custom-label <name>`, which
wrote a run config beside the official ones and never touched the model files.

## The four builds at Strata's own 32k setting

`--context 32k --vision off --tune skip`, one fresh launch per quant, one run per cell.
Every cell returned the planted passcode exactly.

| build | experts in VRAM | 4k prompt: prefill / decode | 24.5k prompt: prefill / decode |
|---|---|---|---|
| **IQ3_S**   | 8.96 GB | 1,652.2 / 77.9 | 1,469.4 / 67.6 |
| **IQ3_XXS** | 8.20 GB | **1,672.7 / 78.4** | **1,481.5 / 68.0** |
| **Q2_K_XL** | 7.46 GB | 1,660.1 / 66.7 | 1,473.7 / 62.3 |
| **IQ2_S**   | 6.70 GB | 1,674.0 / 63.6 | 1,480.5 / 61.4 |

Prefill is flat across all four (~1,650-1,675 tok/s): prompt reading is arithmetic, and the
expert budget does not change how many FLOPs a prompt costs. Decode is not flat, and it falls as
the file gets smaller - see the caveat below.

**No build failed to load, and no build produced anything but the correct passcode at any depth.**

## IQ3_S against llama.cpp, same window, same prompts

Both at a 32,768 window, both with the same prompt generator, same sampling:

| prompt | llama.cpp b12803 | Strata inkling 0.1.71 |
|---|---|---|
| 4,090 tokens | **1,879.2** / 68.1 | 1,652.2 / **77.9** |
| 24,528 tokens | **1,616.4** / 63.4 | 1,469.4 / **67.6** |

llama.cpp reads prompts about 13% faster; Strata decodes about 11% faster. Neither is a
knockout, and both are inside the range you would expect from two engines that solve the same
problem with different memory strategies.

## The 128k cliff - and the one flag that removes it

At a 131,072 window on the same card, Strata's default KV format is fp16. The load line says what
happens next:

```
Auto Host KV Offload (kv_fmt=0, 4.36 GiB free VRAM):
global KV = 71936 VRAM + 59136 mapped host tokens (1848 MiB host RAM, max_ctx=131072)
```

**Every expert is already resident** (`experts=3072 GPU0 / 0 host` at all four budgets - the model
has exactly 3072, so there is nothing left for a bigger expert budget to cache). The card is fully
used; the 8.96 GB is simply the expert share after KV takes its part. Past ~72k tokens the KV tail
lives in host RAM, and that is what the decode cliff actually is.

Setting `--kv fp8` halves the KV and the offload disappears entirely (no "Auto Host KV Offload"
line at all):

| depth | llama.cpp | Strata fp16 KV | Strata fp8 KV |
|---|---|---|---|
| 49,631 | **1,534.2** / **69.4** | 1,212.5 / 59.5 | 1,229.5 / 60.7 |
| 73,486 | **1,311.0** / **64.3** | 1,092.8 / 50.1 | 1,110.5 / 54.3 |
| 97,932 | 989.0 / 49.1 | 954.1 / **14.1** | **1,001.1** / **49.3** |

**Decode at 98k goes from 14.1 to 49.3 - a 3.5x recovery, and it now matches llama.cpp's 49.1.**
Prefill crosses over too.

So the earlier reading was wrong, and the correction matters: the cliff is **Strata's default KV
format on a 16 GB card, not a limit of the engine**. At shallow and mid depths llama.cpp is still
the faster engine (13-18% on prefill, 9-16% on decode); at the deepest prompt they tie.

**Making fp8 stick.** `--kv fp8` lives in the model's run config
(`AppData/Local/Strata/install/strata-inkling-2-mini-custom-...json`), and that file is Strata's to
rewrite: loading the model through the app or through `strata launch` re-fits it and writes fp16
back. `strata launch --kv fp8` does not help either - the flag is accepted and then ignored, which
is how the first attempt at this measured nothing. The working recipe is to write the flag into the
config and start with `strata serve --profile <that config>`; re-apply it after any app launch.

`--kv` accepts only `auto, fp8, fp16, k8v8, k8v4` on this engine. `int8` - llama.cpp's name for the
same idea - is rejected, and `strata launch --kv int8` is silently ignored, which is how the first
attempt at this measured nothing.

## Experts in host RAM: yes, natively

The engine has a hybrid expert mode, the same idea Strata uses for Flash-Next:

```
[InkHybrid] host expert arena 9.52 GB pinned (available RAM 53.7 GB)
[InkCUDA] experts=1984 GPU0 + 0 GPU-1 / 1088 host (hyb=1)
```

`--ram-experts-gb N` keeps a pinned host arena and lets the card read the cold experts itself;
`--ssd-experts` exists for when RAM is not enough either. Without the flag the count is
`0 host`, which is why every earlier run reported none.

At the 131,072 window on this card, giving experts room in RAM also frees VRAM for KV, so the
offload disappears without touching the KV format. The three ways to hold this model at 98k depth:

| configuration | prefill | decode |
|---|---|---|
| all experts in VRAM, fp16 KV (**default**) | 954.1 | **14.1** |
| 1,984 experts VRAM + 1,088 in RAM, fp16 KV | 880.0 | 41.1 |
| all experts in VRAM, **fp8 KV** | **1,001.1** | **49.3** |

**fp8 KV with every expert in VRAM wins on both axes**, so that is the recommendation for a 16 GB
card. The hybrid mode is not a worse option so much as a different tool: it is what lets a card that
cannot hold the model at all still run it, and with 53.7 GB of RAM here it would allow a context
beyond what VRAM alone can hold. It costs about 17% of decode and 12% of prefill against the best
configuration.

## 262,144 window: collapse, and why

At ¾ depth of a 262,144 window (196,372 tokens), with fp8 KV and every expert in VRAM:

| window | depth | prefill | decode |
|---|---|---|---|
| 131,072 | 97,932 | 1,001.1 | 49.3 |
| **262,144** | **196,372** | **687.4** | **7.2** |

Both collapse. The load line shows why: fp8 halves the KV, but at 262,144 it still does not fit, so
the engine splits it `145152 VRAM + 116992 mapped host tokens`. A 196k prompt runs ~51k tokens past
the VRAM line, and every one of those is read from system RAM per token.

**The interesting part is which resource the engine chose to spill.** It kept all 3,072 experts in
VRAM (`experts=3072 GPU0 / 0 host`) and offloaded the *KV* instead. For Flash-Next, Strata does the
opposite and that is the whole reason it is fast: the most-routed experts stay on the card, the cold
ones go to RAM, and the KV stays resident.

That machinery is not in this engine. Counting the flags each binary actually contains:

- **Qwen / Flash-Next engine 0.1.70: 31 expert-tier flags**, including `--expert-profile`,
  `--expert-profile-save`, `--expert-cache`, `--expert-cache-per-layer`, `--expert-slots`,
  `--adapt-every`, `--adapt-swaps`, `--adapt-min-gain`, `--adapt-async`, `--resident-experts`,
  `--resident-cpu-experts`, `--mmap-experts`, `--kv-resident`.
- **Inkling engine 0.1.71: 4** - `--vram-experts-gb`, `--ram-experts-gb`, `--ssd-experts`,
  `--draft-adapt`.

So Inkling gets a *static* split with no routing-aware placement and no adaptive tier: it cannot
learn which experts matter, and it does not keep KV resident at the expense of cold experts. That is
very likely the gap between Inkling and Flash-Next performance on the same card, and it is a
statement about the shipped binary, not about a roadmap we can see.

**What this means in practice.** At 262,144 on a 16 GB card these files are not usable in Strata at
depth, and no flag currently available fixes it: `--ram-experts-gb` moves experts to RAM, which is
the opposite of what the collapse needs. 131,072 with `--kv fp8` is the sensible ceiling here, which
matches what llama.cpp needs too.

## Second experiment: one expert budget for all four

The first table could not separate the files from the fit, because Strata's automatic sizing gave
each build a different amount of VRAM for experts (8.96 / 8.20 / 7.46 / 6.70 GB). This run holds
`--vram-experts-gb` at **8.96 GB for every build**, same 32k window, same prompts.

Every build was started the same way: `strata launch` once to generate the config, then the budget
written into that config and the server started from it with `strata serve`. (`launch --set
vram_experts_gb=...` is accepted but has no effect - the fit overwrites it. Mixing one build started
by `launch` with another by `serve` would have compared the start paths instead of the files.)

| build | budget | 4k prefill / decode | 24.5k prefill / decode |
|---|---|---|---|
| IQ3_S   | 8.96 GB | 1,550.8 / 72.9 | 1,378.2 / 63.5 |
| IQ3_XXS | 8.96 GB | 1,565.6 / 72.8 | 1,372.3 / 63.4 |
| Q2_K_XL | 8.96 GB | 1,638.2 / 73.4 | 1,446.4 / 64.0 |
| IQ2_S   | 8.96 GB | **1,695.6** / **74.3** | **1,483.1** / **64.9** |

**The ordering inverts.** With the budget equal:

- **Decode is flat**: 72.8 to 74.3 tok/s, a 2.1% spread across a build that is 21% smaller. The
  smaller quant is *not* slower to decode once it is given the same expert cache.
- **Prefill improves as the file shrinks**: 1,550.8 to 1,695.6, a 9.3% gain from IQ3_S to IQ2_S.
  Fewer bits per expert means fewer bytes moved per routed expert, and prompt reading is exactly
  that arithmetic.

So the first table's story - smaller builds decode slower - was **the fit, not the files**. Strata
sized the expert budget down as the file got smaller, and the smaller cache cost more than the
smaller file saved.

**A start-path effect worth knowing.** These figures sit about 5% below the first table for the same
build and the same budget (IQ3_S 77.9 -> 72.9 decode). The difference is `launch` against `serve`:
the launcher applies something the plain serve path does not, most likely the Windows QoS
unthrottle helper. Compare runs within one table, never across the two.

**What this means for choosing a file.** In Strata at a fixed budget, smaller costs you nothing in
decode and buys you prompt speed. The reason to pick IQ3_S over IQ2_S is therefore the quality
figure - KL 0.0479 against 0.1382 - not throughput.

## Caveats a reader should weigh

- **The expert budget was not held constant in the first table**, and the second experiment below
  shows it changed the answer. Read the first table as "each build as Strata would run it", not as
  a comparison between files.
- One run per cell, no repetitions, no seed spread. Differences under about 5% are noise here.
- `--draft off`: speculative decoding was off on both engines, so these are raw decode figures.
- The four-build table used Strata's default fp16 KV. At a 32k window the KV is small enough that
  nothing is offloaded, so the comparison between builds is not affected - but a run at 128k on the
  same defaults would measure the KV offload, not the build.
- Their release notes claim "IQ3_S reads prompts about 2x faster" moving 0.1.70 to 0.1.71 on their
  hardware. Our figure neither confirms nor disputes it: we never ran the Inkling 0.1.70 engine.
- Vision was off. Our builds support it, but the picture reader is not redistributed with them
  (see NOTICE); in Strata it is a 0.6 GB download from Strata's own sources, and enabling it
  allocates memory that changes the fit.
