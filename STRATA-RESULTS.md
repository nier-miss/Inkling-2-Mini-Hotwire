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

## Where Strata falls off, and why it matters

At a 131,072 window on the same card, Strata's automatic fit keeps only 8.96 GB of experts
resident. Decode survives to about 73k and then collapses:

| prompt | llama.cpp (131,072 window) | Strata (131,072 window) |
|---|---|---|
| 49,569 / 49,631 | **1,534.2** / **69.4** | 1,212.5 / 59.5 |
| 73,555 / 73,486 | **1,311.0** / **64.3** | 1,092.8 / 50.1 |
| 98,047 / 97,932 | **989.0** / **49.1** | 954.1 / **14.1** |

That 14.1 is not a cold-cache artifact: the first run measured 13.9 and a warm re-run measured
14.1. It is a real cliff between 73k and 98k, and it is the same mechanism this document already
records for llama.cpp at large windows - once the working set no longer fits, paging costs more
than the decode itself.

**For a single user on a 16 GB card, llama.cpp is the better long-context engine.** Strata's
strength is elsewhere: it holds the model as a shared serving pool, and its short-context decode
is genuinely faster.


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
- Their release notes claim "IQ3_S reads prompts about 2x faster" moving 0.1.70 to 0.1.71 on their
  hardware. Our figure neither confirms nor disputes it: we never ran the Inkling 0.1.70 engine.
- Vision was off. Our builds support it, but the picture reader is not redistributed with them
  (see NOTICE); in Strata it is a 0.6 GB download from Strata's own sources, and enabling it
  allocates memory that changes the fit.
