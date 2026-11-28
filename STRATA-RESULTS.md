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

## Caveats a reader should weigh

- **The expert budget is not held constant.** Strata's automatic fit gave each build a different
  amount of VRAM for experts (8.96 / 8.20 / 7.46 / 6.70 GB), so the four-build table above
  measures the fit as much as it measures the files. That is very likely why the smaller builds
  decode *slower*: fewer resident experts means more reads from system RAM, which costs more than
  the smaller file saves. Comparing the four fairly would need the same expert budget forced on
  every run, and that has not been done.
- One run per cell, no repetitions, no seed spread. Differences under about 5% are noise here.
- `--draft off`: speculative decoding was off on both engines, so these are raw decode figures.
- Their release notes claim "IQ3_S reads prompts about 2x faster" moving 0.1.70 to 0.1.71 on their
  hardware. Our figure neither confirms nor disputes it: we never ran the Inkling 0.1.70 engine.
- Vision was off. Our builds support it, but the picture reader is not redistributed with them
  (see NOTICE); in Strata it is a 0.6 GB download from Strata's own sources, and enabling it
  allocates memory that changes the fit.
