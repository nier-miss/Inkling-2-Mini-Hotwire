"""Parse llama-perplexity --kl-divergence logs and compare builds.

Extracts the per-chunk KL series for each model, then answers two questions:
  1. does build A deviate from the reference in the SAME PLACES as build B?
     (Pearson correlation of their per-chunk KL series - if two independent builds
     carry the same ablation, they should spike on the same chunks)
  2. what is the global KL of each build against this reference?

Usage: analyze_kl.py ref-label log1=file1 [log2=file2 ...]
Reads only ASCII-safe lines; the table uses a non-ASCII +- sign, which is replaced.
"""
import re
import statistics
import sys


def parse(path):
    """Return (per_chunk_kl list, mean_kl or None) from a llama-perplexity log."""
    chunks = []
    mean = None
    for raw in open(path, "rb").read().decode("utf-8", "replace").splitlines():
        line = raw.replace("\u00b1", " ? ").replace("\u2013", "-")
        m = re.match(r"^\s*(\d+)\s+(.*)$", line)
        if m and ("%" in line):
            nums = []
            for tok in m.group(2).split():
                try:
                    nums.append(float(tok))
                except ValueError:
                    pass
            # ppl ppl_err ln ln_err KL kl_err rms rms_err sametop sametop_err
            # (the chunk index was consumed by the regex, so KL is index 4)
            if len(nums) >= 5:
                chunks.append((int(m.group(1)), nums[4]))
        mm = re.search(r"Mean\s+KLD:\s*([\d.]+)", line)
        if mm:
            mean = float(mm.group(1))
    return chunks, mean


def pearson(a, b):
    n = min(len(a), len(b))
    if n < 3:
        return None
    x, y = a[:n], b[:n]
    mx, my = statistics.fmean(x), statistics.fmean(y)
    num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    dx = sum((xi - mx) ** 2 for xi in x) ** 0.5
    dy = sum((yi - my) ** 2 for yi in y) ** 0.5
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


ref_label = sys.argv[1]
series = {}
means = {}
for arg in sys.argv[2:]:
    label, path = arg.split("=", 1)
    ch, mean = parse(path)
    if not ch:
        print("%-24s NO DATA (%s)" % (label, path))
        continue
    series[label] = [v for _, v in ch]
    means[label] = mean if mean is not None else statistics.fmean(series[label])
    print("%-24s chunks=%-3d mean KL=%.5f  (first chunk %.4f, median %.4f)"
          % (label, len(ch), means[label], series[label][0], statistics.median(series[label])))

print("\nreference: %s" % ref_label)
labels = list(series)
if len(labels) >= 2:
    print("\nper-chunk KL correlation (do two builds deviate in the same places?)")
    base = labels[0]
    for other in labels[1:]:
        r = pearson(series[base], series[other])
        print("  %-22s vs %-22s r = %s  (n=%d)"
              % (base, other, ("%.4f" % r) if r is not None else "n/a",
                 min(len(series[base]), len(series[other]))))
