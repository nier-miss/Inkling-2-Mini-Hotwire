# Inkling-2-Mini loop stress test - Hotwire vs stock ISTA host (2026-11-30)

Single-seed replicate of Abiray's card stress test, run at Jon's ask after the
mikan_919_main thread (loop-fork hype). One prompt, both models, fresh server each.

## instrument
- engine: Botwire/b12849-cuda12/llama-server.exe, --jinja --reasoning-format auto
  --reasoning-effort high, -ngl 99 -fa on, -c 8192, temp 0.6, top-p 1.0, top-k 0,
  min-p 0.0, seed 42, max_tokens 1200 (card's settings)
- prompt: reconstructed from the card's description ("4-sentence clockmaker paragraph,
  exact 9 words per sentence, letter 'z' in every sentence") - the card does not publish
  the verbatim user prompt, so this is NOT their literal string
- script: scratch/loop_stress_cell.py (killed its own server after each cell)

## cells
- ours: Inkling-2-Mini-Hotwire-IQ3_S.gguf -> finish=stop, 1144 completion tokens,
  thinking closed in one pass, paragraph verified 4/4 sentences, 9/9/9/9 words,
  'z' in all four (checked by regex arithmetic, not by eye)
- host: ista-iq3s.gguf (stock ISTA GSQ-RCO) -> finish=length (hit the 1200 cap still
  inside thinking, empty content, zero answer). reasoning tail shows the same recount
  shape Abiray's card describes for their v3: repeated word-count re-verification
  ("Contains z in zigzagged. Good.", "Ensure no sentence accidentally has 10")

## temp-0 addendum (same prompt, seed 42, cap 1200, curiosity only - not for the post)

- ours (Hotwire IQ3_S): finish=stop, 917 tokens, clean one-pass close, answer verified
  4/4 sentences, 9 words each, 'z' in all four.
- host (ista IQ3_S): finish=stop, 962 tokens, clean close, answer verified 4/4/9/9/'z'.

Reading: the host DID close at temp 0 where it burned the full cap at temp 0.6 on the
identical prompt and seed. So the loop signature is not temp-zero-bound on this prompt;
it showed at 0.6 and not at 0. n=1 per cell, do not generalize. (Room anecdote from the
thread claims the opposite direction - "temp 0 loops" - which may be prompt-specific or
harness-specific; both sets of claims stay untested beyond this single prompt.)

## reading
On this prompt at this seed, the loop habit is LIVE in the stock host and the Hotwire
splice closed cleanly in one pass. Interesting but n=1: one prompt, one seed, one
quant family. Do not claim "ours fixes loops" - the splice was never designed for
that. If SC117's 20 abliterated attn_output tensors incidentally damp the loop
controller's failure mode, that is a hypothesis for a proper sweep (say 10 loop-prone
prompts x 3 seeds per model), not a tweet claim.

## caveat for the X thread
The honest line stands: theirs ships a designed loop fix with sweep numbers; ours is
the uncensor splice with a clean single-seed stress result. If Jon cites this anywhere:
"on their own stress prompt, our IQ3_S closed thinking in one pass while the stock
host burned the full 1200-token budget thinking - single-seed, unrepeatable claim
until swept."
