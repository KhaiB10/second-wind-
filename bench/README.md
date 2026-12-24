# Why is INT8 attention slow on Pascal?

`attn.py` left a question open: its attention kernel is *not* limited by arithmetic, so it must be waiting on memory or on
occupancy. This benchmark separates the two, on a Tesla P40 (GP102) and a Quadro P5000 (GP104).

    bench/run.sh        # needs nvcc 12.x; CUDA 13 cannot build for these cards

No PyTorch, no ComfyUI, no model. The inputs are synthetic and shaped like Z-Image at 1024x1024 (30 heads, 4096 tokens).
Each variant is checked against an exact double-precision answer before it is timed.

## What limits the original kernel

| Per SM | Available | One block uses | Blocks that fit |
| --- | --- | --- | --- |
| Shared memory | 96 KB | 38.4 KB | 2 |
| Registers | 65,536 | up to 128 x 256 threads | 2 |

Both caps say 2, so relieving only one of them cannot help.

## Predictions, written before the first run

1. **Fewer bytes** (`half_fetch`): values are 512 of the 644 bytes fetched per key. Storing them in 16 bits cuts
   the traffic by 40%. If the kernel is waiting on memory, this wins.
2. **More blocks** (`tray16_3`, `tray16_4`): same bytes, more blocks per SM. If the kernel is waiting on occupancy,
   this wins. `tray16_2` is the control: the small tray without the extra blocks.
3. **`half_counter_3`** may lose: it converts 16-bit to 32-bit inside the hot loop, 16 times more often than `half_fetch`.
4. **`tray16_4`** may lose to `tray16_3`: at 64 registers the compiler starts spilling to memory.

## Round 1 results (2026-12-23)

Median of 25 rounds. All variants: 0.06% error against the exact answer.

| Variant | Blocks per SM | P5000 ms | P5000 speed | P40 ms | P40 speed |
| --- | --- | --- | --- | --- | --- |
| `original` | 2 | 42.68 | 1.00x | 31.58 | 1.00x |
| `half_fetch` | 2 | 41.93 | 1.02x | 31.02 | 1.02x |
| `half_counter_3` | 3 | 39.64 | 1.08x | 29.99 | 1.05x |
| **`half_both_3`** | 3 | **38.50** | **1.11x** | **29.11** | **1.08x** |
| `tray16_2` | 2 | 52.34 | 0.82x | 39.59 | 0.80x |
| `tray16_3` | 3 | 49.11 | 0.87x | 37.14 | 0.85x |
| `tray16_4` | 4 | 46.71 | 0.91x | 34.47 | 0.92x |
| `tray16_3_half` | 3 | 46.09 | 0.93x | 34.85 | 0.91x |
| `tray16_4_half` | 4 | 45.75 | 0.93x | 33.72 | 0.94x |

Scorecard:

1. **Memory: mostly wrong.** Fetching 40% fewer bytes bought 2%.
2. **Occupancy: partly right.** More blocks help each design, but the small tray costs more than the extra blocks return.
3. **`half_counter_3` may lose: wrong.** It won 5-8%, conversions and all.
4. **`tray16_4` may lose to `tray16_3`: wrong.** It was faster despite spilling.

## Round 2: a new suspect

The P5000 has more measured memory bandwidth than the P40 (273 vs 252 GB/s) and is still 1.35x slower. That is close to the
gap in SMs x clock, so the limit is inside the SM. The arithmetic does not fill the time either, which leaves the
**shared-memory load path**.

Counting shared-memory loads per 32 keys, per block, in warp instructions (from the source, before the compiler merges any):

| Kernel | Loads | Relative | Measured time, P5000 / P40 |
| --- | --- | --- | --- |
| `original` | 4736 | 1.00 | 1.00 / 1.00 |
| `tray16_2` | 5760 | 1.22 | 1.23 / 1.25 |
| `wide` | 3200 | 0.68 | predicted 0.68 |
| `wide_half` | 2688 | 0.57 | predicted 0.57 at best |

`tray16_2` also adds synchronisation, so it does not prove the theory. `wide` is the real test: same arithmetic, same bytes
from GPU memory, a third fewer shared-memory loads.

**Prediction, written before running it:** `wide` takes about 29 ms on the P5000 and 21 ms on the P40. If it barely moves,
the theory is wrong.

## Round 2 results (2026-12-23)

Round 1 variants repeated within 0.3%. 0.06% error throughout.

| Variant | Threads x blocks per SM | P5000 ms | P5000 speed | P40 ms | P40 speed |
| --- | --- | --- | --- | --- | --- |
| `original` | 256 x 2 | 42.71 | 1.00x | 31.58 | 1.00x |
| `wide` | 128 x 2 | 41.89 | 1.02x | 31.74 | 1.00x |
| `wide_fetch` | 128 x 2 | 41.29 | 1.03x | 31.48 | 1.00x |
| **`wide_half`** | 128 x 3 | **32.27** | **1.32x** | **24.17** | **1.31x** |

**The prediction was wrong.** `wide` was predicted at 29 / 21 ms and did not move, so shared-memory loads alone are not the
limit. One possible reason, not yet tested: `wide` also halves the threads on each SM (512 to 256), leaving fewer to cover
for each other while loads are in flight.

`wide_half` is the best kernel so far, but it changes two things at once: two values per load, and a third block per SM.
Round 3 has to separate them. Until then we know *that* it is faster, not *why*.

## Round 3: why did `wide_half` win?

It changed two things at once: a third block per SM, and pair loads (one 4-byte load brings two 16-bit values). Here is every
combination, with everything else held the same. The two-block versions carry unused shared memory, which does no work and
only stops a third block from fitting.

| | 2 blocks per SM | 3 blocks per SM |
| --- | --- | --- |
| One value per load | `single_2blk` | `single_3blk` |
| Two values per load | `pair_2blk` | `pair_3blk` (= `wide_half`) |

Two extras: `small_pair_4blk` asks whether a fourth block pays, and `256thr_pair_3blk` asks whether pair loads help without
the bigger tiles. Run with `bench/run.sh --round 3`.

**Predictions, written before running (P5000):** the third block does most of the work.
`single_2blk` about 41 ms, `pair_2blk` about 38, `single_3blk` about 34, `pair_3blk` 32.3 as before.
If `pair_2blk` beats `single_3blk`, that is wrong.

## Round 3 results (2026-12-23)

| Variant | P5000 ms | P5000 speed | P40 ms | P40 speed |
| --- | --- | --- | --- | --- |
| `original` | 42.35 | 1.00x | 31.61 | 1.00x |
| `single_2blk` | 41.98 | 1.01x | 31.79 | 0.99x |
| `pair_2blk` | 39.26 | 1.08x | 29.59 | 1.07x |
| `single_3blk` | 33.46 | 1.27x | 25.27 | 1.25x |
| **`pair_3blk`** | **32.02** | **1.32x** | **24.18** | **1.31x** |
| `small_pair_4blk` | 35.75 | 1.18x | 26.61 | 1.19x |
| `256thr_pair_3blk` | 34.85 | 1.22x | 26.55 | 1.19x |

**The prediction held.** What each change is worth, on its own:

| Change | P5000 | P40 |
| --- | --- | --- |
| Third block per SM (`single_2blk` to `single_3blk`) | 1.25x | 1.26x |
| Pair loads, with two blocks | 1.07x | 1.07x |
| Pair loads, with three blocks | 1.04x | 1.05x |
| 8 x 8 tiles (`256thr_pair_3blk` to `pair_3blk`) | 1.09x | 1.10x |

- **The kernel was limited by occupancy.** A third block, with no other change, is worth 25%.
- The third block pays more with 8 x 8 tiles (1.25x) than it did in the 256-thread design (about 1.09x, `half_fetch` to
  `half_both_3`).
- A fourth block did not pay, because fitting it needs a 16-key tray, which means twice as many trips and barriers.
- Both cards agree within 2 points on every row, so this looks like a property of the architecture, not of one card.

16-bit values are what made room for the third block. That is the whole trick: **store values in 16 bits to buy occupancy,
not to save bandwidth.**

## Round 4: fetch the next tray early

At the start of every tray a block waits for GPU memory. `pre_*` asks for the next tray right after unpacking the current one,
and carries it in registers while it scores and blends. Same bytes, same arithmetic. Run with `bench/run.sh --round 4`.

**Predictions, written before running:** if that wait is what extra blocks were hiding, `pre_2blk` gains the most over
`pair_2blk` (39.3 ms on the P5000), because it has the fewest other blocks to cover for it. `pre_3blk` gains 5-15% over
`best_so_far`. If neither moves, the stall is somewhere else, most likely in the barriers.

## Round 4 results (2026-12-23)

| Variant | P5000 ms | P5000 speed | P40 ms | P40 speed |
| --- | --- | --- | --- | --- |
| `original` | 42.70 | 1.00x | 31.62 | 1.00x |
| `best_so_far` | 32.28 | 1.32x | 24.17 | 1.31x |
| `pre_2blk` | 35.44 | 1.20x | 26.34 | 1.20x |
| **`pre_3blk`** | **29.76** | **1.43x** | **22.33** | **1.42x** |
| `pre_small_4blk` | 33.61 | 1.27x | 24.83 | 1.27x |

**Both predictions held.** Early fetch is worth 8% with three blocks and 11-12% with two (against `pair_2blk` in round 3).
Waiting on GPU memory was part of what the third block had been hiding, but not all of it.

### Through PyTorch, as the node calls it

`bench/attn_check.py`, PyTorch 2.5.1, 30 heads x 4096 tokens, preparation included. This is v4 before early fetch was added.

| | P5000 | P40 | Error, P5000 / P40 |
| --- | --- | --- | --- |
| INT8 v2 (old) | 44.16 ms | 33.28 ms | 0.193% / 0.218% |
| INT8 v4 (new) | 34.64 ms (1.27x) | 26.80 ms (1.24x) | 0.193% / 0.218% |

The gain is smaller than the kernel's alone because preparing the inputs takes the same few milliseconds either way.

## Round 5: wider shared-memory loads

Most shared-memory loads here are broadcasts: 32 threads ask for only 2 to 16 different numbers, so most lanes return copies.
Loading 16 bytes at a time fills them. `wide_score` does that for scoring; `+w2` and `+w4` also take 2 or 4 attention weights
per load in the blend. Run with `bench/run.sh --round 5`.

**Prediction, written before running:** `wide_score+w4` gains 5-10% over `early_fetch`. **Stopping rule, also set in advance:**
if the best of these gains less than 3%, this kernel is finished.

## Round 5 results (2026-12-23)

| Variant | P5000 ms | P5000 speed | P40 ms | P40 speed |
| --- | --- | --- | --- | --- |
| `original` | 42.73 | 1.00x | 31.63 | 1.00x |
| **`early_fetch`** | **29.77** | **1.44x** | **22.34** | **1.42x** |
| `wide_score` | 32.31 | 1.32x | 24.34 | 1.30x |
| `wide_score+w2` | 33.74 | 1.27x | 25.48 | 1.24x |
| `wide_score+w4` | 32.61 | 1.31x | 24.56 | 1.29x |

**The prediction was wrong.** Wider shared-memory loads were 8-14% slower on both cards, not 5-10% faster. We did not
measure why. By the rule set in advance, this kernel is finished: `early_fetch` is the final version, and it is what
`attn.py` ships as v4.

### Final numbers through PyTorch, preparation included

| | P5000 | P40 | Error, P5000 / P40 |
| --- | --- | --- | --- |
| INT8 v2 (old) | 44.36 ms | 33.28 ms | 0.193% / 0.218% |
| **INT8 v4 (final)** | **32.22 ms (1.38x)** | **25.01 ms (1.33x)** | 0.193% / 0.218% |
