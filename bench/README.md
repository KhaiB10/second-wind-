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

Results go here once measured, including the predictions that turn out wrong.
