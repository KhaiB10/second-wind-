"""Old kernel (v2) against new kernel (v4), called through attn.py exactly as the node would call them.
Timings include the preparation, so this is the honest end-to-end gain for one attention call.
usage: python bench/attn_check.py [tokens]     (needs PyTorch built for sm_61, nvcc 12.x and ninja)"""
import os, statistics, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import attn

L = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
H, D = 30, 128
torch.manual_seed(7)
q = 1.5 * torch.randn(1, H, L, D, device="cuda"); k = torch.randn(1, H, L, D, device="cuda")
q[..., 5] += 20; k[..., 5] += 8                              # a channel spike, like the real model has
v = torch.randn(1, H, L, D, device="cuda") + torch.randn(D, device="cuda")

pick = torch.arange(0, L, max(1, L // 64), device="cuda")    # exact answer for a spread of queries, in fp64
exact = torch.empty(H, len(pick), D, device="cuda", dtype=torch.float64)
for h in range(H):
    s = (q[0, h, pick].double() @ k[0, h].double().T) / D ** 0.5
    exact[h] = s.softmax(-1) @ v[0, h].double()

def fp32():
    return torch.cat([((q[0, h] @ k[0, h].T) / D ** 0.5).softmax(-1) @ v[0, h] for h in range(H)]).view(1, H, L, D)

print(f"{torch.cuda.get_device_name()} | torch {torch.__version__} | {H} heads x {L} tokens")
base = None
for name, fn in (("fp32 (plain)", fp32), ("INT8 v2 (old)", lambda: attn.int8_attention(q, k, v, ver=2)),
                 ("INT8 v4 (new)", lambda: attn.int8_attention(q, k, v, ver=4))):
    for _ in range(3): o = fn()
    ts = []
    for _ in range(15):
        torch.cuda.synchronize(); t = time.perf_counter(); o = fn(); torch.cuda.synchronize(); ts.append(1e3 * (time.perf_counter() - t))
    ms = statistics.median(ts); base = ms if "old" in name else base
    err = 100 * ((o[0][:, pick].double() - exact).norm() / exact.norm()).item()
    print(f"{name:16s} {ms:8.2f} ms   error {err:.3f}%" + (f"   {base / ms:.2f}x vs old" if "new" in name else ""))
