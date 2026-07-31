"""GPU smoke test: text + multimodal + bf16 autocast forward/backward on CUDA.

Catches device-placement and mixed-precision issues (memory fp32 guard, RoPE cache
device, patch-embed on GPU) before committing to a long training run.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from newneko import Newneko1, NewnekoMM, tiny_config, tiny_mm_config


def main():
    assert torch.cuda.is_available(), "CUDA not available"
    dev = torch.device("cuda")
    print("device:", torch.cuda.get_device_name(0))

    # text model
    m = Newneko1(tiny_config()).to(dev)
    x = torch.randint(0, 64, (8, 48), device=dev)
    loss, _ = m.compute_loss(x[:, :-1], x[:, 1:])
    loss.backward()
    print(f"text cuda fwd/bwd ok  loss={float(loss):.3f}")

    # multimodal model
    mm = NewnekoMM(tiny_mm_config()).to(dev)
    t = torch.randint(0, 64, (8, 20), device=dev)
    img = torch.randn(8, 3, 16, 16, device=dev)
    l2, _ = mm.compute_loss(text=t, image=img)
    l2.backward()
    print(f"mm   cuda fwd/bwd ok  loss={float(l2):.3f}")

    # bf16 autocast (delta-rule memory must stay fp32 internally)
    m.zero_grad()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        l3, _ = m.compute_loss(x[:, :-1], x[:, 1:])
    l3.backward()
    print(f"bf16 autocast ok      loss={float(l3):.3f}")

    print("\nGPU SMOKE PASS")


if __name__ == "__main__":
    main()
