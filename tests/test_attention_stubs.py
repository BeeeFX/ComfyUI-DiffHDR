"""Stub attention modules registered by other packs must not be used. No GPU, no weights.

SeedVR2_VideoUpscaler registers a fake ``flash_attn`` (``flash_attn_func = None``) when the
real package is missing. Upstream diffsynth set ``FLASH_ATTN_2_AVAILABLE`` from a bare
import, so in a ComfyUI that also loads SeedVR2 the first attention call raised
``TypeError: 'NoneType' object is not callable``. See DiffHDR/VENDORED.md, item 6. This
suite registers stubs for all three backends, imports the vendored DiT fresh, and checks
it falls back to SDPA.
"""

import importlib
import os
import sys
import types

import torch

_PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PACK)

for name, attr in (("flash_attn", "flash_attn_func"),
                   ("flash_attn_interface", "flash_attn_func"),
                   ("sageattention", "sageattn")):
    stub = types.ModuleType(name)
    setattr(stub, attr, None)
    sys.modules[name] = stub

from diffhdr_runtime import vendor  # noqa: E402

vendor.diffsynth()
dit_mod = importlib.import_module("diffhdr_vendored_diffsynth.models.wan_video_dit")

fails = []


def ck(name, cond, extra=""):
    print(f"  [{'ok ' if cond else 'FAIL'}] {name} {extra}")
    if not cond:
        fails.append(name)


print("attention backends with stub modules registered")
ck("flash-attn 3 off", dit_mod.FLASH_ATTN_3_AVAILABLE is False)
ck("flash-attn 2 off", dit_mod.FLASH_ATTN_2_AVAILABLE is False)
ck("sage off", dit_mod.SAGE_ATTN_AVAILABLE is False)

q, k, v = (torch.randn(1, 8, 2 * 16) for _ in range(3))
try:
    x = dit_mod.flash_attention(q, k, v, num_heads=2)
    want = torch.nn.functional.scaled_dot_product_attention(
        q.view(1, 8, 2, 16).transpose(1, 2), k.view(1, 8, 2, 16).transpose(1, 2),
        v.view(1, 8, 2, 16).transpose(1, 2)).transpose(1, 2).reshape(1, 8, 32)
    ck("falls back to SDPA", torch.allclose(x, want, atol=1e-5))
except TypeError as e:
    ck("falls back to SDPA", False, repr(e))

if fails:
    sys.exit(f"FAILED: {fails}")
print("all ok")
