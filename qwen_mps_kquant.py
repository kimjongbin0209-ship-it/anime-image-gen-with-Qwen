"""Metal decoder for the GGUF-Reboot K-quant backend interface."""

from functools import lru_cache
from pathlib import Path

import torch
from torch.nn.functional import linear as dense_linear


QUANT_TYPES = ("Q4_K", "Q6_K")
KERNEL_SUFFIXES = {torch.float16: "f16", torch.bfloat16: "bf16"}
supports_dequant_dtype = True


def supports(*, qtype, device, input_dtype, weight_shape, weight_dtype):
    return (device.type == "mps" and weight_dtype == torch.uint8 and qtype in QUANT_TYPES
            and input_dtype in KERNEL_SUFFIXES
            and all(dim > 0 for dim in weight_shape))


def should_use(*, dequant_dtype, **_):
    # GGUF-Reboot supplies the effective precision, including the default FP16.
    return dequant_dtype == torch.float16


@lru_cache(maxsize=1)
def _kernels():
    source = Path(__file__).with_suffix(".metal").read_text(encoding="utf-8")
    return torch.mps.compile_shader(source)


def decode(weight, qtype, weight_shape, dtype):
    decoded = torch.empty(weight_shape, dtype=dtype, device=weight.device)
    kernel = getattr(_kernels(), f"decode_{qtype.lower()}_{KERNEL_SUFFIXES[dtype]}")
    kernel(weight, decoded, threads=decoded.numel(), group_size=256)
    return decoded


def linear(*, input, weight, qtype, weight_shape, bias=None, dequant_dtype):
    return dense_linear(input, decode(weight, qtype, weight_shape, input.dtype), bias)
