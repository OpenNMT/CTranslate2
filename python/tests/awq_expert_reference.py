"""Independent canonical AWQ fixtures for expert-only model regression tests."""

import numpy as np

from ctranslate2.specs.model_spec import NumpyVariable


def pack_experts(spec, group_size, gemv, floating_projection=None):
    """Replace only expert matrices, after ordinary FP16 optimization."""

    def pack(layer, name, value):
        if not name.endswith("/weight") or not any(
            marker in name for marker in ("/experts_", "/shared_expert/")
        ):
            return
        target = {
            "gate_proj": "linear_0",
            "up_proj": "linear_0_noact",
            "down_proj": "linear_1",
        }.get(floating_projection)
        if target and name.endswith("/" + target + "/weight"):
            return
        if not hasattr(value, "numpy") or len(value.shape) != 2:
            return
        w = value.numpy().astype(np.float32)
        n, k = w.shape
        blocks = w.reshape(n, k // group_size, group_size)
        minimum = np.minimum(blocks.min(-1), 0)
        maximum = np.maximum(blocks.max(-1), 0)
        scale = ((maximum - minimum) / 15).astype(np.float16)
        scale[scale == 0] = 1
        zero = (
            np.rint(-minimum / scale.astype(np.float32)).clip(0, 15).astype(np.uint32)
        )
        codes = (
            np.rint(blocks / scale.astype(np.float32)[..., None] + zero[..., None])
            .clip(0, 15)
            .astype(np.uint32)
            .reshape(n, k)
        )
        if gemv:
            packed = np.zeros((n, k // 8), np.uint32)
            width = (
                ((k // group_size + 7) // 8 + 128 // group_size - 1)
                // (128 // group_size)
                * (128 // group_size)
            )
            zeros = np.zeros((n, width), np.uint32)
            scales = np.full((n, width * 8), np.nan, np.float16)
            for c in range(n):
                for d in range(k):
                    packed[c, d // 8] |= codes[c, d] << (4 * (d % 8))
                for g in range(k // group_size):
                    zeros[c, g // 8] |= zero[c, g] << (4 * (g % 8))
                    scales[c, g] = scale[c, g]
        else:
            packed = np.zeros((k, n // 8), np.uint32)
            zeros = np.zeros((k // group_size, n // 8), np.uint32)
            for c in range(n):
                shift = 4 * (c % 8 // 2 + c % 2 * 4)
                packed[:, c // 8] |= codes[c] << shift
                zeros[:, c // 8] |= zero[c] << shift
            scales = np.ascontiguousarray(scale.T)
        layer.weight = NumpyVariable(packed.view(np.int32))
        layer.weight_scale = NumpyVariable(scales)
        layer.weight_zero = NumpyVariable(zeros.view(np.int32))

    spec._visit(pack)
    spec.config.add_attribute("quantization_type", 2 if gemv else 1)
    spec.config.add_attribute("quantization_group_size", group_size)
    spec.config.add_attribute("quantization_bits", 4)


def quantize_source_experts(source, group_size, floating_projection=None):
    """Torch fake quantization independent of serialized packed arrays."""
    import torch

    with torch.no_grad():
        for name, value in source.named_parameters():
            if name.endswith(".gate.weight"):
                continue
            value.copy_(value.half().float())
            if value.ndim < 2 or not any(
                marker in name for marker in (".experts.", ".shared_expert.")
            ):
                continue
            if floating_projection and name.endswith(
                ("." + floating_projection + ".weight", "." + floating_projection)
            ):
                continue
            if name.endswith(".gate_up_proj") and floating_projection in (
                "gate_proj",
                "up_proj",
            ):
                width = value.shape[1] // 2
                value = (
                    value[:, width:]
                    if floating_projection == "gate_proj"
                    else value[:, :width]
                )
            rows = value.reshape(-1, value.shape[-1])
            blocks = rows.reshape(rows.shape[0], -1, group_size)
            minimum = blocks.amin(-1, keepdim=True).clamp(max=0)
            maximum = blocks.amax(-1, keepdim=True).clamp(min=0)
            scale = ((maximum - minimum) / 15).half().float()
            scale[scale == 0] = 1
            zero = (-minimum / scale).round().clamp(0, 15)
            values = ((blocks / scale + zero).round().clamp(0, 15) - zero) * scale
            value.copy_(values.reshape_as(value).half().float())
