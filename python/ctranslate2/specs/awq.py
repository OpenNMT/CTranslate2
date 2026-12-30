"""Pack floating-point matrices into CT2's existing AWQ GEMM layout.

This is groupwise round-to-nearest quantization, without AWQ calibration.
"""

import numpy as np


def pack_gemm(weight, group_size=64):
    """Return canonical int32 weights/zeros and FP16 scales for [out, in]."""
    weight = np.asarray(weight, dtype=np.float32)
    if (
        weight.ndim != 2
        or not all(weight.shape)
        or not isinstance(group_size, (int, np.integer))
        or group_size not in (32, 64, 128)
        or weight.shape[1] % group_size
        or weight.shape[0] % 8
        or not np.isfinite(weight).all()
    ):
        raise ValueError("Invalid AWQ matrix, group size, or nonfinite weights")
    group_size = int(group_size)
    rows, depth = weight.shape
    blocks = weight.reshape(rows, depth // group_size, group_size)
    minimum = np.minimum(blocks.min(-1), 0)
    maximum = np.maximum(blocks.max(-1), 0)
    with np.errstate(over="ignore"):
        scales = (maximum - minimum) / np.float32(15)
    if not np.isfinite(scales).all() or (scales > np.finfo(np.float16).max).any():
        raise ValueError("AWQ scales are not representable in float16")
    scales[scales == 0] = 1
    # The portable format stores FP16 scales. Quantize with the stored values.
    scales = np.maximum(scales, np.finfo(np.float16).smallest_subnormal).astype(
        np.float16
    )
    if not np.isfinite(scales).all():
        raise ValueError("AWQ scales are not representable in float16")
    scales32 = scales.astype(np.float32)
    zeros = np.rint(-minimum / scales32).clip(0, 15).astype(np.uint32)
    codes = np.rint(
        blocks / scales32[..., None] + zeros.astype(np.float32)[..., None]
    ).clip(0, 15)
    # Native AWQ rounds decoded weights to FP16. Even a finite input such as
    # 65504 can overflow after its group scale rounds up to FP16.
    if (scales32 > np.finfo(np.float16).max / np.float32(15)).any():
        peak = np.maximum(
            np.abs(codes.min(-1) - zeros.astype(np.float32)),
            np.abs(codes.max(-1) - zeros.astype(np.float32)),
        )
        with np.errstate(over="ignore"):
            decoded_peak = (peak * scales32).astype(np.float16)
        if not np.isfinite(decoded_peak).all():
            raise ValueError("AWQ dequantized weights are not representable in float16")

    def pack_channels(values):
        ordered = values.reshape(values.shape[0], -1, 8)[..., [0, 2, 4, 6, 1, 3, 5, 7]]
        shifts = np.arange(8, dtype=np.uint32) * 4
        return np.bitwise_or.reduce(ordered.astype(np.uint32) << shifts, axis=-1).view(
            np.int32
        )

    return (
        pack_channels(codes.reshape(rows, depth).T),
        np.ascontiguousarray(scales.T),
        pack_channels(zeros.T),
    )
