import enum

import numpy as np

from ctranslate2.specs import common_spec, model_spec


# This enum should match the C++ equivalent in include/ctranslate2/layers/attention.h.
class RotaryScalingType(enum.IntEnum):
    """RoPE scaling type."""

    Linear = 0
    Su = 1
    Llama3 = 2


class MultiHeadAttentionSpec(model_spec.LayerSpec):
    def __init__(
        self,
        self_attention=False,
        relative_position=False,
        relative_asymmetric_position=False,
        relative_attention_bias=False,
        rms_norm=False,
        rotary_dim=None,
        rotary_interleave=True,
        rotary_scaling_type=None,
        rotary_scaling_factor=1,
        rotary_base=10000,
        original_max_position_embeddings=0,
        max_position_embeddings=0,
        num_heads_kv=None,
        head_dim=None,
        sliding_window=None,
        qk_norm=False,
        qk_norm_rms=True,
        v_norm=False,
        has_norm=True,
        merged_encoder_attention=False,
    ):
        self.queries_scale = model_spec.OPTIONAL
        self.attn_logit_softcapping = model_spec.OPTIONAL
        self.absolute_window = model_spec.OPTIONAL
        self.sliding_window = model_spec.OPTIONAL
        self.rotary_scaling_type = model_spec.OPTIONAL
        self.rotary_scaling_factor = model_spec.OPTIONAL
        # When set, the fused projection is [q | k | v | gate] and the attention output is
        # multiplied by sigmoid(gate) before the output projection (Qwen3.5).
        self.output_gate = model_spec.OPTIONAL

        if has_norm:
            self.layer_norm = common_spec.LayerNormSpec(rms_norm=rms_norm)
        self.linear = [
            common_spec.LinearSpec() for _ in range(2 if self_attention else 3)
        ]

        if qk_norm:
            self.q_norm = common_spec.LayerNormSpec(rms_norm=qk_norm_rms)
            self.k_norm = common_spec.LayerNormSpec(rms_norm=qk_norm_rms)

        if v_norm:
            self.v_norm = common_spec.LayerNormSpec(rms_norm=True)

        if relative_position:
            self.relative_position_keys = None
            self.relative_position_values = None

        if relative_attention_bias:
            self.relative_attention_bias = None
            self.relative_attention_max_distance = None

        if relative_asymmetric_position:
            self.relative_asymmetric_position_keys = None
            self.relative_left_max_position = None
            self.relative_right_max_position = None

        if original_max_position_embeddings != 0:
            self.original_max_position_embeddings = np.dtype("int32").type(
                original_max_position_embeddings
            )
        if max_position_embeddings != 0:
            self.max_position_embeddings = np.dtype("int32").type(
                max_position_embeddings
            )

        if rotary_dim is not None:
            self.rotary_dim = np.dtype("int32").type(rotary_dim)
            self.rotary_interleave = rotary_interleave
            self.rotary_base = np.dtype("float32").type(rotary_base)

            if rotary_scaling_type is not None:
                self.rotary_scaling_type = np.dtype("int8").type(rotary_scaling_type)
            if rotary_scaling_type in (
                RotaryScalingType.Linear,
                RotaryScalingType.Llama3,
            ):
                self.rotary_scaling_factor = np.dtype("float32").type(
                    rotary_scaling_factor
                )
            if rotary_scaling_type is RotaryScalingType.Su:
                self.rotary_scaling_long_factor = None
                self.rotary_scaling_short_factor = None
            elif rotary_scaling_type is RotaryScalingType.Llama3:
                self.rotary_low_freq_factor = None
                self.rotary_high_freq_factor = None

        if num_heads_kv is not None:
            self.num_heads_kv = np.dtype("int32").type(num_heads_kv)

        if head_dim is not None:
            self.head_dim = np.dtype("int32").type(head_dim)

        if sliding_window is not None:
            self.sliding_window = np.dtype("int32").type(sliding_window)

        if merged_encoder_attention:
            self.merged_encoder_attention = True
            self.memory_kv = common_spec.LinearSpec()


class GatedDeltaNetAttentionSpec(model_spec.LayerSpec):
    """Gated DeltaNet token mixer (Qwen3.5 linear attention).

    ``in_proj`` fuses the projections in the order [qkv | z | b | a] and ``conv_kernel`` has
    shape [channels, kernel]. ``a_log`` and ``dt_bias`` are per value head.
    """

    def __init__(self, num_key_heads, num_value_heads, key_head_dim, value_head_dim):
        self.num_key_heads = np.dtype("int32").type(num_key_heads)
        self.num_value_heads = np.dtype("int32").type(num_value_heads)
        self.key_head_dim = np.dtype("int32").type(key_head_dim)
        self.value_head_dim = np.dtype("int32").type(value_head_dim)
        self.layer_norm = common_spec.LayerNormSpec(rms_norm=True)
        self.in_proj = common_spec.LinearSpec()
        self.conv_kernel = None
        self.a_log = None
        self.dt_bias = None
        self.norm = common_spec.LayerNormSpec(rms_norm=True)
        self.out_proj = common_spec.LinearSpec()
