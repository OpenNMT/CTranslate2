"""OmniVoice's bidirectional Qwen3 backbone and multi-codebook audio I/O."""

import numpy as np

from ctranslate2.specs import common_spec, model_spec, transformer_spec


class _EmbeddingSpec(model_spec.LayerSpec):
    def __init__(self):
        # Keep embeddings floating point; only the linear maps are quantized.
        self.weight = None


class OmniVoiceSpec(model_spec.ModelSpec):
    def __init__(self, config):
        super().__init__()
        llm = config["llm_config"]
        if llm.get("model_type") != "qwen3":
            raise ValueError("OmniVoice requires a Qwen3 backbone")
        if llm.get("use_sliding_window", False) or llm.get("attention_bias", False):
            raise ValueError("Unsupported OmniVoice attention configuration")
        if llm.get("hidden_act", "silu") != "silu":
            raise ValueError("OmniVoice requires SwiGLU feed-forward layers")
        heads = llm["num_attention_heads"]
        kv_heads = llm.get("num_key_value_heads", heads)
        dimensions = [
            llm[k]
            for k in (
                "hidden_size",
                "num_hidden_layers",
                "intermediate_size",
                "vocab_size",
            )
        ]
        if any(type(x) is not int or x <= 0 for x in dimensions + [heads, kv_heads]):
            raise ValueError("OmniVoice dimensions must be positive integers")
        depth = llm.get("head_dim", llm["hidden_size"] // heads)
        rope = llm.get("rope_parameters") or llm.get("rope_scaling") or {}
        if rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError("Unsupported OmniVoice RoPE scaling")
        books = config.get("num_audio_codebook", 8)
        vocab = config.get("audio_vocab_size", 1025)
        mask = config.get("audio_mask_id", vocab - 1)
        if any(
            type(x) is not int or x <= 0 for x in (books, vocab, heads, kv_heads, depth)
        ):
            raise ValueError("OmniVoice dimensions must be positive integers")
        if (
            heads % kv_heads
            or depth % 2
            or type(mask) is not int
            or not 0 <= mask < vocab
        ):
            raise ValueError("Invalid OmniVoice GQA or audio mask configuration")
        layer_types = llm.get("layer_types")
        if (
            layer_types is not None
            and layer_types != ["full_attention"] * llm["num_hidden_layers"]
        ):
            raise ValueError(
                "OmniVoice requires full bidirectional attention in every layer"
            )
        self.num_audio_codebook = np.int32(books)
        self.audio_vocab_size = np.int32(vocab)
        self.audio_mask_id = np.int32(mask)
        self.backbone = transformer_spec.TransformerEncoderSpec(
            llm["num_hidden_layers"],
            heads,
            activation=common_spec.Activation.SWISH,
            pre_norm=True,
            ffn_glu=True,
            rms_norm=True,
            num_heads_kv=kv_heads if kv_heads != heads else None,
            head_dim=depth,
            rotary_dim=depth,
            rotary_interleave=False,
            rotary_base=rope.get("rope_theta", llm.get("rope_theta", 1_000_000)),
            qk_norm=True,
        )
        self.backbone.scale_embeddings = False
        self.backbone.embeddings[0] = _EmbeddingSpec()
        self.audio_embeddings = _EmbeddingSpec()
        self.audio_head = common_spec.LinearSpec()
        self.audio_decoder = model_spec.OPTIONAL
        self._config = model_spec.ModelConfig(
            model_type="omnivoice",
            layer_norm_epsilon=llm.get("rms_norm_eps", 1e-6),
            rms_norm_round_before_scale=True,
            rotary_round_products=True,
            mps_tiled_attention=True,
            sample_rate=24000,
            frame_rate=25,
            num_audio_codebook=books,
            audio_mask_id=mask,
            max_position_embeddings=llm.get("max_position_embeddings", 40960),
        )

    @property
    def name(self):
        return "OmniVoiceSpec"

    def optimize(self, quantization=None):
        # The convolutional codec currently uses FP32 on every device. Apply
        # aliasing after dtype conversion to avoid aliases across precisions.
        self._quantize(quantization, lambda name: not name.startswith("audio_decoder/"))
        self._alias_variables()
