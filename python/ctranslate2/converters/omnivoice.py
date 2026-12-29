"""Convert OmniVoice checkpoints without importing its training/inference package."""

import argparse
import json

from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ctranslate2.converters.converter import Converter
from ctranslate2.specs.omnivoice_spec import OmniVoiceSpec


def make_spec(config, tensor):
    """Map named source tensors into the native bidirectional transformer."""
    spec = OmniVoiceSpec(config)
    spec.backbone.embeddings[0].weight = tensor("llm.embed_tokens.weight")
    spec.audio_embeddings.weight = tensor("audio_embeddings.weight")
    spec.audio_head.weight = tensor("audio_heads.weight")
    spec.backbone.layer_norm.gamma = tensor("llm.norm.weight")
    for index, layer in enumerate(spec.backbone.layer):
        scope = "llm.layers.%d." % index
        layer.self_attention.layer_norm.gamma = tensor(scope + "input_layernorm.weight")
        layer.ffn.layer_norm.gamma = tensor(scope + "post_attention_layernorm.weight")
        for name in ("q_norm", "k_norm"):
            getattr(layer.self_attention, name).gamma = tensor(
                scope + "self_attn." + name + ".weight"
            )
        layer.self_attention.linear[0].weight = np.concatenate(
            [
                tensor(scope + "self_attn." + name + "_proj.weight")
                for name in ("q", "k", "v")
            ],
            axis=0,
        )
        layer.self_attention.linear[1].weight = tensor(
            scope + "self_attn.o_proj.weight"
        )
        for target, source in (
            ("linear_0", "gate"),
            ("linear_0_noact", "up"),
            ("linear_1", "down"),
        ):
            getattr(layer.ffn, target).weight = tensor(
                scope + "mlp." + source + "_proj.weight"
            )
    return spec


class OmniVoiceConverter(Converter):
    def __init__(self, model, include_audio_decoder=True):
        self._model = model
        self._include_audio_decoder = include_audio_decoder

    def _load(self):
        from safetensors import safe_open

        root = Path(self._model)
        if not root.is_dir():
            from huggingface_hub import snapshot_download

            root = Path(
                snapshot_download(
                    self._model, allow_patterns=["*.json", "*.safetensors"]
                )
            )
        config = json.loads((root / "config.json").read_text())
        if config.get("model_type") != "omnivoice":
            raise ValueError("The checkpoint is not an OmniVoice model")
        index_path = root / "model.safetensors.index.json"
        if index_path.is_file():
            mapping = json.loads(index_path.read_text())["weight_map"]
            names = sorted(set(mapping.values()))
        else:
            names = ["model.safetensors"]
        with ExitStack() as stack:
            tensors = {}
            for name in names:
                path = root / name
                # Hub snapshots deliberately symlink files into a shared blob
                # cache. Validate the shard name, not its resolved destination.
                if Path(name).name != name or name in (".", ".."):
                    raise ValueError("Invalid OmniVoice checkpoint shard path")
                reader = stack.enter_context(
                    safe_open(str(path), framework="pt", device="cpu")
                )
                for key in reader.keys():
                    if key in tensors:
                        raise ValueError("Duplicate OmniVoice tensor: " + key)
                    tensors[key] = reader

            def tensor(name):
                if name not in tensors:
                    raise ValueError("Missing OmniVoice tensor: " + name)
                return tensors[name].get_tensor(name).float().numpy()

            spec = make_spec(config, tensor)
        if self._include_audio_decoder:
            from ctranslate2.specs.omnivoice_codec_spec import OmniVoiceAudioDecoderSpec

            codec_root = root / "audio_tokenizer"
            codec_config = json.loads((codec_root / "config.json").read_text())
            if (
                codec_config["codebook_size"]
                != config.get("audio_vocab_size", 1025) - 1
            ):
                raise ValueError("OmniVoice model and codec vocabularies differ")
            hop = int(
                np.prod(codec_config["acoustic_model_config"]["upsampling_ratios"])
            )
            sample_rate = codec_config.get("sample_rate", 24000)
            if hop <= 0 or sample_rate % hop:
                raise ValueError("Unsupported OmniVoice codec frame rate")
            spec._config.sample_rate = sample_rate
            spec._config.frame_rate = sample_rate // hop
            with safe_open(
                str(codec_root / "model.safetensors"), framework="pt", device="cpu"
            ) as reader:
                spec.audio_decoder = OmniVoiceAudioDecoderSpec(
                    codec_config,
                    lambda name: reader.get_tensor(name).float().numpy(),
                    config.get("num_audio_codebook", 8),
                )
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ):
            if (root / name).is_file():
                spec.register_file(str(root / name))
        return spec


def main():
    parser = Converter.declare_arguments(argparse.ArgumentParser())
    parser.add_argument("--model", required=True)
    parser.add_argument("--without_audio_decoder", action="store_true")
    args = parser.parse_args()
    OmniVoiceConverter(
        args.model, include_audio_decoder=not args.without_audio_decoder
    ).convert_from_args(args)


if __name__ == "__main__":
    main()
