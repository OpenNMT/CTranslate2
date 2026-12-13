"""Decode-only HiggsAudio V2 RVQ and DAC weights used by OmniVoice."""

import numpy as np

from ctranslate2.specs import model_spec


class _Tensor(model_spec.LayerSpec):
    def __init__(self, **tensors):
        for name, value in tensors.items():
            setattr(self, name, np.asarray(value, dtype=np.float32))


class _Unit(model_spec.LayerSpec):
    def __init__(self, tensor, prefix):
        self.snake1 = _Tensor(alpha=tensor(prefix + ".snake1.alpha"))
        self.conv1 = _Tensor(
            weight=tensor(prefix + ".conv1.weight"), bias=tensor(prefix + ".conv1.bias")
        )
        self.snake2 = _Tensor(alpha=tensor(prefix + ".snake2.alpha"))
        self.conv2 = _Tensor(
            weight=tensor(prefix + ".conv2.weight"), bias=tensor(prefix + ".conv2.bias")
        )


class _Block(model_spec.LayerSpec):
    def __init__(self, tensor, prefix, stride):
        self.stride = np.int32(stride)
        self.snake = _Tensor(alpha=tensor(prefix + ".snake1.alpha"))
        self.conv = _Tensor(
            weight=tensor(prefix + ".conv_t1.weight"),
            bias=tensor(prefix + ".conv_t1.bias"),
        )
        self.unit = [_Unit(tensor, prefix + ".res_unit%d" % i) for i in (1, 2, 3)]


class OmniVoiceAudioDecoderSpec(model_spec.LayerSpec):
    def __init__(self, config, tensor, books):
        acoustic = config["acoustic_model_config"]
        strides = acoustic["upsampling_ratios"]
        if (
            config.get("model_type") != "higgs_audio_v2_tokenizer"
            or acoustic["model_type"] != "dac"
        ):
            raise ValueError("Unsupported OmniVoice audio decoder")
        if not strides or any(type(s) is not int or s <= 0 for s in strides):
            raise ValueError("Invalid DAC upsampling strides")
        tables = []
        for c in range(books):
            prefix = "quantizer.quantizers.%d" % c
            # Each codebook is a fixed lookup followed by a fixed affine map.
            # Fold that map once during conversion, preserving the FP32 sum
            # across codebooks before the acoustic projection.
            table = tensor(prefix + ".codebook.embed")
            weight = tensor(prefix + ".project_out.weight")
            bias = tensor(prefix + ".project_out.bias")
            tables.append(table @ weight.T + bias)
        self.books = np.int32(books)
        self.vocab = np.int32(config["codebook_size"])
        self.embeddings = _Tensor(weight=np.concatenate(tables))
        self.dummy_text = _Tensor(
            weight=np.zeros((1, tables[0].shape[1]), dtype=np.float32)
        )
        self.projection = _Tensor(
            weight=tensor("fc2.weight")[:, :, None], bias=tensor("fc2.bias")
        )
        self.conv1 = _Tensor(
            weight=tensor("acoustic_decoder.conv1.weight"),
            bias=tensor("acoustic_decoder.conv1.bias"),
        )
        self.block = [
            _Block(tensor, "acoustic_decoder.block.%d" % i, stride)
            for i, stride in enumerate(strides)
        ]
        self.snake = _Tensor(alpha=tensor("acoustic_decoder.snake1.alpha"))
        self.conv2 = _Tensor(
            weight=tensor("acoustic_decoder.conv2.weight"),
            bias=tensor("acoustic_decoder.conv2.bias"),
        )
