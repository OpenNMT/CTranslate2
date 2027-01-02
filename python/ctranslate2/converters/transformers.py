import abc
import argparse
import gc
import itertools
import json
import math
import os
import re

from pathlib import Path
from typing import List, Optional

import numpy as np

try:
    import huggingface_hub
    import torch
    import transformers
except ImportError:
    pass

from ctranslate2.converters import utils
from ctranslate2.converters.converter import Converter
from ctranslate2.specs import (
    attention_spec,
    common_spec,
    model_spec,
    transformer_spec,
    wav2vec2_spec,
    wav2vec2bert_spec,
    whisper_spec,
)
from ctranslate2.specs.model_spec import ACCEPTED_MODEL_TYPES, OPTIONAL

_SUPPORTED_ACTIVATIONS = {
    "gelu": common_spec.Activation.GELU,
    "gelu_fast": common_spec.Activation.GELUTanh,
    "gelu_new": common_spec.Activation.GELUTanh,
    "gelu_python": common_spec.Activation.GELU,
    "gelu_pytorch_tanh": common_spec.Activation.GELUTanh,
    "quick_gelu": common_spec.Activation.GELUSigmoid,
    "relu": common_spec.Activation.RELU,
    "silu": common_spec.Activation.SWISH,
    "swish": common_spec.Activation.SWISH,
}

_SUPPORTED_ROPE_SCALING = {
    "linear": attention_spec.RotaryScalingType.Linear,
    "su": attention_spec.RotaryScalingType.Su,
    "llama3": attention_spec.RotaryScalingType.Llama3,
    "longrope": attention_spec.RotaryScalingType.Su,
}

_SUPPORTED_QUANTIZATION = {
    "gemm": common_spec.Quantization.AWQ_GEMM,
    "gemv": common_spec.Quantization.AWQ_GEMV,
}


def _get_awq_quantization_type(quantization_config):
    # Transformers 5.x renamed AwqConfig.version to format.
    variant = getattr(quantization_config, "format", None)
    if variant is None:
        variant = quantization_config.version
    return _SUPPORTED_QUANTIZATION.get(variant)


_MODEL_LOADERS = {}


def register_loader(config_name):
    """Registers a model loader for this configuration name."""

    def decorator(cls):
        _MODEL_LOADERS[config_name] = cls()
        return cls

    return decorator


class TransformersConverter(Converter):
    """Converts models from Hugging Face Transformers."""

    def __init__(
        self,
        model_name_or_path: str,
        activation_scales: Optional[str] = None,
        copy_files: Optional[List[str]] = None,
        load_as_float16: bool = False,
        revision: Optional[str] = None,
        low_cpu_mem_usage: bool = False,
        trust_remote_code: bool = False,
    ):
        """Initializes the converter.

        Arguments:
          model_name_or_path: Name of the pretrained model to download, or path to the
            directory containing the pretrained model.
          activation_scales: Path to the pre-computed activation scales. Models may
            use them to rescale some weights to smooth the intermediate activations
            and improve the quantization accuracy. See
            https://github.com/mit-han-lab/smoothquant.
          copy_files: List of filenames to copy from the Hugging Face model to the
            converted model directory.
          load_as_float16: Load the model weights as float16. More precisely, the model
            will be loaded with ``from_pretrained(..., dtype=torch.float16)``.
          revision: Revision of the model to download from the Hugging Face Hub.
          low_cpu_mem_usage: Enable the flag ``low_cpu_mem_usage`` when loading the model
            with ``from_pretrained``.
          trust_remote_code: Allow converting models using custom code.
        """
        self._model_name_or_path = model_name_or_path
        self._activation_scales = activation_scales
        self._copy_files = copy_files
        self._load_as_float16 = load_as_float16
        self._revision = revision
        self._low_cpu_mem_usage = low_cpu_mem_usage
        self._trust_remote_code = trust_remote_code

    def _get_drama3_path(self):
        # Fish Speech checkpoints are not Transformers AutoModel classes, but
        # can still use this converter's public API and command-line interface.
        path = Path(self._model_name_or_path)
        config_path = path / "config.json"
        if not config_path.is_file():
            return None
        with config_path.open(encoding="utf-8") as config_file:
            config = json.load(config_file)
        if config.get("model_type") != "fish_omni":
            return None
        if (
            self._activation_scales
            or self._copy_files
            or self._load_as_float16
            or self._low_cpu_mem_usage
        ):
            raise ValueError(
                "Drama 3 does not support activation_scales, copy_files, "
                "load_as_float16, or low_cpu_mem_usage"
            )
        return path

    def inspect(self, quantization=None):
        """Audit a local Drama 3 checkpoint without loading weight payloads."""
        path = self._get_drama3_path()
        if path is None:
            raise ValueError(
                "Dry-run inspection is only supported for local Drama 3 checkpoints"
            )
        self.conversion_report = Drama3Loader.inspect_checkpoint(
            path,
            quantization=quantization,
        )[-1]
        return self.conversion_report

    def convert(self, output_dir, vmap=None, quantization=None, force=False):
        path = self._get_drama3_path()
        self.conversion_report = None
        if path is not None:
            output_dir = str(output_dir)
            if vmap is not None:
                raise ValueError("Drama 3 does not support vocabulary mapping")
            quantization = quantization or "float32"
            Drama3Loader.resolve_quantization(Drama3Loader.FP8_POLICY, quantization)
            self._drama3_quantization = quantization
            if path.resolve().is_relative_to(Path(output_dir).resolve()):
                raise ValueError(
                    "output directory must not contain the source checkpoint"
                )
        output_dir = super().convert(
            output_dir, vmap=vmap, quantization=quantization, force=force
        )
        if self.conversion_report is not None:
            self.conversion_report.update(
                output=str(output_dir),
                output_bytes=(Path(output_dir) / "model.bin").stat().st_size,
            )
            self.write_report(Path(output_dir) / "conversion.json")
        return output_dir

    def write_report(self, path):
        """Write the current inspection or conversion report as JSON."""
        Path(path).write_text(json.dumps(self.conversion_report, indent=2) + "\n")

    def _load(self):
        path = self._get_drama3_path()
        if path is not None:
            loader = Drama3Loader(
                quantization=getattr(self, "_drama3_quantization", None)
            )
            spec = loader(path, None)
            self.conversion_report = loader.conversion_report
            return spec
        with torch.no_grad():
            config = transformers.AutoConfig.from_pretrained(
                self._model_name_or_path,
                trust_remote_code=self._trust_remote_code,
                revision=self._revision,
            )

            config_name = config.__class__.__name__
            loader = _MODEL_LOADERS.get(config_name)

            if loader is None:
                raise ValueError(
                    "No conversion is registered for the model configuration %s "
                    "(supported configurations are: %s)"
                    % (config_name, ", ".join(sorted(_MODEL_LOADERS.keys())))
                )

            model_class = getattr(transformers, loader.architecture_name)
            if hasattr(loader, "get_model_class"):
                model_class = loader.get_model_class(config, model_class)
            tokenizer_class = transformers.AutoTokenizer

            extra_kwargs = {"config": config}
            if hasattr(loader, "get_model_kwargs"):
                extra_kwargs.update(loader.get_model_kwargs(config))

            kwargs = {
                "dtype": (
                    torch.float16
                    if self._load_as_float16
                    else getattr(config, "dtype", None)
                    or getattr(config, "torch_dtype", None)
                )
            }

            if self._revision:
                kwargs["revision"] = self._revision
            if self._low_cpu_mem_usage:
                kwargs["low_cpu_mem_usage"] = self._low_cpu_mem_usage
            if self._trust_remote_code:
                kwargs["trust_remote_code"] = self._trust_remote_code

            model = self.load_model(
                model_class, self._model_name_or_path, **kwargs, **extra_kwargs
            )

            tokenizer_kwargs = {}
            if self._trust_remote_code:
                tokenizer_kwargs["trust_remote_code"] = self._trust_remote_code

            tokenizer = self.load_tokenizer(
                tokenizer_class,
                self._model_name_or_path,
                revision=self._revision,
                **tokenizer_kwargs,
            )

            spec = loader(model, tokenizer)

            if self._activation_scales:
                activation_scales = torch.load(
                    self._activation_scales, map_location="cpu"
                )
                loader.smooth_activation(spec, activation_scales)

            if self._copy_files:
                for filename in self._copy_files:
                    spec.register_file(self.get_model_file(filename))

            return spec

    def load_model(self, model_class, model_name_or_path, **kwargs):
        return model_class.from_pretrained(model_name_or_path, **kwargs)

    def load_tokenizer(self, tokenizer_class, model_name_or_path, **kwargs):
        return tokenizer_class.from_pretrained(model_name_or_path, **kwargs)

    def get_model_file(self, filename):
        if os.path.isdir(self._model_name_or_path):
            path = os.path.join(self._model_name_or_path, filename)
        else:
            try:
                path = huggingface_hub.hf_hub_download(
                    repo_id=self._model_name_or_path,
                    filename=filename,
                    revision=self._revision,
                )
            except huggingface_hub.utils.EntryNotFoundError:
                path = None

        if path is None or not os.path.isfile(path):
            raise ValueError(
                "File %s does not exist in model %s"
                % (filename, self._model_name_or_path)
            )

        return path


class ModelLoader(abc.ABC):
    """Base class for loading Transformers models into a CTranslate2 model specification."""

    @property
    def architecture_name(self):
        return None

    @abc.abstractmethod
    def get_model_spec(self, model):
        raise NotImplementedError()

    def __call__(self, model, tokenizer):
        spec = self.get_model_spec(model)
        self.set_config(spec.config, model, tokenizer)
        spec.config.add_attribute("loader", type(self).__name__)

        tokens = self.get_vocabulary(model, tokenizer)
        self.set_vocabulary(spec, tokens)

        return spec

    def get_vocabulary(self, model, tokenizer):
        return [
            token
            for token, _ in sorted(
                tokenizer.get_vocab().items(), key=lambda item: item[1]
            )
        ]

    def set_vocabulary(self, spec, tokens):
        pass

    def set_config(self, config, model, tokenizer):
        pass

    def set_layer_norm(self, spec, module):
        spec.gamma = module.weight
        spec.beta = module.bias

    def set_linear(self, spec, module, quant_type=common_spec.Quantization.CT2):
        if quant_type == common_spec.Quantization.CT2:
            spec.weight = module.weight
        else:
            spec.weight = module.qweight
            spec.weight_scale = module.scales
            spec.weight_zero = module.qzeros

        if isinstance(module, transformers.Conv1D):
            spec.weight = spec.weight.transpose(0, 1)
        if hasattr(module, "bias") and module.bias is not None:
            spec.bias = module.bias

    def set_embeddings(self, spec, module):
        spec.weight = module.weight

    def set_moe_feed_forward(self, spec, module, quant_type, projections):
        if quant_type not in (
            common_spec.Quantization.CT2,
            common_spec.Quantization.AWQ_GEMM,
            common_spec.Quantization.AWQ_GEMV,
        ):
            raise ValueError("Unsupported MoE expert quantization format")
        router, experts = module.gate, module.experts
        stacked = hasattr(experts, "gate_up_proj")
        count = experts.gate_up_proj.shape[0] if stacked else len(experts)
        topk = getattr(module, "top_k", getattr(router, "top_k", None))
        normalize = getattr(
            module, "norm_topk_prob", getattr(router, "norm_topk_prob", True)
        )
        sparse = transformer_spec.MoEFeedForwardSpec(count, topk, normalize)
        sparse.layer_norm = spec.layer_norm
        if getattr(router, "bias", None) is not None:
            raise ValueError("Biased MoE routers are not supported")
        sparse.router.weight = router.weight
        if stacked:
            if quant_type != common_spec.Quantization.CT2:
                raise ValueError(
                    "Prequantized stacked expert tensors are not supported"
                )
            gate_up, down = experts.gate_up_proj, experts.down_proj
            if (
                gate_up.ndim != 3
                or down.ndim != 3
                or gate_up.shape[0] != down.shape[0]
                or gate_up.shape[1] != 2 * down.shape[2]
                or gate_up.shape[2] != down.shape[1]
            ):
                raise ValueError("Invalid stacked SwiGLU expert shapes")
            width = down.shape[2]
            for e, target in enumerate(sparse.experts):
                target.linear_0.weight = gate_up[e, :width]
                target.linear_0_noact.weight = gate_up[e, width:]
                target.linear_1.weight = down[e]
        else:
            for target, expert in zip(sparse.experts, experts):
                for target_name, source_name in zip(
                    ("linear_0", "linear_0_noact", "linear_1"), projections
                ):
                    projection = getattr(expert, source_name)
                    self.set_linear(
                        getattr(target, target_name),
                        projection,
                        quant_type=(
                            quant_type
                            if hasattr(projection, "qweight")
                            else common_spec.Quantization.CT2
                        ),
                    )
        if hasattr(module, "shared_expert"):
            sparse.shared_expert = transformer_spec.MoEExpertSpec()
            for target, source in zip(
                ("linear_0", "linear_0_noact", "linear_1"),
                ("gate_proj", "up_proj", "down_proj"),
            ):
                projection = getattr(module.shared_expert, source)
                self.set_linear(
                    getattr(sparse.shared_expert, target),
                    projection,
                    quant_type=(
                        quant_type
                        if hasattr(projection, "qweight")
                        else common_spec.Quantization.CT2
                    ),
                )
            sparse.shared_expert_gate = common_spec.LinearSpec()
            self.set_linear(sparse.shared_expert_gate, module.shared_expert_gate)
        return sparse

    def set_position_encodings(self, spec, module):
        spec.encodings = module.weight
        offset = getattr(module, "offset", 0)
        if offset > 0:
            spec.encodings = spec.encodings[offset:]

    def smooth_activation(self, spec, activation_scales):
        raise NotImplementedError(
            "No activation smoothing logic is defined for this model"
        )

    def get_rotary_params(self, config, default_rope_theta):
        rope_scaling = getattr(config, "rope_scaling", None)
        if rope_scaling:
            rope_type = rope_scaling.get("type") or rope_scaling.get("rope_type")

            if rope_type == "default":
                rotary_scaling_type = None
            else:
                rotary_scaling_type = _SUPPORTED_ROPE_SCALING.get(rope_type)
                if rotary_scaling_type is None:
                    raise NotImplementedError(
                        "RoPE scaling type '%s' is not yet implemented. "
                        "The following RoPE scaling types are currently supported: %s"
                        % (rope_type, ", ".join(_SUPPORTED_ROPE_SCALING.keys()))
                    )
            rotary_scaling_factor = rope_scaling.get("factor", 1)
            # Transformers 4.x keeps rope_theta at the top level of the config
            # (not inside rope_scaling), so fall back to it before the default.
            rope_theta = rope_scaling.get("rope_theta") or getattr(
                config, "rope_theta", default_rope_theta
            )
        else:
            rotary_scaling_type = None
            rotary_scaling_factor = 1
            rope_theta = getattr(config, "rope_theta", default_rope_theta)

        return rotary_scaling_type, rotary_scaling_factor, rope_theta


class Drama3Loader(ModelLoader):
    """Load Fish Speech checkpoints directly into a Drama3 model specification.

    The checkpoint has no Transformers AutoModel implementation. Reuse the
    ModelLoader specification and vocabulary flow with a local checkpoint path.
    """

    SOURCE_REVISION = "dd64a85cd82e9521f7202610ede97b367fc83946"
    FP8_POLICY = "experts_fp8_sensitive_float32"
    STANDARD_POLICY = "standard"
    ASSETS = (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "LICENSE",
        "README.md",
    )

    def __init__(self, quantization=None):
        self.quantization = quantization
        self.conversion_report = None

    def get_model_spec(self, model):
        spec, self.conversion_report = self.load_spec(
            model, quantization=self.quantization
        )
        return spec

    def get_vocabulary(self, model, tokenizer):
        # Drama3 registers the original tokenizer assets in load_spec.
        return []

    @staticmethod
    def unique_json(path):
        from ctranslate2.converters import drama3_weights as READERS

        return json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=READERS._unique_object,
        )

    @staticmethod
    def source_file(root, name):
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or "\\" in name
            or name in ("", ".", "..")
        ):
            raise ValueError("checkpoint asset must be a plain filename")
        path = root / name
        if (
            path.resolve().parent != root.resolve()
            or not path.is_file()
            or path.is_symlink()
        ):
            raise ValueError("missing or unsafe checkpoint asset: " + name)
        return path

    @classmethod
    def inspect_shards(cls, root):
        from ctranslate2.converters import drama3_weights as READERS

        root = Path(root)
        index = cls.unique_json(cls.source_file(root, "model.safetensors.index.json"))
        mapping = index.get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("checkpoint index needs a nonempty weight_map")
        readers, tensors = {}, {}
        for name, shard in mapping.items():
            if (
                not isinstance(name, str)
                or not isinstance(shard, str)
                or not re.fullmatch(r"model-\d+-of-\d+\.safetensors", shard)
            ):
                raise ValueError("invalid checkpoint index name/shard")
            if shard not in readers:
                readers[shard] = READERS.SafeTensorMatrixReader(
                    cls.source_file(root, shard)
                )
        actual_shards = {p.name for p in root.glob("*.safetensors")}
        if actual_shards != set(readers):
            raise ValueError("checkpoint index and actual shard set differ")
        for shard, reader in readers.items():
            for name, tensor in reader.tensors.items():
                if name in tensors or mapping.get(name) != shard:
                    raise ValueError(
                        "duplicate tensor or shard/index mismatch: " + name
                    )
                tensors[name] = {**tensor, "shard": shard}
        if set(tensors) != set(mapping):
            raise ValueError("checkpoint index names absent from shard headers")
        return readers, tensors

    @staticmethod
    def canonical_name(source):
        if source == "model.language_model.embed_tokens.weight":
            return "backbone/embeddings/weight"
        if source == "model.language_model.norm.weight":
            return "backbone/norm/weight"
        if source == "lm_head.weight":
            return "backbone/lm_head/weight"
        match = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.(.+)", source)
        if match:
            tail = re.sub(r"^mlp\.gate\.", "mlp.router.", match[2])
            tail = re.sub(r"\.experts\.(\d+)\.", r".experts_\1.", tail)
            return "backbone/layers_" + match[1] + "/" + tail.replace(".", "/")
        if source == "audio_decoder.codebook_embeddings.weight":
            return "tower/codebook_embeddings/weight"
        match = re.fullmatch(
            r"audio_decoder_mtp(_shared)?\.layers\.(\d+)\.(.+)", source
        )
        if match:
            tail = match[3].replace("attention.wo.", "attention.o_proj.")
            tail = tail.replace("feed_forward.w1.", "feed_forward.gate_proj.")
            tail = tail.replace("feed_forward.w3.", "feed_forward.up_proj.")
            tail = tail.replace("feed_forward.w2.", "feed_forward.down_proj.")
            kind = "shared_layers_" if match[1] else "residual_layers_"
            return "tower/" + kind + match[2] + "/" + tail.replace(".", "/")
        match = re.fullmatch(r"audio_decoder_mtp\.heads\.(\d+)\.weight", source)
        if match:
            return "tower/heads_" + match[1] + "/weight"
        raise ValueError("unmapped official checkpoint tensor: " + source)

    @classmethod
    def resolve_quantization(cls, policy, quantization=None):
        if policy not in (cls.FP8_POLICY, cls.STANDARD_POLICY):
            raise ValueError("unknown Drama3 quantization policy: " + repr(policy))
        quantization = quantization or "float32"
        if quantization not in ACCEPTED_MODEL_TYPES:
            raise ValueError("Invalid Drama3 quantization: " + repr(quantization))
        return quantization

    @staticmethod
    def routed_expert_matrix(target):
        return (
            re.fullmatch(
                r"backbone/layers_[0-9]+/mlp/experts_[0-9]+/(gate_proj|up_proj|down_proj)/weight",
                target,
            )
            is not None
        )

    @classmethod
    def build_plan(cls, tensors, config, quantization_policy=FP8_POLICY):
        cls.resolve_quantization(quantization_policy)
        audio = config["audio_decoder_config"]
        heads, kv_heads, head_dim = (
            audio["n_head"],
            audio["n_local_heads"],
            audio["head_dim"],
        )
        if (
            any(type(d) is not int or d <= 0 for d in (heads, kv_heads, head_dim))
            or heads % kv_heads
        ):
            raise ValueError("invalid tower attention dimensions")
        block_size = config["quantization_config"]["weight_block_size"]
        if (
            not isinstance(block_size, list)
            or len(block_size) != 2
            or any(type(d) is not int or d <= 0 for d in block_size)
        ):
            raise ValueError("invalid explicit FP8 block dimensions")
        if block_size != [128, 128] or config["quantization_config"].get(
            "quant_method"
        ) not in ("fp8", "bsgemm-moe"):
            raise ValueError(
                "lossless FP8 requires a supported quant_method and 128x128 blocks"
            )
        result, destinations, consumed_scales = [], set(), set()
        for source, tensor in sorted(tensors.items()):
            if source.endswith(".weight_scale_inv"):
                continue
            shape, dtype = tensor["shape"], tensor["dtype"]
            if not shape or any(d <= 0 for d in shape):
                raise ValueError("model tensors must have positive dimensions")
            target = cls.canonical_name(source)
            variants = [(target, None, tuple(shape))]
            if source.endswith(".attention.wqkv.weight") and source.startswith(
                "audio_decoder_mtp"
            ):
                if len(shape) != 2 or shape[0] != 2 * (heads + kv_heads) * head_dim:
                    raise ValueError("tower fused projection shape mismatch")
                if dtype not in ("BF16", "F16", "F32"):
                    raise ValueError("FP8 fused tower source slicing is unsupported")
                prefix = target[: -len("wqkv/weight")]
                variants = [
                    (
                        prefix + kind + "/weight",
                        kind,
                        (
                            (
                                2 * heads * head_dim
                                if kind == "q_proj"
                                else kv_heads * head_dim
                            ),
                            shape[1],
                        ),
                    )
                    for kind in ("q_proj", "k_proj", "v_proj")
                ]
            inverse_scale = None
            if dtype.startswith("F8_"):
                if len(shape) != 2:
                    raise ValueError("FP8 source must be an explicitly scaled matrix")
                inverse_scale = source + "_scale_inv"
                if inverse_scale not in tensors:
                    raise ValueError(
                        "FP8 matrix has no explicit inverse scale: " + source
                    )
                scale = tensors[inverse_scale]
                expected = tuple(
                    (size + block - 1) // block
                    for size, block in zip(shape, block_size)
                )
                if (
                    scale["dtype"] not in ("F32", "F16", "BF16")
                    or tuple(scale["shape"]) != expected
                ):
                    raise ValueError(
                        "invalid source FP8 inverse-scale shape/type: " + source
                    )
                consumed_scales.add(inverse_scale)
            elif source + "_scale_inv" in tensors:
                raise ValueError("inverse scale accompanies a non-FP8 matrix")
            for target, kind, output_shape in variants:
                matrix = len(output_shape) == 2
                if matrix and not target.endswith("/weight"):
                    raise ValueError("matrix target must use canonical /weight naming")
                if not matrix and (
                    len(output_shape) not in (1, 3) or dtype.startswith("F8_")
                ):
                    raise ValueError("unsupported non-matrix model tensor")
                fp8 = (
                    quantization_policy == cls.FP8_POLICY
                    and cls.routed_expert_matrix(target)
                )
                if fp8 and (
                    dtype not in ("F8_E4M3", "F8_E4M3FN") or scale["dtype"] != "F32"
                ):
                    raise ValueError(
                        "lossless FP8 experts require E4M3FN weights and F32 inverse scales"
                    )
                emitted = [target, target + "_scale_inv"] if fp8 else [target]
                if destinations.intersection(emitted):
                    raise ValueError("duplicate converted tensor target")
                destinations.update(emitted)
                result.append(
                    {
                        "source": source,
                        "shard": tensor["shard"],
                        "target": target,
                        "shape": list(output_shape),
                        "dtype": "fp8" if fp8 else "float32",
                        "inverse_scale": inverse_scale,
                        "scale_shard": (
                            tensors[inverse_scale]["shard"] if inverse_scale else None
                        ),
                        "tower_slice": kind,
                    }
                )
        if {
            name for name in tensors if name.endswith(".weight_scale_inv")
        } != consumed_scales:
            raise ValueError("orphan source inverse-scale tensors")
        return result

    @staticmethod
    def float_chunks(reader, name, chunk_elements=1048576):
        from ctranslate2.converters import drama3_weights as READERS

        if type(chunk_elements) is not int or chunk_elements <= 0:
            raise ValueError("chunk_elements must be positive")
        tensor = reader.tensors[name]
        if tensor["dtype"].startswith("F8_"):
            raise ValueError("unscaled FP8 raw tensor conversion is forbidden")
        raw = reader._map(name).reshape(-1)
        for start in range(0, len(raw), chunk_elements):
            values = READERS._float32(
                raw[start : start + chunk_elements], tensor["dtype"]
            )
            if not np.isfinite(values).all():
                raise ValueError("nonfinite source vector/convolution")
            yield np.ascontiguousarray(values, dtype=np.float32)

    @staticmethod
    def tower_matrix_chunks(reader, item, audio, chunk_rows):
        """Read a planned Q/G/K/V slice without decoding the full fused matrix."""
        from ctranslate2.converters import drama3_weights as weights

        raw = reader._map(item["source"])
        dim = audio["head_dim"]
        width, kv_width = audio["n_head"] * dim, audio["n_local_heads"] * dim
        for start in range(0, item["shape"][0], chunk_rows):
            rows = np.arange(start, min(start + chunk_rows, item["shape"][0]))
            kind = item["tower_slice"]
            if kind == "q_proj":
                within = rows % (2 * dim)
                rows = rows // (2 * dim) * dim + within % dim + (within >= dim) * width
            elif kind in ("k_proj", "v_proj"):
                rows += 2 * width + (kv_width if kind == "v_proj" else 0)
            else:
                raise ValueError("invalid tower attention projection")
            yield weights._float32(raw[rows], reader.tensors[item["source"]]["dtype"])

    @classmethod
    def load_model_tensors(cls, plan, readers, config, chunk_rows=128):
        """Preserve source FP8 experts and load other weights as float32."""
        audio = config["audio_decoder_config"]
        variables = {}
        for index, item in enumerate(plan):
            source = readers[item["shard"]]
            if item["dtype"] == "fp8":
                raw = source._map(item["source"])
                if np.any((raw & 0x7F) == 0x7F):
                    raise ValueError(
                        "nonfinite E4M3FN source weight: " + item["source"]
                    )
                scale = np.array(
                    readers[item["scale_shard"]]._map(item["inverse_scale"]), copy=True
                )
                if not np.isfinite(scale).all() or np.any(scale <= 0):
                    raise ValueError("FP8 inverse scales must be finite and positive")
                variables[item["target"]] = np.array(raw, copy=True).view(np.int8)
                variables[item["target"] + "_scale_inv"] = scale
                continue
            if item["tower_slice"]:
                chunks = cls.tower_matrix_chunks(source, item, audio, chunk_rows)
            elif len(item["shape"]) == 2:
                chunks = source.iter_matrix_rows(
                    item["source"],
                    chunk_rows=chunk_rows,
                    inverse_scale=item["inverse_scale"],
                    scale_reader=(
                        readers[item["scale_shard"]] if item["scale_shard"] else None
                    ),
                    block_size=config["quantization_config"]["weight_block_size"],
                )
            else:
                chunks = cls.float_chunks(source, item["source"])
            value = np.empty(item["shape"], dtype=np.float32)
            flat = value.reshape(-1)
            offset = 0
            for chunk in chunks:
                if not np.isfinite(chunk).all():
                    raise ValueError("nonfinite source matrix")
                flat[offset : offset + chunk.size] = chunk.reshape(-1)
                offset += chunk.size
            variables[item["target"]] = value
            if (index + 1) % 1000 == 0:
                print(f"Loaded {index + 1}/{len(plan)} model tensors", flush=True)
        return variables

    @classmethod
    def inspect_checkpoint(
        cls,
        source,
        chunk_rows=128,
        source_revision=SOURCE_REVISION,
        quantization_policy=FP8_POLICY,
        quantization=None,
    ):
        from ctranslate2.converters import drama3_codec as codec

        quantization = cls.resolve_quantization(quantization_policy, quantization)
        if quantization != "float32":
            quantization_policy = cls.STANDARD_POLICY
        if type(chunk_rows) is not int or chunk_rows < 1:
            raise ValueError("chunk_rows must be positive")
        source = Path(source)
        config = cls.unique_json(cls.source_file(source, "config.json"))
        if config.get("model_type") != "fish_omni":
            raise ValueError("expected official Fish Omni checkpoint")
        for name in cls.ASSETS:
            cls.source_file(source, name)
        cls.source_file(source, "codec.pth")
        readers, tensors = cls.inspect_shards(source)
        plan = cls.build_plan(tensors, config, quantization_policy)
        codec_plan = codec.conversion_plan(
            codec.state_schema(codec.load_checkpoint(source / "codec.pth"))
        )
        codec_count = len(codec_plan)
        codec_bytes = sum(math.prod(t["shape"]) * 4 for t in codec_plan)
        count = codec_count
        payload_bytes = loading_bytes = float32_bytes = codec_bytes
        for item in plan:
            elements = math.prod(item["shape"])
            float32_bytes += elements * 4
            count += 1
            if item["dtype"] == "fp8":
                size = elements + 4 * math.prod(tensors[item["inverse_scale"]]["shape"])
                count += 1
            elif len(item["shape"]) != 2 or quantization == "float32":
                size = elements * 4
            elif quantization.startswith("int8"):
                size = elements + item["shape"][0] * 4
                count += 1
            elif quantization == "int16":
                size = elements * 2 + 4
                count += 1
            else:
                size = elements * 2
            payload_bytes += size
            loading_bytes += size if item["dtype"] == "fp8" else elements * 4
        result = {
            "estimated_float32_loading_bytes": float32_bytes,
            "estimated_loading_bytes": loading_bytes,
            "quantization": quantization,
            "model_name": "Drama3Spec",
            "ct2_layout_version": 1,
            "source_revision": source_revision,
            "source_shards": len(readers),
            "source_tensor_count": len(tensors),
            "model_mapping_count": len(plan),
            "codec_parameter_count": codec_count,
            "variable_count": count,
            "estimated_payload_bytes": payload_bytes,
            "dry_run": True,
            "mappings": plan,
            "quantization_policy": quantization_policy,
            "matrix_counts": {
                dtype: sum(
                    len(item["shape"]) == 2 and item["dtype"] == dtype for item in plan
                )
                for dtype in ("fp8", "float32")
            },
        }
        if quantization_policy == cls.FP8_POLICY:
            result["fp8_format"] = "e4m3fn_block128"
        return config, readers, plan, codec_plan, result

    @classmethod
    def load_spec(
        cls,
        model_path,
        quantization=None,
        chunk_rows=128,
        source_revision=SOURCE_REVISION,
        quantization_policy=FP8_POLICY,
    ):
        """Load Drama3 weights into the standard model specification."""
        from ctranslate2.converters import drama3_codec as codec
        from ctranslate2.specs.drama3_spec import Drama3Spec

        model_path = Path(model_path)
        config, readers, plan, codec_plan, result = cls.inspect_checkpoint(
            model_path, chunk_rows, source_revision, quantization_policy, quantization
        )
        quantization = result["quantization"]
        state = codec.load_checkpoint(model_path / "codec.pth")
        codec_variables = codec.load_codec_tensors(
            state, plan=codec_plan, chunk_rows=min(chunk_rows, 32)
        )
        variables = cls.load_model_tensors(plan, readers, config, chunk_rows)
        variables.update(codec_variables)
        quantization_policy = result["quantization_policy"]
        for item in plan:
            if len(item["shape"]) == 2 and item["dtype"] != "fp8":
                variables[item["target"] + "_scale"] = OPTIONAL
        package_config = {
            "model_type": "drama3",
            "ct2_layout_version": 1,
            "source_config": config,
            "source_revision": source_revision,
            "activation_dtype": "float32",
            "matrix_dtype": "fp8_float32"
            if quantization_policy == cls.FP8_POLICY
            else quantization,
            "quantization_policy": quantization_policy,
        }
        if quantization_policy == cls.FP8_POLICY:
            package_config["fp8_format"] = "e4m3fn_block128"
        spec = Drama3Spec(variables, package_config)
        spec.register_file(model_path / "config.json", "source_config.json")
        for name in cls.ASSETS:
            spec.register_file(cls.source_file(model_path, name))
        return spec, dict(result, dry_run=False)


@register_loader("BartConfig")
class BartLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "BartForConditionalGeneration"

    def get_model_spec(self, model):
        spec = transformer_spec.TransformerSpec.from_config(
            (model.config.encoder_layers, model.config.decoder_layers),
            model.config.encoder_attention_heads,
            pre_norm=model.config.normalize_before,
            activation=_SUPPORTED_ACTIVATIONS[model.config.activation_function],
            layernorm_embedding=getattr(model.config, "normalize_embedding", True),
        )

        self.set_encoder(spec.encoder, model.model.encoder)
        self.set_decoder(spec.decoder, model.model.decoder)
        self.set_linear(spec.decoder.projection, model.lm_head)

        final_logits_bias = getattr(model, "final_logits_bias", None)
        if final_logits_bias is not None and final_logits_bias.nonzero().numel() != 0:
            spec.decoder.projection.bias = final_logits_bias.squeeze()

        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)
        if model.config.vocab_size < len(tokens):
            tokens = tokens[: model.config.vocab_size]
        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_source_vocabulary(tokens)
        spec.register_target_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token
        config.decoder_start_token = tokenizer.convert_ids_to_tokens(
            model.config.decoder_start_token_id
        )

    def set_encoder(self, spec, encoder):
        self.set_common_layers(spec, encoder)

        for layer_spec, layer in zip(spec.layer, encoder.layers):
            self.set_attention(
                layer_spec.self_attention,
                layer.self_attn,
                self_attention=True,
            )
            self.set_layer_norm(
                layer_spec.self_attention.layer_norm,
                layer.self_attn_layer_norm,
            )

            self.set_linear(layer_spec.ffn.linear_0, layer.fc1)
            self.set_linear(layer_spec.ffn.linear_1, layer.fc2)
            self.set_layer_norm(layer_spec.ffn.layer_norm, layer.final_layer_norm)

    def set_decoder(self, spec, decoder):
        self.set_common_layers(spec, decoder)

        for layer_spec, layer in zip(spec.layer, decoder.layers):
            self.set_attention(
                layer_spec.self_attention,
                layer.self_attn,
                self_attention=True,
            )
            self.set_layer_norm(
                layer_spec.self_attention.layer_norm,
                layer.self_attn_layer_norm,
            )

            if hasattr(layer, "encoder_attn"):
                self.set_attention(
                    layer_spec.attention,
                    layer.encoder_attn,
                    self_attention=False,
                )
                self.set_layer_norm(
                    layer_spec.attention.layer_norm,
                    layer.encoder_attn_layer_norm,
                )

            self.set_linear(layer_spec.ffn.linear_0, layer.fc1)
            self.set_linear(layer_spec.ffn.linear_1, layer.fc2)
            self.set_layer_norm(layer_spec.ffn.layer_norm, layer.final_layer_norm)

    def set_attention(self, spec, attention, self_attention=False):
        split_layers = [common_spec.LinearSpec() for _ in range(3)]
        self.set_linear(split_layers[0], attention.q_proj)
        self.set_linear(split_layers[1], attention.k_proj)
        self.set_linear(split_layers[2], attention.v_proj)

        if self_attention:
            utils.fuse_linear(spec.linear[0], split_layers)
        else:
            utils.fuse_linear(spec.linear[0], split_layers[:1])
            utils.fuse_linear(spec.linear[1], split_layers[1:])

        self.set_linear(spec.linear[-1], attention.out_proj)

    def set_common_layers(self, spec, module):
        import math

        if not hasattr(module, "embed_scale"):
            embed_scale = (
                math.sqrt(module.config.d_model)
                if module.config.scale_embedding
                else 1.0
            )
        else:
            embed_scale = module.embed_scale
        spec.scale_embeddings = embed_scale
        self.set_position_encodings(spec.position_encodings, module.embed_positions)
        self.set_embeddings(
            (
                spec.embeddings[0]
                if isinstance(spec.embeddings, list)
                else spec.embeddings
            ),
            module.embed_tokens,
        )

        if hasattr(module, "layer_norm"):
            self.set_layer_norm(spec.layer_norm, module.layer_norm)
        if hasattr(module, "layernorm_embedding"):
            self.set_layer_norm(spec.layernorm_embedding, module.layernorm_embedding)


@register_loader("MarianConfig")
class MarianMTLoader(BartLoader):
    @property
    def architecture_name(self):
        return "MarianMTModel"

    def get_model_spec(self, model):
        model.config.normalize_before = False
        model.config.normalize_embedding = False
        spec = super().get_model_spec(model)
        self._remove_pad_weights(spec)
        return spec

    def set_config(self, config, model, tokenizer):
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token

        # The decoder start token can be any token because the decoder always starts
        # from a zero embedding.
        config.decoder_start_token = tokenizer.eos_token

    def set_decoder(self, spec, decoder):
        spec.start_from_zero_embedding = True
        super().set_decoder(spec, decoder)

    def get_vocabulary(self, model, tokenizer):
        # The <pad> token is added by Transformers to start the decoder from a zero embedding,
        # but we already have a dedicated option "start_from_zero_embedding". We remove this token
        # to match the original Marian vocabulary and prevent this token from being generated.
        tokens = super().get_vocabulary(model, tokenizer)
        if tokens[-1] == "<pad>":
            tokens.pop()
        return tokens

    def _remove_pad_weights(self, spec):
        vocab_specs = [
            spec.encoder.embeddings[0],
            spec.decoder.embeddings,
            spec.decoder.projection,
        ]

        # Weights may be shared so we check against the expected size to prevent
        # updating the same weight multiple times.
        new_vocab_size = vocab_specs[0].weight.shape[0] - 1

        for vocab_spec in vocab_specs:
            if vocab_spec.weight.shape[0] == new_vocab_size + 1:
                vocab_spec.weight = vocab_spec.weight[:-1]
            if (
                isinstance(vocab_spec, common_spec.LinearSpec)
                and vocab_spec.has_bias()
                and vocab_spec.bias.shape[0] == new_vocab_size + 1
            ):
                vocab_spec.bias = vocab_spec.bias[:-1]


@register_loader("M2M100Config")
class M2M100Loader(BartLoader):
    @property
    def architecture_name(self):
        return "M2M100ForConditionalGeneration"

    def get_model_spec(self, model):
        model.config.normalize_before = True
        model.config.normalize_embedding = False
        return super().get_model_spec(model)

    def set_position_encodings(self, spec, module):
        spec.encodings = module.weights[module.offset :]

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        # Workaround for issue https://github.com/OpenNMT/CTranslate2/issues/1039.
        if tokens[-1] == tokenizer.unk_token:
            tokens.insert(tokenizer.unk_token_id, tokens.pop())

        for token in tokenizer.special_tokens_map.get("additional_special_tokens", []):
            if token not in tokens:
                tokens.append(token)

        num_madeup_words = getattr(
            tokenizer, "num_madeup_words", model.config.vocab_size - len(tokens)
        )
        if num_madeup_words > 0:
            tokens += ["madeupword%d" % i for i in range(num_madeup_words)]

        return tokens


@register_loader("MBartConfig")
class MBartLoader(BartLoader):
    @property
    def architecture_name(self):
        return "MBartForConditionalGeneration"

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token

        # MBart-25 passes the language code as the decoder start token.
        if getattr(model.config, "tokenizer_class", None) in ("MBartTokenizer", None):
            config.decoder_start_token = None
        else:
            config.decoder_start_token = tokenizer.eos_token


@register_loader("PegasusConfig")
class PegasusLoader(BartLoader):
    @property
    def architecture_name(self):
        return "PegasusForConditionalGeneration"

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.pad_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token
        config.decoder_start_token = tokenizer.pad_token


@register_loader("OPTConfig")
class OPTLoader(BartLoader):
    @property
    def architecture_name(self):
        return "OPTForCausalLM"

    def get_model_spec(self, model):
        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            model.config.num_hidden_layers,
            model.config.num_attention_heads,
            pre_norm=model.config.do_layer_norm_before,
            activation=_SUPPORTED_ACTIVATIONS[model.config.activation_function],
            project_in_out=model.config.word_embed_proj_dim != model.config.hidden_size,
        )

        self.set_decoder(spec.decoder, model.model.decoder)
        self.set_linear(spec.decoder.projection, model.lm_head)
        return spec

    def smooth_activation(self, spec, activation_scales):
        for i, layer in enumerate(spec.decoder.layer):
            layer_scope = "model.decoder.layers.%d" % i

            utils.smooth_activation(
                layer.self_attention.layer_norm,
                layer.self_attention.linear[0],
                activation_scales["%s.self_attn.q_proj" % layer_scope],
            )

            utils.smooth_activation(
                layer.ffn.layer_norm,
                layer.ffn.linear_0,
                activation_scales["%s.fc1" % layer_scope],
            )

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token

    def set_decoder(self, spec, decoder):
        super().set_decoder(spec, decoder)

        if decoder.project_in is not None:
            self.set_linear(spec.project_in, decoder.project_in)
        if decoder.project_out is not None:
            self.set_linear(spec.project_out, decoder.project_out)
        if decoder.final_layer_norm is not None:
            self.set_layer_norm(spec.layer_norm, decoder.final_layer_norm)

    def set_common_layers(self, spec, module):
        spec.scale_embeddings = False
        self.set_position_encodings(spec.position_encodings, module.embed_positions)
        self.set_embeddings(spec.embeddings, module.embed_tokens)

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        i = 0
        while len(tokens) % 8 != 0:
            symbol = "madeupword{:04d}".format(i)
            if symbol not in tokens:
                tokens.append(symbol)
            i += 1

        return tokens


@register_loader("GPTBigCodeConfig")
class GPTBigCodeMHALoader(ModelLoader):
    @property
    def architecture_name(self):
        return "GPTBigCodeForCausalLM"

    def get_model_spec(self, model):
        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            model.config.n_layer,
            model.config.n_head,
            pre_norm=True,
            activation=_SUPPORTED_ACTIVATIONS[model.config.activation_function],
            multi_query_attention=True,
        )

        self.set_decoder(spec.decoder, model.transformer)
        self.set_linear(spec.decoder.projection, model.lm_head)
        return spec

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)

        return tokens

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token

    def set_decoder(self, spec, module):
        spec.scale_embeddings = False
        self.set_embeddings(spec.embeddings, module.wte)
        self.set_position_encodings(spec.position_encodings, module.wpe)
        self.set_layer_norm(spec.layer_norm, module.ln_f)

        for layer_spec, layer in zip(spec.layer, module.h):
            self.set_layer_norm(layer_spec.self_attention.layer_norm, layer.ln_1)
            self.set_linear(layer_spec.self_attention.linear[0], layer.attn.c_attn)
            self.set_linear(layer_spec.self_attention.linear[1], layer.attn.c_proj)
            self.set_layer_norm(layer_spec.ffn.layer_norm, layer.ln_2)
            self.set_linear(layer_spec.ffn.linear_0, layer.mlp.c_fc)
            self.set_linear(layer_spec.ffn.linear_1, layer.mlp.c_proj)


@register_loader("GPT2Config")
class GPT2Loader(ModelLoader):
    @property
    def architecture_name(self):
        return "GPT2LMHeadModel"

    def get_model_spec(self, model):
        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            model.config.n_layer,
            model.config.n_head,
            pre_norm=True,
            activation=_SUPPORTED_ACTIVATIONS[model.config.activation_function],
        )

        self.set_decoder(spec.decoder, model.transformer)
        self.set_linear(spec.decoder.projection, model.lm_head)
        return spec

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token

    def set_decoder(self, spec, module):
        spec.scale_embeddings = False
        self.set_embeddings(spec.embeddings, module.wte)
        self.set_position_encodings(spec.position_encodings, module.wpe)
        self.set_layer_norm(spec.layer_norm, module.ln_f)

        for layer_spec, layer in zip(spec.layer, module.h):
            self.set_layer_norm(layer_spec.self_attention.layer_norm, layer.ln_1)
            self.set_linear(layer_spec.self_attention.linear[0], layer.attn.c_attn)
            self.set_linear(layer_spec.self_attention.linear[1], layer.attn.c_proj)
            self.set_layer_norm(layer_spec.ffn.layer_norm, layer.ln_2)
            self.set_linear(layer_spec.ffn.linear_0, layer.mlp.c_fc)
            self.set_linear(layer_spec.ffn.linear_1, layer.mlp.c_proj)


@register_loader("GPTJConfig")
class GPTJLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "GPTJForCausalLM"

    def get_model_spec(self, model):
        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            model.config.n_layer,
            model.config.n_head,
            pre_norm=True,
            activation=_SUPPORTED_ACTIVATIONS[model.config.activation_function],
            rotary_dim=model.config.rotary_dim,
            rotary_interleave=False,
            parallel_residual=True,
            shared_layer_norm=True,
        )

        self.set_decoder(
            spec.decoder,
            model.transformer,
            model.config.rotary_dim,
            model.config.n_head,
        )
        self.set_linear(spec.decoder.projection, model.lm_head)
        return spec

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token

    def set_decoder(self, spec, module, rotary_dim, num_heads):
        spec.scale_embeddings = False
        self.set_embeddings(spec.embeddings, module.wte)
        self.set_layer_norm(spec.layer_norm, module.ln_f)

        for layer_spec, layer in zip(spec.layer, module.h):
            self.set_layer_norm(layer_spec.shared_layer_norm, layer.ln_1)

            qw = layer.attn.q_proj.weight
            kw = layer.attn.k_proj.weight
            vw = layer.attn.v_proj.weight

            qw = utils.permute_for_sliced_rotary(qw, num_heads, rotary_dim)
            kw = utils.permute_for_sliced_rotary(kw, num_heads, rotary_dim)

            layer_spec.self_attention.linear[0].weight = torch.cat((qw, kw, vw))
            self.set_linear(layer_spec.self_attention.linear[1], layer.attn.out_proj)

            self.set_linear(layer_spec.ffn.linear_0, layer.mlp.fc_in)
            self.set_linear(layer_spec.ffn.linear_1, layer.mlp.fc_out)


@register_loader("CodeGenConfig")
class CodeGenLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "CodeGenForCausalLM"

    def get_model_spec(self, model):
        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            model.config.n_layer,
            model.config.n_head,
            pre_norm=True,
            activation=_SUPPORTED_ACTIVATIONS[model.config.activation_function],
            rotary_dim=model.config.rotary_dim,
            rotary_interleave=False,
            parallel_residual=True,
            shared_layer_norm=True,
        )

        mp_num = 4
        if hasattr(model.config, "head_dim") and model.config.head_dim in [128, 256]:
            # models forked from "Salesforce/codegen2-1B" and "Salesforce/codegen2-3_7B"
            # use a special setting of mp_num=8, all other using 4
            # these model.config's use a special setting of head_dim
            mp_num = 8

        self.set_decoder(
            spec.decoder,
            model.transformer,
            model.config.rotary_dim,
            model.config.n_head,
            model.config.n_embd,
            mp_num=mp_num,
        )
        self.set_linear(spec.decoder.projection, model.lm_head)
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            # fix for additional vocab, see GPTNeoX Converter
            tokens.append("<extra_id_%d>" % i)

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token

    def set_decoder(self, spec, module, rotary_dim, num_heads, embed_dim, mp_num):
        spec.scale_embeddings = False
        self.set_embeddings(spec.embeddings, module.wte)
        self.set_layer_norm(spec.layer_norm, module.ln_f)

        base_permutation = np.arange(0, mp_num * 3).reshape(-1, 3).T.flatten().tolist()
        local_dim = embed_dim // mp_num
        permutation = torch.cat(
            [torch.arange(i * local_dim, (i + 1) * local_dim) for i in base_permutation]
        )

        for layer_spec, layer in zip(spec.layer, module.h):
            self.set_layer_norm(layer_spec.shared_layer_norm, layer.ln_1)
            # [start convert CodeGen to GPT-J format]
            # see https://github.com/fauxpilot/fauxpilot/blob/fb4073a9078dd001ebeb7dfefb8cb2ecc8a88f4b/converter/codegen_gptj_convert.py # noqa
            qkv_proj = layer.attn.qkv_proj.weight

            # GPT-J and CodeGen slice up the qkv projection slightly differently.
            # the following permutation brings Codegen 'qkv_proj'
            # in GPT-J order of qw, vw, kw
            # we permute the *rows* here because the computation is xA.T
            new_qkv_proj = qkv_proj[permutation, :]
            # the name QKV is misleading here; they are actually stored in QVK
            qw, vw, kw = new_qkv_proj.chunk(3, dim=0)
            # [end convert CodeGen to GPT-J.]

            qw = utils.permute_for_sliced_rotary(qw, num_heads, rotary_dim)
            kw = utils.permute_for_sliced_rotary(kw, num_heads, rotary_dim)

            layer_spec.self_attention.linear[0].weight = torch.cat((qw, kw, vw))
            self.set_linear(layer_spec.self_attention.linear[1], layer.attn.out_proj)

            self.set_linear(layer_spec.ffn.linear_0, layer.mlp.fc_in)
            self.set_linear(layer_spec.ffn.linear_1, layer.mlp.fc_out)


@register_loader("GPTNeoXConfig")
class GPTNeoXLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "GPTNeoXForCausalLM"

    def get_model_spec(self, model):
        rotary_pct = getattr(model.config, "rotary_pct", None)
        if rotary_pct is None:
            rotary_pct = model.config.rope_parameters["partial_rotary_factor"]

        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            model.config.num_hidden_layers,
            model.config.num_attention_heads,
            pre_norm=True,
            activation=_SUPPORTED_ACTIVATIONS[model.config.hidden_act],
            rotary_dim=int(
                rotary_pct
                * (model.config.hidden_size // model.config.num_attention_heads)
            ),
            rotary_interleave=False,
            parallel_residual=model.config.use_parallel_residual,
            shared_layer_norm=False,
        )

        self.set_decoder(spec.decoder, model.gpt_neox, model.config.num_attention_heads)
        self.set_linear(
            spec.decoder.projection,
            model.embed_out if hasattr(model, "embed_out") else model.lm_head,
        )
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token

    def set_decoder(self, spec, module, num_heads):
        spec.scale_embeddings = False
        self.set_embeddings(spec.embeddings, module.embed_in)
        self.set_layer_norm(spec.layer_norm, module.final_layer_norm)

        for layer_spec, layer in zip(spec.layer, module.layers):
            if hasattr(layer_spec, "input_layer_norm"):  # Use parallel residual.
                self.set_layer_norm(layer_spec.input_layer_norm, layer.input_layernorm)
                self.set_layer_norm(
                    layer_spec.post_attention_layer_norm, layer.post_attention_layernorm
                )
            else:
                self.set_layer_norm(
                    layer_spec.self_attention.layer_norm, layer.input_layernorm
                )
                self.set_layer_norm(
                    layer_spec.ffn.layer_norm, layer.post_attention_layernorm
                )

            qkv_w = layer.attention.query_key_value.weight
            qkv_b = layer.attention.query_key_value.bias

            qkv_w = (
                qkv_w.reshape(num_heads, 3, -1, qkv_w.shape[-1])
                .swapaxes(0, 1)
                .reshape(-1, qkv_w.shape[-1])
            )
            qkv_b = qkv_b.reshape(num_heads, 3, -1).swapaxes(0, 1).reshape(-1)

            layer_spec.self_attention.linear[0].weight = qkv_w
            layer_spec.self_attention.linear[0].bias = qkv_b

            self.set_linear(layer_spec.self_attention.linear[1], layer.attention.dense)

            self.set_linear(layer_spec.ffn.linear_0, layer.mlp.dense_h_to_4h)
            self.set_linear(layer_spec.ffn.linear_1, layer.mlp.dense_4h_to_h)


@register_loader("WhisperConfig")
class WhisperLoader(BartLoader):
    @property
    def architecture_name(self):
        return "WhisperForConditionalGeneration"

    def get_model_spec(self, model):
        spec = whisper_spec.WhisperSpec(
            model.config.encoder_layers,
            model.config.encoder_attention_heads,
            model.config.decoder_layers,
            model.config.decoder_attention_heads,
        )

        self.set_encoder(spec.encoder, model.model.encoder)
        self.set_decoder(spec.decoder, model.model.decoder)
        self.set_linear(spec.decoder.projection, model.proj_out)

        return spec

    def _get_lang_ids_from_tokenizer(self, tokenizer):
        non_lang_special_tokens = [
            "<|endoftext|>",
            "<|startoftranscript|>",
            "<|translate|>",
            "<|transcribe|>",
            "<|startoflm|>",
            "<|startofprev|>",
            "<|nocaptions|>",
            "<|notimestamps|>",
        ]

        additional_tokens = getattr(tokenizer, "additional_special_tokens", [])
        if not additional_tokens:
            return []

        return [
            tokenizer.convert_tokens_to_ids(token)
            for token in additional_tokens
            if token not in non_lang_special_tokens
        ]

    def set_config(self, config, model, tokenizer):
        gen_config = getattr(model, "generation_config", None)

        if gen_config is not None:
            config.suppress_ids = gen_config.suppress_tokens
            config.suppress_ids_begin = gen_config.begin_suppress_tokens
            if hasattr(gen_config, "alignment_heads"):
                config.alignment_heads = gen_config.alignment_heads
            if hasattr(gen_config, "lang_to_id"):
                config.lang_ids = sorted(gen_config.lang_to_id.values())
        else:
            config.suppress_ids = model.config.suppress_tokens
            config.suppress_ids_begin = model.config.begin_suppress_tokens
            config.alignment_heads = _WHISPER_ALIGNMENT_HEADS.get(model.name_or_path)

        if getattr(config, "lang_ids", None) is None:
            config.lang_ids = self._get_lang_ids_from_tokenizer(tokenizer)

        if config.alignment_heads is None:
            # Use the last half layers for alignment by default.
            num_layers = model.config.decoder_layers
            num_heads = model.config.decoder_attention_heads
            config.alignment_heads = list(
                itertools.product(
                    range(num_layers // 2, num_layers),
                    range(num_heads),
                )
            )

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        # Add timestamp tokens.
        tokens.extend(
            "<|%.2f|>" % (i * 0.02)
            for i in range(model.config.vocab_size - len(tokens))
        )

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_encoder(self, spec, encoder):
        self.set_conv1d(spec.conv1, encoder.conv1)
        self.set_conv1d(spec.conv2, encoder.conv2)
        super().set_encoder(spec, encoder)

    def set_decoder(self, spec, decoder):
        self.set_embeddings(spec.embeddings, decoder.embed_tokens)
        super().set_decoder(spec, decoder)

    def set_common_layers(self, spec, module):
        self.set_position_encodings(spec.position_encodings, module.embed_positions)
        self.set_layer_norm(spec.layer_norm, module.layer_norm)

    def set_conv1d(self, spec, module):
        spec.weight = module.weight
        spec.bias = module.bias


@register_loader("Wav2Vec2Config")
class Wav2Vec2Loader(BartLoader):
    @property
    def architecture_name(self):
        return "Wav2Vec2ForCTC"

    def get_model_spec(self, model):
        return_hidden = getattr(model.wav2vec2.config, "return_hidden", False)
        spec = wav2vec2_spec.Wav2Vec2Spec(
            model.wav2vec2.config.num_feat_extract_layers,
            model.wav2vec2.encoder.config.num_hidden_layers,
            model.wav2vec2.encoder.config.num_attention_heads,
            model.lm_head.weight.shape[0],
            return_hidden,
        )

        # layer component name matching (no duplications saving)
        for layer in model.wav2vec2.encoder.layers:
            layer.self_attn = layer.attention
            layer.self_attn_layer_norm = layer.layer_norm
            layer.activation_fn = layer.feed_forward.intermediate_act_fn
            layer.fc1 = layer.feed_forward.intermediate_dense
            layer.fc2 = layer.feed_forward.output_dense

        self.set_encoder(spec.encoder, model, model.wav2vec2.config)
        return spec

    def set_config(self, config, model, tokenizer):
        return

    def get_vocabulary(self, model, tokenizer):
        return tokenizer.get_vocab()

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_feature_extractor(self, spec, feature_extractor):
        spec.feat_layer0.conv.weight = feature_extractor.conv_layers[0].conv.weight
        spec.feat_layer0.conv.bias = feature_extractor.conv_layers[0].conv.bias
        self.set_layer_norm(
            spec.feat_layer0.layer_norm, feature_extractor.conv_layers[0].layer_norm
        )
        for spec_layer, module_layer in zip(
            spec.feat_layer, feature_extractor.conv_layers[1:]
        ):
            spec_layer.conv.weight = module_layer.conv.weight
            spec_layer.conv.bias = module_layer.conv.bias
            self.set_layer_norm(spec_layer.layer_norm, module_layer.layer_norm)

    def set_feature_projection(self, spec, feature_projection):
        self.set_layer_norm(spec.fp_layer_norm, feature_projection.layer_norm)
        self.set_linear(spec.fp_projection, feature_projection.projection)

    def set_pos_conv_embed(self, spec, encoder, config):
        # forcing parameters to be set because some transformers version initializes garbage numbers
        # conv parameters are float16 so force float32 for the loading
        encoder.pos_conv_embed.conv.weight.data = (
            encoder.pos_conv_embed.conv.weight.data.float()
        )
        encoder.pos_conv_embed.conv.bias.data = encoder.pos_conv_embed.conv.bias.float()
        for param in encoder.pos_conv_embed.parameters():
            param.data = param.data.float()
        encoder.pos_conv_embed(torch.randn((1, 1, config.hidden_size)))
        spec.pos_conv_embed.conv.weight = encoder.pos_conv_embed.conv.weight
        spec.pos_conv_embed.conv.bias = encoder.pos_conv_embed.conv.bias

    def set_encoder(self, spec, model, config):
        self.set_feature_extractor(spec, model.wav2vec2.feature_extractor)
        self.set_feature_projection(spec, model.wav2vec2.feature_projection)
        self.set_pos_conv_embed(spec, model.wav2vec2.encoder, config)
        super().set_encoder(spec, model.wav2vec2.encoder)
        return_hidden = getattr(model.wav2vec2.config, "return_hidden", False)
        if not return_hidden:
            self.set_linear(spec.lm_head, model.lm_head)

    def set_common_layers(self, spec, module):
        self.set_layer_norm(spec.layer_norm, module.layer_norm)


@register_loader("Wav2Vec2BertConfig")
class Wav2Vec2BertLoader(BartLoader):
    @property
    def architecture_name(self):
        return "Wav2Vec2BertForCTC"

    def get_model_spec(self, model):
        return_hidden = getattr(model.wav2vec2_bert.config, "return_hidden", False)
        spec = wav2vec2bert_spec.Wav2Vec2BertSpec(
            model.wav2vec2_bert.config.num_adapter_layers,
            model.wav2vec2_bert.config.num_hidden_layers,
            model.lm_head.weight.shape[0],
            return_hidden,
        )
        self.set_encoder(spec.encoder, model)
        return spec

    def set_config(self, config, model, tokenizer):
        return

    def get_vocabulary(self, model, tokenizer):
        return tokenizer.get_vocab()

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_feature_projection(self, spec, feature_projection):
        self.set_layer_norm(spec.fp_layer_norm, feature_projection.layer_norm)
        self.set_linear(spec.fp_projection, feature_projection.projection)

    def set_attention(
        self, spec, attention, left_max_position=None, right_max_position=None
    ):
        split_layers = [common_spec.LinearSpec() for _ in range(3)]
        self.set_linear(split_layers[0], attention.linear_q)
        self.set_linear(split_layers[1], attention.linear_k)
        self.set_linear(split_layers[2], attention.linear_v)
        utils.fuse_linear(spec.linear[0], split_layers)
        self.set_linear(spec.linear[-1], attention.linear_out)
        if left_max_position or right_max_position:
            spec.relative_asymmetric_position_keys = attention.distance_embedding.weight
            spec.relative_left_max_position = np.dtype("int32").type(left_max_position)
            spec.relative_right_max_position = np.dtype("int32").type(
                right_max_position
            )

    def set_wav2vec2bert_encoder(
        self, spec_layers, layers, left_max_position, right_max_position
    ):
        for slayer, layer in zip(spec_layers, layers):
            self.set_layer_norm(slayer.enc_ffn1_layer_norm, layer.ffn1_layer_norm)
            self.set_linear(slayer.enc_ffn1.linear_0, layer.ffn1.intermediate_dense)
            self.set_linear(slayer.enc_ffn1.linear_1, layer.ffn1.output_dense)
            self.set_attention(
                slayer.enc_attn, layer.self_attn, left_max_position, right_max_position
            )
            self.set_layer_norm(slayer.enc_attn_layer_norm, layer.self_attn_layer_norm)
            self.set_layer_norm(
                slayer.enc_conv_layer_norm, layer.conv_module.layer_norm
            )
            self.set_conv1d(
                slayer.enc_conv_pointwise_conv1, layer.conv_module.pointwise_conv1
            )
            self.set_conv1d(
                slayer.enc_conv_depthwise_conv, layer.conv_module.depthwise_conv
            )
            self.set_layer_norm(
                slayer.enc_conv_depthwise_layer_norm,
                layer.conv_module.depthwise_layer_norm,
            )
            self.set_conv1d(
                slayer.enc_conv_pointwise_conv2, layer.conv_module.pointwise_conv2
            )
            self.set_layer_norm(slayer.enc_ffn2_layer_norm, layer.ffn2_layer_norm)
            self.set_linear(slayer.enc_ffn2.linear_0, layer.ffn2.intermediate_dense)
            self.set_linear(slayer.enc_ffn2.linear_1, layer.ffn2.output_dense)
            self.set_layer_norm(slayer.enc_final_layer_norm, layer.final_layer_norm)

    def set_wav2vec2bert_adapter(self, spec_layers, layers):
        for slayer, layer in zip(spec_layers, layers):
            self.set_layer_norm(
                slayer.adpt_residual_layer_norm, layer.residual_layer_norm
            )
            self.set_conv1d(slayer.adpt_residual_conv, layer.residual_conv)
            self.set_layer_norm(slayer.adpt_attn_layer_norm, layer.self_attn_layer_norm)
            self.set_conv1d(slayer.adpt_attn_conv, layer.self_attn_conv)
            self.set_attention(slayer.adpt_attn_layer, layer.self_attn)
            self.set_layer_norm(slayer.adpt_ffn_layer_norm, layer.ffn_layer_norm)
            self.set_linear(slayer.adpt_ffn.linear_0, layer.ffn.intermediate_dense)
            self.set_linear(slayer.adpt_ffn.linear_1, layer.ffn.output_dense)

    def set_encoder(self, spec, model):
        self.set_feature_projection(spec, model.wav2vec2_bert.feature_projection)
        self.set_wav2vec2bert_encoder(
            spec.encoder_layers,
            model.wav2vec2_bert.encoder.layers,
            model.wav2vec2_bert.config.left_max_position_embeddings,
            model.wav2vec2_bert.config.right_max_position_embeddings,
        )
        self.set_wav2vec2bert_adapter(
            spec.adapter_layers, model.wav2vec2_bert.adapter.layers
        )
        return_hidden = getattr(model.wav2vec2_bert.config, "return_hidden", False)
        if not return_hidden:
            self.set_linear(spec.lm_head, model.lm_head)

    def set_conv1d(self, spec, module):
        spec.weight = module.weight
        if module.bias is not None:
            spec.bias = module.bias

    def set_layer_norm(self, spec, module):
        spec.gamma = module.weight
        if module.bias is not None:
            spec.beta = module.bias


@register_loader("T5Config")
class T5Loader(ModelLoader):
    @property
    def architecture_name(self):
        return "T5ForConditionalGeneration"

    def get_model_spec(self, model):
        spec = transformer_spec.TransformerSpec.from_config(
            (model.config.num_layers, model.config.num_decoder_layers),
            model.config.num_heads,
            pre_norm=True,
            activation=_SUPPORTED_ACTIVATIONS[model.config.dense_act_fn],
            ffn_glu=model.config.is_gated_act,
            relative_attention_bias=True,
            rms_norm=True,
        )

        self.set_stack(spec.encoder, model.encoder)
        self.set_stack(spec.decoder, model.decoder, is_decoder=True)
        self.set_linear(spec.decoder.projection, model.lm_head)

        if self._scale_decoder_outputs(model.config):
            spec.decoder.scale_outputs = model.config.d_model**-0.5

        return spec

    def _scale_decoder_outputs(self, config):
        # Transformers 4 rescales when the word embeddings are tied. Transformers 5
        # always sets tie_word_embeddings=True and decides with scale_decoder_outputs.
        return getattr(config, "scale_decoder_outputs", config.tie_word_embeddings)

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_source_vocabulary(tokens)
        spec.register_target_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.pad_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token
        if hasattr(model.config, "decoder_start_token_id"):
            config.decoder_start_token = tokenizer.convert_ids_to_tokens(
                model.config.decoder_start_token_id
            )
        else:
            config.decoder_start_token = tokenizer.pad_token

    def set_stack(self, spec, module, is_decoder=False):
        self.set_layer_norm(spec.layer_norm, module.final_layer_norm)
        self.set_embeddings(
            (
                spec.embeddings[0]
                if isinstance(spec.embeddings, list)
                else spec.embeddings
            ),
            module.embed_tokens,
        )

        spec.scale_embeddings = False

        for i, (layer_spec, block) in enumerate(zip(spec.layer, module.block)):
            self.set_self_attention(layer_spec.self_attention, block.layer[0])

            if i > 0:
                # Reuse relative attention bias from the first layer.
                first_self_attention = spec.layer[0].self_attention
                layer_spec.self_attention.relative_attention_bias = (
                    first_self_attention.relative_attention_bias
                )
                layer_spec.self_attention.relative_attention_max_distance = (
                    first_self_attention.relative_attention_max_distance
                )

            if is_decoder:
                self.set_cross_attention(layer_spec.attention, block.layer[1])

            self.set_ffn(layer_spec.ffn, block.layer[-1])

    def set_ffn(self, spec, module):
        if hasattr(spec, "linear_0_noact"):
            self.set_linear(spec.linear_0, module.DenseReluDense.wi_0)
            self.set_linear(spec.linear_0_noact, module.DenseReluDense.wi_1)
        else:
            self.set_linear(spec.linear_0, module.DenseReluDense.wi)

        self.set_linear(spec.linear_1, module.DenseReluDense.wo)
        self.set_layer_norm(spec.layer_norm, module.layer_norm)

    def set_self_attention(self, spec, module):
        self.set_attention(spec, module.SelfAttention, self_attention=True)
        self.set_layer_norm(spec.layer_norm, module.layer_norm)

    def set_cross_attention(self, spec, module):
        self.set_attention(spec, module.EncDecAttention)
        self.set_layer_norm(spec.layer_norm, module.layer_norm)

    def set_attention(self, spec, attention, self_attention=False):
        spec.queries_scale = 1.0

        split_layers = [common_spec.LinearSpec() for _ in range(3)]
        self.set_linear(split_layers[0], attention.q)
        self.set_linear(split_layers[1], attention.k)
        self.set_linear(split_layers[2], attention.v)

        if self_attention:
            utils.fuse_linear(spec.linear[0], split_layers)
        else:
            utils.fuse_linear(spec.linear[0], split_layers[:1])
            utils.fuse_linear(spec.linear[1], split_layers[1:])

        self.set_linear(spec.linear[-1], attention.o)

        if attention.has_relative_attention_bias:
            spec.relative_attention_bias = attention.relative_attention_bias.weight
            spec.relative_attention_max_distance = np.dtype("int32").type(
                attention.relative_attention_max_distance
            )

    def set_layer_norm(self, spec, layer_norm):
        spec.gamma = layer_norm.weight


@register_loader("MT5Config")
class MT5Loader(T5Loader):
    @property
    def architecture_name(self):
        return "MT5ForConditionalGeneration"

    def _scale_decoder_outputs(self, config):
        # Transformers 4 rescales when the word embeddings are tied. Transformers 5
        # never rescales mT5 outputs and always sets tie_word_embeddings=True.
        transformers_major_version = int(transformers.__version__.split(".")[0])
        return transformers_major_version < 5 and config.tie_word_embeddings


@register_loader("UMT5Config")
class UMT5Loader(T5Loader):
    """Loader for UMT5 (https://arxiv.org/abs/2304.09151).

    UMT5 is structurally identical to mT5 except that every self-attention layer has
    its own relative attention bias, whereas T5 and mT5 compute the bias in the first
    layer and share it with the following layers.
    """

    @property
    def architecture_name(self):
        return "UMT5ForConditionalGeneration"

    def get_vocabulary(self, model, tokenizer):
        # The UMT5 tokenizer already includes the <extra_id_*> tokens, so the vocabulary
        # is padded with placeholders instead of the sentinels added by T5Loader.
        tokens = ModelLoader.get_vocabulary(self, model, tokenizer)

        for i in range(model.config.vocab_size - len(tokens)):
            tokens.append("<unused_%d>" % i)

        if len(tokens) != model.config.vocab_size:
            raise ValueError(
                "The tokenizer returned %d tokens but the model embedding expects %d"
                % (len(tokens), model.config.vocab_size)
            )

        return tokens

    def set_stack(self, spec, module, is_decoder=False):
        self.set_layer_norm(spec.layer_norm, module.final_layer_norm)
        self.set_embeddings(
            (
                spec.embeddings[0]
                if isinstance(spec.embeddings, list)
                else spec.embeddings
            ),
            module.embed_tokens,
        )

        spec.scale_embeddings = False

        for layer_spec, block in zip(spec.layer, module.block):
            # Each layer has its own relative attention bias so there is no bias to
            # reuse from the first layer, unlike T5Loader.set_stack.
            self.set_self_attention(layer_spec.self_attention, block.layer[0])

            if layer_spec.self_attention.relative_attention_bias is None:
                raise ValueError(
                    "Expected each UMT5 self-attention layer to define a relative "
                    "attention bias, but one layer did not"
                )

            if is_decoder:
                self.set_cross_attention(layer_spec.attention, block.layer[1])

            self.set_ffn(layer_spec.ffn, block.layer[-1])


@register_loader("BloomConfig")
class BloomLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "BloomForCausalLM"

    def get_model_spec(self, model):
        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            model.config.n_layer,
            model.config.n_head,
            pre_norm=True,
            activation=common_spec.Activation.GELUTanh,
            layernorm_embedding=True,
            alibi=True,
            alibi_use_positive_positions=True,
        )

        self.set_decoder(spec.decoder, model.transformer)
        self.set_linear(spec.decoder.projection, model.lm_head)
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token

    def set_decoder(self, spec, module):
        spec.scale_embeddings = False
        self.set_embeddings(spec.embeddings, module.word_embeddings)
        self.set_layer_norm(spec.layernorm_embedding, module.word_embeddings_layernorm)
        self.set_layer_norm(spec.layer_norm, module.ln_f)

        for layer_spec, layer in zip(spec.layer, module.h):
            self.set_layer_norm(
                layer_spec.self_attention.layer_norm, layer.input_layernorm
            )
            self.set_qkv_linear(
                layer_spec.self_attention.linear[0],
                layer.self_attention.query_key_value,
                layer.self_attention.num_heads,
            )
            self.set_linear(
                layer_spec.self_attention.linear[1], layer.self_attention.dense
            )

            self.set_layer_norm(
                layer_spec.ffn.layer_norm, layer.post_attention_layernorm
            )
            self.set_linear(layer_spec.ffn.linear_0, layer.mlp.dense_h_to_4h)
            self.set_linear(layer_spec.ffn.linear_1, layer.mlp.dense_4h_to_h)

    def set_qkv_linear(self, spec, module, num_heads):
        weight = module.weight
        weight = weight.reshape(num_heads, 3, -1, weight.shape[-1])
        weight = weight.transpose(0, 1)
        weight = weight.reshape(-1, weight.shape[-1])

        bias = module.bias
        bias = bias.reshape(num_heads, 3, -1)
        bias = bias.transpose(0, 1)
        bias = bias.reshape(-1)

        spec.weight = weight
        spec.bias = bias


@register_loader("MPTConfig")
class MPTLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "AutoModelForCausalLM"

    def get_model_spec(self, model):
        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            model.config.n_layers,
            model.config.n_heads,
            pre_norm=True,
            activation=common_spec.Activation.GELU,
            alibi=True,
        )

        self.set_decoder(spec.decoder, model.transformer)
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token

    def set_decoder(self, spec, module):
        self.set_embeddings(spec.embeddings, module.wte)
        self.set_layer_norm(spec.layer_norm, module.norm_f)

        spec.scale_embeddings = False
        spec.projection.weight = spec.embeddings.weight

        for layer_spec, layer in zip(spec.layer, module.blocks):
            self.set_layer_norm(layer_spec.self_attention.layer_norm, layer.norm_1)
            self.set_linear(layer_spec.self_attention.linear[0], layer.attn.Wqkv)
            self.set_linear(layer_spec.self_attention.linear[1], layer.attn.out_proj)

            self.set_layer_norm(layer_spec.ffn.layer_norm, layer.norm_2)
            self.set_linear(layer_spec.ffn.linear_0, layer.ffn.up_proj)
            self.set_linear(layer_spec.ffn.linear_1, layer.ffn.down_proj)

    def set_layer_norm(self, spec, module):
        spec.gamma = module.weight
        spec.beta = torch.zeros_like(spec.gamma)


@register_loader("GemmaConfig")
class GemmaLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "GemmaForCausalLM"

    def get_model_spec(self, model):
        num_layers = model.config.num_hidden_layers

        num_heads = model.config.num_attention_heads
        num_heads_kv = getattr(model.config, "num_key_value_heads", num_heads)
        if num_heads_kv == num_heads:
            num_heads_kv = None

        activation_config = getattr(
            model.config, "hidden_activation", "gelu_pytorch_tanh"
        )

        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            num_layers,
            num_heads,
            activation=(
                common_spec.Activation.GELU
                if activation_config == "gelu"
                else common_spec.Activation.GELUTanh
            ),
            pre_norm=True,
            ffn_glu=True,
            rms_norm=True,
            rotary_dim=0,
            rotary_interleave=False,
            rotary_base=getattr(model.config, "rope_theta", 10000),
            num_heads_kv=num_heads_kv,
            head_dim=model.config.head_dim,
        )

        self.set_decoder(spec.decoder, model.model)
        self.set_linear(spec.decoder.projection, model.lm_head)
        spec.decoder.embeddings.multiply_by_sqrt_depth = model.config.hidden_size**0.5
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)
        if model.config.vocab_size < len(tokens):
            tokens = tokens[: model.config.vocab_size]

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token
        config.layer_norm_epsilon = model.config.rms_norm_eps

    def set_layer_norm(self, spec, layer_norm):
        spec.gamma = layer_norm.weight
        spec.layer_norm_use_residual = True

    def set_decoder(self, spec, module):
        spec.scale_embeddings = True
        spec.start_from_zero_embedding = False
        self.set_embeddings(spec.embeddings, module.embed_tokens)
        self.set_layer_norm(spec.layer_norm, module.norm)

        for layer_spec, layer in zip(spec.layer, module.layers):
            self.set_layer_norm(
                layer_spec.self_attention.layer_norm, layer.input_layernorm
            )
            self.set_layer_norm(
                layer_spec.ffn.layer_norm, layer.post_attention_layernorm
            )

            wq = layer.self_attn.q_proj.weight
            wk = layer.self_attn.k_proj.weight
            wv = layer.self_attn.v_proj.weight
            wo = layer.self_attn.o_proj.weight

            layer_spec.self_attention.linear[0].weight = torch.cat([wq, wk, wv])
            layer_spec.self_attention.linear[1].weight = wo

            self.set_linear(layer_spec.ffn.linear_0, layer.mlp.gate_proj)
            self.set_linear(layer_spec.ffn.linear_0_noact, layer.mlp.up_proj)
            self.set_linear(layer_spec.ffn.linear_1, layer.mlp.down_proj)

            delattr(layer, "self_attn")
            delattr(layer, "mlp")
            gc.collect()


@register_loader("Gemma2Config")
class Gemma2Loader(ModelLoader):
    @property
    def architecture_name(self):
        return "Gemma2ForCausalLM"

    def get_model_spec(self, model):
        num_layers = model.config.num_hidden_layers

        num_heads = model.config.num_attention_heads
        num_heads_kv = getattr(model.config, "num_key_value_heads", num_heads)
        if num_heads_kv == num_heads:
            num_heads_kv = None

        activation_config = getattr(
            model.config, "hidden_activation", "gelu_pytorch_tanh"
        )

        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            num_layers,
            num_heads,
            activation=(
                common_spec.Activation.GELU
                if activation_config == "gelu"
                else common_spec.Activation.GELUTanh
            ),
            pre_norm=True,
            ffn_glu=True,
            rms_norm=True,
            rotary_dim=0,
            rotary_interleave=False,
            rotary_base=getattr(model.config, "rope_theta", 10000),
            num_heads_kv=num_heads_kv,
            head_dim=model.config.head_dim,
            pre_post_layer_norm=True,
        )

        # Queries are scaled by query_pre_attn_scalar, which differs from head_dim
        # in Gemma 2 27B.
        queries_scale = np.float32(model.config.query_pre_attn_scalar**-0.5)
        window = getattr(model.config, "sliding_window", None) or 0
        layer_types = getattr(model.config, "layer_types", None)
        if layer_types is None:
            layer_types = [
                "sliding_attention" if i % 2 == 0 else "full_attention"
                for i in range(num_layers)
            ]
        if len(layer_types) != num_layers or any(
            kind not in ("sliding_attention", "full_attention") for kind in layer_types
        ):
            raise ValueError("Unsupported Gemma 2 attention layer schedule")
        softcap = getattr(model.config, "attn_logit_softcapping", None)
        for layer_spec, kind in zip(spec.decoder.layer, layer_types):
            layer_spec.self_attention.queries_scale = queries_scale
            layer_spec.self_attention.sliding_window = np.int32(
                window if kind == "sliding_attention" else 0
            )
            # Keep absolute cache positions for mixed local/global layers.
            layer_spec.self_attention.absolute_window = (
                kind == "sliding_attention" and window > 0
            )
            if softcap is not None and softcap > 0:
                layer_spec.self_attention.attn_logit_softcapping = np.float32(softcap)

        self.set_decoder(spec.decoder, model.model)
        self.set_linear(spec.decoder.projection, model.lm_head)
        spec.decoder.embeddings.multiply_by_sqrt_depth = model.config.hidden_size**0.5
        final_softcap = getattr(model.config, "final_logit_softcapping", None)
        if final_softcap is not None and final_softcap > 0:
            spec.decoder.final_logit_softcapping = np.float32(final_softcap)
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)
        if model.config.vocab_size < len(tokens):
            tokens = tokens[: model.config.vocab_size]

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token
        config.layer_norm_epsilon = model.config.rms_norm_eps

    def set_layer_norm(self, spec, layer_norm):
        spec.gamma = layer_norm.weight
        spec.layer_norm_use_residual = True

    def set_decoder(self, spec, module):
        spec.scale_embeddings = True
        spec.start_from_zero_embedding = False
        self.set_embeddings(spec.embeddings, module.embed_tokens)
        self.set_layer_norm(spec.layer_norm, module.norm)

        for layer_spec, layer in zip(spec.layer, module.layers):
            self.set_layer_norm(layer_spec.input_layer_norm, layer.input_layernorm)

            self.set_layer_norm(
                layer_spec.post_attention_layer_norm, layer.post_attention_layernorm
            )

            self.set_layer_norm(
                layer_spec.pre_feedforward_layer_norm, layer.pre_feedforward_layernorm
            )

            self.set_layer_norm(
                layer_spec.post_feedforward_layer_norm, layer.post_feedforward_layernorm
            )

            wq = layer.self_attn.q_proj.weight
            wk = layer.self_attn.k_proj.weight
            wv = layer.self_attn.v_proj.weight
            wo = layer.self_attn.o_proj.weight

            layer_spec.self_attention.linear[0].weight = torch.cat([wq, wk, wv])
            layer_spec.self_attention.linear[1].weight = wo

            self.set_linear(layer_spec.ffn.linear_0, layer.mlp.gate_proj)
            self.set_linear(layer_spec.ffn.linear_0_noact, layer.mlp.up_proj)
            self.set_linear(layer_spec.ffn.linear_1, layer.mlp.down_proj)

            delattr(layer, "self_attn")
            delattr(layer, "mlp")
            gc.collect()


@register_loader("LlamaConfig")
class LlamaLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "LlamaForCausalLM"

    def get_model_spec(self, model):
        num_layers = model.config.num_hidden_layers

        num_heads = model.config.num_attention_heads
        num_heads_kv = getattr(model.config, "num_key_value_heads", num_heads)
        if num_heads_kv == num_heads:
            num_heads_kv = None

        rotary_scaling_type, rotary_scaling_factor, rope_theta = self.get_rotary_params(
            model.config, 10_000
        )

        # Llama 3 RoPE scaling needs the pre-extension context length, which
        # Transformers keeps inside rope_scaling.
        rope_scaling = getattr(model.config, "rope_scaling", None)
        original_max_position_embeddings = 0
        if rotary_scaling_type == attention_spec.RotaryScalingType.Llama3:
            original_max_position_embeddings = rope_scaling[
                "original_max_position_embeddings"
            ]

        quantization_config = getattr(model.config, "quantization_config", None)
        if quantization_config:
            quant_type = None
            if quantization_config.quant_method == "awq":
                quant_type = _get_awq_quantization_type(quantization_config)
            if quant_type is None:
                raise NotImplementedError(
                    "Quantization type '%s' is not yet implemented. "
                    "The following Quantization types are currently supported: %s"
                    % (
                        quantization_config.quant_method,
                        ", ".join(_SUPPORTED_QUANTIZATION.keys()),
                    )
                )
            quant_group_size = quantization_config.group_size
            quant_bits = quantization_config.bits
        else:
            quant_type = common_spec.Quantization.CT2
            quant_group_size = None
            quant_bits = None

        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            num_layers,
            num_heads,
            activation=common_spec.Activation.SWISH,
            pre_norm=True,
            ffn_glu=True,
            rms_norm=True,
            rotary_dim=0,
            rotary_interleave=False,
            rotary_scaling_type=rotary_scaling_type,
            rotary_scaling_factor=rotary_scaling_factor,
            rotary_base=rope_theta,
            original_max_position_embeddings=original_max_position_embeddings,
            num_heads_kv=num_heads_kv,
            quant_type=quant_type,
            quant_group_size=quant_group_size,
            quant_bits=quant_bits,
        )

        self.set_decoder(spec.decoder, model.model, quant_type)
        self.set_linear(spec.decoder.projection, model.lm_head)

        # set extra RoPE parameters for Llama-3.1
        if rotary_scaling_type == attention_spec.RotaryScalingType.Llama3:
            for layer in spec.decoder.layer:
                layer.self_attention.rotary_low_freq_factor = rope_scaling[
                    "low_freq_factor"
                ]
                layer.self_attention.rotary_high_freq_factor = rope_scaling[
                    "high_freq_factor"
                ]
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)
        if model.config.vocab_size < len(tokens):
            tokens = tokens[: model.config.vocab_size]

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = (
            tokenizer.unk_token if tokenizer.unk_token is not None else ""
        )
        config.layer_norm_epsilon = model.config.rms_norm_eps

    def set_layer_norm(self, spec, layer_norm):
        spec.gamma = layer_norm.weight

    def set_decoder(self, spec, module, quant_type=common_spec.Quantization.CT2):
        spec.scale_embeddings = False
        self.set_embeddings(spec.embeddings, module.embed_tokens)
        self.set_layer_norm(spec.layer_norm, module.norm)

        for layer_spec, layer in zip(spec.layer, module.layers):
            self.set_layer_norm(
                layer_spec.self_attention.layer_norm, layer.input_layernorm
            )
            self.set_layer_norm(
                layer_spec.ffn.layer_norm, layer.post_attention_layernorm
            )

            split_layers = [common_spec.LinearSpec() for _ in range(3)]
            self.set_linear(
                split_layers[0], layer.self_attn.q_proj, quant_type=quant_type
            )
            self.set_linear(
                split_layers[1], layer.self_attn.k_proj, quant_type=quant_type
            )
            self.set_linear(
                split_layers[2], layer.self_attn.v_proj, quant_type=quant_type
            )

            if quant_type == common_spec.Quantization.CT2:
                utils.fuse_linear(layer_spec.self_attention.linear[0], split_layers)
            else:
                cc_dim = 1 if quant_type == common_spec.Quantization.AWQ_GEMM else 0
                utils.fuse_linear_prequant(
                    layer_spec.self_attention.linear[0], split_layers, cc_dim
                )
            self.set_linear(
                layer_spec.self_attention.linear[1],
                layer.self_attn.o_proj,
                quant_type=quant_type,
            )

            self.set_linear(
                layer_spec.ffn.linear_0, layer.mlp.gate_proj, quant_type=quant_type
            )
            self.set_linear(
                layer_spec.ffn.linear_0_noact, layer.mlp.up_proj, quant_type=quant_type
            )
            self.set_linear(
                layer_spec.ffn.linear_1, layer.mlp.down_proj, quant_type=quant_type
            )

            delattr(layer, "self_attn")
            delattr(layer, "mlp")
            gc.collect()


@register_loader("Gemma3TextConfig")
@register_loader("Gemma3Config")
class Gemma3Loader(ModelLoader):
    @property
    def architecture_name(self):
        return "Gemma3ForCausalLM"

    def get_model_class(self, config, default_class):
        # Gemma3Config (4b/12b/27b multimodal) needs ForConditionalGeneration to
        # load weights correctly. Gemma3TextConfig (1b text-only) uses ForCausalLM.
        if config.__class__.__name__ == "Gemma3Config":
            return transformers.Gemma3ForConditionalGeneration
        return default_class

    def get_model_spec(self, model):
        text_config = getattr(model.config, "text_config", model.config)
        num_layers = text_config.num_hidden_layers
        num_heads = text_config.num_attention_heads
        num_heads_kv = getattr(text_config, "num_key_value_heads", num_heads)
        if num_heads_kv == num_heads:
            num_heads_kv = None

        head_dim = text_config.head_dim

        activation_config = getattr(
            text_config, "hidden_activation", "gelu_pytorch_tanh"
        )

        # Get RoPE parameters
        rope_theta = getattr(text_config, "rope_theta", 1_000_000)  # Global: 1M
        rope_local_base_freq = getattr(
            text_config, "rope_local_base_freq", 10_000
        )  # Local: 10k
        rope_parameters = getattr(text_config, "rope_parameters", None) or {}
        global_rope = rope_parameters.get("full_attention", {})
        local_rope = rope_parameters.get("sliding_attention", {})
        rope_theta = global_rope.get("rope_theta", rope_theta)
        rope_local_base_freq = local_rope.get("rope_theta", rope_local_base_freq)
        global_scaling = global_rope or getattr(text_config, "rope_scaling", None) or {}
        global_rope_type = global_scaling.get(
            "rope_type", global_scaling.get("type", "default")
        )
        if global_rope_type not in ("default", "linear"):
            raise NotImplementedError(
                "Unsupported Gemma 3 full-attention RoPE: %s" % global_rope_type
            )
        if local_rope.get("rope_type", "default") != "default":
            raise NotImplementedError("Unsupported Gemma 3 sliding-attention RoPE")

        # Get sliding window configuration
        sliding_window = getattr(text_config, "sliding_window", 1024)
        layer_types = getattr(text_config, "layer_types", None)
        if layer_types is None:
            sliding_window_pattern = getattr(
                text_config, "_sliding_window_pattern", None
            )
            if sliding_window_pattern is not None:
                layer_types = [
                    (
                        "full_attention"
                        if (i + 1) % sliding_window_pattern == 0
                        else "sliding_attention"
                    )
                    for i in range(num_layers)
                ]

        quantization_config = getattr(text_config, "quantization_config", None)
        if quantization_config:
            if quantization_config.quant_method == "awq":
                quant_type = _get_awq_quantization_type(quantization_config)
            if quant_type is None:
                raise NotImplementedError(
                    "Quantization type '%s' is not yet implemented."
                    % quantization_config.quant_method
                )
            quant_group_size = quantization_config.group_size
            quant_bits = quantization_config.bits
        else:
            quant_type = common_spec.Quantization.CT2
            quant_group_size = None
            quant_bits = None

        # Create base spec using from_config
        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            num_layers,
            num_heads,
            activation=(
                common_spec.Activation.GELU
                if activation_config == "gelu"
                else common_spec.Activation.GELUTanh
            ),
            pre_norm=True,
            ffn_glu=True,
            rms_norm=True,
            rotary_dim=head_dim,
            rotary_interleave=False,
            rotary_base=rope_local_base_freq,  # Default to local base freq
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            pre_post_layer_norm=True,
            quant_type=quant_type,
            quant_group_size=quant_group_size,
            quant_bits=quant_bits,
            qk_norm=True,
        )

        # Store layer_types for use in set_decoder
        self._layer_types = layer_types

        # Queries are scaled by query_pre_attn_scalar, which differs from head_dim
        # in Gemma 3 27B.
        queries_scale = np.float32(text_config.query_pre_attn_scalar**-0.5)

        # Override per-layer settings for global vs local attention
        for i, layer_type in enumerate(layer_types):
            layer = spec.decoder.layer[i]
            layer.self_attention.queries_scale = queries_scale
            if layer_type == "full_attention":
                layer.self_attention.rotary_base = np.dtype("float32").type(rope_theta)
                layer.self_attention.sliding_window = np.dtype("int32").type(0)
                if global_rope_type == "linear":
                    layer.self_attention.rotary_scaling_type = np.int8(
                        attention_spec.RotaryScalingType.Linear
                    )
                    layer.self_attention.rotary_scaling_factor = np.float32(
                        global_scaling["factor"]
                    )
            elif layer_type == "sliding_attention":
                layer.self_attention.rotary_base = np.dtype("float32").type(
                    rope_local_base_freq
                )
                layer.self_attention.sliding_window = np.dtype("int32").type(
                    sliding_window
                )
                layer.self_attention.absolute_window = sliding_window > 0

        text_model = getattr(model.model, "language_model", model.model)
        self.set_decoder(spec.decoder, text_model, quant_type)
        self.set_linear(spec.decoder.projection, model.lm_head)
        final_softcap = getattr(text_config, "final_logit_softcapping", None)
        if final_softcap is not None and final_softcap > 0:
            spec.decoder.final_logit_softcapping = np.float32(final_softcap)
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        text_config = getattr(model.config, "text_config", model.config)
        extra_ids = text_config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)
        if text_config.vocab_size < len(tokens):
            tokens = tokens[: text_config.vocab_size]

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.unk_token = tokenizer.unk_token

        if (
            hasattr(tokenizer, "chat_template")
            and isinstance(tokenizer.chat_template, str)
            and tokenizer.chat_template.strip()
        ):
            config.eos_token = "<end_of_turn>"
        else:
            config.eos_token = tokenizer.eos_token

    def set_layer_norm(self, spec, layer_norm):
        spec.gamma = layer_norm.weight
        spec.layer_norm_use_residual = True

    def set_decoder(self, spec, module, quant_type=common_spec.Quantization.CT2):
        spec.scale_embeddings = True
        spec.start_from_zero_embedding = False
        self.set_embeddings(spec.embeddings, module.embed_tokens)  # Input
        self.set_layer_norm(spec.layer_norm, module.norm)  # Output

        for layer_spec, layer in zip(spec.layer, module.layers):
            self.set_layer_norm(layer_spec.input_layer_norm, layer.input_layernorm)

            self.set_layer_norm(
                layer_spec.post_attention_layer_norm, layer.post_attention_layernorm
            )

            self.set_layer_norm(
                layer_spec.pre_feedforward_layer_norm, layer.pre_feedforward_layernorm
            )

            self.set_layer_norm(
                layer_spec.post_feedforward_layer_norm, layer.post_feedforward_layernorm
            )

            # Set QK-norm weights (Gemma 3 uses this instead of soft-capping)
            self.set_layer_norm(
                layer_spec.self_attention.q_norm, layer.self_attn.q_norm
            )
            self.set_layer_norm(
                layer_spec.self_attention.k_norm, layer.self_attn.k_norm
            )

            # Set attention projections
            split_layers = [common_spec.LinearSpec() for _ in range(3)]
            self.set_linear(
                split_layers[0], layer.self_attn.q_proj, quant_type=quant_type
            )
            self.set_linear(
                split_layers[1], layer.self_attn.k_proj, quant_type=quant_type
            )
            self.set_linear(
                split_layers[2], layer.self_attn.v_proj, quant_type=quant_type
            )

            if quant_type == common_spec.Quantization.CT2:
                utils.fuse_linear(layer_spec.self_attention.linear[0], split_layers)
            else:
                cc_dim = 1 if quant_type == common_spec.Quantization.AWQ_GEMM else 0
                utils.fuse_linear_prequant(
                    layer_spec.self_attention.linear[0], split_layers, cc_dim
                )

            self.set_linear(
                layer_spec.self_attention.linear[1],
                layer.self_attn.o_proj,
                quant_type=quant_type,
            )

            # Set FFN weights
            self.set_linear(
                layer_spec.ffn.linear_0, layer.mlp.gate_proj, quant_type=quant_type
            )
            self.set_linear(
                layer_spec.ffn.linear_0_noact, layer.mlp.up_proj, quant_type=quant_type
            )
            self.set_linear(
                layer_spec.ffn.linear_1, layer.mlp.down_proj, quant_type=quant_type
            )

            delattr(layer, "self_attn")
            delattr(layer, "mlp")
            gc.collect()


@register_loader("Gemma4UnifiedTextConfig")
@register_loader("Gemma4UnifiedConfig")
@register_loader("Gemma4TextConfig")
@register_loader("Gemma4Config")
class Gemma4Loader(ModelLoader):
    @property
    def architecture_name(self):
        return "Gemma4ForCausalLM"

    def get_model_class(self, config, default_class):
        if config.__class__.__name__ == "Gemma4Config":
            return transformers.Gemma4ForConditionalGeneration
        if config.__class__.__name__ == "Gemma4UnifiedConfig":
            return transformers.Gemma4UnifiedForConditionalGeneration
        return default_class

    def get_model_spec(self, model):
        text_config = getattr(model.config, "text_config", model.config)
        # Transformers >= 5.15 raises on global reads of per-layer attributes.
        text_config.allow_global_per_layer_attribute_access = True
        num_layers = text_config.num_hidden_layers
        num_heads = text_config.num_attention_heads
        num_heads_kv = getattr(text_config, "num_key_value_heads", num_heads)
        if num_heads_kv == num_heads:
            num_heads_kv = None

        # KV-sharing is not yet supported (E2B/E4B)
        num_kv_shared_layers = getattr(text_config, "num_kv_shared_layers", 0)
        if num_kv_shared_layers > 0:
            raise NotImplementedError(
                "Gemma 4 KV-shared layers (num_kv_shared_layers=%d) are not yet "
                "supported. Use the 31B model which has no KV sharing."
                % num_kv_shared_layers
            )

        # Sliding layers use head_dim, global (full) attention layers use global_head_dim
        head_dim = text_config.head_dim
        global_head_dim = getattr(text_config, "global_head_dim", head_dim)

        # num_global_key_value_heads overrides num_key_value_heads for full-attention layers
        num_global_kv_heads = getattr(text_config, "num_global_key_value_heads", None)
        if hasattr(text_config, "per_layer_config") and "full_attention" in (
            text_config.layer_types or []
        ):  # Newer Transformers keep the global values only as per-layer overrides.
            full = text_config.per_layer_config[
                text_config.layer_types.index("full_attention")
            ]
            global_head_dim, num_global_kv_heads = (
                full.head_dim,
                full.num_key_value_heads,
            )

        # attention_k_eq_v: full-attention layers reuse key projection as value projection
        attention_k_eq_v = getattr(text_config, "attention_k_eq_v", False)

        activation_config = getattr(
            text_config, "hidden_activation", "gelu_pytorch_tanh"
        )

        # RoPE parameters are in a nested dict keyed by layer type
        rope_params = getattr(text_config, "rope_parameters", None) or {}
        sliding_rope = rope_params.get("sliding_attention", {})
        global_rope = rope_params.get("full_attention", {})

        rope_local_base_freq = float(sliding_rope.get("rope_theta", 10_000))
        rope_theta = float(global_rope.get("rope_theta", 1_000_000))

        # Proportional RoPE (HF `rope_type="proportional"`, currently Gemma4-only):
        # halves on full head_dim and zero-pads trailing freqs, unlike GPT-NeoX-style
        # partial RoPE which halves on rotary_dim. HF: `1 / rope_theta^(2i/head_dim)`;
        # CT2's RotaryEmbeddings: `1 / base^(2i/rotary_dim)`. Rescale base to match.
        global_partial_factor = float(global_rope.get("partial_rotary_factor", 1.0))
        global_rotary_dim = int(global_head_dim * global_partial_factor)
        global_rope_base = (
            rope_theta ** (global_rotary_dim / global_head_dim)
            if 0 < global_rotary_dim < global_head_dim
            else rope_theta
        )

        sliding_window = getattr(text_config, "sliding_window", 512)
        layer_types = getattr(text_config, "layer_types", None)
        if layer_types is None:
            sliding_window_pattern = 6
            layer_types = [
                (
                    "sliding_attention"
                    if bool((i + 1) % sliding_window_pattern)
                    else "full_attention"
                )
                for i in range(num_layers)
            ]

        quantization_config = getattr(text_config, "quantization_config", None)
        if quantization_config:
            if quantization_config.quant_method == "awq":
                quant_type = _get_awq_quantization_type(quantization_config)
            if quant_type is None:
                raise NotImplementedError(
                    "Quantization type '%s' is not yet implemented."
                    % quantization_config.quant_method
                )
            quant_group_size = quantization_config.group_size
            quant_bits = quantization_config.bits
        else:
            quant_type = common_spec.Quantization.CT2
            quant_group_size = None
            quant_bits = None

        # Build spec with sliding-attention defaults; global layers overridden per-layer below.
        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            num_layers,
            num_heads,
            activation=(
                common_spec.Activation.GELU
                if activation_config == "gelu"
                else common_spec.Activation.GELUTanh
            ),
            pre_norm=True,
            ffn_glu=True,
            rms_norm=True,
            rotary_dim=head_dim,
            rotary_interleave=False,
            rotary_base=rope_local_base_freq,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            sliding_window=sliding_window,
            pre_post_layer_norm=True,
            quant_type=quant_type,
            quant_group_size=quant_group_size,
            quant_bits=quant_bits,
            qk_norm=True,
            v_norm=True,
        )

        # Process all tokens at once and apply the window per attention layer.
        spec.decoder.sliding_window = np.dtype("int32").type(0)

        self._layer_types = layer_types
        self._attention_k_eq_v = attention_k_eq_v
        self._global_head_dim = global_head_dim
        self._global_rotary_dim = global_rotary_dim

        # Per-layer overrides for full-attention layers
        for i, layer_type in enumerate(layer_types):
            layer = spec.decoder.layer[i]
            # Gemma4 uses scaling=1.0 (no 1/sqrt(d_head) scaling)
            layer.self_attention.queries_scale = np.dtype("float32").type(1.0)
            if layer_type == "full_attention":
                layer.self_attention.rotary_dim = np.dtype("int32").type(
                    global_rotary_dim
                )
                layer.self_attention.rotary_base = np.dtype("float32").type(
                    global_rope_base
                )
                layer.self_attention.sliding_window = np.dtype("int32").type(0)
                layer.self_attention.head_dim = np.dtype("int32").type(global_head_dim)
                if num_global_kv_heads is not None:
                    layer.self_attention.num_heads_kv = np.dtype("int32").type(
                        num_global_kv_heads
                    )
            elif layer_type == "sliding_attention":
                layer.self_attention.rotary_base = np.dtype("float32").type(
                    rope_local_base_freq
                )
                layer.self_attention.sliding_window = np.dtype("int32").type(
                    sliding_window
                )
                layer.self_attention.absolute_window = sliding_window > 0

        text_config = getattr(model.config, "text_config", model.config)
        final_softcap = getattr(text_config, "final_logit_softcapping", None)
        if final_softcap:
            spec.decoder.final_logit_softcapping = np.dtype("float32").type(
                final_softcap
            )

        text_model = getattr(model.model, "language_model", model.model)
        self.set_decoder(spec.decoder, text_model, quant_type)
        self.set_linear(spec.decoder.projection, model.lm_head)
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)
        text_config = getattr(model.config, "text_config", model.config)
        extra_ids = text_config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)
        if text_config.vocab_size < len(tokens):
            tokens = tokens[: text_config.vocab_size]
        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.unk_token = tokenizer.unk_token
        if (
            hasattr(tokenizer, "chat_template")
            and isinstance(tokenizer.chat_template, str)
            and tokenizer.chat_template.strip()
        ):
            if "<turn|>" in tokenizer.chat_template:
                config.eos_token = "<turn|>"
            else:
                config.eos_token = "<end_of_turn>"
        else:
            config.eos_token = tokenizer.eos_token

    def set_layer_norm(self, spec, layer_norm):
        spec.gamma = layer_norm.weight
        # Gemma4 uses output * gamma (ones-initialized), not output * (1 + gamma)

    def set_decoder(self, spec, module, quant_type=common_spec.Quantization.CT2):
        spec.scale_embeddings = True
        spec.start_from_zero_embedding = False
        self.set_embeddings(spec.embeddings, module.embed_tokens)
        self.set_layer_norm(spec.layer_norm, module.norm)

        attention_k_eq_v = getattr(self, "_attention_k_eq_v", False)
        ghd = getattr(self, "_global_head_dim", None)
        grd = getattr(self, "_global_rotary_dim", None)
        # HF's proportional partial-RoPE pairs channels [0:R/2]↔[HD/2:HD/2+R/2];
        # CT2's RotaryEmbeddings pairs [0:R/2]↔[R/2:R]. Permute Q/K accordingly.
        partial_perm = None
        if ghd and grd and 0 < grd < ghd:
            partial_perm = (
                list(range(0, grd // 2))
                + list(range(ghd // 2, ghd // 2 + grd // 2))
                + list(range(grd // 2, ghd // 2))
                + list(range(ghd // 2 + grd // 2, ghd))
            )

        for layer_spec, layer in zip(spec.layer, module.layers):
            self.set_layer_norm(layer_spec.input_layer_norm, layer.input_layernorm)
            self.set_layer_norm(
                layer_spec.post_attention_layer_norm, layer.post_attention_layernorm
            )
            self.set_layer_norm(
                layer_spec.pre_feedforward_layer_norm, layer.pre_feedforward_layernorm
            )
            self.set_layer_norm(
                layer_spec.post_feedforward_layer_norm, layer.post_feedforward_layernorm
            )
            self.set_layer_norm(
                layer_spec.self_attention.q_norm, layer.self_attn.q_norm
            )
            self.set_layer_norm(
                layer_spec.self_attention.k_norm, layer.self_attn.k_norm
            )

            # v_norm has no learnable scale; supply all-ones gamma (pure RMS norm)
            layer_spec.self_attention.v_norm.gamma = (
                torch.ones_like(layer.self_attn.k_norm.weight).float().numpy()
            )

            # When attention_k_eq_v is set, full-attention layers have no v_proj —
            # values are the same as keys, so we reuse k_proj weights.
            is_full_attn = layer.self_attn.layer_type == "full_attention"
            use_k_as_v = attention_k_eq_v and is_full_attn

            split_layers = [common_spec.LinearSpec() for _ in range(3)]
            self.set_linear(
                split_layers[0], layer.self_attn.q_proj, quant_type=quant_type
            )
            self.set_linear(
                split_layers[1], layer.self_attn.k_proj, quant_type=quant_type
            )
            if use_k_as_v:
                self.set_linear(
                    split_layers[2], layer.self_attn.k_proj, quant_type=quant_type
                )
            else:
                self.set_linear(
                    split_layers[2], layer.self_attn.v_proj, quant_type=quant_type
                )

            if quant_type == common_spec.Quantization.CT2:
                utils.fuse_linear(layer_spec.self_attention.linear[0], split_layers)
            else:
                cc_dim = 1 if quant_type == common_spec.Quantization.AWQ_GEMM else 0
                utils.fuse_linear_prequant(
                    layer_spec.self_attention.linear[0], split_layers, cc_dim
                )

            # Apply the partial-RoPE permutation to Q/K rows of the fused QKV (and
            # the norm gammas); V rows are left untouched (V is not RoPE-rotated).
            if is_full_attn and partial_perm is not None:
                fused = layer_spec.self_attention.linear[0].weight
                q_rows = split_layers[0].weight.shape[0]
                k_rows = split_layers[1].weight.shape[0]
                qk = fused[: q_rows + k_rows].view(-1, ghd, fused.shape[1])
                fused[: q_rows + k_rows] = qk[:, partial_perm, :].reshape(
                    q_rows + k_rows, fused.shape[1]
                )
                for norm_spec in (
                    layer_spec.self_attention.q_norm,
                    layer_spec.self_attention.k_norm,
                ):
                    norm_spec.gamma = norm_spec.gamma[partial_perm]

            self.set_linear(
                layer_spec.self_attention.linear[1],
                layer.self_attn.o_proj,
                quant_type=quant_type,
            )

            self.set_linear(
                layer_spec.ffn.linear_0, layer.mlp.gate_proj, quant_type=quant_type
            )
            self.set_linear(
                layer_spec.ffn.linear_0_noact, layer.mlp.up_proj, quant_type=quant_type
            )
            self.set_linear(
                layer_spec.ffn.linear_1, layer.mlp.down_proj, quant_type=quant_type
            )

            ls = getattr(layer, "layer_scalar", None)
            if ls is not None:
                layer_spec.layer_scalar = np.dtype("float32").type(ls.float().item())

            delattr(layer, "self_attn")
            delattr(layer, "mlp")
            gc.collect()


@register_loader("MistralConfig")
class MistralLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "MistralForCausalLM"

    def get_model_spec(self, model):
        num_layers = model.config.num_hidden_layers

        num_heads = model.config.num_attention_heads
        num_heads_kv = getattr(model.config, "num_key_value_heads", num_heads)
        if num_heads_kv == num_heads:
            num_heads_kv = None

        sliding_window = getattr(model.config, "sliding_window", 0)

        rotary_scaling_type, rotary_scaling_factor, rope_theta = self.get_rotary_params(
            model.config, 10_000
        )

        quantization_config = getattr(model.config, "quantization_config", None)
        if quantization_config:
            if quantization_config.quant_method == "awq":
                quant_type = _get_awq_quantization_type(quantization_config)
            if quant_type is None:
                raise NotImplementedError(
                    "Quantization type '%s' is not yet implemented. "
                    "The following Quantization types are currently supported: %s"
                    % (
                        quantization_config.quant_method,
                        ", ".join(_SUPPORTED_QUANTIZATION.keys()),
                    )
                )
            quant_group_size = quantization_config.group_size
            quant_bits = quantization_config.bits
        else:
            quant_type = common_spec.Quantization.CT2
            quant_group_size = None
            quant_bits = None

        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            num_layers,
            num_heads,
            activation=common_spec.Activation.SWISH,
            pre_norm=True,
            ffn_glu=True,
            rms_norm=True,
            rotary_dim=0,
            rotary_interleave=False,
            rotary_scaling_type=rotary_scaling_type,
            rotary_scaling_factor=rotary_scaling_factor,
            rotary_base=rope_theta,
            num_heads_kv=num_heads_kv,
            sliding_window=sliding_window,
            quant_type=quant_type,
            quant_group_size=quant_group_size,
            quant_bits=quant_bits,
            head_dim=getattr(
                model.config, "head_dim", model.config.hidden_size // num_heads
            ),
        )

        self.set_decoder(spec.decoder, model.model, quant_type=quant_type)
        self.set_linear(spec.decoder.projection, model.lm_head)
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token
        config.layer_norm_epsilon = model.config.rms_norm_eps

    def set_layer_norm(self, spec, layer_norm):
        spec.gamma = layer_norm.weight

    def set_decoder(self, spec, module, quant_type=common_spec.Quantization.CT2):
        spec.scale_embeddings = False
        self.set_embeddings(spec.embeddings, module.embed_tokens)
        self.set_layer_norm(spec.layer_norm, module.norm)

        for layer_spec, layer in zip(spec.layer, module.layers):
            self.set_layer_norm(
                layer_spec.self_attention.layer_norm, layer.input_layernorm
            )
            self.set_layer_norm(
                layer_spec.ffn.layer_norm, layer.post_attention_layernorm
            )
            split_layers = [common_spec.LinearSpec() for _ in range(3)]
            self.set_linear(
                split_layers[0], layer.self_attn.q_proj, quant_type=quant_type
            )
            self.set_linear(
                split_layers[1], layer.self_attn.k_proj, quant_type=quant_type
            )
            self.set_linear(
                split_layers[2], layer.self_attn.v_proj, quant_type=quant_type
            )

            if quant_type == common_spec.Quantization.CT2:
                utils.fuse_linear(layer_spec.self_attention.linear[0], split_layers)
            else:
                cc_dim = 1 if quant_type == common_spec.Quantization.AWQ_GEMM else 0
                utils.fuse_linear_prequant(
                    layer_spec.self_attention.linear[0], split_layers, cc_dim
                )
            self.set_linear(
                layer_spec.self_attention.linear[1],
                layer.self_attn.o_proj,
                quant_type=quant_type,
            )

            ffn_name = self.get_feed_forward_name(layer)
            layer_spec.ffn = self.set_feed_forward(
                layer_spec.ffn, getattr(layer, ffn_name), quant_type
            )

            delattr(layer, "self_attn")
            delattr(layer, ffn_name)
            gc.collect()

    def get_feed_forward_name(self, layer):
        return "mlp"

    def set_feed_forward(self, spec, module, quant_type):
        self.set_linear(spec.linear_0, module.gate_proj, quant_type=quant_type)
        self.set_linear(spec.linear_0_noact, module.up_proj, quant_type=quant_type)
        self.set_linear(spec.linear_1, module.down_proj, quant_type=quant_type)
        return spec


def _set_decoder_attention_windows(spec, config, layer_types=None):
    """Mask absolute positions; retain prefixes until a cache base is tracked."""
    window = getattr(config, "sliding_window", None) or 0
    kinds = (
        layer_types if layer_types is not None else getattr(config, "layer_types", None)
    )
    if (
        kinds is None
        and window
        and getattr(config, "use_sliding_window", False)
        and getattr(config, "model_type", "") == "qwen2_moe"
        and getattr(config, "max_window_layers", 0) > 0
    ):
        raise ValueError(
            "Qwen2 MoE windows require explicit layer_types: "
            "older eager and FlashAttention schedules differ"
        )
    if kinds is None:
        enabled = getattr(config, "use_sliding_window", bool(window))
        kinds = ["sliding_attention" if enabled and window else "full_attention"] * len(
            spec.decoder.layer
        )
    if len(kinds) != len(spec.decoder.layer) or any(
        kind not in ("full_attention", "sliding_attention") for kind in kinds
    ):
        raise ValueError("Unsupported decoder attention layer schedule")
    if hasattr(spec.decoder, "sliding_window"):
        spec.decoder.sliding_window = np.int32(0)
    for layer, kind in zip(spec.decoder.layer, kinds):
        if kind == "sliding_attention" and window <= 0:
            raise ValueError("Sliding attention requires a positive window")
        layer.self_attention.sliding_window = np.int32(
            window if kind == "sliding_attention" else 0
        )
        layer.self_attention.absolute_window = np.int8(kind == "sliding_attention")


@register_loader("MixtralConfig")
class MixtralLoader(MistralLoader):
    @property
    def architecture_name(self):
        return "MixtralForCausalLM"

    def get_model_spec(self, model):
        if model.config.hidden_act not in ("silu", "swish"):
            raise ValueError("Mixtral MoE requires SwiGLU activation")
        spec = super().get_model_spec(model)
        _set_decoder_attention_windows(spec, model.config)
        return spec

    def get_feed_forward_name(self, layer):
        return "block_sparse_moe" if hasattr(layer, "block_sparse_moe") else "mlp"

    def set_feed_forward(self, spec, module, quant_type):
        return self.set_moe_feed_forward(spec, module, quant_type, ("w1", "w3", "w2"))


@register_loader("Qwen2Config")
class Qwen2Loader(ModelLoader):
    @property
    def architecture_name(self):
        return "Qwen2ForCausalLM"

    def get_model_spec(self, model):
        num_layers = model.config.num_hidden_layers

        num_heads = model.config.num_attention_heads
        num_heads_kv = getattr(model.config, "num_key_value_heads", num_heads)
        if num_heads_kv == num_heads:
            num_heads_kv = None

        rotary_scaling_type, rotary_scaling_factor, rope_theta = self.get_rotary_params(
            model.config, 10_000
        )

        # Check for AWQ quantization config
        quantization_config = getattr(model.config, "quantization_config", None)
        if quantization_config:
            quant_type = None
            if quantization_config.quant_method == "awq":
                quant_type = _get_awq_quantization_type(quantization_config)
            if quant_type is None:
                raise NotImplementedError(
                    "Quantization type '%s' is not yet implemented. "
                    "The following Quantization types are currently supported: %s"
                    % (
                        quantization_config.quant_method,
                        ", ".join(_SUPPORTED_QUANTIZATION.keys()),
                    )
                )
            quant_group_size = quantization_config.group_size
            quant_bits = quantization_config.bits
        else:
            quant_type = common_spec.Quantization.CT2
            quant_group_size = None
            quant_bits = None

        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            num_layers,
            num_heads,
            activation=common_spec.Activation.SWISH,
            pre_norm=True,
            ffn_glu=True,
            rms_norm=True,
            rotary_dim=0,
            rotary_interleave=False,
            rotary_scaling_type=rotary_scaling_type,
            rotary_scaling_factor=rotary_scaling_factor,
            rotary_base=rope_theta,
            num_heads_kv=num_heads_kv,
            head_dim=getattr(model.config, "head_dim", None),
            quant_type=quant_type,
            quant_group_size=quant_group_size,
            quant_bits=quant_bits,
        )

        self.set_decoder(spec.decoder, model.model, quant_type)
        self.set_linear(spec.decoder.projection, model.lm_head)
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)
        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = (
            tokenizer.bos_token
            if tokenizer.bos_token is not None
            else tokenizer.pad_token
        )
        config.eos_token = tokenizer.eos_token
        config.unk_token = (
            tokenizer.unk_token if tokenizer.unk_token is not None else ""
        )
        config.layer_norm_epsilon = model.config.rms_norm_eps

    def set_layer_norm(self, spec, layer_norm):
        spec.gamma = layer_norm.weight

    def set_decoder(self, spec, module, quant_type=common_spec.Quantization.CT2):
        spec.scale_embeddings = False
        self.set_embeddings(spec.embeddings, module.embed_tokens)
        self.set_layer_norm(spec.layer_norm, module.norm)

        for layer_spec, layer in zip(spec.layer, module.layers):
            self.set_layer_norm(
                layer_spec.self_attention.layer_norm, layer.input_layernorm
            )
            self.set_layer_norm(
                layer_spec.ffn.layer_norm, layer.post_attention_layernorm
            )

            split_layers = [common_spec.LinearSpec() for _ in range(3)]
            self.set_linear(
                split_layers[0], layer.self_attn.q_proj, quant_type=quant_type
            )
            self.set_linear(
                split_layers[1], layer.self_attn.k_proj, quant_type=quant_type
            )
            self.set_linear(
                split_layers[2], layer.self_attn.v_proj, quant_type=quant_type
            )

            if quant_type == common_spec.Quantization.CT2:
                utils.fuse_linear(layer_spec.self_attention.linear[0], split_layers)
            else:
                cc_dim = 1 if quant_type == common_spec.Quantization.AWQ_GEMM else 0
                utils.fuse_linear_prequant(
                    layer_spec.self_attention.linear[0], split_layers, cc_dim
                )

            self.set_linear(
                layer_spec.self_attention.linear[1],
                layer.self_attn.o_proj,
                quant_type=quant_type,
            )

            layer_spec.ffn = self.set_feed_forward(
                layer_spec.ffn, layer.mlp, quant_type
            )

            delattr(layer, "self_attn")
            delattr(layer, "mlp")
            gc.collect()

    def set_feed_forward(self, spec, module, quant_type):
        self.set_linear(spec.linear_0, module.gate_proj, quant_type=quant_type)
        self.set_linear(spec.linear_0_noact, module.up_proj, quant_type=quant_type)
        self.set_linear(spec.linear_1, module.down_proj, quant_type=quant_type)
        return spec


@register_loader("Qwen2MoeConfig")
class Qwen2MoeLoader(Qwen2Loader):
    @property
    def architecture_name(self):
        return "Qwen2MoeForCausalLM"

    def get_model_spec(self, model):
        if model.config.hidden_act not in ("silu", "swish"):
            raise ValueError("Qwen2 MoE requires SwiGLU activation")
        spec = super().get_model_spec(model)
        _set_decoder_attention_windows(spec, model.config)
        return spec

    def set_feed_forward(self, spec, module, quant_type):
        if not hasattr(module, "experts"):
            return super().set_feed_forward(spec, module, quant_type)
        return self.set_moe_feed_forward(
            spec, module, quant_type, ("gate_proj", "up_proj", "down_proj")
        )


@register_loader("Qwen3Config")
class Qwen3Loader(ModelLoader):
    @property
    def architecture_name(self):
        return "Qwen3ForCausalLM"

    def get_model_spec(self, model):
        num_layers = model.config.num_hidden_layers
        num_heads = model.config.num_attention_heads
        num_heads_kv = getattr(model.config, "num_key_value_heads", num_heads)
        head_dim = getattr(
            model.config, "head_dim", model.config.hidden_size // num_heads
        )

        if num_heads_kv == num_heads:
            num_heads_kv = None

        rotary_scaling_type, rotary_scaling_factor, rope_theta = self.get_rotary_params(
            model.config, 1_000_000
        )
        # Check for AWQ quantization config
        quantization_config = getattr(model.config, "quantization_config", None)
        if quantization_config:
            quant_type = None
            if quantization_config.quant_method == "awq":
                quant_type = _get_awq_quantization_type(quantization_config)
            if quant_type is None:
                raise NotImplementedError(
                    "Quantization type '%s' is not yet implemented. "
                    "The following Quantization types are currently supported: %s"
                    % (
                        quantization_config.quant_method,
                        ", ".join(_SUPPORTED_QUANTIZATION.keys()),
                    )
                )
            quant_group_size = quantization_config.group_size
            quant_bits = quantization_config.bits
        else:
            quant_type = common_spec.Quantization.CT2
            quant_group_size = None
            quant_bits = None

        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            num_layers,
            num_heads,
            activation=common_spec.Activation.SWISH,
            pre_norm=True,
            ffn_glu=True,
            rms_norm=True,
            rotary_dim=head_dim,
            rotary_interleave=False,
            rotary_scaling_type=rotary_scaling_type,
            rotary_scaling_factor=rotary_scaling_factor,
            rotary_base=rope_theta,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            qk_norm=True,
            quant_type=quant_type,
            quant_group_size=quant_group_size,
            quant_bits=quant_bits,
        )

        self.set_decoder(spec.decoder, model.model, quant_type)
        self.set_linear(spec.decoder.projection, model.lm_head)
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)
        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)
        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = (
            tokenizer.bos_token
            if tokenizer.bos_token is not None
            else tokenizer.pad_token
        )
        config.eos_token = tokenizer.eos_token
        config.unk_token = (
            tokenizer.unk_token if tokenizer.unk_token is not None else ""
        )
        config.layer_norm_epsilon = model.config.rms_norm_eps

    def set_layer_norm(self, spec, layer_norm):
        spec.gamma = layer_norm.weight

    def set_decoder(self, spec, module, quant_type=common_spec.Quantization.CT2):
        spec.scale_embeddings = False
        self.set_embeddings(spec.embeddings, module.embed_tokens)
        self.set_layer_norm(spec.layer_norm, module.norm)

        for layer_idx, (layer_spec, layer) in enumerate(zip(spec.layer, module.layers)):
            self.set_layer_norm(
                layer_spec.self_attention.layer_norm, layer.input_layernorm
            )
            self.set_layer_norm(
                layer_spec.ffn.layer_norm, layer.post_attention_layernorm
            )

            self.set_layer_norm(
                layer_spec.self_attention.q_norm, layer.self_attn.q_norm
            )
            self.set_layer_norm(
                layer_spec.self_attention.k_norm, layer.self_attn.k_norm
            )

            split_layers = [common_spec.LinearSpec() for _ in range(3)]
            self.set_linear(
                split_layers[0], layer.self_attn.q_proj, quant_type=quant_type
            )
            self.set_linear(
                split_layers[1], layer.self_attn.k_proj, quant_type=quant_type
            )
            self.set_linear(
                split_layers[2], layer.self_attn.v_proj, quant_type=quant_type
            )

            if quant_type == common_spec.Quantization.CT2:
                utils.fuse_linear(layer_spec.self_attention.linear[0], split_layers)
            else:
                cc_dim = 1 if quant_type == common_spec.Quantization.AWQ_GEMM else 0
                utils.fuse_linear_prequant(
                    layer_spec.self_attention.linear[0], split_layers, cc_dim
                )

            self.set_linear(
                layer_spec.self_attention.linear[1],
                layer.self_attn.o_proj,
                quant_type=quant_type,
            )

            layer_spec.ffn = self.set_feed_forward(
                layer_spec.ffn, layer.mlp, quant_type
            )

            delattr(layer, "self_attn")
            delattr(layer, "mlp")
            gc.collect()

    def set_feed_forward(self, spec, module, quant_type):
        self.set_linear(spec.linear_0, module.gate_proj, quant_type=quant_type)
        self.set_linear(spec.linear_0_noact, module.up_proj, quant_type=quant_type)
        self.set_linear(spec.linear_1, module.down_proj, quant_type=quant_type)
        return spec


@register_loader("Qwen3MoeConfig")
class Qwen3MoeLoader(Qwen3Loader):
    def get_model_spec(self, model):
        if model.config.hidden_act not in ("silu", "swish"):
            raise ValueError("Qwen3 MoE requires SwiGLU activation")
        spec = super().get_model_spec(model)
        _set_decoder_attention_windows(spec, model.config)
        return spec

    @property
    def architecture_name(self):
        return "Qwen3MoeForCausalLM"

    def set_feed_forward(self, spec, module, quant_type):
        if not hasattr(module, "experts"):
            return super().set_feed_forward(spec, module, quant_type)
        return self.set_moe_feed_forward(
            spec, module, quant_type, ("gate_proj", "up_proj", "down_proj")
        )


@register_loader("Qwen3_5TextConfig")
@register_loader("Qwen3_5Config")
class Qwen3_5Loader(Qwen3Loader):
    """Qwen3.5/3.8 dense text model: gated DeltaNet and gated full-attention layers."""

    @property
    def architecture_name(self):
        return "Qwen3_5ForCausalLM"

    def get_model_class(self, config, default_class):
        if config.__class__.__name__ == "Qwen3_5Config":
            default_class = transformers.Qwen3_5ForConditionalGeneration

        # Preserve the checkpoint's FP32 DeltaNet weights during BF16/FP16 loading.
        class Qwen3_5Model(default_class):
            _keep_in_fp32_modules_strict = {"linear_attn.norm", "linear_attn.A_log"}

        return Qwen3_5Model

    def get_model_spec(self, model):
        config = getattr(model.config, "text_config", model.config)
        if getattr(model.config, "quantization_config", None):
            raise NotImplementedError(
                "Pre-quantized Qwen3.5 checkpoints are not supported"
            )
        if config.attention_bias:
            raise NotImplementedError(
                "Qwen3.5/3.8 checkpoints with attention_bias=True are not supported"
            )
        if config.num_key_value_heads >= config.num_attention_heads:
            raise NotImplementedError(
                "Qwen3.5/3.8 gated attention requires grouped-query attention"
            )

        rope = config.rope_parameters
        if rope.get("rope_type", "default") != "default":
            raise NotImplementedError("Qwen3.5 RoPE type '%s'" % rope["rope_type"])
        head_dim = config.head_dim
        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            config.num_hidden_layers,
            config.num_attention_heads,
            activation=common_spec.Activation.SWISH,
            pre_norm=True,
            ffn_glu=True,
            rms_norm=True,
            rotary_dim=int(head_dim * rope.get("partial_rotary_factor", 1.0)),
            rotary_interleave=False,
            rotary_base=rope["rope_theta"],
            num_heads_kv=config.num_key_value_heads,
            head_dim=head_dim,
            qk_norm=True,
        )
        self.set_decoder(
            spec.decoder, getattr(model.model, "language_model", model.model), config
        )
        self.set_linear(spec.decoder.projection, model.lm_head)
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = ModelLoader.get_vocabulary(self, model, tokenizer)
        config = getattr(model.config, "text_config", model.config)
        tokens.extend(
            "<extra_id_%d>" % i for i in range(config.vocab_size - len(tokens))
        )
        return tokens

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token or tokenizer.pad_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token or ""
        config.layer_norm_epsilon = getattr(
            model.config, "text_config", model.config
        ).rms_norm_eps

    def set_layer_norm(self, spec, layer_norm):
        # Apply the +1 in FP32 inside the RMSNorm kernel.
        spec.gamma = layer_norm.weight
        spec.layer_norm_use_residual = True

    def set_decoder(self, spec, module, config):
        spec.scale_embeddings = False
        self.set_embeddings(spec.embeddings, module.embed_tokens)
        self.set_layer_norm(spec.layer_norm, module.norm)

        for layer_spec, layer, kind in zip(
            spec.layer, module.layers, config.layer_types
        ):
            self.set_layer_norm(
                layer_spec.ffn.layer_norm, layer.post_attention_layernorm
            )
            self.set_linear(layer_spec.ffn.linear_0, layer.mlp.gate_proj)
            self.set_linear(layer_spec.ffn.linear_0_noact, layer.mlp.up_proj)
            self.set_linear(layer_spec.ffn.linear_1, layer.mlp.down_proj)

            if kind == "linear_attention":
                module_ = layer.linear_attn
                delattr(layer_spec, "self_attention")
                attn = attention_spec.GatedDeltaNetAttentionSpec(
                    config.linear_num_key_heads,
                    config.linear_num_value_heads,
                    config.linear_key_head_dim,
                    config.linear_value_head_dim,
                )
                layer_spec.linear_attention = attn
                self.set_layer_norm(attn.layer_norm, layer.input_layernorm)
                attn.in_proj.weight = torch.cat(
                    [
                        module_.in_proj_qkv.weight,
                        module_.in_proj_z.weight,
                        module_.in_proj_b.weight,
                        module_.in_proj_a.weight,
                    ]
                )
                attn.conv_kernel = module_.conv1d.weight.squeeze(1)
                attn.a_log = module_.A_log.float()
                attn.dt_bias = module_.dt_bias.float()
                attn.norm.gamma = module_.norm.weight
                self.set_linear(attn.out_proj, module_.out_proj)
                delattr(layer, "linear_attn")
            elif kind == "full_attention":
                module_ = layer.self_attn
                attn = layer_spec.self_attention
                self.set_layer_norm(attn.layer_norm, layer.input_layernorm)
                self.set_layer_norm(attn.q_norm, module_.q_norm)
                self.set_layer_norm(attn.k_norm, module_.k_norm)
                # q_proj rows are [heads, (query | gate), head_dim].
                q_proj = module_.q_proj.weight
                query, gate = (
                    q_proj.reshape(config.num_attention_heads, 2, config.head_dim, -1)
                    .transpose(0, 1)
                    .reshape(2, -1, q_proj.shape[-1])
                )
                attn.linear[0].weight = torch.cat(
                    [query, module_.k_proj.weight, module_.v_proj.weight, gate]
                )
                attn.output_gate = True
                self.set_linear(attn.linear[1], module_.o_proj)
                delattr(layer, "self_attn")
            else:
                raise NotImplementedError("Qwen3.5 layer type '%s'" % kind)
            delattr(layer, "mlp")
            gc.collect()


@register_loader("MixFormerSequentialConfig")
class MixFormerSequentialLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "AutoModelForCausalLM"

    def get_model_spec(self, model):
        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            num_layers=model.config.n_layer,
            num_heads=model.config.n_head,
            pre_norm=True,
            activation=_SUPPORTED_ACTIVATIONS[model.config.activation_function],
            rotary_dim=model.config.rotary_dim,
            rotary_interleave=False,
            parallel_residual=True,
            shared_layer_norm=True,
        )

        self.set_decoder(spec.decoder, model.layers)
        self.set_linear(spec.decoder.projection, model.layers[-1].linear)
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token

    def set_decoder(self, spec, module):
        spec.scale_embeddings = False
        self.set_embeddings(spec.embeddings, module[0].wte)
        self.set_layer_norm(spec.layer_norm, module[-1].ln)

        for layer_spec, layer in zip(spec.layer, module[1:-1]):
            self.set_layer_norm(layer_spec.shared_layer_norm, layer.ln)
            self.set_linear(layer_spec.self_attention.linear[0], layer.mixer.Wqkv)
            self.set_linear(layer_spec.self_attention.linear[1], layer.mixer.out_proj)
            self.set_linear(layer_spec.ffn.linear_0, layer.mlp.fc1)
            self.set_linear(layer_spec.ffn.linear_1, layer.mlp.fc2)


@register_loader("PhiConfig")
class PhiLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "AutoModelForCausalLM"

    def get_model_spec(self, model):
        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            num_layers=model.config.n_layer,
            num_heads=model.config.n_head,
            pre_norm=True,
            activation=_SUPPORTED_ACTIVATIONS[model.config.activation_function],
            rotary_dim=model.config.rotary_dim,
            rotary_interleave=False,
            parallel_residual=True,
            shared_layer_norm=True,
        )

        self.set_decoder(spec.decoder, model.transformer)
        self.set_linear(spec.decoder.projection, model.lm_head.linear)
        self.set_layer_norm(spec.decoder.layer_norm, model.lm_head.ln)
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token

    def set_decoder(self, spec, module):
        spec.scale_embeddings = False
        self.set_embeddings(spec.embeddings, module.embd.wte)

        for layer_spec, layer in zip(spec.layer, module.h):
            self.set_layer_norm(layer_spec.shared_layer_norm, layer.ln)
            self.set_linear(layer_spec.self_attention.linear[0], layer.mixer.Wqkv)
            self.set_linear(layer_spec.self_attention.linear[1], layer.mixer.out_proj)
            self.set_linear(layer_spec.ffn.linear_0, layer.mlp.fc1)
            self.set_linear(layer_spec.ffn.linear_1, layer.mlp.fc2)


@register_loader("Phi3Config")
class Phi3Loader(ModelLoader):
    @property
    def architecture_name(self):
        return "AutoModelForCausalLM"

    def get_model_spec(self, model):
        num_layers = model.config.num_hidden_layers

        num_heads = model.config.num_attention_heads
        num_heads_kv = getattr(model.config, "num_key_value_heads", num_heads)
        if num_heads_kv == num_heads:
            num_heads_kv = None

        original_max_position_embeddings = getattr(
            model.config, "original_max_position_embeddings", 0
        )
        max_position_embeddings = getattr(model.config, "max_position_embeddings", 0)
        # transformers 4.x: rope_scaling["type"]; 5.x: rope_parameters["rope_type"].
        rope_scaling = getattr(model.config, "rope_scaling", None) or {}
        rope_type = rope_scaling.get("type") or rope_scaling.get("rope_type")
        if rope_type not in (None, "default"):
            rotary_scaling_type = _SUPPORTED_ROPE_SCALING.get(rope_type)
            rotary_scaling_factor = rope_scaling.get("factor", 1)

            if rotary_scaling_type is None:
                raise NotImplementedError(
                    "RoPE scaling type '%s' is not yet implemented. "
                    "The following RoPE scaling types are currently supported: %s"
                    % (rope_type, ", ".join(_SUPPORTED_ROPE_SCALING.keys()))
                )
        else:
            rotary_scaling_type = None
            rotary_scaling_factor = 1

        # Check for AWQ quantization config
        quantization_config = getattr(model.config, "quantization_config", None)
        if quantization_config:
            quant_type = None
            if quantization_config.quant_method == "awq":
                quant_type = _get_awq_quantization_type(quantization_config)
            if quant_type is None:
                raise NotImplementedError(
                    "Quantization type '%s' is not yet implemented. "
                    "The following Quantization types are currently supported: %s"
                    % (
                        quantization_config.quant_method,
                        ", ".join(_SUPPORTED_QUANTIZATION.keys()),
                    )
                )
            quant_group_size = quantization_config.group_size
            quant_bits = quantization_config.bits
        else:
            quant_type = common_spec.Quantization.CT2
            quant_group_size = None
            quant_bits = None

        # Phi-4-mini rotates only part of each head (5.x keeps the factor in rope_scaling).
        partial_rotary_factor = getattr(
            model.config, "partial_rotary_factor", None
        ) or rope_scaling.get("partial_rotary_factor", 1.0)
        head_dim = model.config.hidden_size // num_heads
        rotary_dim = (
            int(head_dim * partial_rotary_factor) if partial_rotary_factor < 1 else 0
        )

        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            num_layers,
            num_heads,
            activation=common_spec.Activation.SWISH,
            pre_norm=True,
            ffn_glu=True,
            rms_norm=True,
            rotary_dim=rotary_dim,
            rotary_interleave=False,
            rotary_scaling_type=rotary_scaling_type,
            rotary_scaling_factor=rotary_scaling_factor,
            rotary_base=getattr(model.config, "rope_theta", None)
            or rope_scaling.get("rope_theta", 10000),
            original_max_position_embeddings=original_max_position_embeddings,
            max_position_embeddings=max_position_embeddings,
            num_heads_kv=num_heads_kv,
            quant_type=quant_type,
            quant_group_size=quant_group_size,
            quant_bits=quant_bits,
        )

        self.set_decoder(spec.decoder, model.model, quant_type)
        self.set_linear(spec.decoder.projection, model.lm_head)
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token
        config.layer_norm_epsilon = model.config.rms_norm_eps

    def set_layer_norm(self, spec, layer_norm):
        spec.gamma = layer_norm.weight

    def set_rotary_embeddings(
        self, spec, rotary_scaling_long_factor, rotary_scaling_short_factor
    ):
        spec.rotary_scaling_long_factor = torch.tensor(
            rotary_scaling_long_factor, dtype=torch.float32
        )
        spec.rotary_scaling_short_factor = torch.tensor(
            rotary_scaling_short_factor, dtype=torch.float32
        )

    def set_decoder(self, spec, module, quant_type=common_spec.Quantization.CT2):
        spec.scale_embeddings = False
        rope_scaling = getattr(module.config, "rope_scaling", None) or {}
        self.set_embeddings(spec.embeddings, module.embed_tokens)
        self.set_layer_norm(spec.layer_norm, module.norm)

        for layer_spec, layer in zip(spec.layer, module.layers):
            self.set_layer_norm(
                layer_spec.self_attention.layer_norm, layer.input_layernorm
            )
            self.set_layer_norm(
                layer_spec.ffn.layer_norm, layer.post_attention_layernorm
            )

            self.set_linear(
                layer_spec.self_attention.linear[0],
                layer.self_attn.qkv_proj,
                quant_type=quant_type,
            )
            self.set_linear(
                layer_spec.self_attention.linear[1],
                layer.self_attn.o_proj,
                quant_type=quant_type,
            )
            # The factors are on rotary_emb in older transformers, only in the config in newer ones.
            rotary_emb = getattr(layer.self_attn, "rotary_emb", None)
            factors = [
                getattr(rotary_emb, name, rope_scaling.get(name))
                for name in ("long_factor", "short_factor")
            ]
            if None not in factors:
                self.set_rotary_embeddings(layer_spec.self_attention, *factors)

            # Handle gate_up_proj differently for AWQ vs regular models
            if quant_type == common_spec.Quantization.CT2:
                gate_proj, up_proj = layer.mlp.gate_up_proj.weight.chunk(2, dim=0)
                layer_spec.ffn.linear_0.weight = gate_proj
                layer_spec.ffn.linear_0_noact.weight = up_proj
            else:
                # AWQ: chunk qweight, scales, and qzeros. GEMM stores the output
                # features on axis 1; GEMV stores them on axis 0.
                chunk_dim = 1 if quant_type == common_spec.Quantization.AWQ_GEMM else 0
                gate_qweight, up_qweight = layer.mlp.gate_up_proj.qweight.chunk(
                    2, dim=chunk_dim
                )
                gate_scales, up_scales = layer.mlp.gate_up_proj.scales.chunk(
                    2, dim=chunk_dim
                )
                gate_qzeros, up_qzeros = layer.mlp.gate_up_proj.qzeros.chunk(
                    2, dim=chunk_dim
                )

                layer_spec.ffn.linear_0.weight = gate_qweight
                layer_spec.ffn.linear_0.weight_scale = gate_scales
                layer_spec.ffn.linear_0.weight_zero = gate_qzeros

                layer_spec.ffn.linear_0_noact.weight = up_qweight
                layer_spec.ffn.linear_0_noact.weight_scale = up_scales
                layer_spec.ffn.linear_0_noact.weight_zero = up_qzeros

            self.set_linear(
                layer_spec.ffn.linear_1, layer.mlp.down_proj, quant_type=quant_type
            )

            delattr(layer, "self_attn")
            delattr(layer, "mlp")
            gc.collect()


@register_loader("RWConfig")
class RWLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "AutoModelForCausalLM"

    def get_falcon_spec(self, model):
        self._num_layers = model.config.n_layer
        self._num_heads = model.config.n_head
        self._num_heads_kv = getattr(model.config, "n_head_kv", None)
        self._num_kv_attr = "num_kv"

    def get_model_spec(self, model):
        self.get_falcon_spec(model)

        if getattr(model.config, "new_decoder_architecture", False)
            and not getattr(model.config, "multi_query", False):
            num_heads_kv = self._num_heads_kv
        else:
            num_heads_kv = 1

        shared_layer_norm = False
        if model.config.parallel_attn and (not hasattr(model.config, 'num_ln_in_parallel_attn') or
           model.config.num_ln_in_parallel_attn != 2):
           shared_layer_norm = True

        spec = transformer_spec.TransformerDecoderModelSpec.from_config(
            self._num_layers,
            self._num_heads,
            pre_norm=True,
            activation=common_spec.Activation.GELU,
            alibi=model.config.alibi,
            alibi_use_positive_positions=True,
            scale_alibi=True,
            rotary_dim=0 if model.config.rotary else None,
            rotary_interleave=False,
            parallel_residual=model.config.parallel_attn,
            shared_layer_norm=shared_layer_norm,
            num_heads_kv=num_heads_kv,
        )

        self.set_decoder(spec.decoder, model.transformer)
        self.set_linear(spec.decoder.projection, model.lm_head)
        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.eos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.eos_token

    def set_decoder(self, spec, module):
        spec.scale_embeddings = False
        self.set_embeddings(spec.embeddings, module.word_embeddings)
        self.set_layer_norm(spec.layer_norm, module.ln_f)

        for layer_spec, layer in zip(spec.layer, module.h):
            if hasattr(layer, "ln_attn"):
                self.set_layer_norm(layer_spec.input_layer_norm, layer.ln_attn)
                self.set_layer_norm(layer_spec.post_attention_layer_norm, layer.ln_mlp)
            elif hasattr(layer_spec, "shared_layer_norm"):
                self.set_layer_norm(layer_spec.shared_layer_norm, layer.input_layernorm)
            else:
                self.set_layer_norm(
                    layer_spec.self_attention.layer_norm, layer.input_layernorm
                )
                self.set_layer_norm(
                    layer_spec.ffn.layer_norm, layer.post_attention_layernorm
                )

            num_kv = getattr(layer.self_attention, self._num_kv_attr)
            if num_kv == 1:
                self.set_linear(
                    layer_spec.self_attention.linear[0],
                    layer.self_attention.query_key_value,
                )
            else:
                self.set_qkv_linear(
                    layer_spec.self_attention.linear[0],
                    layer.self_attention.query_key_value,
                    layer.self_attention.num_heads,
                    num_kv if num_kv < layer.self_attention.num_heads else None,
                )

            self.set_linear(
                layer_spec.self_attention.linear[1], layer.self_attention.dense
            )

            self.set_linear(layer_spec.ffn.linear_0, layer.mlp.dense_h_to_4h)
            self.set_linear(layer_spec.ffn.linear_1, layer.mlp.dense_4h_to_h)

    def set_qkv_linear(self, spec, module, num_heads, num_kv=None):
        weight = module.weight

        if num_kv is None:
            weight = weight.reshape(num_heads, 3, -1, weight.shape[-1])
            weight = weight.transpose(0, 1)
            weight = weight.reshape(-1, weight.shape[-1])
        else:
            head_dim = weight.shape[0] // (num_heads + num_kv * 2)
            weight = weight.reshape(
                -1, num_heads // num_kv + 2, head_dim, weight.shape[-1]
            )
            q, k, v = weight.split([num_heads // num_kv, 1, 1], dim=1)
            weight = torch.cat(
                [
                    q.reshape(num_heads * head_dim, -1),
                    k.reshape(num_kv * head_dim, -1),
                    v.reshape(num_kv * head_dim, -1),
                ]
            )

        spec.weight = weight

        if module.bias is not None:
            bias = module.bias

            if num_kv is None:
                bias = bias.reshape(num_heads, 3, -1)
                bias = bias.transpose(0, 1)
                bias = bias.reshape(-1)
            else:
                bias = bias.reshape(-1, num_heads // num_kv + 2, head_dim)
                q, k, v = bias.split([num_heads // num_kv, 1, 1], dim=1)
                bias = torch.cat(
                    [
                        q.reshape(num_heads * head_dim),
                        k.reshape(num_kv * head_dim),
                        v.reshape(num_kv * head_dim),
                    ]
                )

            spec.bias = bias


@register_loader("FalconConfig")
class FalconLoader(RWLoader):
    def get_falcon_spec(self, model):
        self._num_layers = model.config.num_hidden_layers
        self._num_heads = model.config.num_attention_heads
        self._num_heads_kv = getattr(model.config, "num_kv_heads", None)
        self._num_kv_attr = "num_kv_heads"


@register_loader("DistilBertConfig")
class DistilBertLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "DistilBertModel"

    def get_model_spec(self, model):
        encoder_spec = transformer_spec.TransformerEncoderSpec(
            model.config.n_layers,
            model.config.n_heads,
            pre_norm=False,
            activation=_SUPPORTED_ACTIVATIONS[model.config.activation],
            layernorm_embedding=True,
        )
        spec = transformer_spec.TransformerEncoderModelSpec(
            encoder_spec,
        )

        spec.encoder.scale_embeddings = False

        self.set_embeddings(
            spec.encoder.embeddings[0], model.embeddings.word_embeddings
        )
        self.set_position_encodings(
            spec.encoder.position_encodings, model.embeddings.position_embeddings
        )
        self.set_layer_norm(
            spec.encoder.layernorm_embedding, model.embeddings.LayerNorm
        )

        for layer_spec, layer in zip(spec.encoder.layer, model.transformer.layer):
            split_layers = [common_spec.LinearSpec() for _ in range(3)]
            self.set_linear(split_layers[0], layer.attention.q_lin)
            self.set_linear(split_layers[1], layer.attention.k_lin)
            self.set_linear(split_layers[2], layer.attention.v_lin)
            utils.fuse_linear(layer_spec.self_attention.linear[0], split_layers)

            self.set_linear(
                layer_spec.self_attention.linear[1], layer.attention.out_lin
            )
            self.set_layer_norm(
                layer_spec.self_attention.layer_norm, layer.sa_layer_norm
            )

            self.set_linear(layer_spec.ffn.linear_0, layer.ffn.lin1)
            self.set_linear(layer_spec.ffn.linear_1, layer.ffn.lin2)
            self.set_layer_norm(layer_spec.ffn.layer_norm, layer.output_layer_norm)

        return spec

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.unk_token = tokenizer.unk_token
        config.layer_norm_epsilon = 1e-12


@register_loader("BertConfig")
class BertLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "BertModel"

    def get_model_spec(self, model):
        assert (
            getattr(model.config, "position_embedding_type", "absolute") == "absolute"
        )

        encoder_spec = transformer_spec.TransformerEncoderSpec(
            model.config.num_hidden_layers,
            model.config.num_attention_heads,
            pre_norm=False,
            activation=_SUPPORTED_ACTIVATIONS[model.config.hidden_act],
            layernorm_embedding=True,
            num_source_embeddings=2,
            embeddings_merge=common_spec.EmbeddingsMerge.ADD,
        )

        spec = transformer_spec.TransformerEncoderModelSpec(
            encoder_spec,
            pooling_layer=True,
            pooling_activation=common_spec.Activation.Tanh,
        )

        spec.encoder.scale_embeddings = False

        self.set_embeddings(
            spec.encoder.embeddings[0], model.embeddings.word_embeddings
        )
        self.set_embeddings(
            spec.encoder.embeddings[1], model.embeddings.token_type_embeddings
        )
        self.set_position_encodings(
            spec.encoder.position_encodings, model.embeddings.position_embeddings
        )
        self.set_layer_norm(
            spec.encoder.layernorm_embedding, model.embeddings.LayerNorm
        )

        self.set_linear(spec.pooler_dense, model.pooler.dense)

        for layer_spec, layer in zip(spec.encoder.layer, model.encoder.layer):
            split_layers = [common_spec.LinearSpec() for _ in range(3)]
            self.set_linear(split_layers[0], layer.attention.self.query)
            self.set_linear(split_layers[1], layer.attention.self.key)
            self.set_linear(split_layers[2], layer.attention.self.value)
            utils.fuse_linear(layer_spec.self_attention.linear[0], split_layers)

            self.set_linear(
                layer_spec.self_attention.linear[1], layer.attention.output.dense
            )
            self.set_layer_norm(
                layer_spec.self_attention.layer_norm, layer.attention.output.LayerNorm
            )

            self.set_linear(layer_spec.ffn.linear_0, layer.intermediate.dense)
            self.set_linear(layer_spec.ffn.linear_1, layer.output.dense)
            self.set_layer_norm(layer_spec.ffn.layer_norm, layer.output.LayerNorm)

        return spec

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)

        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)

        return tokens

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.unk_token = tokenizer.unk_token
        config.layer_norm_epsilon = model.config.layer_norm_eps


@register_loader("XLMRobertaConfig")
class XLMRobertaLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "XLMRobertaForSequenceClassification"

    def get_model_spec(self, model):
        assert (
            getattr(model.config, "position_embedding_type", "absolute") == "absolute"
        )

        encoder_spec = transformer_spec.TransformerEncoderSpec(
            model.config.num_hidden_layers,
            model.config.num_attention_heads,
            pre_norm=False,
            activation=_SUPPORTED_ACTIVATIONS[model.config.hidden_act],
            layernorm_embedding=True,
            num_source_embeddings=2,
            embeddings_merge=common_spec.EmbeddingsMerge.ADD,
        )

        if model.roberta.pooler is None:
            pooling_layer = False
        else:
            pooling_layer = True

        spec = transformer_spec.TransformerEncoderModelSpec(
            encoder_spec,
            pooling_layer=pooling_layer,
            pooling_activation=common_spec.Activation.Tanh,
        )

        spec.encoder.scale_embeddings = False

        self.set_embeddings(
            spec.encoder.embeddings[0], model.roberta.embeddings.word_embeddings
        )
        self.set_embeddings(
            spec.encoder.embeddings[1], model.roberta.embeddings.token_type_embeddings
        )
        self.set_position_encodings(
            spec.encoder.position_encodings,
            model.roberta.embeddings.position_embeddings,
        )
        self.set_layer_norm(
            spec.encoder.layernorm_embedding, model.roberta.embeddings.LayerNorm
        )
        if pooling_layer:
            self.set_linear(spec.pooler_dense, model.roberta.pooler.dense)

        for layer_spec, layer in zip(spec.encoder.layer, model.roberta.encoder.layer):
            split_layers = [common_spec.LinearSpec() for _ in range(3)]
            self.set_linear(split_layers[0], layer.attention.self.query)
            self.set_linear(split_layers[1], layer.attention.self.key)
            self.set_linear(split_layers[2], layer.attention.self.value)
            utils.fuse_linear(layer_spec.self_attention.linear[0], split_layers)

            self.set_linear(
                layer_spec.self_attention.linear[1], layer.attention.output.dense
            )
            self.set_layer_norm(
                layer_spec.self_attention.layer_norm, layer.attention.output.LayerNorm
            )

            self.set_linear(layer_spec.ffn.linear_0, layer.intermediate.dense)
            self.set_linear(layer_spec.ffn.linear_1, layer.output.dense)
            self.set_layer_norm(layer_spec.ffn.layer_norm, layer.output.LayerNorm)

        return spec

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.unk_token = tokenizer.unk_token
        config.layer_norm_epsilon = model.config.layer_norm_eps

    def set_position_encodings(self, spec, module):
        spec.encodings = module.weight
        offset = getattr(module, "padding_idx", 0)
        if offset > 0:
            spec.encodings = spec.encodings[offset + 1 :]


@register_loader("RobertaConfig")
class RobertaLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "RobertaModel"

    def get_model_spec(self, model):
        assert (
            getattr(model.config, "position_embedding_type", "absolute") == "absolute"
        )

        encoder_spec = transformer_spec.TransformerEncoderSpec(
            model.config.num_hidden_layers,
            model.config.num_attention_heads,
            pre_norm=False,
            activation=_SUPPORTED_ACTIVATIONS[model.config.hidden_act],
            layernorm_embedding=True,
            num_source_embeddings=2,
            embeddings_merge=common_spec.EmbeddingsMerge.ADD,
        )

        if model.pooler is None:
            pooling_layer = False
        else:
            pooling_layer = True

        spec = transformer_spec.TransformerEncoderModelSpec(
            encoder_spec,
            pooling_layer=pooling_layer,
            pooling_activation=common_spec.Activation.Tanh,
        )

        spec.encoder.scale_embeddings = False

        self.set_embeddings(
            spec.encoder.embeddings[0], model.embeddings.word_embeddings
        )
        self.set_embeddings(
            spec.encoder.embeddings[1], model.embeddings.token_type_embeddings
        )
        self.set_position_encodings(
            spec.encoder.position_encodings,
            model.embeddings.position_embeddings,
        )
        self.set_layer_norm(
            spec.encoder.layernorm_embedding, model.embeddings.LayerNorm
        )
        if pooling_layer:
            self.set_linear(spec.pooler_dense, model.pooler.dense)

        for layer_spec, layer in zip(spec.encoder.layer, model.encoder.layer):
            split_layers = [common_spec.LinearSpec() for _ in range(3)]
            self.set_linear(split_layers[0], layer.attention.self.query)
            self.set_linear(split_layers[1], layer.attention.self.key)
            self.set_linear(split_layers[2], layer.attention.self.value)
            utils.fuse_linear(layer_spec.self_attention.linear[0], split_layers)

            self.set_linear(
                layer_spec.self_attention.linear[1], layer.attention.output.dense
            )
            self.set_layer_norm(
                layer_spec.self_attention.layer_norm, layer.attention.output.LayerNorm
            )

            self.set_linear(layer_spec.ffn.linear_0, layer.intermediate.dense)
            self.set_linear(layer_spec.ffn.linear_1, layer.output.dense)
            self.set_layer_norm(layer_spec.ffn.layer_norm, layer.output.LayerNorm)

        return spec

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.unk_token = tokenizer.unk_token
        config.layer_norm_epsilon = model.config.layer_norm_eps

    def set_position_encodings(self, spec, module):
        spec.encodings = module.weight
        offset = getattr(module, "padding_idx", 0)
        if offset > 0:
            spec.encodings = spec.encodings[offset + 1 :]


@register_loader("CamembertConfig")
class CamembertLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "CamembertModel"

    def get_model_spec(self, model):
        assert (
            getattr(model.config, "position_embedding_type", "absolute") == "absolute"
        )

        encoder_spec = transformer_spec.TransformerEncoderSpec(
            model.config.num_hidden_layers,
            model.config.num_attention_heads,
            pre_norm=False,
            activation=_SUPPORTED_ACTIVATIONS[model.config.hidden_act],
            layernorm_embedding=True,
            num_source_embeddings=2,
            embeddings_merge=common_spec.EmbeddingsMerge.ADD,
        )

        if model.pooler is None:
            pooling_layer = False
        else:
            pooling_layer = True

        spec = transformer_spec.TransformerEncoderModelSpec(
            encoder_spec,
            pooling_layer=pooling_layer,
            pooling_activation=common_spec.Activation.Tanh,
        )

        spec.encoder.scale_embeddings = False

        self.set_embeddings(
            spec.encoder.embeddings[0], model.embeddings.word_embeddings
        )
        self.set_embeddings(
            spec.encoder.embeddings[1], model.embeddings.token_type_embeddings
        )
        self.set_position_encodings(
            spec.encoder.position_encodings,
            model.embeddings.position_embeddings,
        )
        self.set_layer_norm(
            spec.encoder.layernorm_embedding, model.embeddings.LayerNorm
        )
        if pooling_layer:
            self.set_linear(spec.pooler_dense, model.pooler.dense)

        for layer_spec, layer in zip(spec.encoder.layer, model.encoder.layer):
            split_layers = [common_spec.LinearSpec() for _ in range(3)]
            self.set_linear(split_layers[0], layer.attention.self.query)
            self.set_linear(split_layers[1], layer.attention.self.key)
            self.set_linear(split_layers[2], layer.attention.self.value)
            utils.fuse_linear(layer_spec.self_attention.linear[0], split_layers)

            self.set_linear(
                layer_spec.self_attention.linear[1], layer.attention.output.dense
            )
            self.set_layer_norm(
                layer_spec.self_attention.layer_norm, layer.attention.output.LayerNorm
            )

            self.set_linear(layer_spec.ffn.linear_0, layer.intermediate.dense)
            self.set_linear(layer_spec.ffn.linear_1, layer.output.dense)
            self.set_layer_norm(layer_spec.ffn.layer_norm, layer.output.LayerNorm)

        return spec

    def set_vocabulary(self, spec, tokens):
        spec.register_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.unk_token = tokenizer.unk_token
        config.layer_norm_epsilon = model.config.layer_norm_eps

    def set_position_encodings(self, spec, module):
        spec.encodings = module.weight
        offset = getattr(module, "padding_idx", 0)
        if offset > 0:
            spec.encodings = spec.encodings[offset + 1 :]


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--model",
        required=True,
        help=(
            "Name of the pretrained model to download, "
            "or path to a directory containing the pretrained model."
        ),
    )
    parser.add_argument(
        "--activation_scales",
        help=(
            "Path to the pre-computed activation scales. Models may "
            "use them to rescale some weights to smooth the intermediate activations "
            "and improve the quantization accuracy. See "
            "https://github.com/mit-han-lab/smoothquant."
        ),
    )
    parser.add_argument(
        "--copy_files",
        nargs="+",
        help=(
            "List of filenames to copy from the Hugging Face model to the converted "
            "model directory."
        ),
    )
    parser.add_argument(
        "--revision",
        help="Revision of the model to download from the Hugging Face Hub.",
    )
    parser.add_argument(
        "--low_cpu_mem_usage",
        action="store_true",
        help="Enable the flag low_cpu_mem_usage when loading the model with from_pretrained.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Allow converting models using custom code.",
    )

    Converter.declare_arguments(parser)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit a local Drama 3 checkpoint without loading weights.",
    )
    parser.add_argument(
        "--report", type=Path, help="Write a Drama 3 conversion report as JSON."
    )
    args = parser.parse_args()
    converter = TransformersConverter(
        args.model,
        activation_scales=args.activation_scales,
        copy_files=args.copy_files,
        load_as_float16=args.quantization in ("float16", "int8_float16"),
        revision=args.revision,
        low_cpu_mem_usage=args.low_cpu_mem_usage,
        trust_remote_code=args.trust_remote_code,
    )
    if args.dry_run or args.report:
        if converter._get_drama3_path() is None:
            parser.error("--dry-run and --report require a local Drama 3 checkpoint")
    if args.dry_run:
        if args.vocab_mapping:
            parser.error("Drama 3 does not support vocabulary mapping")
        report = converter.inspect(args.quantization)
        print(
            json.dumps(
                {key: value for key, value in report.items() if key != "mappings"},
                indent=2,
            )
        )
    else:
        converter.convert_from_args(args)
    if args.report:
        converter.write_report(args.report)


if __name__ == "__main__":
    main()


# Cross-attention heads that are highly correlated to the word-level timing,
# i.e. the alignment between audio and text tokens.
# Obtained from https://github.com/openai/whisper/blob/v20231106/whisper/__init__.py#L32-L47
_WHISPER_ALIGNMENT_HEADS = {
    "openai/whisper-tiny.en": [
        (1, 0),
        (2, 0),
        (2, 5),
        (3, 0),
        (3, 1),
        (3, 2),
        (3, 3),
        (3, 4),
    ],
    "openai/whisper-tiny": [(2, 2), (3, 0), (3, 2), (3, 3), (3, 4), (3, 5)],
    "openai/whisper-base.en": [(3, 3), (4, 7), (5, 1), (5, 5), (5, 7)],
    "openai/whisper-base": [
        (3, 1),
        (4, 2),
        (4, 3),
        (4, 7),
        (5, 1),
        (5, 2),
        (5, 4),
        (5, 6),
    ],
    "openai/whisper-small.en": [
        (6, 6),
        (7, 0),
        (7, 3),
        (7, 8),
        (8, 2),
        (8, 5),
        (8, 7),
        (9, 0),
        (9, 4),
        (9, 8),
        (9, 10),
        (10, 0),
        (10, 1),
        (10, 2),
        (10, 3),
        (10, 6),
        (10, 11),
        (11, 2),
        (11, 4),
    ],
    "openai/whisper-small": [
        (5, 3),
        (5, 9),
        (8, 0),
        (8, 4),
        (8, 7),
        (8, 8),
        (9, 0),
        (9, 7),
        (9, 9),
        (10, 5),
    ],
    "openai/whisper-medium.en": [
        (11, 4),
        (14, 1),
        (14, 12),
        (14, 14),
        (15, 4),
        (16, 0),
        (16, 4),
        (16, 9),
        (17, 12),
        (17, 14),
        (18, 7),
        (18, 10),
        (18, 15),
        (20, 0),
        (20, 3),
        (20, 9),
        (20, 14),
        (21, 12),
    ],
    "openai/whisper-medium": [(13, 15), (15, 4), (15, 15), (16, 1), (20, 0), (23, 4)],
    "openai/whisper-large": [
        (9, 19),
        (11, 2),
        (11, 4),
        (11, 17),
        (22, 7),
        (22, 11),
        (22, 17),
        (23, 2),
        (23, 15),
    ],
    "openai/whisper-large-v2": [
        (10, 12),
        (13, 17),
        (16, 11),
        (16, 12),
        (16, 13),
        (17, 15),
        (17, 16),
        (18, 4),
        (18, 11),
        (18, 19),
        (19, 11),
        (21, 2),
        (21, 3),
        (22, 3),
        (22, 9),
        (22, 12),
        (23, 5),
        (23, 7),
        (23, 13),
        (25, 5),
        (26, 1),
        (26, 12),
        (27, 15),
    ],
    "openai/whisper-large-v3": [
        (7, 0),
        (10, 17),
        (12, 18),
        (13, 12),
        (16, 1),
        (17, 14),
        (19, 11),
        (21, 4),
        (24, 1),
        (25, 6),
    ],
}


# Paper: https://arxiv.org/pdf/2504.06225
@register_loader("T5GemmaConfig")
class T5GemmaLoader(ModelLoader):
    @property
    def architecture_name(self):
        return "T5GemmaForConditionalGeneration"

    def set_layer_norm(self, spec, layer_norm):
        spec.gamma = layer_norm.weight.data.float() + 1.0

    def get_model_spec(self, model):
        encoder_config = model.config.encoder
        decoder_config = model.config.decoder
        sliding_window = getattr(model.config, "sliding_window", 4096)

        encoder_num_heads = encoder_config.num_attention_heads
        encoder_num_heads_kv = getattr(
            encoder_config, "num_key_value_heads", encoder_num_heads
        )
        if encoder_num_heads_kv == encoder_num_heads:
            encoder_num_heads_kv = None

        encoder = transformer_spec.TransformerEncoderSpec(
            encoder_config.num_hidden_layers,
            encoder_config.num_attention_heads,
            pre_norm=True,
            activation=_SUPPORTED_ACTIVATIONS[encoder_config.hidden_activation],
            ffn_glu=True,
            rms_norm=True,
            rotary_dim=encoder_config.head_dim,
            rotary_interleave=False,
            rotary_base=getattr(encoder_config, "rope_theta", 10000),
            sliding_window=sliding_window,
            pre_post_layer_norm=True,
            num_heads_kv=encoder_num_heads_kv,
            head_dim=encoder_config.head_dim,
        )

        decoder_num_heads = decoder_config.num_attention_heads
        decoder_num_heads_kv = getattr(
            decoder_config, "num_key_value_heads", decoder_num_heads
        )
        if decoder_num_heads_kv == decoder_num_heads:
            decoder_num_heads_kv = None

        decoder = transformer_spec.TransformerDecoderSpec(
            decoder_config.num_hidden_layers,
            decoder_config.num_attention_heads,
            pre_norm=True,
            activation=_SUPPORTED_ACTIVATIONS[decoder_config.hidden_activation],
            ffn_glu=True,
            rms_norm=True,
            with_encoder_attention=True,
            rotary_dim=decoder_config.head_dim,
            rotary_interleave=False,
            rotary_base=getattr(decoder_config, "rope_theta", 10000),
            sliding_window=sliding_window,
            pre_post_layer_norm=True,
            external_pre_post_encoder_layers=True,
            num_heads_kv=decoder_num_heads_kv,
            head_dim=decoder_config.head_dim,
        )

        spec = transformer_spec.TransformerSpec(encoder, decoder)

        self.set_encoder(spec.encoder, model.model.encoder, encoder_config)

        self.set_decoder(
            spec.decoder,
            model.model.decoder,
            decoder_config,
            common_spec.Quantization.CT2,
        )

        # Tie_word_embeddings
        self.set_linear(spec.decoder.projection, model.model.decoder.embed_tokens)
        final_softcap = getattr(decoder_config, "final_logit_softcapping", None)
        if final_softcap is not None and final_softcap > 0:
            spec.decoder.final_logit_softcapping = np.float32(final_softcap)
        return spec

    def set_vocabulary(self, spec, tokens):
        spec.register_source_vocabulary(tokens)
        spec.register_target_vocabulary(tokens)

    def set_config(self, config, model, tokenizer):
        config.bos_token = tokenizer.bos_token
        config.eos_token = tokenizer.eos_token
        config.unk_token = tokenizer.unk_token

        if hasattr(model.config, "encoder"):
            config.layer_norm_epsilon = model.config.encoder.rms_norm_eps
        elif hasattr(model.config, "rms_norm_eps"):
            config.layer_norm_epsilon = model.config.rms_norm_eps
        else:
            config.layer_norm_epsilon = 1e-6

        config.decoder_start_token = tokenizer.bos_token

    def set_encoder(
        self, spec, encoder, encoder_config, quant_type=common_spec.Quantization.CT2
    ):
        spec.scale_embeddings = True

        encoder_emb_spec = (
            spec.embeddings[0] if isinstance(spec.embeddings, list) else spec.embeddings
        )

        self.set_embeddings(encoder_emb_spec, encoder.embed_tokens)
        encoder_emb_spec.multiply_by_sqrt_depth = encoder_config.hidden_size**0.5
        self.set_layer_norm(spec.layer_norm, encoder.norm)

        module = encoder
        for i, (layer_spec, layer) in enumerate(zip(spec.layer, module.layers)):
            self.set_layer_norm(
                layer_spec.input_layer_norm, layer.pre_self_attn_layernorm
            )
            self.set_layer_norm(
                layer_spec.post_attention_layer_norm, layer.post_self_attn_layernorm
            )

            # T5GemmaSelfAttention
            qkv_split_layers = [common_spec.LinearSpec() for _ in range(3)]
            self.set_linear(
                qkv_split_layers[0], layer.self_attn.q_proj, quant_type=quant_type
            )
            self.set_linear(
                qkv_split_layers[1], layer.self_attn.k_proj, quant_type=quant_type
            )
            self.set_linear(
                qkv_split_layers[2], layer.self_attn.v_proj, quant_type=quant_type
            )
            utils.fuse_linear(layer_spec.self_attention.linear[0], qkv_split_layers)
            softcap = getattr(encoder_config, "attn_logit_softcapping", None)
            if softcap:
                layer_spec.self_attention.attn_logit_softcapping = np.float32(softcap)
            self.set_linear(
                layer_spec.self_attention.linear[1],
                layer.self_attn.o_proj,
                quant_type=quant_type,
            )

            # T5GemmaRMSNorm
            self.set_layer_norm(
                layer_spec.pre_feedforward_layer_norm, layer.pre_feedforward_layernorm
            )
            # T5GemmaRMSNorm
            self.set_layer_norm(
                layer_spec.post_feedforward_layer_norm, layer.post_feedforward_layernorm
            )

            # T5GemmaMLP
            self.set_linear(
                layer_spec.ffn.linear_0, layer.mlp.gate_proj, quant_type=quant_type
            )
            self.set_linear(
                layer_spec.ffn.linear_0_noact, layer.mlp.up_proj, quant_type=quant_type
            )
            self.set_linear(
                layer_spec.ffn.linear_1, layer.mlp.down_proj, quant_type=quant_type
            )

            # Clean up
            delattr(layer, "self_attn")
            delattr(layer, "mlp")
            gc.collect()

    def set_decoder(
        self, spec, module, decoder_config, quant_type=common_spec.Quantization.CT2
    ):
        spec.scale_embeddings = True
        spec.start_from_zero_embedding = False

        self.set_embeddings(spec.embeddings, module.embed_tokens)
        spec.embeddings.multiply_by_sqrt_depth = decoder_config.hidden_size**0.5
        self.set_layer_norm(spec.layer_norm, module.norm)

        for i, (layer_spec, layer) in enumerate(zip(spec.layer, module.layers)):
            # Self-attention block
            self.set_layer_norm(
                layer_spec.input_layer_norm, layer.pre_self_attn_layernorm
            )
            self.set_layer_norm(
                layer_spec.post_attention_layer_norm, layer.post_self_attn_layernorm
            )

            # T5GemmaSelfAttention - QKV projections
            qkv_split_layers = [common_spec.LinearSpec() for _ in range(3)]
            self.set_linear(
                qkv_split_layers[0], layer.self_attn.q_proj, quant_type=quant_type
            )
            self.set_linear(
                qkv_split_layers[1], layer.self_attn.k_proj, quant_type=quant_type
            )
            self.set_linear(
                qkv_split_layers[2], layer.self_attn.v_proj, quant_type=quant_type
            )
            utils.fuse_linear(layer_spec.self_attention.linear[0], qkv_split_layers)
            softcap = getattr(decoder_config, "attn_logit_softcapping", None)
            if softcap:
                layer_spec.self_attention.attn_logit_softcapping = np.float32(softcap)
            self.set_linear(
                layer_spec.self_attention.linear[1],
                layer.self_attn.o_proj,
                quant_type=quant_type,
            )

            # Pre and post cross-attention layer norm
            self.set_layer_norm(
                layer_spec.external_pre_encoder_attention_layer_norm,
                layer.pre_cross_attn_layernorm,
            )

            self.set_layer_norm(
                layer_spec.external_post_encoder_attention_layer_norm,
                layer.post_cross_attn_layernorm,
            )

            softcap = getattr(decoder_config, "attn_logit_softcapping", None)
            if softcap:
                layer_spec.attention.attn_logit_softcapping = np.float32(softcap)

            # Cross-attention Q projection
            self.set_linear(
                layer_spec.attention.linear[0],
                layer.cross_attn.q_proj,
                quant_type=quant_type,
            )

            # Cross-attention K+V fused
            kv_split_layers = [common_spec.LinearSpec() for _ in range(2)]
            self.set_linear(
                kv_split_layers[0],
                layer.cross_attn.k_proj,
                quant_type=quant_type,
            )
            self.set_linear(
                kv_split_layers[1],
                layer.cross_attn.v_proj,
                quant_type=quant_type,
            )
            utils.fuse_linear(layer_spec.attention.linear[1], kv_split_layers)

            # Cross-attention output projection
            self.set_linear(
                layer_spec.attention.linear[2],
                layer.cross_attn.o_proj,
                quant_type=quant_type,
            )

            # Feed-forward block
            self.set_layer_norm(
                layer_spec.pre_feedforward_layer_norm, layer.pre_feedforward_layernorm
            )
            self.set_layer_norm(
                layer_spec.post_feedforward_layer_norm, layer.post_feedforward_layernorm
            )

            # T5GemmaMLP
            self.set_linear(
                layer_spec.ffn.linear_0, layer.mlp.gate_proj, quant_type=quant_type
            )
            self.set_linear(
                layer_spec.ffn.linear_0_noact, layer.mlp.up_proj, quant_type=quant_type
            )
            self.set_linear(
                layer_spec.ffn.linear_1, layer.mlp.down_proj, quant_type=quant_type
            )

            # Clean up
            delattr(layer, "self_attn")
            delattr(layer, "cross_attn")
            delattr(layer, "mlp")
            gc.collect()


@register_loader("T5Gemma2Config")
class T5Gemma2Loader(ModelLoader):
    @property
    def architecture_name(self):
        return "T5Gemma2ForConditionalGeneration"

    def _side_kwargs(self, side_config):
        num_heads = side_config.num_attention_heads
        num_heads_kv = getattr(side_config, "num_key_value_heads", num_heads)
        if num_heads_kv == num_heads:
            num_heads_kv = None
        head_dim = side_config.head_dim
        rope_params = getattr(side_config, "rope_parameters", {}) or {}
        global_theta = rope_params.get("full_attention", {}).get(
            "rope_theta", getattr(side_config, "rope_theta", 1_000_000)
        )
        return dict(
            num_layers=side_config.num_hidden_layers,
            num_heads=num_heads,
            pre_norm=True,
            activation=_SUPPORTED_ACTIVATIONS[side_config.hidden_activation],
            ffn_glu=True,
            rms_norm=True,
            rotary_dim=head_dim,
            rotary_interleave=False,
            rotary_scaling_type=attention_spec.RotaryScalingType.Linear,
            rotary_scaling_factor=1,
            rotary_base=global_theta,
            sliding_window=getattr(side_config, "sliding_window", 0),
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            qk_norm=True,
            pre_post_layer_norm=True,
        )

    def _apply_layer_types(self, side_config, spec_layers):
        layer_types = getattr(side_config, "layer_types", None)
        if not layer_types:
            return
        rope_params = getattr(side_config, "rope_parameters", {}) or {}
        global_theta = rope_params.get("full_attention", {}).get(
            "rope_theta", 1_000_000
        )
        local_theta = rope_params.get("sliding_attention", {}).get("rope_theta", 10_000)
        sliding_window = getattr(side_config, "sliding_window", 0)
        full_attn_params = rope_params.get("full_attention", {})
        full_rope_type = full_attn_params.get("rope_type", "default")
        full_rope_factor = full_attn_params.get("factor", 1.0)
        for layer_type, layer_spec in zip(layer_types, spec_layers):
            attn = layer_spec.self_attention
            if layer_type == "full_attention":
                attn.rotary_base = np.dtype("float32").type(global_theta)
                attn.sliding_window = np.dtype("int32").type(0)
                if full_rope_type == "linear":
                    attn.rotary_scaling_factor = np.dtype("float32").type(
                        full_rope_factor
                    )
            else:
                attn.rotary_base = np.dtype("float32").type(local_theta)
                attn.sliding_window = np.dtype("int32").type(sliding_window)

    def get_model_spec(self, model):
        encoder_config = model.config.encoder.text_config
        decoder_config = model.config.decoder

        encoder = transformer_spec.TransformerEncoderSpec(
            **self._side_kwargs(encoder_config)
        )
        decoder = transformer_spec.TransformerDecoderSpec(
            **self._side_kwargs(decoder_config),
            with_encoder_attention=True,
            merged_encoder_attention=True,
        )
        spec = transformer_spec.TransformerSpec(encoder, decoder)

        self.set_encoder(spec.encoder, model.model.encoder.text_model)
        self._apply_layer_types(encoder_config, spec.encoder.layer)

        self.set_decoder(spec.decoder, model.model.decoder)
        self._apply_layer_types(decoder_config, spec.decoder.layer)

        lm_head = getattr(model.lm_head, "out_proj", model.lm_head)
        if hasattr(lm_head, "weight"):
            self.set_linear(spec.decoder.projection, lm_head)
        else:
            self.set_linear(spec.decoder.projection, model.model.decoder.embed_tokens)
        return spec

    def set_vocabulary(self, spec, tokens):
        spec.register_source_vocabulary(tokens)
        spec.register_target_vocabulary(tokens)

    def get_vocabulary(self, model, tokenizer):
        tokens = super().get_vocabulary(model, tokenizer)
        extra_ids = model.config.vocab_size - len(tokens)
        for i in range(extra_ids):
            tokens.append("<extra_id_%d>" % i)
        return tokens

    def set_config(self, config, model, tokenizer):
        config.bos_token = getattr(tokenizer, "bos_token", None)
        config.eos_token = getattr(tokenizer, "eos_token", None)
        config.unk_token = getattr(tokenizer, "unk_token", None)
        config.decoder_start_token = getattr(tokenizer, "bos_token", None)
        config.layer_norm_epsilon = model.config.encoder.text_config.rms_norm_eps

    def set_encoder(self, spec, encoder):
        encoder_emb_spec = (
            spec.embeddings[0] if isinstance(spec.embeddings, list) else spec.embeddings
        )
        self.set_embeddings(encoder_emb_spec, encoder.embed_tokens)
        self.set_layer_norm(spec.layer_norm, encoder.norm)
        embed_scale = getattr(encoder.embed_tokens, "embed_scale", None)
        spec.scale_embeddings = float(embed_scale) if embed_scale is not None else False

        for layer_spec, layer in zip(spec.layer, encoder.layers):
            self.set_layer_norm(
                layer_spec.input_layer_norm, layer.pre_self_attn_layernorm
            )
            self.set_layer_norm(
                layer_spec.post_attention_layer_norm, layer.post_self_attn_layernorm
            )
            self._set_self_attention(layer_spec.self_attention, layer)
            self.set_layer_norm(
                layer_spec.pre_feedforward_layer_norm, layer.pre_feedforward_layernorm
            )
            self.set_layer_norm(
                layer_spec.post_feedforward_layer_norm, layer.post_feedforward_layernorm
            )
            self.set_linear(layer_spec.ffn.linear_0, layer.mlp.gate_proj)
            self.set_linear(layer_spec.ffn.linear_0_noact, layer.mlp.up_proj)
            self.set_linear(layer_spec.ffn.linear_1, layer.mlp.down_proj)
            delattr(layer, "self_attn")
            delattr(layer, "mlp")
            gc.collect()

    def set_decoder(self, spec, module, quant_type=common_spec.Quantization.CT2):
        # The decoder's canonical FP32 initialization uses this original scalar.
        # Loading weights in BF16 otherwise rounds its nonpersistent buffer.
        embed_scale = getattr(
            module.embed_tokens,
            "scalar_embed_scale",
            getattr(module.embed_tokens, "embed_scale", None),
        )
        spec.scale_embeddings = float(embed_scale) if embed_scale is not None else False
        spec.start_from_zero_embedding = False
        self.set_embeddings(spec.embeddings, module.embed_tokens)
        self.set_layer_norm(spec.layer_norm, module.norm)

        for layer_spec, layer in zip(spec.layer, module.layers):
            attn_spec = layer_spec.self_attention
            self.set_layer_norm(
                layer_spec.input_layer_norm, layer.pre_self_attn_layernorm
            )
            self.set_layer_norm(
                layer_spec.post_attention_layer_norm, layer.post_self_attn_layernorm
            )
            # Merged attention: same K/V projections feed both self-attn and cross-attn.
            # Save them again as a fused memory_kv linear so the runtime can project
            # encoder memory through them at inference time.
            kv_split = [common_spec.LinearSpec() for _ in range(2)]
            self.set_linear(kv_split[0], layer.self_attn.k_proj, quant_type=quant_type)
            self.set_linear(kv_split[1], layer.self_attn.v_proj, quant_type=quant_type)
            utils.fuse_linear(attn_spec.memory_kv, kv_split)

            self._set_self_attention(attn_spec, layer, quant_type=quant_type)

            self.set_layer_norm(
                layer_spec.pre_feedforward_layer_norm, layer.pre_feedforward_layernorm
            )
            self.set_layer_norm(
                layer_spec.post_feedforward_layer_norm, layer.post_feedforward_layernorm
            )
            self.set_linear(
                layer_spec.ffn.linear_0, layer.mlp.gate_proj, quant_type=quant_type
            )
            self.set_linear(
                layer_spec.ffn.linear_0_noact, layer.mlp.up_proj, quant_type=quant_type
            )
            self.set_linear(
                layer_spec.ffn.linear_1, layer.mlp.down_proj, quant_type=quant_type
            )
            delattr(layer, "self_attn")
            delattr(layer, "mlp")
            gc.collect()

    def _set_self_attention(
        self, attn_spec, layer, quant_type=common_spec.Quantization.CT2
    ):
        # T5Gemma2 wraps self-attn pre/post norms on the layer (not inside attention).
        # We map them via input_layer_norm/post_attention_layer_norm on the layer spec.
        qkv_split = [common_spec.LinearSpec() for _ in range(3)]
        self.set_linear(qkv_split[0], layer.self_attn.q_proj, quant_type=quant_type)
        self.set_linear(qkv_split[1], layer.self_attn.k_proj, quant_type=quant_type)
        self.set_linear(qkv_split[2], layer.self_attn.v_proj, quant_type=quant_type)
        utils.fuse_linear(attn_spec.linear[0], qkv_split)
        self.set_linear(
            attn_spec.linear[1], layer.self_attn.o_proj, quant_type=quant_type
        )
        self.set_layer_norm(attn_spec.q_norm, layer.self_attn.q_norm)
        self.set_layer_norm(attn_spec.k_norm, layer.self_attn.k_norm)

    def set_layer_norm(self, spec, layer_norm):
        # T5Gemma2 applies the offset in FP32, even with BF16 source weights.
        # Adding in BF16 first can lose the unit offset for large trained norms.
        spec.gamma = layer_norm.weight.data.float() + 1.0
