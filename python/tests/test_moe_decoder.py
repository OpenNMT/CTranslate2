"""Local, deterministic complete decoder tests; no model downloads."""

import copy

import numpy as np
import pytest
import test_utils

import ctranslate2


def _host(storage):
    if storage.dtype == ctranslate2.DataType.bfloat16:
        storage = storage.to(ctranslate2.DataType.float32)
    return np.array(storage.to_device(ctranslate2.Device.cpu), copy=True).astype(
        np.float32
    )


@pytest.mark.parametrize(
    "architecture",
    [
        "qwen3_moe",
        "qwen3_moe_top1",
        "qwen3_moe_all",
        "qwen3_moe_mixed",
        "qwen3_moe_default_head_dim",
        "qwen2_moe_wide_head_dim",
        "mixtral",
        "mixtral_window",
        "qwen3_moe_window",
        "qwen3_moe_mqa",
        "qwen3_moe_mqa_window",
        "qwen2_moe",
        "qwen2_moe_normalized",
        "qwen3",
    ],
)
@pytest.mark.parametrize(
    "backend",
    [
        "cpu",
        pytest.param("cuda_float32", marks=test_utils.require_cuda),
        pytest.param("mps", marks=test_utils.require_mps),
        pytest.param("mps_float32", marks=test_utils.require_mps),
    ],
)
def test_tiny_decoder_logits_greedy_and_cache(tmp_path, architecture, backend):
    _check_tiny_decoder(tmp_path, architecture, backend)


@pytest.mark.parametrize(
    "device,dtype",
    [
        ("cpu", "float32"),
        pytest.param("cuda", "float16", marks=test_utils.require_cuda),
        pytest.param("cuda", "bfloat16", marks=test_utils.require_cuda),
        pytest.param("mps", "float16", marks=test_utils.require_mps),
        pytest.param("mps", "bfloat16", marks=test_utils.require_mps),
    ],
)
@pytest.mark.parametrize("topk", [2, 4])
def test_qwen2_moe_prefill_and_cache(tmp_path, device, dtype, topk):
    if dtype not in ctranslate2.get_supported_compute_types(device):
        pytest.skip(f"{device} does not support {dtype}")
    _check_tiny_decoder(tmp_path, "qwen2_moe", device, dtype=dtype, prefill_topk=topk)


def _check_tiny_decoder(
    tmp_path,
    architecture,
    backend,
    matched_precision=False,
    awq_group_size=64,
    floating_projection=None,
    dtype=None,
    prefill_topk=None,
):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers", minversion="4.51.3")
    from ctranslate2.converters.transformers import (
        MixtralLoader,
        Qwen2MoeLoader,
        Qwen3Loader,
        Qwen3MoeLoader,
    )

    torch.set_num_threads(2)
    torch.manual_seed(42)
    options = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1 if "mqa" in architecture else 2,
        head_dim=8,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
    )
    awq = backend.startswith("mps_awq")
    if prefill_topk:
        options.update(vocab_size=32)
    if awq:
        options.update(hidden_size=128, intermediate_size=256, head_dim=32)
    if architecture == "qwen3_moe_default_head_dim":
        options.pop("head_dim")
    elif architecture == "qwen2_moe_wide_head_dim":
        options["head_dim"] = 12
    if architecture.startswith("qwen3_moe"):
        config = transformers.Qwen3MoeConfig(
            **options,
            moe_intermediate_size=options["intermediate_size"],
            num_experts=4,
            num_experts_per_tok=(
                1
                if architecture.endswith("top1")
                else 4
                if architecture.endswith("all")
                else 2
            ),
            norm_topk_prob=True,
            use_sliding_window=architecture.endswith("window"),
            sliding_window=8,
            mlp_only_layers=[1] if architecture.endswith("mixed") else [],
        )
        model_class, loader = transformers.Qwen3MoeForCausalLM, Qwen3MoeLoader()
    elif architecture.startswith("mixtral"):
        config = transformers.MixtralConfig(
            **options,
            num_local_experts=4,
            num_experts_per_tok=2,
            sliding_window=8 if architecture.endswith("window") else None,
        )
        model_class, loader = transformers.MixtralForCausalLM, MixtralLoader()
    elif architecture.startswith("qwen2_moe"):
        config = transformers.Qwen2MoeConfig(
            **options,
            moe_intermediate_size=32 if prefill_topk else options["intermediate_size"],
            shared_expert_intermediate_size=48 if prefill_topk else 256 if awq else 40,
            num_experts=4,
            num_experts_per_tok=prefill_topk or 2,
            norm_topk_prob=architecture.endswith("normalized"),
            use_sliding_window=False,
        )
        model_class, loader = transformers.Qwen2MoeForCausalLM, Qwen2MoeLoader()
    else:
        config = transformers.Qwen3Config(**options)
        model_class, loader = transformers.Qwen3ForCausalLM, Qwen3Loader()
    config._attn_implementation = "eager"
    try:
        source = model_class(config).eval()
    except ValueError as error:
        if architecture != "qwen2_moe_wide_head_dim" or (
            "hidden_size must be divisible by num_heads" not in str(error)
        ):
            raise
        pytest.skip(
            "This Transformers version rejects custom Qwen2 MoE head dimensions"
        )
    if (
        architecture == "qwen2_moe_wide_head_dim"
        and source.model.layers[0].self_attn.q_proj.weight.shape[0] != 48
    ):
        pytest.skip(
            "This Transformers version ignores custom Qwen2 MoE head dimensions"
        )
    # The normalized Qwen2 fixture from Transformers 5.x has a discontinuous
    # TopK cutoff: random router rows select different experts after FP16
    # activation rounding, even with a correct FP32 router projection.
    # Signed, power-of-two multiples preserve two token-dependent expert pairs
    # and predictable binary scaling. Near-cutoff routing has a separate native
    # regression that compares identical representable inputs, not FP16 vs FP32
    # hidden states. AWQ format fixtures use the same stable routing margins;
    # separate native/model tests retain the original near-cutoff routers.
    # Do not change the seed or relax the logit/token assertions.
    with torch.no_grad():
        for name, module in source.named_modules():
            if (
                (
                    (architecture == "qwen2_moe_normalized" and not matched_precision)
                    or awq
                )
                and name.endswith(".gate")
                and tuple(module.weight.shape) == (4, options["hidden_size"])
            ):
                direction = module.weight[0].clone()
                for index, scale in enumerate((1.0, -1.0, 0.125, -0.125)):
                    module.weight[index].copy_(direction * scale)
    # Compare independent source arithmetic at the selected activation precision.
    reference_source = copy.deepcopy(source)
    if awq:
        from awq_expert_reference import quantize_source_experts

        quantize_source_experts(reference_source, awq_group_size, floating_projection)
    if matched_precision:
        # Preserve the original near-tied random router. Match MPS's explicit
        # precision boundaries instead of expecting FP32 and FP16 hidden states
        # to select the same experts. No routes or logits are forced/replayed.
        router_weights = {
            name: module.weight.detach().float().clone()
            for name, module in reference_source.named_modules()
            if name.endswith(".gate")
            and tuple(module.weight.shape) == (4, options["hidden_size"])
        }
        reference_source.half()
        for name, module in reference_source.named_modules():
            if name in router_weights:
                module.float()
                with torch.no_grad():
                    module.weight.copy_(router_weights[name])
        for block in reference_source.model.layers:
            if hasattr(block.mlp, "gate"):
                block.mlp.gate.float()
                block.mlp.gate.register_forward_pre_hook(
                    lambda module, args: (args[0].float(),)
                )
                # Newer Transformers routers cast scores to the projection's
                # dtype. Preserve the native boundary: FP32 logits/selection,
                # then activation-precision weights for expert aggregation.
                block.mlp.gate.register_forward_hook(
                    lambda module, args, result: (
                        (result[0], result[1].half(), result[2])
                        if isinstance(result, tuple) and len(result) == 3
                        else result
                    )
                )
    spec = loader.get_model_spec(copy.deepcopy(source))
    spec.register_vocabulary([f"t{i}" for i in range(config.vocab_size)])
    spec.config.bos_token = "t0"
    spec.config.eos_token = "t1"
    spec.config.unk_token = "t2"
    spec.config.layer_norm_epsilon = config.rms_norm_eps
    spec.validate()
    device = backend.split("_")[0]
    dtype = dtype or (
        "float32" if device == "cpu" or backend.endswith("_float32") else "float16"
    )
    spec.optimize(quantization=dtype)
    if awq:
        from awq_expert_reference import pack_experts

        pack_experts(
            spec, awq_group_size, backend.endswith("gemv"), floating_projection
        )
    spec.save(tmp_path)
    generator = ctranslate2.Generator(
        str(tmp_path),
        device=device,
        compute_type=dtype,
        flash_attention=backend.endswith("flash"),
        inter_threads=1,
        intra_threads=2,
    )
    tolerance = {"float32": 2e-5, "float16": 0.003, "bfloat16": 0.016}[dtype]
    if prefill_topk:
        prompts = [[3 + i % 28 for i in range(29)]]
        steps, repeats = 3, 1
    else:
        lengths = (7, 33, 65) if architecture.endswith("window") else (7, 33)
        prompts = [[3 + (i * 7) % 60 for i in range(length)] for length in lengths]
        steps, repeats = 4, 2
    for prompt in prompts:
        with torch.inference_mode():
            full = (
                reference_source(torch.tensor([prompt]), use_cache=False)
                .logits[0]
                .numpy()
            )
        actual = _host(generator.forward_batch([prompt]))[0]
        np.testing.assert_allclose(actual, full, atol=tolerance, rtol=0)
        for repeat in range(repeats):
            result = generator.generate_batch(
                [[f"t{i}" for i in prompt]],
                include_prompt_in_result=False,
                beam_size=1,
                sampling_topk=1,
                max_length=steps,
                min_length=steps,
                end_token=[],
                return_logits_vocab=True,
            )[0]
            ids = result.sequences_ids[0]
            assert len(ids) == len(result.logits[0]) == steps
            if repeat == 0:
                # Low-precision rounding can change a greedy choice. Compare
                # cached logits against the actual prefix returned by the decoder.
                cached = [full[-1]]
                with torch.inference_mode():
                    for i in range(1, steps):
                        logits = reference_source(
                            torch.tensor([prompt + ids[:i]]), use_cache=False
                        ).logits[0, -1]
                        cached.append(logits.numpy())
                cached = np.stack(cached)
            if not prefill_topk:
                assert ids == cached.argmax(axis=-1).tolist()
            # Includes the result-copy handoff after final hypothesis sorting.
            # Small GPU copies exposed stale/zero snapshots before that fix.
            actual_cached = np.stack(
                [_host(step).reshape(-1) for step in result.logits[0]]
            )
            np.testing.assert_allclose(actual_cached, cached, atol=tolerance, rtol=0)
        if prefill_topk:
            return
        log_probs = actual - np.logaddexp.reduce(actual, axis=-1, keepdims=True)
        scored = generator.score_batch([[f"t{i}" for i in prompt]], max_input_length=0)[
            0
        ]
        np.testing.assert_allclose(
            scored.log_probs,
            log_probs[:-1, prompt[1:]].diagonal(),
            # FP16 log-softmax stores the probability in half precision too.
            atol=0.003 if dtype == "float16" else 0.002,
            rtol=0,
        )

    # Different prompt lengths and multiple hypotheses exercise the sparse FFN
    # after cache expansion/reordering, including shrinking active beam batches.
    prompts = [[f"t{i}" for i in prompt] for prompt in prompts]
    options = dict(
        include_prompt_in_result=False,
        beam_size=4,
        num_hypotheses=4,
        max_length=4,
        min_length=4,
        end_token=[],
        return_scores=True,
    )
    batched = generator.generate_batch(prompts, **options)
    for prompt, result in zip(prompts, batched):
        single = generator.generate_batch([prompt], **options)[0]
        if dtype == "float32":
            assert result.sequences_ids == single.sequences_ids
        else:
            # FP16 batch shapes can reorder near-tied beam candidates. Check
            # their scores and independently score every returned hypothesis;
            # greedy token/logit comparisons above remain exact/unchanged.
            # Scores accumulate in FP16 before length normalization: allow
            # two representable score steps, not a relative token/logit budget.
            score_tolerance = 2 * float(
                np.max(np.abs(np.spacing(np.asarray(single.scores, dtype=np.float16))))
            )
            np.testing.assert_allclose(
                result.scores, single.scores, atol=score_tolerance, rtol=0
            )
            prefix = [int(token[1:]) for token in prompt]
            with torch.inference_mode():
                for output in (result, single):
                    for ids, score in zip(output.sequences_ids, output.scores):
                        logits = (
                            reference_source(
                                torch.tensor([prefix + ids]), use_cache=False
                            )
                            .logits[0, len(prefix) - 1 : -1]
                            .float()
                        )
                        expected = logits.log_softmax(-1)[torch.arange(len(ids)), ids]
                        assert abs(score - expected.mean().item()) <= max(
                            0.003, score_tolerance
                        )

    if architecture == "qwen3_moe" and backend == "mps":
        import os
        import subprocess
        import sys

        # The backend random counter is process-wide. A seed supplied before
        # device initialization must reproduce sampling in fresh processes.
        code = """
import sys, numpy as np, ctranslate2
ctranslate2.set_random_seed(42)
model = ctranslate2.Generator(sys.argv[1], device='mps', compute_type='float16',
                             inter_threads=1)
result = model.generate_batch([['t3', 't10', 't17', 't24', 't31', 't38', 't45']],
    include_prompt_in_result=False, beam_size=1, max_length=8, min_length=8,
    end_token=[], sampling_temperature=.6, sampling_topk=10, sampling_topp=.7,
    return_logits_vocab=True)[0]
logits = np.stack([np.array(x.to_device(ctranslate2.Device.cpu)).reshape(-1)
                   for x in result.logits[0]])
np.savez(sys.argv[2], ids=result.sequences_ids[0], logits=logits)
"""
        paths = [tmp_path / f"sampling-{i}.npz" for i in range(2)]
        for path in paths:
            child = subprocess.run(
                [sys.executable, "-c", code, str(tmp_path), str(path)],
                env=os.environ.copy(),
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert child.returncode == 0, child.stdout + child.stderr
        with np.load(paths[0]) as first, np.load(paths[1]) as second:
            np.testing.assert_array_equal(first["ids"], second["ids"])
            np.testing.assert_array_equal(first["logits"], second["logits"])
            for token, raw in zip(first["ids"], first["logits"]):
                order = np.lexsort((np.arange(raw.size), -raw.astype(np.float32)))[:10]
                scaled = (raw[order] * np.asarray(1 / 0.6, dtype=raw.dtype)).astype(
                    np.float32
                )
                probabilities = np.exp(scaled - scaled.max())
                probabilities /= probabilities.sum()
                allowed = order[(np.cumsum(probabilities) - probabilities) < 0.7]
                assert token in allowed


@test_utils.require_cuda
def test_cuda_shared_expert_float16_accumulates_in_float32(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers", minversion="4.51.3")
    from ctranslate2.converters.transformers import Qwen2MoeLoader

    if "float16" not in ctranslate2.get_supported_compute_types("cuda"):
        pytest.skip("float16 is not supported on this device")

    hidden, width = 1024, 64
    config = transformers.Qwen2MoeConfig(
        vocab_size=16,
        hidden_size=hidden,
        intermediate_size=width,
        moe_intermediate_size=width,
        shared_expert_intermediate_size=width,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=256,
        num_experts=2,
        num_experts_per_tok=1,
        norm_topk_prob=True,
        use_sliding_window=False,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
    )
    config._attn_implementation = "eager"
    source = transformers.Qwen2MoeForCausalLM(config).eval()
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.zero_()
        for module in source.modules():
            if "RMSNorm" in type(module).__name__:
                module.weight.fill_(1)
        # The MLP input is all ones. Each gate dot product is exactly 1, but its
        # partial sum reaches 102400, above the float16 range.
        source.model.embed_tokens.weight.fill_(1)
        source.lm_head.weight[0, 0] = 1
        source.lm_head.weight[1, -1] = 1
        shared = source.model.layers[0].mlp.shared_expert
        shared.gate_proj.weight[:, : hidden // 2] = 200
        shared.gate_proj.weight[:, hidden // 2 :] = -200
        shared.gate_proj.weight[:, -1] = -199
        shared.up_proj.weight.fill_(1 / hidden)
        shared.down_proj.weight[: hidden // 2] = 1 / width
        expected = source(torch.tensor([[3]])).logits[0, -1].numpy()

    spec = Qwen2MoeLoader().get_model_spec(source)
    spec.register_vocabulary([f"t{i}" for i in range(config.vocab_size)])
    spec.config.bos_token = "t0"
    spec.config.eos_token = "t1"
    spec.config.unk_token = "t2"
    spec.config.layer_norm_epsilon = config.rms_norm_eps
    spec.validate()
    spec.optimize(quantization="float16")
    spec.save(str(tmp_path))
    generator = ctranslate2.Generator(
        str(tmp_path), device="cuda", compute_type="float16"
    )
    logits = _host(generator.forward_batch([["t3"]]))[0, -1]
    np.testing.assert_allclose(logits, expected, rtol=0, atol=0.003)


def test_moe_spec_rejects_invalid_or_unsupported_routing():
    from ctranslate2.specs.transformer_spec import MoEFeedForwardSpec

    for experts, topk in ((0, 1), (4, 0), (4, 5)):
        with pytest.raises(ValueError):
            MoEFeedForwardSpec(experts, topk)
    assert MoEFeedForwardSpec(4, 2, normalize_topk=False).normalize_topk == 0


@test_utils.require_mps
@pytest.mark.parametrize("backend", ["mps"])
def test_original_qwen2_near_cutoff_matches_fp16_reference(tmp_path, backend):
    _check_tiny_decoder(
        tmp_path, "qwen2_moe_normalized", backend, matched_precision=True
    )


def test_moe_loaders_reject_unsupported_attention_schedules():
    from types import SimpleNamespace

    from ctranslate2.converters.transformers import _set_decoder_attention_windows
    from ctranslate2.specs.transformer_spec import TransformerDecoderModelSpec

    for kinds, window in (
        (["linear_attention"], 8),
        (["full_attention"] * 2, 8),
        (["sliding_attention"], 0),
    ):
        spec = TransformerDecoderModelSpec.from_config(1, 4)
        with pytest.raises(ValueError):
            _set_decoder_attention_windows(
                spec, SimpleNamespace(layer_types=kinds, sliding_window=window)
            )


def test_moe_window_schedule_keeps_full_attention_optimizations_enabled():
    from types import SimpleNamespace

    from ctranslate2.converters.transformers import _set_decoder_attention_windows
    from ctranslate2.specs.transformer_spec import TransformerDecoderModelSpec

    spec = TransformerDecoderModelSpec.from_config(3, 4)
    kinds = ["full_attention", "sliding_attention", "full_attention"]
    _set_decoder_attention_windows(
        spec, SimpleNamespace(layer_types=kinds, sliding_window=8)
    )
    for layer, kind in zip(spec.decoder.layer, kinds):
        assert layer.self_attention.absolute_window == (kind == "sliding_attention")
        assert layer.self_attention.sliding_window == (
            8 if kind == "sliding_attention" else 0
        )


@pytest.mark.parametrize("layout", ["gemm", "gemv"])
@pytest.mark.parametrize("floating_projection", ["gate_proj", "up_proj", "down_proj"])
@test_utils.require_mps
def test_partial_awq_routed_and_shared_expert_model(
    tmp_path, layout, floating_projection
):
    _check_tiny_decoder(
        tmp_path,
        "qwen2_moe",
        "mps_awq_" + layout,
        floating_projection=floating_projection,
    )


@test_utils.require_mps
@pytest.mark.parametrize(
    "architecture",
    ["qwen3_moe", "qwen2_moe", "qwen3_moe_default_head_dim", "qwen2_moe_wide_head_dim"],
)
@pytest.mark.parametrize("layout", ["gemm", "gemv"])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_awq_experts_logits_cache_shared_experts_and_beams(
    tmp_path, architecture, layout, group_size
):
    _check_tiny_decoder(
        tmp_path,
        architecture,
        "mps_awq_" + layout,
        matched_precision=True,
        awq_group_size=group_size,
    )


@pytest.mark.parametrize("layout", ["gemm", "gemv"])
@pytest.mark.parametrize(
    "floating",
    [
        None,
        "gate_proj",
        "up_proj",
        "down_proj",
        "shared_gate_proj",
        "shared_up_proj",
        "shared_down_proj",
    ],
)
def test_moe_converter_preserves_prequantized_experts_and_shared_expert(
    layout, floating
):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from ctranslate2.converters.transformers import Qwen2MoeLoader
    from ctranslate2.specs.common_spec import Quantization
    from ctranslate2.specs.model_spec import OPTIONAL
    from ctranslate2.specs.transformer_spec import FeedForwardSpec

    quantization = Quantization.AWQ_GEMM if layout == "gemm" else Quantization.AWQ_GEMV

    next_word = 0

    def linear():
        nonlocal next_word
        words = (
            torch.arange(64 * 8, dtype=torch.int32).reshape(64, 8) * 104729 + next_word
        )
        next_word += 1
        return SimpleNamespace(
            qweight=words,
            qzeros=torch.zeros(
                (1, 8) if layout == "gemm" else (64, 2), dtype=torch.int32
            ),
            scales=torch.ones(
                (1, 64) if layout == "gemm" else (64, 16), dtype=torch.float16
            ),
            bias=None,
        )

    def expert():
        return SimpleNamespace(gate_proj=linear(), up_proj=linear(), down_proj=linear())

    source = SimpleNamespace(
        gate=torch.nn.Linear(64, 2, bias=False),
        experts=[expert(), expert()],
        shared_expert=expert(),
        shared_expert_gate=torch.nn.Linear(64, 1, bias=False),
        top_k=2,
        norm_topk_prob=False,
    )
    if floating:
        shared = floating.startswith("shared_")
        projection = floating.removeprefix("shared_")
        setattr(
            source.shared_expert if shared else source.experts[0],
            projection,
            torch.nn.Linear(64, 64, bias=False),
        )
    spec = FeedForwardSpec(glu=True, rms_norm=True)
    spec.layer_norm.gamma = torch.ones(64)
    converted = Qwen2MoeLoader().set_moe_feed_forward(
        spec, source, quantization, ("gate_proj", "up_proj", "down_proj")
    )
    for target, expert in zip(
        [*converted.experts, converted.shared_expert],
        [*source.experts, source.shared_expert],
    ):
        for target_name, source_name in zip(
            ("linear_0", "linear_0_noact", "linear_1"),
            ("gate_proj", "up_proj", "down_proj"),
        ):
            target_projection = getattr(target, target_name)
            source_projection = getattr(expert, source_name)
            if hasattr(source_projection, "qweight"):
                assert target_projection.weight is source_projection.qweight
                assert target_projection.weight_zero is source_projection.qzeros
                assert target_projection.weight_scale is source_projection.scales
            else:
                assert target_projection.weight is source_projection.weight
                assert target_projection.weight_zero == OPTIONAL
    assert converted.shared_expert_gate.weight is source.shared_expert_gate.weight
    converted.validate()
    expected = {
        name: value.numpy().copy()
        for name, value in converted.variables().items()
        if (name.endswith("/weight") or name.endswith("/weight_zero"))
        and getattr(value, "dtype", None) == "int32"
    }
    # Distinct packed weights share identical zero points: optimization aliases
    # those zero points before converting the remaining floating-point tensors.
    converted.optimize("float16")
    variables = converted.variables()
    for name, words in expected.items():
        value = variables[name]
        while isinstance(value, str):
            value = variables[value]
        assert value.dtype == "int32", name
        np.testing.assert_array_equal(value.numpy(), words)


@pytest.mark.parametrize("layout", ["gemm", "gemv"])
def test_moe_converter_rejects_prequantized_stacked_experts(layout):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from ctranslate2.converters.transformers import Qwen3MoeLoader
    from ctranslate2.specs.common_spec import Quantization
    from ctranslate2.specs.transformer_spec import FeedForwardSpec

    source = SimpleNamespace(
        gate=torch.nn.Linear(64, 2, bias=False),
        experts=SimpleNamespace(
            gate_up_proj=torch.zeros((2, 128, 64), dtype=torch.int32),
            down_proj=torch.zeros((2, 64, 64), dtype=torch.int32),
        ),
        top_k=2,
        norm_topk_prob=True,
    )
    with pytest.raises(ValueError, match="Prequantized stacked"):
        Qwen3MoeLoader().set_moe_feed_forward(
            FeedForwardSpec(glu=True, rms_norm=True),
            source,
            Quantization.AWQ_GEMM if layout == "gemm" else Quantization.AWQ_GEMV,
            ("gate_proj", "up_proj", "down_proj"),
        )
