"""Download-free OmniVoice model parity, masks, and converter validation."""

import copy

from pathlib import Path

import numpy as np
import pytest
import test_utils

import ctranslate2


@pytest.fixture(scope="module", params=[1, 2, 4], ids=["mqa", "gqa", "mha"])
def omnivoice_case(request, tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers", minversion="4.57")
    from ctranslate2.converters.omnivoice import make_spec

    torch.manual_seed(73)
    config = dict(
        model_type="omnivoice",
        num_audio_codebook=3,
        audio_vocab_size=13,
        audio_mask_id=12,
        llm_config=dict(
            model_type="qwen3",
            vocab_size=37,
            hidden_size=24,
            num_hidden_layers=2,
            intermediate_size=40,
            num_attention_heads=4,
            num_key_value_heads=request.param,
            head_dim=8,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            attention_bias=False,
            hidden_act="silu",
            use_cache=False,
        ),
    )
    llm_config = transformers.Qwen3Config(**config["llm_config"])
    llm_config._attn_implementation = "eager"

    class Reference(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.llm = transformers.Qwen3Model(llm_config)
            self.audio_embeddings = torch.nn.Embedding(39, 24)
            self.audio_heads = torch.nn.Linear(24, 39, bias=False)
            torch.nn.init.normal_(self.audio_embeddings.weight, std=0.02)
            torch.nn.init.normal_(self.audio_heads.weight, std=0.02)

        def forward(self, ids, mask, lengths):
            text = self.llm.embed_tokens(ids[:, 0])
            shifted = ids * mask[:, None, :] + torch.arange(3)[None, :, None] * 13
            audio = self.audio_embeddings(shifted).sum(1)
            hidden = torch.where(mask[:, :, None].bool(), audio, text)
            time = ids.shape[-1]
            valid = torch.arange(time)[None, :] < lengths[:, None]
            attention_mask = torch.zeros((len(ids), 1, time, time))
            attention_mask.masked_fill_(~valid[:, None, None, :], -float("inf"))
            output = self.llm(
                inputs_embeds=hidden, attention_mask=attention_mask
            ).last_hidden_state
            return (
                self.audio_heads(output)
                .reshape(len(ids), time, 3, 13)
                .permute(0, 2, 1, 3)
            )

    source = Reference().eval()
    # Opposite signs in each weight pair avoid the 16-bit intermediate
    # saturation of pre-VNNI u8*s8 kernels. Keep random magnitudes so this
    # fixture tests model/converter parity across CPU backends at the same tolerance.
    with torch.no_grad():
        for module in source.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight[:, 0::2].abs_()
                module.weight[:, 1::2].abs_().neg_()
    state = {k: v.detach().numpy().copy() for k, v in source.state_dict().items()}
    spec = make_spec(config, state.__getitem__)
    spec.validate()
    spec.optimize(quantization="float32")
    path = tmp_path_factory.mktemp("omnivoice")
    spec.save(str(path))
    return source, str(path), config, state


def inputs():
    ids = np.array(
        [[[2, 5, 7, 12, 1, 4, 12]] * 3, [[3, 8, 12, 9, 12, 0, 0]] * 3],
        dtype=np.int32,
    )
    ids[:, 1, 3:5] = 6
    ids[:, 2, 3:5] = 10
    mask = np.array([[0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 0, 0]], dtype=np.int32)
    return ids, mask, np.array([7, 5], dtype=np.int32)


_types = [
    ("cpu", "float32", 2e-5),
    ("cpu", "int8_float32", 3e-2),
    pytest.param("mps", "float32", 2e-5, marks=test_utils.require_mps),
    pytest.param("mps", "float16", 3e-3, marks=test_utils.require_mps),
    pytest.param("mps", "bfloat16", 3e-2, marks=test_utils.require_mps),
    pytest.param("cuda", "float32", 2e-5, marks=test_utils.require_cuda),
    pytest.param("cuda", "float16", 3e-3, marks=test_utils.require_cuda),
    pytest.param("cuda", "bfloat16", 3e-2, marks=test_utils.require_cuda),
    pytest.param("cuda", "int8_float16", 3e-2, marks=test_utils.require_cuda),
]


@pytest.mark.parametrize("device,compute_type,tolerance", _types)
def test_omnivoice_bidirectional_audio_logits(
    omnivoice_case, device, compute_type, tolerance
):
    import torch

    if compute_type not in ctranslate2.get_supported_compute_types(device):
        pytest.skip("Requested compute type is unavailable")
    source, path, _, _ = omnivoice_case
    model = ctranslate2.models.OmniVoice(
        path, device=device, compute_type=compute_type, intra_threads=2
    )
    assert model.compute_type == compute_type
    ids, mask, lengths = inputs()
    views = [ctranslate2.StorageView.from_array(x) for x in (ids, mask, lengths)]
    actual = np.asarray(model.forward(*views).to(ctranslate2.DataType.float32))
    with torch.no_grad():
        reference = source(
            *[torch.from_numpy(x).long() for x in (ids, mask, lengths)]
        ).numpy()
    assert np.isfinite(actual).all()
    for row, length in enumerate(lengths):
        np.testing.assert_allclose(
            actual[row, :, :length], reference[row, :, :length], rtol=0, atol=tolerance
        )
    # Padding and batching must not change an item's live logits.
    for row, length in enumerate(lengths):
        alone = [
            np.ascontiguousarray(ids[row : row + 1, :, :length]),
            np.ascontiguousarray(mask[row : row + 1, :length]),
            lengths[row : row + 1],
        ]
        separate = np.asarray(
            model.forward(*[ctranslate2.StorageView.from_array(x) for x in alone]).to(
                ctranslate2.DataType.float32
            )
        )
        np.testing.assert_allclose(
            actual[row, :, :length], separate[0], rtol=0, atol=tolerance
        )


def test_omnivoice_future_audio_affects_earlier_logits(omnivoice_case):
    _, path, _, _ = omnivoice_case
    model = ctranslate2.models.OmniVoice(path, intra_threads=2)
    ids, mask, lengths = inputs()

    def run(data):
        return np.array(
            model.forward(
                *[ctranslate2.StorageView.from_array(x) for x in (data, mask, lengths)]
            ),
            copy=True,
        )

    before = run(ids)
    ids[0, :, -1] = 5
    after = run(ids)
    assert np.max(np.abs(before[0, :, 0] - after[0, :, 0])) > 1e-5


@pytest.mark.parametrize(
    "bad", ["negative-text", "audio-overflow", "mask", "length", "dtype"]
)
def test_omnivoice_rejects_invalid_inputs(omnivoice_case, bad):
    _, path, _, _ = omnivoice_case
    model = ctranslate2.models.OmniVoice(path, intra_threads=2)
    ids, mask, lengths = inputs()
    if bad == "negative-text":
        ids[0, 0, 0] = -1
    if bad == "audio-overflow":
        ids[0, 0, -1] = 13
    if bad == "mask":
        mask[0, 0] = 2
    if bad == "length":
        lengths[0] = 8
    if bad == "dtype":
        ids = ids.astype(np.float32)
    with pytest.raises(ValueError):
        model.forward(
            *[ctranslate2.StorageView.from_array(x) for x in (ids, mask, lengths)]
        )


@pytest.mark.parametrize(
    "override", [{"llm_config": {"model_type": "llama"}}, {"audio_mask_id": 13}]
)
def test_omnivoice_converter_rejects_unsupported_config(omnivoice_case, override):
    from ctranslate2.specs.omnivoice_spec import OmniVoiceSpec

    config = copy.deepcopy(omnivoice_case[2])
    config.update(override)
    with pytest.raises(ValueError):
        OmniVoiceSpec(config)


def _noise(seed, step, positions):
    with np.errstate(over="ignore"):
        x = np.uint32(seed) ^ (np.uint32(step) * np.uint32(0x9E3779B9))
        x = x ^ (positions.astype(np.uint32) * np.uint32(0x85EBCA6B))
        x ^= x >> 16
        x *= np.uint32(0x7FEB352D)
        x ^= x >> 15
        x *= np.uint32(0x846CA68B)
        x ^= x >> 16
    u = ((x >> 8).astype(np.float32) + np.float32(0.5)) / np.float32(16777216)
    return -np.log(-np.log(u + np.float32(1e-10)) + np.float32(1e-10))


def _reference_generate(
    source, ids, mask, lengths, targets, steps, guidance, temperature, seed
):
    import torch

    batch, books, time = ids.shape
    all_ids = np.full((batch * 2, books, time), 12, dtype=np.int32)
    all_ids[:batch] = ids
    all_mask = np.zeros((batch * 2, time), dtype=np.int32)
    all_mask[:batch] = mask
    for b, target in enumerate(targets):
        all_mask[batch + b, :target] = 1
    all_lengths = np.concatenate((lengths, targets))
    remaining = np.array(targets) * books
    ts = torch.linspace(0, 1, steps + 1)
    ts = (0.1 * ts / (1 - 0.9 * ts)).numpy()
    for step in range(steps):
        with torch.no_grad():
            logits = source(
                *[torch.from_numpy(x).long() for x in (all_ids, all_mask, all_lengths)]
            )
        for b, target in enumerate(targets):
            start = lengths[b] - target
            c = logits[b, :, start : lengths[b]]
            u = logits[batch + b, :, :target]
            # Preserve the reference's order of log_softmax and MASK exclusion.
            clp, ulp = c.log_softmax(-1), u.log_softmax(-1)
            lp = (clp + guidance * (clp - ulp)).log_softmax(-1)
            lp[..., 12] = -float("inf")
            confidence, prediction = lp.max(-1)
            scores = (
                confidence.numpy() - np.arange(books, dtype=np.float32)[:, None] * 5
            )
            if temperature:
                positions = np.arange(books * target).reshape(books, target)
                request_seed = seed[b] if isinstance(seed, (list, tuple)) else seed
                scores = scores / temperature + _noise(request_seed, step, positions)
            scores[all_ids[b, :, start : lengths[b]] != 12] = -float("inf")
            k = (
                remaining[b]
                if step + 1 == steps
                else min(
                    int(
                        np.ceil(np.float32(books * target) * (ts[step + 1] - ts[step]))
                    ),
                    remaining[b],
                )
            )
            selected = np.argsort(-scores.ravel(), kind="stable")[:k]
            tokens = all_ids[b, :, start : lengths[b]].copy()
            tokens.flat[selected] = prediction.numpy().flat[selected]
            all_ids[b, :, start : lengths[b]] = tokens
            all_ids[batch + b, :, :target] = tokens
            remaining[b] -= k
    return [
        all_ids[b, :, lengths[b] - target : lengths[b]]
        for b, target in enumerate(targets)
    ]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("mps", marks=test_utils.require_mps),
        pytest.param("cuda", marks=test_utils.require_cuda),
    ],
)
@pytest.mark.parametrize(
    "steps,guidance,temperature", [(1, 0, 0), (4, 2, 0), (32, 2, 5)]
)
def test_omnivoice_iterative_generation(
    omnivoice_case, device, steps, guidance, temperature
):
    source, path, _, _ = omnivoice_case
    model = ctranslate2.models.OmniVoice(
        path, device=device, compute_type="float32", intra_threads=2
    )
    ids, mask, lengths = inputs()
    ids[mask[:, None, :].repeat(3, axis=1).astype(bool)] = 12
    targets = [4, 3]
    kwargs = dict(
        num_steps=steps,
        guidance_scale=guidance,
        position_temperature=temperature,
        seed=17,
    )
    views = [ctranslate2.StorageView.from_array(x) for x in (ids, mask, lengths)]
    expected = _reference_generate(
        source, ids, mask, lengths, targets, steps, guidance, temperature, 17
    )
    actual = model.generate_tokens(*views, targets, **kwargs)
    repeated = model.generate_tokens(*views, targets, **kwargs)
    for output, repeat, reference in zip(actual, repeated, expected):
        np.testing.assert_array_equal(np.asarray(output), reference)
        np.testing.assert_array_equal(np.asarray(repeat), reference)
        assert (np.asarray(output) < 12).all()


@test_utils.require_cuda
def test_omnivoice_cuda_graph_reuses_changed_inputs_and_options(omnivoice_case):
    source, path, _, _ = omnivoice_case
    model = ctranslate2.models.OmniVoice(path, device="cuda", compute_type="float32")
    cases = [(17, 2, [7, 5], [4, 3]), (41, 0, [6, 4], [3, 2]), (73, 2, [7, 5], [4, 3])]
    for seed, guidance, item_lengths, targets in cases:
        ids, mask, _ = inputs()
        ids[mask[:, None, :].repeat(3, axis=1).astype(bool)] = 12
        ids[:, 0, 0] = 1 + seed % 10
        lengths = np.array(item_lengths, dtype=np.int32)
        expected = _reference_generate(
            source, ids, mask, lengths, targets, 4, guidance, 5, seed
        )
        actual = model.generate_tokens(
            *[ctranslate2.StorageView.from_array(x) for x in (ids, mask, lengths)],
            targets,
            num_steps=4,
            guidance_scale=guidance,
            position_temperature=5,
            seed=seed,
        )
        for output, reference in zip(actual, expected):
            np.testing.assert_array_equal(np.asarray(output), reference)


@test_utils.require_cuda
def test_omnivoice_cuda_graph_after_rope_cache_growth(omnivoice_case):
    _, path, _, _ = omnivoice_case
    model = ctranslate2.models.OmniVoice(path, device="cuda", compute_type="float32")
    ids, mask, lengths = inputs()
    ids[mask[:, None, :].repeat(3, axis=1).astype(bool)] = 12
    views = [ctranslate2.StorageView.from_array(x) for x in (ids, mask, lengths)]
    options = dict(num_steps=4, position_temperature=5, seed=17)
    expected = model.generate_tokens(*views, [4, 3], **options)

    # RoPE initially caches 2048 positions. A direct forward with 2049 positions
    # replaces those buffers while generation's captured shape stays the same.
    long_ids = np.ones((1, 3, 2049), dtype=np.int32)
    long_mask = np.zeros((1, 2049), dtype=np.int32)
    long_lengths = np.array([2049], dtype=np.int32)
    logits = model.forward(
        *[
            ctranslate2.StorageView.from_array(x)
            for x in (long_ids, long_mask, long_lengths)
        ]
    )
    assert np.isfinite(np.asarray(logits)).all()
    for _ in range(2):
        actual = model.generate_tokens(*views, [4, 3], **options)
        for output, reference in zip(actual, expected):
            np.testing.assert_array_equal(np.asarray(output), np.asarray(reference))


@pytest.fixture(scope="module")
def audio_decoder_case(omnivoice_case, tmp_path_factory):
    pytest.importorskip("transformers", minversion="5.3")
    import torch

    from transformers import DacConfig, HiggsAudioV2TokenizerConfig
    from transformers.models.dac.modeling_dac import DacDecoder
    from transformers.models.higgs_audio_v2_tokenizer.modeling_higgs_audio_v2_tokenizer import (
        HiggsAudioV2TokenizerModel,
        HiggsAudioV2TokenizerResidualVectorQuantization,
    )

    from ctranslate2.converters.omnivoice import make_spec
    from ctranslate2.specs.omnivoice_codec_spec import OmniVoiceAudioDecoderSpec

    torch.manual_seed(91)
    config = HiggsAudioV2TokenizerConfig(
        codebook_dim=4,
        codebook_size=12,
        target_bandwidths=[48],
        semantic_model_config={"model_type": "hubert", "hidden_size": 8},
        acoustic_model_config=DacConfig(
            hidden_size=4,
            decoder_hidden_size=16,
            upsampling_ratios=[3, 2],
            downsampling_ratios=[3, 2],
        ),
    )

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.quantizer = HiggsAudioV2TokenizerResidualVectorQuantization(config)
            self.fc2 = torch.nn.Linear(12, 4)
            self.acoustic_decoder = DacDecoder(config.acoustic_model_config)
            HiggsAudioV2TokenizerModel._adjust_dac_decoder(self.acoustic_decoder)
            with torch.no_grad():
                for q in self.quantizer.quantizers:
                    q.codebook.embed.normal_(std=0.1)
                self.acoustic_decoder.conv2.bias.fill_(2.5)

        def forward(self, codes):
            hidden = self.quantizer.decode(codes.transpose(0, 1))
            hidden = self.fc2(hidden.transpose(1, 2)).transpose(1, 2)
            return self.acoustic_decoder(hidden)

    source = Decoder().eval()
    state = {k: v.detach().numpy().copy() for k, v in source.state_dict().items()}
    spec = make_spec(omnivoice_case[2], omnivoice_case[3].__getitem__)
    spec.audio_decoder = OmniVoiceAudioDecoderSpec(
        config.to_dict(), state.__getitem__, 3
    )
    spec._config.frame_rate = 4000
    spec.validate()
    spec.optimize(quantization="float16")
    assert spec.audio_decoder.conv1.weight.dtype == "float32"
    assert not hasattr(spec.audio_decoder, "dummy_text")
    path = tmp_path_factory.mktemp("omnivoice-decoder")
    spec.save(str(path))
    return source, str(path), spec


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("mps", marks=test_utils.require_mps),
        pytest.param("cuda", marks=test_utils.require_cuda),
    ],
)
@pytest.mark.parametrize("frames", [1, 7, 33])
def test_omnivoice_waveform_decoder(audio_decoder_case, device, frames):
    import torch

    source, path, _ = audio_decoder_case
    codes = np.random.default_rng(41).integers(
        0, 12, size=(2, 3, frames), dtype=np.int32
    )
    with torch.no_grad():
        expected = source(torch.from_numpy(codes).long()).numpy()
    model = ctranslate2.models.OmniVoice(
        path, device=device, compute_type="float32", intra_threads=2
    )
    output = np.asarray(model.decode(ctranslate2.StorageView.from_array(codes)))
    assert output.shape == (2, 1, frames * 6)
    assert np.isfinite(output).all()
    assert np.max(output) > 1  # HiggsAudio deliberately removes DAC's final tanh.
    np.testing.assert_allclose(output, expected, rtol=0, atol=1e-5)


def test_omnivoice_missing_codec_has_explicit_error(omnivoice_case):
    model = ctranslate2.models.OmniVoice(omnivoice_case[1], intra_threads=2)
    codes = ctranslate2.StorageView.from_array(np.zeros((1, 3, 1), dtype=np.int32))
    with pytest.raises(ValueError, match="does not include an audio decoder"):
        model.decode(codes)


def test_omnivoice_converter_accepts_hub_snapshot_symlinks(omnivoice_case, tmp_path):
    import json

    from safetensors.numpy import save_file

    from ctranslate2.converters.omnivoice import OmniVoiceConverter

    blob = tmp_path / "weights.safetensors"
    save_file(omnivoice_case[3], str(blob))
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.safetensors").symlink_to(blob)
    (snapshot / "config.json").write_text(json.dumps(omnivoice_case[2]))
    output = tmp_path / "converted"
    OmniVoiceConverter(str(snapshot), include_audio_decoder=False).convert(str(output))
    assert ctranslate2.contains_model(str(output))
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"llm.norm.weight": "../weights.safetensors"}})
    )
    with pytest.raises(ValueError, match="shard path"):
        OmniVoiceConverter(str(snapshot), include_audio_decoder=False).convert(
            str(tmp_path / "bad")
        )


@pytest.mark.parametrize(
    "options",
    [
        dict(num_steps=0),
        dict(time_shift=0),
        dict(position_temperature=-1),
        dict(guidance_scale=float("nan")),
        dict(seeds=[17]),
    ],
)
def test_omnivoice_generation_rejects_invalid_options(omnivoice_case, options):
    model = ctranslate2.models.OmniVoice(omnivoice_case[1], intra_threads=2)
    ids, mask, lengths = inputs()
    ids[mask[:, None, :].repeat(3, axis=1).astype(bool)] = 12
    with pytest.raises(ValueError):
        model.generate_tokens(
            *[ctranslate2.StorageView.from_array(x) for x in (ids, mask, lengths)],
            [4, 3],
            **options,
        )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("mps", marks=test_utils.require_mps),
        pytest.param("cuda", marks=test_utils.require_cuda),
    ],
)
def test_omnivoice_generation_rejects_nonfinite_logits(
    omnivoice_case, tmp_path, device
):
    from ctranslate2.converters.omnivoice import make_spec

    state = dict(omnivoice_case[3])
    state["audio_heads.weight"] = np.full_like(state["audio_heads.weight"], np.nan)
    spec = make_spec(omnivoice_case[2], state.__getitem__)
    spec.validate()
    spec.optimize(quantization="float32")
    spec.save(str(tmp_path))
    model = ctranslate2.models.OmniVoice(
        str(tmp_path), device=device, compute_type="float32", intra_threads=2
    )
    ids, mask, lengths = inputs()
    ids[mask[:, None, :].repeat(3, axis=1).astype(bool)] = 12
    with pytest.raises(RuntimeError, match="non-finite logits"):
        model.generate_tokens(
            *[ctranslate2.StorageView.from_array(x) for x in (ids, mask, lengths)],
            [4, 3],
            num_steps=1,
        )


@pytest.mark.parametrize("reference_text", [None, "", "   ", "\t\n", 17, 0, False])
def test_omnivoice_frontend_rejects_invalid_reference_text(reference_text):
    from ctranslate2.models import OmniVoiceTTS

    # Input validation should fail before tokenization or native model execution.
    tts = OmniVoiceTTS.__new__(OmniVoiceTTS)
    tts._config = {"num_audio_codebook": 3, "audio_mask_id": 12}
    tts.frame_rate = 25
    with pytest.raises(ValueError, match="reference"):
        tts.prepare_inputs(
            "Hello",
            0.1,
            reference_text=reference_text,
            reference_codes=np.zeros((3, 2), dtype=np.int32),
        )


def test_omnivoice_text_to_waveform_frontend(audio_decoder_case):
    from tokenizers import Tokenizer, models, pre_tokenizers

    from ctranslate2.models import OmniVoiceTTS

    _, path, _ = audio_decoder_case
    tags = [
        "<|lang_start|>",
        "<|lang_end|>",
        "<|instruct_start|>",
        "<|instruct_end|>",
        "<|text_start|>",
        "<|text_end|>",
        "<|denoise|>",
    ]
    vocabulary = {
        word: i for i, word in enumerate(["[UNK]", "Hello", "en", "None"] + tags)
    }
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.add_special_tokens(tags)
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(Path(path) / "tokenizer.json"))
    tts = OmniVoiceTTS(path, intra_threads=2, compute_type="float32")
    ids, mask, target = tts.prepare_inputs("Hello", 0.0005, language="en")
    assert target == 2
    assert ids.dtype == mask.dtype == np.int32
    assert np.all(ids[:, -2:] == 12)
    assert np.all(mask[-2:] == 1) and np.all(mask[:-2] == 0)
    waveform = tts.generate("Hello", 0.0005, language="en", num_steps=4, seed=17)
    assert waveform.shape == (12,) and waveform.dtype == np.float32
    assert np.isfinite(waveform).all()
    reference_codes = np.zeros((3, 2), dtype=np.int32)
    cloned = tts.prepare_inputs(
        "Hello", 0.0005, reference_text="  Hello  ", reference_codes=reference_codes
    )
    trimmed = tts.prepare_inputs(
        "Hello", 0.0005, reference_text="Hello", reference_codes=reference_codes
    )
    for actual, expected in zip(cloned, trimmed):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(cloned[0][:, -4:-2], reference_codes)
    with pytest.raises(ValueError, match="both reference"):
        tts.prepare_inputs("Hello", 0.0005, reference_text="Hello")
    with pytest.raises(ValueError, match="duration"):
        tts.prepare_inputs("Hello", float("nan"))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("mps", marks=test_utils.require_mps),
        pytest.param("cuda", marks=test_utils.require_cuda),
    ],
)
@pytest.mark.parametrize("temperature", [0, 5])
def test_omnivoice_request_seeds_ignore_padding_and_batch_order(
    omnivoice_case, device, temperature
):
    source, path, _, _ = omnivoice_case
    model = ctranslate2.models.OmniVoice(
        path, device=device, compute_type="float32", intra_threads=2
    )
    ids, mask, lengths = inputs()
    ids[mask[:, None, :].repeat(3, axis=1).astype(bool)] = 12
    seeds, targets = [17, 0xFFFFFFFF], [4, 3]

    def generate(i, m, length, target, **kwargs):
        return [
            np.asarray(x)
            for x in model.generate_tokens(
                *[
                    ctranslate2.StorageView.from_array(np.ascontiguousarray(x))
                    for x in (i, m, length)
                ],
                target,
                num_steps=8,
                position_temperature=temperature,
                **kwargs,
            )
        ]

    expected = generate(ids, mask, lengths, targets, seeds=seeds)
    reference = _reference_generate(
        source, ids, mask, lengths, targets, 8, 2, temperature, seeds
    )
    for actual, ref in zip(expected, reference):
        np.testing.assert_array_equal(actual, ref)
    for padding in [0, 10]:
        padded = np.pad(ids, ((0, 0), (0, 0), (0, padding)))
        padded_mask = np.pad(mask, ((0, 0), (0, padding)))
        actual = generate(
            padded[::-1].copy(),
            padded_mask[::-1].copy(),
            lengths[::-1].copy(),
            targets[::-1],
            seeds=seeds[::-1],
        )
        for result, reference in zip(actual, expected[::-1]):
            np.testing.assert_array_equal(result, reference)
    for b in range(2):
        end = lengths[b]
        actual = generate(
            ids[b : b + 1, :, :end],
            mask[b : b + 1, :end],
            lengths[b : b + 1],
            [targets[b]],
            seed=seeds[b],
        )
        np.testing.assert_array_equal(actual[0], expected[b])


def test_omnivoice_serialized_config_is_hardware_independent(omnivoice_case):
    import json

    config = json.loads((Path(omnivoice_case[1]) / "config.json").read_text())
    assert "mps_tiled_attention" not in config


@pytest.mark.parametrize("invalid", ["missing", "dtype", "bias", "snake", "residual"])
def test_omnivoice_decoder_rejects_invalid_weights_at_load(
    audio_decoder_case, tmp_path, invalid
):
    from ctranslate2.specs.model_spec import NumpyVariable

    spec = copy.deepcopy(audio_decoder_case[2])
    if invalid == "missing":
        del spec.audio_decoder.block[-1].unit[-1].conv2.weight
    elif invalid == "dtype":
        spec.audio_decoder.projection.weight = spec.audio_decoder.projection.weight.to(
            "float16"
        )
    elif invalid == "bias":
        spec.audio_decoder.conv1.bias = NumpyVariable(np.zeros((99,), dtype=np.float32))
    elif invalid == "snake":
        spec.audio_decoder.block[-1].unit[-1].snake2.alpha = NumpyVariable(
            np.ones((99,), dtype=np.float32)
        )
    else:
        spec.audio_decoder.block[-1].unit[-1].conv2.weight = NumpyVariable(
            np.zeros((99, 99, 1), dtype=np.float32)
        )
    spec.save(str(tmp_path))
    with pytest.raises(
        (ValueError, IndexError), match="(OmniVoice decoder|variable audio_decoder)"
    ):
        ctranslate2.models.OmniVoice(
            str(tmp_path), compute_type="float32", intra_threads=2
        )
