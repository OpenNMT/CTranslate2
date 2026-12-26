"""Download-free Whisper timestamp-rule integration checks."""

import copy
import json
import shutil

import numpy as np
import pytest
import test_utils

import ctranslate2


@pytest.fixture(scope="module")
def timestamp_whisper(tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from ctranslate2.converters.transformers import WhisperLoader

    torch.manual_seed(42)
    config = transformers.WhisperConfig(
        vocab_size=64,
        num_mel_bins=4,
        d_model=16,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=24,
        decoder_ffn_dim=24,
        max_source_positions=8,
        max_target_positions=32,
        bos_token_id=33,
        eos_token_id=32,
        pad_token_id=32,
        decoder_start_token_id=33,
    )
    source = transformers.WhisperForConditionalGeneration(config).eval()
    spec = WhisperLoader().get_model_spec(copy.deepcopy(source))
    tokens = (
        ["t%d" % i for i in range(32)]
        + [
            "<|endoftext|>",
            "<|startoftranscript|>",
            "<|translate|>",
            "<|transcribe|>",
            "<|startoflm|>",
            "<|startofprev|>",
            "<|nospeech|>",
            "<|notimestamps|>",
        ]
        + ["<|%.2f|>" % (i * 0.02) for i in range(24)]
    )
    spec.register_vocabulary(tokens)
    spec.config.suppress_ids = []
    spec.config.suppress_ids_begin = []
    # Constant, separated logits make this a rules test, independent of GEMM
    # rounding or near-tied random-model decisions across devices and beams.
    spec.decoder.projection.weight = np.zeros((64, 16), dtype=np.float32)
    bias = np.full(64, -5, dtype=np.float32)
    bias[4] = 2
    bias[40:] = np.linspace(1.5, -0.8, 24)
    bias[43] = 2.5
    spec.decoder.projection.bias = bias
    spec.validate()
    spec.optimize(quantization="float32")
    path = tmp_path_factory.mktemp("timestamp_whisper")
    spec.save(path)
    return str(path)


@pytest.mark.parametrize("beam", [1, 5])
@pytest.mark.parametrize("timestamps", [False, True])
@pytest.mark.parametrize("initial_timestamp", [0, 3, 2**31])
@pytest.mark.parametrize("fused_timestamp_rules", [None, "1", "0"])
@pytest.mark.parametrize(
    "device,compute_type",
    [
        ("cpu", "float32"),
        pytest.param("mps", "float32", marks=test_utils.require_mps),
        pytest.param("mps", "float16", marks=test_utils.require_mps),
        pytest.param("cuda", "float32", marks=test_utils.require_cuda),
        pytest.param("cuda", "float16", marks=test_utils.require_cuda),
    ],
)
def test_whisper_timestamp_rules_batch_and_beams(
    timestamp_whisper,
    device,
    compute_type,
    beam,
    timestamps,
    initial_timestamp,
    fused_timestamp_rules,
    monkeypatch,
):
    if fused_timestamp_rules is None:
        monkeypatch.delenv("CT2_USE_FUSED_TIMESTAMP_RULES", raising=False)
    else:
        monkeypatch.setenv("CT2_USE_FUSED_TIMESTAMP_RULES", fused_timestamp_rules)
    model = ctranslate2.models.Whisper(
        timestamp_whisper, device=device, compute_type=compute_type, intra_threads=2
    )
    features = np.random.default_rng(42).normal(size=(3, 4, 16)).astype(np.float32)
    prompt = [33] if timestamps else [33, 39]
    options = dict(
        beam_size=beam,
        max_length=12,
        max_initial_timestamp_index=initial_timestamp,
        suppress_tokens=[],
        suppress_blank=False,
        return_scores=True,
    )
    for _ in range(2):
        results = model.generate(
            ctranslate2.StorageView.from_array(features), [prompt] * 3, **options
        )
        for index, result in enumerate(results):
            alone = model.generate(
                ctranslate2.StorageView.from_array(features[index : index + 1]),
                [prompt],
                **options,
            )[0]
            assert result.sequences_ids == alone.sequences_ids
            np.testing.assert_allclose(result.scores, alone.scores, atol=1e-5, rtol=0)
            assert np.isfinite(result.scores).all()
            ids = result.sequences_ids[0]
            assert ids
            if timestamps:
                assert 40 <= ids[0] <= min(40 + initial_timestamp, 63)
                assert any(token == 4 for token in ids)
                times = [token for token in ids if token >= 40]
                assert len(times) >= 4
                assert times == sorted(times)
                if beam == 1:
                    assert ids[:3] == (
                        [40, 4, 43] if initial_timestamp == 0 else [43, 4, 44]
                    )
            else:
                # <|notimestamps|> disables this processor. The synthetic head
                # deliberately keeps preferring 43, without timestamp pairing.
                assert ids == [43] * len(ids)


@pytest.mark.parametrize("fused_timestamp_rules", ["1", "0"])
def test_whisper_token_ids_outside_output_layer(
    timestamp_whisper, tmp_path, fused_timestamp_rules, monkeypatch
):
    """The token IDs come from the vocabulary and the configuration, not the weights."""
    monkeypatch.setenv("CT2_USE_FUSED_TIMESTAMP_RULES", fused_timestamp_rules)
    path = tmp_path / "model"
    shutil.copytree(timestamp_whisper, path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    tokens = json.loads((path / "vocabulary.json").read_text(encoding="utf-8"))
    tokens[0] = ""  # Marks a multilingual model.
    features = ctranslate2.StorageView.from_array(np.zeros((1, 4, 16), np.float32))

    def load(tokens=tokens, lang_ids=(34, 35)):
        config.update(alignment_heads=[[0, 0]], lang_ids=lang_ids)
        (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (path / "vocabulary.json").write_text(json.dumps(tokens), encoding="utf-8")
        return ctranslate2.models.Whisper(str(path), device="cpu")

    def move_to_end(token):
        return ["moved" if t == token else t for t in tokens] + [token]

    model = load()
    assert len(model.detect_language(features)[0]) == 2
    assert len(model.align(features, [33], [[4, 5]], 16)[0].text_token_probs) == 2
    assert model.generate(features, [[33]], max_length=8, return_no_speech_prob=True)

    error = "outside of the output layer"
    for lang_ids in ((34, 64), (34, -1)):
        with pytest.raises(ValueError, match=error):
            load(lang_ids=lang_ids).detect_language(features)
    with pytest.raises(ValueError, match=error):
        load(move_to_end("<|endoftext|>")).align(features, [33], [[4, 5]], 16)
    with pytest.raises(ValueError, match=error):
        load(move_to_end("<|nospeech|>")).generate(
            features, [[33, 39]], max_length=8, return_no_speech_prob=True
        )

    model = load(tokens + ["<|0.48|>"])
    for prompt in ([33], [33, 4]):
        with pytest.raises(ValueError, match=error):
            model.generate(features, [prompt], max_length=8)
    # The additional token is not used without timestamps.
    assert model.generate(features, [[33, 39]], max_length=8)
