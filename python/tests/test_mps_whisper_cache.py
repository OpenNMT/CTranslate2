"""Download-free Whisper beam/cache checks with mixed decoder-prefix lengths."""

import copy

import numpy as np
import pytest
import test_utils

import ctranslate2


@pytest.fixture(scope="module")
def whisper_cache_model(tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from ctranslate2.converters.transformers import WhisperLoader

    torch.set_num_threads(2)
    torch.manual_seed(2163)
    source = transformers.WhisperForConditionalGeneration(
        transformers.WhisperConfig(
            vocab_size=64,
            d_model=32,
            encoder_layers=1,
            decoder_layers=2,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            encoder_ffn_dim=48,
            decoder_ffn_dim=48,
            max_source_positions=16,
            max_target_positions=64,
            bos_token_id=57,
            eos_token_id=56,
            pad_token_id=56,
            decoder_start_token_id=57,
        )
    ).eval()
    with torch.no_grad():
        source.proj_out.weight.mul_(8)
    spec = WhisperLoader().get_model_spec(copy.deepcopy(source))
    spec.register_vocabulary(
        [f"t{i}" for i in range(56)]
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
    )
    spec.config.lang_ids = []
    spec.config.suppress_ids = []
    spec.config.suppress_ids_begin = []
    spec.config.alignment_heads = [[0, 0]]
    spec.validate()
    spec.optimize(quantization="float16")
    directory = tmp_path_factory.mktemp("whisper-cache")
    spec.save(directory)
    return str(directory)


@test_utils.require_mps
@pytest.mark.parametrize("beam", [1, 5])
def test_whisper_flash_beams_preserve_batch_order_and_repeated_requests(
    whisper_cache_model, beam
):
    model = ctranslate2.models.Whisper(
        whisper_cache_model,
        device="mps",
        compute_type="float16",
        flash_attention=True,
        intra_threads=2,
    )
    features = (
        np.random.default_rng(2163).normal(0, 0.1, (3, 80, 32)).astype(np.float32)
    )
    prompts = [[57, 63], [57, 63, 11, 12, 13], [57, 63, 17]]
    options = dict(
        beam_size=beam, max_length=32, return_scores=True, suppress_tokens=[56]
    )
    expected = [
        model.generate(
            ctranslate2.StorageView.from_array(features[i : i + 1]), [prompt], **options
        )[0]
        for i, prompt in enumerate(prompts)
    ]
    for _ in range(2):
        actual = model.generate(
            ctranslate2.StorageView.from_array(features), prompts, **options
        )
        for result, reference in zip(actual, expected):
            assert result.sequences_ids == reference.sequences_ids
            np.testing.assert_allclose(
                result.scores, reference.scores, atol=0.02, rtol=0
            )
