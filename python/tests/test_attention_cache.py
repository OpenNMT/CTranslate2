"""Self-attention cache of decoders with random weights; no model downloads."""

import numpy as np
import pytest

import ctranslate2

from ctranslate2.specs import common_spec, transformer_spec

NUM_HEADS = 6
HEAD_DIM = 8
DEPTH = NUM_HEADS * HEAD_DIM
VOCAB_SIZE = 50


def _save_decoder(path, num_heads_kv, repeat_heads=False):
    """Saves a decoder with num_heads_kv key and value heads.

    With repeat_heads, the same decoder is saved as a decoder with standard
    multi-head attention: all its key and value heads are present in the weights.
    """
    rng = np.random.default_rng(42)

    def weight(*shape):
        return rng.normal(0, 0.15, shape).astype(np.float32)

    spec = transformer_spec.TransformerDecoderModelSpec.from_config(
        2,
        NUM_HEADS,
        activation=common_spec.Activation.SWISH,
        pre_norm=True,
        ffn_glu=True,
        rms_norm=True,
        rotary_dim=0,
        rotary_interleave=False,
        num_heads_kv=None if repeat_heads else num_heads_kv,
    )
    decoder = spec.decoder
    decoder.scale_embeddings = False
    decoder.embeddings.weight = weight(VOCAB_SIZE, DEPTH)
    decoder.layer_norm.gamma = np.ones(DEPTH, np.float32)
    decoder.projection.weight = weight(VOCAB_SIZE, DEPTH)
    for layer in decoder.layer:
        attention = layer.self_attention
        attention.layer_norm.gamma = np.ones(DEPTH, np.float32)
        queries = weight(DEPTH, DEPTH)
        keys_values = weight(2, num_heads_kv, HEAD_DIM, DEPTH)
        if repeat_heads:
            keys_values = keys_values.repeat(NUM_HEADS // num_heads_kv, axis=1)
        attention.linear[0].weight = np.concatenate(
            [queries, keys_values.reshape(-1, DEPTH)]
        )
        attention.linear[1].weight = weight(DEPTH, DEPTH)
        layer.ffn.layer_norm.gamma = np.ones(DEPTH, np.float32)
        layer.ffn.linear_0.weight = weight(2 * DEPTH, DEPTH)
        layer.ffn.linear_0_noact.weight = weight(2 * DEPTH, DEPTH)
        layer.ffn.linear_1.weight = weight(DEPTH, 2 * DEPTH)

    tokens = [f"t{i}" for i in range(VOCAB_SIZE - 3)] + ["<unk>", "<s>", "</s>"]
    spec.register_vocabulary(tokens)
    spec.config.unk_token = "<unk>"
    spec.config.bos_token = "<s>"
    spec.config.eos_token = "</s>"
    spec.validate()
    spec.optimize()
    path.mkdir()
    spec.save(str(path))
    return str(path)


def _prompts(*lengths):
    rng = np.random.default_rng(7)
    return [[f"t{i}" for i in rng.integers(0, 40, length)] for length in lengths]


@pytest.mark.parametrize("intra_threads", [1, 4])
@pytest.mark.parametrize("num_heads_kv", [1, 2, 3, 6])
def test_cached_logits_match_full_sequence(tmp_path, num_heads_kv, intra_threads):
    generator = ctranslate2.Generator(
        _save_decoder(tmp_path / "model", num_heads_kv),
        compute_type="float32",
        intra_threads=intra_threads,
    )

    # The cache grows several times.
    for prompt_length in (1, 2, 30):
        (prompt,) = _prompts(prompt_length)
        (result,) = generator.generate_batch(
            [prompt],
            min_length=70,
            max_length=70,
            sampling_topk=1,
            end_token=[],
            include_prompt_in_result=False,
            return_logits_vocab=True,
        )
        cached = np.stack([np.array(x) for x in result.logits[0]])
        full = np.array(
            generator.forward_batch(
                [prompt + result.sequences[0]], return_log_probs=False
            )
        )[0]
        assert len(cached) == 70
        np.testing.assert_allclose(
            cached, full[prompt_length - 1 : -1], rtol=0, atol=2e-5
        )


@pytest.mark.parametrize("num_heads_kv", [1, 2, 3])
@pytest.mark.parametrize("beam_size", [1, 3])
def test_grouped_heads_match_repeated_heads(tmp_path, num_heads_kv, beam_size):
    options = dict(
        beam_size=beam_size,
        num_hypotheses=beam_size,
        max_length=50,
        end_token=["t3", "t11", "t24"],
        include_prompt_in_result=False,
        return_scores=True,
    )
    batch = _prompts(3, 19, 8, 1)
    results = []
    for repeat_heads in (False, True):
        path = tmp_path / str(repeat_heads)
        generator = ctranslate2.Generator(
            _save_decoder(path, num_heads_kv, repeat_heads), compute_type="float32"
        )
        # Sequences leave the batch at different steps, and beams change their order.
        results.append(generator.generate_batch(batch, **options))
        results[-1] += generator.generate_batch(
            batch, static_prompt=["t5", "t6", "t7"], **options
        )

    for grouped, repeated in zip(*results):
        assert grouped.sequences == repeated.sequences
        np.testing.assert_allclose(grouped.scores, repeated.scores, rtol=0, atol=2e-5)
