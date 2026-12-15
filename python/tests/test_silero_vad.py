import os

import numpy as np
import pytest

import ctranslate2

from ctranslate2.specs.silero_vad_spec import SileroVADSpec

CHUNK = 512
CONTEXT = 64


def _random_spec(seed=0):
    """Silero VAD v6 topology with random weights (the shapes are checked at load time)."""
    rng = np.random.default_rng(seed)

    def rand(*shape, scale=0.1):
        return (rng.standard_normal(shape) * scale).astype("float32")

    spec = SileroVADSpec()
    spec.stft.weight = rand(258, 1, 256, scale=0.05)
    for i, (out_channels, in_channels) in enumerate(
        [(128, 129), (64, 128), (64, 64), (128, 64)]
    ):
        layer = getattr(spec, "encoder_%d" % i)
        layer.weight = rand(out_channels, in_channels, 3)
        layer.bias = rand(out_channels)
    spec.lstm.weight_ih = rand(512, 128)
    spec.lstm.weight_hh = rand(512, 128)
    spec.lstm.bias_ih = rand(512)
    spec.lstm.bias_hh = rand(512)
    spec.decoder.weight = rand(1, 128, 1)
    spec.decoder.bias = rand(1)
    return spec


def _save(spec, output_dir):
    os.makedirs(str(output_dir))
    spec.validate()
    spec.optimize()
    spec.save(str(output_dir))
    return str(output_dir)


@pytest.fixture
def spec():
    return _random_spec()


@pytest.fixture
def model(spec, tmp_dir):
    return ctranslate2.models.SileroVAD(_save(spec, tmp_dir.join("model")))


def _conv1d(x, weight, bias, stride, padding):
    x = np.pad(x, ((0, 0), (padding, padding)))
    kernel = weight.shape[-1]
    steps = (x.shape[1] - kernel) // stride + 1
    out = np.stack(
        [
            np.einsum("ock,ck->o", weight, x[:, i * stride : i * stride + kernel])
            for i in range(steps)
        ],
        axis=1,
    )
    return out if bias is None else out + bias[:, None]


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _reference(spec, audio):
    """Straightforward float64 implementation of the model, one chunk at a time."""
    var = {
        k: np.asarray(v.numpy() if hasattr(v, "numpy") else v, dtype="float64")
        for k, v in spec.variables().items()
    }
    audio = np.pad(audio.astype("float64"), (0, -len(audio) % CHUNK))
    h = np.zeros(128)
    c = np.zeros(128)
    probs = []

    for start in range(0, len(audio), CHUNK):
        context = audio[start - CONTEXT : start] if start else np.zeros(CONTEXT)
        x = np.pad(
            np.concatenate([context, audio[start : start + CHUNK]]), 128, mode="reflect"
        )

        # STFT: strided convolution, real part then imaginary part, first frame dropped.
        stft = _conv1d(x[None, :], var["stft/weight"], None, stride=128, padding=0)
        real, imag = stft[:129, 1:], stft[129:, 1:]
        x = np.sqrt(real**2 + imag**2)

        for i, stride in enumerate([1, 2, 2, 1]):
            x = _conv1d(
                x,
                var["encoder_%d/weight" % i],
                var["encoder_%d/bias" % i],
                stride=stride,
                padding=1,
            )
            x = np.maximum(x, 0)

        # LSTM cell with the torch.nn.LSTMCell gate order (i, f, g, o).
        gates = (
            var["lstm/weight_ih"] @ x[:, 0]
            + var["lstm/bias_ih"]
            + var["lstm/weight_hh"] @ h
            + var["lstm/bias_hh"]
        )
        i, f, g, o = np.split(gates, 4)
        c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
        h = _sigmoid(o) * np.tanh(c)

        logit = (
            var["decoder/weight"][0, :, 0] @ np.maximum(h, 0) + var["decoder/bias"][0]
        )
        probs.append(_sigmoid(logit))

    return np.array(probs)


def _audio(num_samples, seed=1):
    return (np.random.default_rng(seed).standard_normal(num_samples) * 0.1).astype(
        "float32"
    )


# 514 chunks: the audio is processed in blocks of 512 chunks, with the LSTM state carried over.
@pytest.mark.parametrize(
    "num_samples", [CHUNK, 1000, 5 * CHUNK + 77, 16000, 513 * CHUNK + 77]
)
def test_matches_reference_implementation(spec, model, num_samples):
    audio = _audio(num_samples)
    probs = model.predict(audio)

    assert probs.dtype == np.float32
    assert probs.shape == (-(-num_samples // CHUNK),)
    np.testing.assert_allclose(probs, _reference(spec, audio), atol=1e-4)


def test_probabilities_depend_only_on_previous_audio(model):
    audio = _audio(10 * CHUNK + 100)
    full = model.predict(audio)
    prefix = model.predict(audio[: 4 * CHUNK])

    np.testing.assert_allclose(full[:4], prefix, atol=1e-6)


@pytest.mark.parametrize(
    "num_samples,num_chunks", [(0, 0), (1, 1), (100, 1), (CHUNK + 1, 2)]
)
def test_output_length(model, num_samples, num_chunks):
    probs = model.predict(np.zeros(num_samples, dtype="float32"))
    assert probs.shape == (num_chunks,)
    assert np.all((probs >= 0) & (probs <= 1))


def test_input_validation(model):
    audio = _audio(2000)

    with pytest.raises(ValueError, match="1-D"):
        model.predict(audio.reshape(2, -1))

    # Other array types are converted to float32.
    np.testing.assert_allclose(
        model.predict(audio.astype("float64")), model.predict(audio)
    )


def test_call_is_compatible_with_faster_whisper(model):
    audio = _audio(2000)

    np.testing.assert_array_equal(model(audio), model.predict(audio))
    np.testing.assert_array_equal(
        model(audio, num_samples=512, context_size_samples=64), model.predict(audio)
    )
    with pytest.raises(ValueError, match="num_samples=512"):
        model(audio, num_samples=256)


@pytest.mark.parametrize(
    "layer,attribute,shape",
    [
        ("stft", "weight", (258, 1, 128)),
        ("encoder_2", "bias", (32,)),
        ("lstm", "bias_hh", (100,)),
        ("decoder", "weight", (2, 128, 1)),
    ],
)
def test_rejects_unexpected_weight_shapes(spec, tmp_dir, layer, attribute, shape):
    setattr(getattr(spec, layer), attribute, np.zeros(shape, "float32"))

    with pytest.raises(RuntimeError, match="Invalid Silero VAD model"):
        ctranslate2.models.SileroVAD(_save(spec, tmp_dir.join("model")))


@pytest.mark.parametrize("quantization", ["int8", "int16", "float16", "bfloat16"])
def test_rejects_unsupported_quantization(tmp_dir, quantization):
    converter = ctranslate2.converters.SileroVADConverter("unused.onnx")
    with pytest.raises(ValueError, match="only supports float32"):
        converter.convert(str(tmp_dir.join("model")), quantization=quantization)


def test_rejects_incompatible_onnx_export(tmp_dir):
    onnx = pytest.importorskip("onnx")
    path = str(tmp_dir.join("other.onnx"))
    onnx.save(onnx.helper.make_model(onnx.helper.make_graph([], "other", [], [])), path)

    converter = ctranslate2.converters.SileroVADConverter(path)
    with pytest.raises(ValueError, match="missing initializer.*faster-whisper"):
        converter.convert(str(tmp_dir.join("model")))


def test_matches_onnx_runtime(tmp_dir):
    # Needs the official Silero VAD v6 file, e.g. SILERO_VAD_ONNX=.../silero_vad_v6.onnx
    path = os.environ.get("SILERO_VAD_ONNX")
    if not path:
        pytest.skip("SILERO_VAD_ONNX is not set")
    onnxruntime = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")

    from ctranslate2.converters import SileroVADConverter

    model = ctranslate2.models.SileroVAD(
        SileroVADConverter(path).convert(str(tmp_dir.join("model")))
    )
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])

    audio = _audio(600 * CHUNK + 33)  # more than one block of 512 chunks
    padded = np.pad(audio, (0, -len(audio) % CHUNK)).reshape(-1, CHUNK)
    context = np.concatenate(
        [np.zeros((1, CONTEXT), "float32"), padded[:-1, -CONTEXT:]]
    )
    state = np.zeros((1, 1, 128), "float32")
    expected, _, _ = session.run(
        None, {"input": np.concatenate([context, padded], 1), "h": state, "c": state}
    )

    np.testing.assert_allclose(model.predict(audio), expected.ravel(), atol=1e-5)
