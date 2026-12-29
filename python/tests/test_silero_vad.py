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
    converter = ctranslate2.converters.SileroVADConverter("unused.safetensors")
    with pytest.raises(ValueError, match="only supports float32"):
        converter.convert(str(tmp_dir.join("model")), quantization=quantization)


def test_rejects_incompatible_safetensors_file(tmp_dir):
    safetensors_numpy = pytest.importorskip("safetensors.numpy")
    path = str(tmp_dir.join("other.safetensors"))
    safetensors_numpy.save_file({"other": np.zeros(1, "float32")}, path)

    converter = ctranslate2.converters.SileroVADConverter(path)
    with pytest.raises(ValueError, match="missing tensor.*snakers4/silero-vad"):
        converter.convert(str(tmp_dir.join("model")))


def test_rejects_incompatible_onnx_file(tmp_dir):
    onnx = pytest.importorskip("onnx")
    path = str(tmp_dir.join("other.onnx"))
    onnx.save(onnx.helper.make_model(onnx.helper.make_graph([], "other", [], [])), path)

    converter = ctranslate2.converters.SileroVADConverter(path)
    with pytest.raises(ValueError, match="missing tensor.*snakers4/silero-vad"):
        converter.convert(str(tmp_dir.join("model")))


def test_converts_onnx_and_safetensors_identically(tmp_dir):
    onnx = pytest.importorskip("onnx")
    safetensors_numpy = pytest.importorskip("safetensors.numpy")

    from ctranslate2.converters import SileroVADConverter
    from ctranslate2.converters.silero_vad import ONNX_NAMES, SAFETENSORS_NAMES

    values = _random_spec().variables()

    onnx_path = str(tmp_dir.join("model.onnx"))
    initializers = [
        onnx.numpy_helper.from_array(values[k], name) for k, name in ONNX_NAMES.items()
    ]
    graph = onnx.helper.make_graph([], "silero", [], [], initializer=initializers)
    onnx.save(onnx.helper.make_model(graph), onnx_path)

    safetensors_path = str(tmp_dir.join("model.safetensors"))
    safetensors_numpy.save_file(
        {name: values[k] for k, name in SAFETENSORS_NAMES.items()}, safetensors_path
    )

    for path in (onnx_path, safetensors_path):
        variables = SileroVADConverter(path)._load().variables()
        for key, value in values.items():
            np.testing.assert_array_equal(variables[key], value)


def test_matches_onnx_runtime(tmp_dir):
    # Needs the official files from snakers4/silero-vad (src/silero_vad/data), e.g.
    # SILERO_VAD_MODEL=.../silero_vad_16k.safetensors (or the 16k_op15.onnx)
    # SILERO_VAD_ONNX=.../silero_vad_16k_op15.onnx
    weights = os.environ.get("SILERO_VAD_MODEL")
    onnx_path = os.environ.get("SILERO_VAD_ONNX")
    if not weights or not onnx_path:
        pytest.skip("SILERO_VAD_MODEL and SILERO_VAD_ONNX are not both set")
    onnxruntime = pytest.importorskip("onnxruntime")
    pytest.importorskip("safetensors" if weights.endswith(".safetensors") else "onnx")

    from ctranslate2.converters import SileroVADConverter

    model = ctranslate2.models.SileroVAD(
        SileroVADConverter(weights).convert(str(tmp_dir.join("model")))
    )
    session = onnxruntime.InferenceSession(
        onnx_path, providers=["CPUExecutionProvider"]
    )

    audio = _audio(600 * CHUNK + 33)  # more than one block of 512 chunks
    padded = np.pad(audio, (0, -len(audio) % CHUNK)).reshape(-1, CHUNK)
    sample_rate = np.array(16000, dtype=np.int64)

    # This export keeps h and c in one state array and takes one chunk at a time.
    state = np.zeros((2, 1, 128), "float32")
    context = np.zeros((1, CONTEXT), "float32")
    expected = []
    for chunk in padded:
        window = np.concatenate([context, chunk[None]], 1)
        output, state = session.run(
            None, {"input": window, "state": state, "sr": sample_rate}
        )
        context = window[:, -CONTEXT:]
        expected.append(output.ravel()[0])

    np.testing.assert_allclose(model.predict(audio), np.array(expected), atol=1e-5)
