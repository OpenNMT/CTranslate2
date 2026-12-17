# Silero VAD

[Silero VAD](https://github.com/snakers4/silero-vad) is a small voice activity detection (VAD) model (about 300k parameters). It estimates whether each 32 ms of audio contains speech, which is used to skip silence and noise before speech recognition, for example by [faster-whisper](https://github.com/SYSTRAN/faster-whisper). CTranslate2 supports the version 6 model (16 kHz).

## Conversion

The converter reads the 16 kHz model published in the [Silero VAD repository](https://github.com/snakers4/silero-vad), either as a `.safetensors` file (requires `safetensors`) or as an `.onnx` file (requires `onnx`). All Silero VAD 6.x releases (v6.0 to v6.3) are supported.

```bash
pip install onnx
curl -fLO https://raw.githubusercontent.com/snakers4/silero-vad/v6.2/src/silero_vad/data/silero_vad_16k_op15.onnx
ct2-silero-vad-converter --model silero_vad_16k_op15.onnx --output_dir silero_vad_ct2
```

The converted model is a single 1.2 MB file. The Silero VAD weights are released under the MIT license.

## Usage

The model takes a mono 16 kHz waveform and returns one speech probability for each chunk of 512 samples (32 ms). The last chunk is padded with zeros.

The example below needs the `soundfile` library: `pip install soundfile`.

```python
import ctranslate2
import numpy as np
import soundfile as sf  # Any loader returning mono 16 kHz float32 works.

vad = ctranslate2.models.SileroVAD("silero_vad_ct2")

audio, sampling_rate = sf.read("audio.wav", dtype="float32")  # Float32 array in [-1, 1].
assert sampling_rate == 16000 and audio.ndim == 1, "Expected a mono 16 kHz file."
probabilities = vad.predict(audio)  # One value per 32 ms chunk.

# Group consecutive chunks into runs of speech / silence.
chunk = 512 / 16000  # 32 ms
is_speech = probabilities > 0.5
edges = np.flatnonzero(np.diff(is_speech.astype(np.int8))) + 1
starts = np.concatenate([[0], edges])
ends = np.concatenate([edges, [len(is_speech)]])

for start, end in zip(starts, ends):
    label = "speech " if is_speech[start] else "silence"
    print(f"{label} {start * chunk:7.2f}s -> {min(end * chunk, len(audio) / 16000):7.2f}s")
```

Example output:

```text
silence    0.00s ->    1.34s
speech     1.34s ->    4.80s
silence    4.80s ->    5.76s
speech     5.76s ->    9.12s
```

The probabilities are the raw model output. Turning them into speech segments (thresholds, minimum durations, padding) is left to the caller, for example with the post-processing code from faster-whisper.

## Use with faster-whisper

The example below needs the `faster-whisper` library: `pip install faster-whisper`.

`ctranslate2.models.SileroVAD` has the same call signature as `faster_whisper.vad.SileroVADModel`. faster-whisper loads its VAD model with `faster_whisper.vad.get_vad_model()`, so replacing that function is enough to use CTranslate2 for the `vad_filter` option, without changing anything else:

```python
import faster_whisper.vad
from ctranslate2.models import SileroVAD
from faster_whisper import WhisperModel

vad_model = SileroVAD("silero_vad_ct2")
faster_whisper.vad.get_vad_model = lambda: vad_model

model = WhisperModel("small")
segments, info = model.transcribe("audio.wav", vad_filter=True)

for segment in segments:
    print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))
```

`onnxruntime` is no longer used for the VAD. Converting the v6.2 file gives the same probabilities and speech segments as faster-whisper (on a 55 minute recording the probabilities agree within 1e-4 and the speech segments are identical), so the same `vad_parameters` such as `threshold` give the same result. Other weights, including the v6.0 file, can produce different segments.

## Limitations

* The whole waveform is processed in one call, starting from a zero state. There is no streaming API that keeps the state between calls.
* The input must be 16 kHz audio.
