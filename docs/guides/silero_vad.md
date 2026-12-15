# Silero VAD

[Silero VAD](https://github.com/snakers4/silero-vad) is a small voice activity detection (VAD) model (about 300k parameters). It estimates whether each 32 ms of audio contains speech, which is used to skip silence and noise before speech recognition, for example by [faster-whisper](https://github.com/SYSTRAN/faster-whisper). CTranslate2 supports the version 6 model (16 kHz).

## Conversion

The converter reads the 16 kHz model published in the [Silero VAD repository](https://github.com/snakers4/silero-vad), either as a `.safetensors` file (requires `safetensors`) or as an `.onnx` file (requires `onnx`). The weights differ between Silero releases, so choose the file that matches the behavior you need:

| File | Weights | Used by |
|---|---|---|
| [`silero_vad_16k_op15.onnx` at tag `v6.0`](https://raw.githubusercontent.com/snakers4/silero-vad/v6.0/src/silero_vad/data/silero_vad_16k_op15.onnx) | v6.0 | faster-whisper (same weights as its `silero_vad_v6.onnx`) |
| [`silero_vad_16k.safetensors` at tag `v6.3`](https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad_16k.safetensors) | v6.3 (latest) | |

```bash
pip install onnx
curl -fLO https://raw.githubusercontent.com/snakers4/silero-vad/v6.0/src/silero_vad/data/silero_vad_16k_op15.onnx
ct2-silero-vad-converter --model silero_vad_16k_op15.onnx --output_dir silero_vad_ct2
```

The converted model is a single 1.2 MB file. The Silero VAD weights are released under the MIT license.

## Usage

The model takes a mono 16 kHz waveform and returns one speech probability for each chunk of 512 samples (32 ms). The last chunk is padded with zeros.

```python
import ctranslate2
import numpy as np

vad = ctranslate2.models.SileroVAD("silero_vad_ct2")

audio = np.zeros(16000, dtype=np.float32)  # Mono 16 kHz audio in [-1, 1].
probabilities = vad.predict(audio)  # Float32 array with shape [32].

speech = probabilities > 0.5
```

The probabilities are the raw model output. Turning them into speech segments (thresholds, minimum durations, padding) is left to the caller, for example with the post-processing code from faster-whisper.

## Use with faster-whisper

`ctranslate2.models.SileroVAD` has the same call signature as `faster_whisper.vad.SileroVADModel`. faster-whisper loads its VAD model with `faster_whisper.vad.get_vad_model()`, so replacing that function is enough to use CTranslate2 for the `vad_filter` option, without changing anything else:

```python
import faster_whisper.vad
from ctranslate2.models import SileroVAD
from faster_whisper import WhisperModel

vad_model = SileroVAD("silero_vad_ct2")
faster_whisper.vad.get_vad_model = lambda: vad_model

model = WhisperModel("small")
segments, info = model.transcribe("audio.wav", vad_filter=True)
```

`onnxruntime` is no longer used for the VAD. Converting the v6.0 file gives the same probabilities and speech segments as faster-whisper; newer weights can produce different segments.

## Limitations

* The whole waveform is processed in one call, starting from a zero state. There is no streaming API that keeps the state between calls.
* The input must be 16 kHz audio.
