# Silero VAD

[Silero VAD](https://github.com/snakers4/silero-vad) is a small voice activity detection model (about 300k parameters). CTranslate2 supports version 6 of the model on CPU. Older versions and the 8 kHz model are not supported.

Only `float32` is supported and the model always runs on the CPU.

## Conversion

The converter expects the `silero_vad_v6.onnx` export bundled with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) in `faster_whisper/assets/`. Other Silero v6 exports may use different weight names. Only `float32` weights are supported.

Download the tested export and convert it with the `onnx` package installed:

```bash
pip install onnx
curl -fLO https://raw.githubusercontent.com/SYSTRAN/faster-whisper/2eeafe05de1ec8d5e63b2a858cce4f4c6530da0d/faster_whisper/assets/silero_vad_v6.onnx
ct2-silero-vad-converter --model silero_vad_v6.onnx --output_dir silero_vad_ct2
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

`ctranslate2.models.SileroVAD` has the same constructor and call signature as `faster_whisper.vad.SileroVADModel`, so it can replace it without changing the rest of `faster_whisper/vad.py` (`get_speech_timestamps`, `collect_chunks`, ...):

```python
from ctranslate2.models import SileroVAD as SileroVADModel

model = SileroVADModel("silero_vad_ct2")
speech_probs = model(padded_audio)
```

The model directory replaces `silero_vad_v6.onnx` in the faster-whisper assets, and `onnxruntime` is no longer needed.

## Limitations

* CPU and `float32` only.
* The whole waveform is processed in one call, starting from a zero state. There is no streaming API that keeps the state between calls.
* The input must be 16 kHz audio.
