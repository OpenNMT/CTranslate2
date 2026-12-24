# OmniVoice

CTranslate2 provides experimental [OmniVoice](https://github.com/k2-fsa/OmniVoice) text-to-speech inference, including
its bidirectional Qwen3 backbone and the decode half of the HiggsAudio V2 codec.
PyTorch is required for conversion; synthesis uses the native runtime.

## Convert and synthesize

Start with FP32 when qualifying a checkpoint:

```bash
ct2-omnivoice-converter --model k2-fsa/OmniVoice --output_dir omnivoice-ct2 --quantization float32
```

The converter accepts a Hugging Face model ID or local snapshot and loads the
bundled audio tokenizer. Use `--without_audio_decoder` for audio-code generation
alone. It does not execute checkpoint Python code.

```python
import soundfile as sf
from ctranslate2.models import OmniVoiceTTS

tts = OmniVoiceTTS("omnivoice-ct2")
audio = tts.generate("Hello, how are you today?", duration=2.0, language="en", seed=17)
sf.write("speech.wav", audio, tts.sample_rate)
```

Set `device="cuda"` or `device="mps"` in the constructor to use a supported GPU.
The text API requires a duration of up to 30 seconds. Language conditioning
accepts checkpoint codes such as `en` and `zh`. Voice cloning accepts
`reference_text` and pre-encoded INT32 `reference_codes` shaped `[codebooks, frames]`.
Native waveform-reference encoding, automatic duration estimation, streaming,
long-form chunking and automatic text normalization are not implemented.

## Generation and precision

`OmniVoiceTTS` defaults to FP32. FP16, BF16 and quantized backbone modes require
broader numerical and speech-quality qualification. Codec computation remains
FP32. FP16 projections on CUDA and HIP accumulate in FP32. The converter preserves
OmniVoice's RMSNorm and RoPE rounding boundaries without changing other models.

Generation supports greedy audio classes, classifier-free guidance, shifted time
schedules, codebook penalties and seeded Gumbel position selection. Pass
`num_steps`, `guidance_scale`, `time_shift`, `layer_penalty`,
`position_temperature` and `seed` to `generate`. Positive class sampling
temperatures and other class filters are not supported. The RNG stream is specific
to CTranslate2 and differs from PyTorch's. Noise uses logical target positions;
padding and batch position do not change the request's noise stream.

Each step recomputes bidirectional attention; autoregressive KV reuse would be
incorrect. Kernel selection happens at runtime, with generic attention retained
for unsupported or slower shapes. The `flash_attention` constructor option and
tensor parallelism are not supported. On compatible CUDA builds and allocators,
replicas cache a forward graph for the latest batch/sequence shape. Set
`CT2_OMNIVOICE_CUDA_GRAPH=0` to disable graph replay or
`CT2_OMNIVOICE_FUSED_ATTENTION=0` to compare generic CUDA attention.

## Low-level API

`ctranslate2.models.OmniVoice.forward` takes CPU INT32 IDs `[B,C,T]`, an audio
mask `[B,T]` and lengths `[B]`, and returns logits `[B,C,T,V]`. `generate_tokens`
also takes per-item target lengths and returns one CPU `[C,target_length]` tensor
per input. Targets must initially contain only audio MASK tokens. Padded batches
are supported. The scalar `seed` applies independently to each request; use
`seeds=[17, 23]` to retain distinct request seeds when batching or reordering.
`decode` accepts CPU INT32 codes `[B,C,T]` and returns FP32 PCM `[B,1,samples]`.

Download-free tests compare logits, padding masks, generation and waveform
samples against Transformers references, and check request seeds across padding
and batch changes. Non-finite generation logits cause an error. Model-level
speech quality, longer audio, additional languages, quantization and broader
hardware coverage still require qualification.
