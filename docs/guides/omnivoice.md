# OmniVoice

This branch provides an experimental native OmniVoice inference path. It converts
the bidirectional Qwen3 backbone, summed audio-codebook embeddings, audio output
head, and the decode half of the HiggsAudio V2 codec. PyTorch is used for
conversion and reference tests; synthesis uses the native runtime and the
checkpoint's `tokenizer.json` through the `tokenizers` Python package.

## Convert and synthesize

Start with FP32 for correctness qualification:

```bash
ct2-omnivoice-converter --model k2-fsa/OmniVoice --output_dir omnivoice-ct2 --quantization float32
```

The converter downloads the base model and bundled audio tokenizer when given a
Hub model ID. A local snapshot path also works. Use `--without_audio_decoder` for
audio-code generation alone. Conversion does not import the OmniVoice package
or execute checkpoint Python code.

```python
import soundfile as sf
from ctranslate2.models import OmniVoiceTTS

tts = OmniVoiceTTS("omnivoice-ct2", device="mps")
audio = tts.generate("Hello, how are you today?", duration=2.0, language="en", seed=17)
sf.write("speech.wav", audio, tts.sample_rate)
```

`device="cpu"` uses the same generation algorithm. CUDA/HIP implementations are
included but have not been built or executed during the initial Apple Silicon
qualification. CUDA/ROCm support remains unqualified until those checks run.

The initial text API requires an explicit duration of up to 30 seconds. Language
conditioning uses checkpoint language codes such as `en` and `zh`; language-name
resolution and automatic duration estimation are not included. Voice cloning
accepts `reference_text` and already encoded INT32 `reference_codes` of shape
`[codebooks, frames]`. Native reference-waveform encoding, long-form chunking,
cross-fades, silence trimming, streaming and automatic text normalization are
not yet implemented.

## Generation and precision

`OmniVoiceTTS` defaults to FP32 compute. FP16, BF16 and quantized backbone weights
are experimental and require model-level quality qualification. Codec parameters
and computation remain FP32 for every backbone compute type.

Converted OmniVoice models preserve the source graph's low-precision rounding
boundaries: RMSNorm rounds normalized values before multiplying the learned
scale, and RoPE rounds each product before adding. These choices are opt-in for
OmniVoice and leave the defaults for existing models unchanged. Reference
comparisons must keep RoPE inverse frequencies in FP32 when converting learned
parameters to FP16; calling `half()` on the whole reference module also converts
its nonpersistent frequency buffer.

The native loop supports the default greedy class selection, classifier-free
guidance, shifted time schedules, codebook penalties, and seeded Gumbel position
selection. `num_steps`, `guidance_scale`, `time_shift`, `layer_penalty`,
`position_temperature` and `seed` can be passed to `generate`. Positive class
sampling temperatures and alternative class filters are not implemented yet.
The counter-based RNG is specific to CTranslate2; the same numeric seed does not
reproduce PyTorch's random stream. Equal-score positions use ascending index order.

Every step recomputes bidirectional attention over the current sequence. Reusing
an autoregressive KV cache would give incorrect results. Tokens, logits and
position ranking remain on the model device throughout the loop; only schedule
metadata is copied between steps. Non-finite generation logits cause an error
before audio is returned. FlashAttention and tensor parallelism are explicitly
rejected until qualified for this model.

## Low-level API and validation

`ctranslate2.models.OmniVoice.forward` accepts CPU INT32 IDs `[B,C,T]`, an audio
mask `[B,T]`, and lengths `[B]`, and returns logits `[B,C,T,V]`.
`generate_tokens` takes those inputs plus per-item target lengths, supports
padded mixed-length batches, and returns one `[C,target_length]` CPU tensor per
item. Targets must initially contain only the audio MASK token. `decode` accepts
CPU INT32 codes `[B,C,T]` and returns FP32 PCM `[B,1,samples]`.

Download-free tests compare MQA/GQA/MHA logits, bidirectional masking, padded
batches, iterative generation, deterministic position sampling and PCM against
Transformers references. The codec checks cover odd lengths and DAC's odd-stride
output padding, residual dilation, Snake activation, and removal of the final
`tanh`. Folded codebook projections are computed once during conversion.

Real-model checks on `k2-fsa/OmniVoice` show FP32 Metal logits within 0.00033 of
PyTorch MPS, with identical greedy choices across four saved generation states.
The earlier four-step deterministic request also produced identical audio codes
against the CPU FP32 reference. FP16 has bounded logit and token differences;
corpus speech quality, longer requests, additional languages, quantization and
cross-platform coverage remain open.

On an 8 GB Apple M1, matched 32-step requests using PyTorch 2.6 SDPA and FP32
MPS codecs gave these total synthesis times (median of five warm requests):

| Backbone | Audio duration | CTranslate2 MPS | PyTorch MPS |
| --- | ---: | ---: | ---: |
| FP16 | 2 s | 6.24 s | 6.93 s |
| FP16 | 6 s | 15.34 s | 13.23 s |
| FP32 | 2 s | 7.73 s | 7.97 s |
| FP32 | 6 s | 19.88 s | 14.83 s |

These use matching English phrases suited to each duration, guidance 2, position
temperature 5 and codebook penalty 5. All eight saved samples transcribe correctly
in a small Whisper ASR smoke check; this does not establish corpus speech quality.
Loading is excluded. The engines use different seeded random streams;
all requests have the same fixed shapes and number of transformer passes. This
prototype does not consistently outperform PyTorch MPS or synthesize in real
time on this machine. Native codec decoding is slower, and the longer generation
path also needs optimization.
