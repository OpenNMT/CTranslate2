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

`device="cpu"` and `device="cuda"` use the same generation algorithm. The CUDA
path has been built and checked on an RTX 3090. Real-checkpoint FP32 logits match
PyTorch greedy choices in the tested generation states, and identical-code PCM
matches the FP32 reference. ROCm qualification remains pending.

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
before audio is returned. Converted models select tiled bidirectional Metal
attention automatically for supported FP16/FP32 shapes, with FP32 online softmax
and accumulation. On Ampere or newer CUDA GPUs, a CUDA 12 or newer build also
selects fused bidirectional attention for FP16/BF16 heads of width 128. Prefix
padding masks and query/key tails are supported. Other configurations use generic
attention. The separate
`flash_attention` constructor option and tensor parallelism remain unsupported.

CUDA OmniVoice projections accumulate FP16 products in FP32. This substantially
reduces the numerical differences from the PyTorch reference; FP16 still needs
broader speech-quality qualification. Narrow RMSNorm and audio class selection
use warp reductions. Seeded position noise, stable ties, the generation schedule,
and rejection of non-finite logits are preserved.

With the default asynchronous CUDA allocator and CUDA 11.4 or newer, each replica
caches one CUDA graph for its latest batch/sequence shape. Its input IDs, audio
mask, and lengths are refreshed for each request. Changing text, lengths, seed,
guidance, or step count reuses that forward graph while the iterative schedule
continues to run normally. The first request for a shape includes graph setup.
Set `CT2_OMNIVOICE_CUDA_GRAPH=0` to compare ordinary execution, or
`CT2_OMNIVOICE_FUSED_ATTENTION=0` to compare generic CUDA attention. The
`cub_caching` allocator uses ordinary execution.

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

Real-model checks on `k2-fsa/OmniVoice` show FP32 Metal logits within 0.00026 of
PyTorch MPS, with identical greedy choices across four saved generation states.
The earlier four-step deterministic request also produced identical audio codes
against the CPU FP32 reference. FP16 has bounded logit and token differences;
corpus speech quality, longer requests, additional languages, quantization and
cross-platform coverage remain open.

On an 8 GB Apple M1, matched 32-step requests using PyTorch 2.6 SDPA and FP32
MPS codecs gave these total synthesis times (median of five warm requests):

| Backbone | Audio duration | CTranslate2 MPS | PyTorch MPS | PyTorch / CTranslate2 |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 2 s | 5.02 s | 6.54 s | 1.30× |
| FP16 | 6 s | 11.42 s | 13.15 s | 1.15× |
| FP32 | 2 s | 6.27 s | 7.94 s | 1.27× |
| FP32 | 6 s | 15.05 s | 15.54 s | 1.03× |

These use matching English phrases suited to each duration, guidance 2, position
temperature 5 and codebook penalty 5. All eight saved samples transcribe correctly
in a small Whisper ASR smoke check; this does not establish corpus speech quality.
Loading is excluded. The engines use different seeded random streams;
all requests have the same fixed shapes and number of transformer passes.
The long FP32 difference is small relative to timing variation; treat it as near
parity. Synthesis still takes longer than the generated audio on this machine.

The optimized path retains temporary Metal allocations within each transformer
layer to reduce forced command-buffer submissions, and selects audio classes
with SIMD reductions and a threadgroup position sort. Tiled attention avoids
materializing scores. Codec pointwise convolutions use their existing NCT
layout directly. Guarded 32-bit index calculations speed up codec kernels and
RoPE while preserving wide-index fallbacks; FP32 head transposes also use the
existing vectorized layout. Native MPS matrix multiplication accepts odd row
strides without unnecessary 16-byte alignment restrictions. Broadcast batches
and unsupported matrix strides retain the generic path.

FP32 codec decoding now takes about 0.11 s and 0.35 s for these requests,
respectively, compared with 0.34 s and 1.26 s in the earlier native build.
Identical-code PCM comparisons against PyTorch CPU differ by at most 0.0000044.
Further performance qualification is needed for longer audio, larger batches,
other Apple GPUs and CUDA/HIP. Peak total unified memory has not been measured.
