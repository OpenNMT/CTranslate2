# Speech synthesis

CTranslate2 provides experimental text-to-speech inference, which generates
speech from text using converted models. The supported models are Drama 3 and
OmniVoice.

## Drama 3

CTranslate2 integrates experimental Drama 3 text-to-speech inference.
It generates mono speech from text using a converted local checkpoint.

The implementation supports offline CPU synthesis with optional CUDA/HIP
acceleration for backbone and tower projections. The remaining graph and codec
execute on CPU. Voice cloning from reference audio, streaming, automatic
long-text splitting, and batching are not implemented.

See the [Drama 3 guide](guides/drama3.md) for conversion and synthesis examples.

## OmniVoice

CTranslate2 also provides experimental native OmniVoice synthesis on CPU and
supported GPUs. See the [OmniVoice guide](guides/omnivoice.md) for conversion,
synthesis examples and current limitations.
