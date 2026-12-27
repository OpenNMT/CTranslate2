# Quantization

Quantization is a technique that can reduce the model size and accelerate its execution with little to no degradation in accuracy. CTranslate2 supports the most common types:

* 8-bit integers (INT8)
* 16-bit integers (INT16)
* 16-bit floating points (FP16)
* 16-bit brain floating points (BF16)
* 4-bit AWQ Quantization

```{tip}
See the benchmark results in the main [README](https://github.com/OpenNMT/CTranslate2#benchmarks) to compare the performance and memory usage with and without quantization.
```

## Quantize on model conversion

Enabling the quantization when converting the model is helpful to reduce its size on disk. The converters expose the option `quantization` that accepts the following values:

* `int8`
* `int8_float32`
* `int8_float16`
* `int8_bfloat16`
* `int16`
* `float16`
* `bfloat16`
* `float32`

For example,

```bash
ct2-opennmt-py-converter --model_path model.pt --quantization int8 --output_dir ct2_model
```

When the option `--quantization` is not set, the converted model will be saved with the same type as the original model (typically one of float32, float16, or bfloat16).

```{important}
Whatever quantization type is selected here, the runtime ensures the model can be loaded and executed efficiently. This implies the model weights are possibly converted to another type when the model is loaded, see {ref}`quantization:implicit type conversion on load`.
```

For reference, the table below compares the model size on disk for a base Transformer model without shared embeddings and a vocabulary of size 32k:

| Quantization | Model size |
| --- | --- |
| `float32` | 364MB |
| `int16` | 187MB |
| `float16` | 182MB |
| `bfloat16` | 182MB |
| `int8_float32` | 100MB |
| `int8_float16` | 95MB |
| `int8_bfloat16` | 95MB |

## Quantize on model loading

Quantization can also be enabled or changed when loading the model. The translator exposes the option `compute_type` that accepts the following values:

* `default`: keep the same quantization that was used during model conversion (see {ref}`quantization:implicit type conversion on load` for exceptions)
* `auto`: use the fastest computation type that is supported on this system and device
* `int8`
* `int8_float32`
* `int8_float16`
* `int8_bfloat16`
* `int16`
* `float16`
* `float32`
* `bfloat16`

For example,

```python
translator = ctranslate2.Translator(model_path, compute_type="int8")
```

```{tip}
Conversions between all types are supported. For example, you can convert a model with `quantization="int8"` and then execute in full precision with `compute_type="float32"`.
```

## Implicit type conversion on load

By default, the runtime tries to use the type that is saved in the converted model as the computation type. However, if the current platform or backend do not support optimized execution for this computation type (e.g. `int16` is not optimized on GPU), then the library converts the model weights to another optimized type. The tables below document the fallback types in prebuilt binaries:

**On CPU:**

| Architecture | int8_float32 | int8_float16 | int8_bfloat16 | int16 | float16 | bfloat16 |
| --- | --- | --- | --- | --- | --- | --- |
| x86-64 (Intel) | int8_float32 | int8_float32 | int8_float32 | int16 | float32 | float32 |
| x86-64 (other) | int8_float32 | int8_float32 | int8_float32 | int8_float32 | float32 | float32 |
| AArch64/ARM64 (Apple) | int8_float32 | int8_float32 | int8_float32 | int8_float32 | float32 | float32 |
| AArch64/ARM64 (other) | int8_float32 | int8_float32 | int8_float32 | int8_float32 | float32 | float32 |

**On NVIDIA GPU:**

| Compute Capability | int8_float32 | int8_float16 | int8_bfloat16 | int16 | float16 | bfloat16 |
| --- | --- | --- | --- | --- | --- | -- |
| >= 8.0 | int8_float32 | int8_float16 | int8_bfloat16 | float16 | float16 | bfloat16 |
| >= 7.0, < 8.0 | int8_float32 | int8_float16 | int8_float32 | float16 | float16 | float32 |
| 6.2 | float32 | float32 | float32 | float32 | float32 | float32 |
| 6.1 | int8_float32 | int8_float32 | int8_float32 | float32 | float32 | float32 |
| <= 6.0 | float32 | float32 | float32 | float32 | float32 | float32 |

**On Apple MPS:**

| Device | int8_float32 | int8_float16 | int8_bfloat16 | int16 | float16 | bfloat16 |
| --- | --- | --- | --- | --- | --- | --- |
| Apple Silicon GPU | int8_float32 | float16 | int8_bfloat16 | float16 | float16 | bfloat16 |

MPS `compute_type="auto"`, `int8`, and `int8_float16` select `float16`.
Native INT8 is currently slower than FP16 on Apple GPUs and runtime
activation quantization can change autoregressive decoding decisions. Stored
INT8 weights are expanded once to FP16 while the model is loaded.

```{tip}
You can get more information about the detected capabilities of your system by enabling the info logs (set the environment variable `CT2_VERBOSE=1` or call ``ctranslate2.set_log_level(logging.INFO)``).

The supported compute types can also be queried at runtime with the Python function [`ctranslate2.get_supported_compute_types`](python/ctranslate2.get_supported_compute_types.rst).
```

## Supported types

### 8-bit integers (`int8`)

**Supported on:**

* NVIDIA GPU with Compute Capability >= 7.0 or Compute Capability 6.1
* Apple Silicon GPU with the MPS backend
* x86-64 CPU with the Intel MKL or oneDNN backends
* AArch64/ARM64 CPU with the Ruy backend

The implementation applies the equation from [Wu et al. 2016](https://arxiv.org/abs/1609.08144) to quantize the weights of the embedding and linear layers:

```text
scale[i] = 127 / max(abs(W[i,:]))

WQ[i,j] = round(scale[i] * W[i,j])
```

```{note}
This formula corresponds to a symmetric quantization (absolute maximum of the input range instead of separate min/max values).
```

Non quantized layers are run in the floating point precision of the original model. For example, if the model is saved in `float16`, the actual quantization type will be `int8_float16`. This behavior can be changed by selecting more specific quantization types:

* `int8_float32`
* `int8_float16`
* `int8_bfloat16`

In the experimental native MPS mode, activations are quantized per row to
signed INT8, matrix products accumulate in INT32, and the output is
dequantized with optional bias and activation fusion. Packed and shifted-u8
INT8 matrices are not yet supported.

### 16-bit integers (`int16`)

**Supported on:**

* Intel CPU with the Intel MKL backend

The implementation follows the work by [Devlin 2017](https://arxiv.org/abs/1705.01991). By default we use one quantization scale per layer. The scale is defined as:

```text
scale = 2^10 / max(abs(W))
```

As suggested by the author, the idea is to use 10 bits for the input so that the multiplication is 20 bits which gives 12 bits left for accumulation.

Similar to the `int8` quantization, only the weights of the embedding and linear layers are quantized to 16-bit integers. The other layers are run in FP32.

### 16-bit floating points (`float16`)

**Supported on:**

* NVIDIA GPU with Compute Capability >= 7.0
* Apple Silicon GPU with the MPS backend

In this mode, all model weights are stored in half precision and all layers are run in half precision.

### 16-bit brain floating points (`bfloat16`)

**Supported on:**

* NVIDIA GPU with Compute Capability >= 8.0
* Apple Silicon GPU with the MPS backend

In this mode, all model weights are stored in BF16 and all layers are run with
this type. The MPS implementation stores BF16-encoded values and converts them
to FP32 for GEMM and reduction accumulation before rounding results back to
BF16.

### 4-bit AWQ

**Supported on:**

* NVIDIA GPU with Compute Capability >= 7.5
* AMD GPU with ROCm

AWQ quantization is only supported on CUDA and ROCm.

Currently, CTranslate2 only supports the GEMM and GEMV kernels for AWQ quantization.

#### Checkpoint compatibility

Use 4-bit AWQ GEMM checkpoints from [GPTQModel](https://github.com/ModelCloud/GPTQModel/wiki/AWQ).
In `config.json`, look for `"quant_method": "awq"`, `"bits": 4`, and
`"format": "gemm"` (or the legacy `"version": "gemm"`) under
`quantization_config`. The converter also reads legacy GEMM and GEMV AWQ
checkpoints. Packed GPTQ and `compressed-tensors` require a different importer.

AWQ conversion is available for the Gemma 3, Gemma 4, Llama, Mistral, Phi-3,
Qwen2 and Qwen3 model families.

#### Quantizing your own model

Install GPTQModel in an environment with compatible CUDA-enabled PyTorch
and CTranslate2. If you already have an AWQ checkpoint, skip to
[Converting and running](#converting-and-running).

```bash
python -m pip install gptqmodel transformers
```

Put one representative calibration sample per line in `calibration.txt`.
Set `source` to a Transformers model ID or local checkpoint directory.

```python
from pathlib import Path

import gptqmodel
import torch
from gptqmodel import GPTQModel
from gptqmodel.quantization import AWQConfig, FORMAT
from gptqmodel.utils.backend import BACKEND
from transformers import AutoTokenizer

source = "Qwen/Qwen2.5-0.5B-Instruct"
output = "my-model-awq"
lines = Path("calibration.txt").read_text(encoding="utf-8").splitlines()
calibration = [line.strip() for line in lines if line.strip()]

config = AWQConfig(bits=4, group_size=128, sym=False, format=FORMAT.GEMM)
model = GPTQModel.load(source, quantize_config=config, dtype=torch.float16)
calibration_config = getattr(gptqmodel, "CalibrationConfig", None)
if calibration_config is None:
    model.quantize(calibration, batch_size=1, backend=BACKEND.AWQ_TORCH)
else:
    model.quantize(
        calibration_config(dataset=calibration, batch_size=1),
        backend=BACKEND.AWQ_TORCH,
    )
model.save(output)
AutoTokenizer.from_pretrained(source).save_pretrained(output)
```

#### Converting and running

Convert the AWQ checkpoint without `--quantization`, since the weights are
already quantized:

```bash
ct2-transformers-converter --model my-model-awq --output_dir ct2_model \
    --copy_files tokenizer.json tokenizer_config.json
```

Run inference on CUDA with the copied tokenizer:

```python
import ctranslate2
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("ct2_model")
tokens = tokenizer.tokenize("The capital of France is")
generator = ctranslate2.Generator("ct2_model", device="cuda")
outputs = generator.generate_batch([tokens])
```
