# Transformers

CTranslate2 supports selected models from Hugging Face's [Transformers](https://github.com/huggingface/transformers). The following models are currently supported:

* BART
* BERT
* BLOOM
* CodeGen
* DistilBERT
* Falcon
* Gemma 2
* Gemma 3 (text only)
* Gemma 4 (text only)
* Llama
* M2M100
* MarianMT
* MBART
* MPT
* Mixtral
* NLLB
* OpenAI GPT2
* GPTBigCode
* GPT-J
* GPT-NeoX
* OPT
* Pegasus
* Phi-3
* Phi-4
* Qwen 2/2.5 and Qwen 3 (dense and MoE, text only)
* Qwen 3.5/3.8 (dense, text only)
* T5
* T5Gemma
* T5Gemma2
* UMT5
* Wav2Vec2 (CTC models with a layer-norm feature extractor, see below)
* Whisper
* XLM-RoBERTa

The converter takes as argument the pretrained model name or the path to a model directory:

```bash
pip install transformers[torch]
ct2-transformers-converter --model facebook/m2m100_418M --output_dir ct2_model
```

## Special tokens in translation

For other frameworks, the `Translator` methods implicitly add special tokens to the source input when required. For example, models converted from Fairseq or Marian will implicitly append `</s>` to the source tokens.

However, these special tokens are not implicitly added for Transformers models since they are already returned by the corresponding tokenizer:

```python
>>> import transformers
>>> tokenizer = transformers.AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-de")
>>> tokenizer.convert_ids_to_tokens(tokenizer.encode("Hello world!"))
['▁Hello', '▁world', '!', '</s>']
```

```{important}
If you are not using the Hugging Face tokenizers, make sure to add these special tokens when required.
```

## BART

This example uses the [BART](https://huggingface.co/facebook/bart-large-cnn) model that was fine-tuned on CNN Daily Mail for text summarization.

```bash
ct2-transformers-converter --model facebook/bart-large-cnn --output_dir bart-large-cnn
```

```python
import ctranslate2
import transformers

translator = ctranslate2.Translator("bart-large-cnn")
tokenizer = transformers.AutoTokenizer.from_pretrained("facebook/bart-large-cnn")

text = (
    "PG&E stated it scheduled the blackouts in response to forecasts for high winds "
    "amid dry conditions. "
    "The aim is to reduce the risk of wildfires. "
    "Nearly 800 thousand customers were scheduled to be affected by the shutoffs which "
    "were expected to last through at least midday tomorrow."
)

source = tokenizer.convert_ids_to_tokens(tokenizer.encode(text))
results = translator.translate_batch([source])
target = results[0].hypotheses[0]

print(tokenizer.decode(tokenizer.convert_tokens_to_ids(target), skip_special_tokens=True))
```

## BERT

[BERT](https://huggingface.co/docs/transformers/model_doc/bert) is a pretrained model on English language using a masked language modeling objective.

CTranslate2 only implements the `BertModel` class from Transformers which includes the Transformer encoder and the pooling layer. Task-specific layers should be run with PyTorch as shown in the example below.

```bash
ct2-transformers-converter --model textattack/bert-base-uncased-yelp-polarity --output_dir bert-base-uncased-yelp-polarity
```

```python
import ctranslate2
import numpy as np
import torch
import transformers

device = "cuda"
encoder = ctranslate2.Encoder("bert-base-uncased-yelp-polarity", device=device)

model_name = "textattack/bert-base-uncased-yelp-polarity"
tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
classifier = transformers.AutoModelForSequenceClassification.from_pretrained(model_name).classifier
classifier.eval()
classifier.to(device)

inputs = ["It was good!", "Worst experience in my life.", "It was not good."]
tokens = tokenizer(inputs).input_ids

output = encoder.forward_batch(tokens)
pooler_output = output.pooler_output

if device == "cuda":
    pooler_output = torch.as_tensor(pooler_output, device=device)
else:
    pooler_output = np.array(pooler_output)
    pooler_output = torch.as_tensor(pooler_output)

logits = classifier(pooler_output)
predicted_class_ids = logits.argmax(1)

print(predicted_class_ids)
```

## BLOOM

[BLOOM](https://huggingface.co/docs/transformers/model_doc/bloom) is a collection of multilingual language models trained by the [BigScience workshop](https://bigscience.huggingface.co/).

This example uses the smallest model with 560M parameters.

```bash
ct2-transformers-converter --model bigscience/bloom-560m --output_dir bloom-560m
```

```python
import ctranslate2
import transformers

generator = ctranslate2.Generator("bloom-560m")
tokenizer = transformers.AutoTokenizer.from_pretrained("bigscience/bloom-560m")

text = "Hello, I am"
start_tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(text))
results = generator.generate_batch([start_tokens], max_length=30, sampling_topk=10)
print(tokenizer.decode(results[0].sequences_ids[0]))
```

## DistilBERT

[DistilBERT](https://huggingface.co/docs/transformers/model_doc/distilbert) is a small, fast, cheap and light Transformer Encoder model trained by distilling BERT base.

CTranslate2 only implements the `DistilBertModel` class from Transformers which includes the Transformer encoder. Task-specific layers should be run with PyTorch, similar to the example for {ref}`guides/transformers:bert`.

```bash
ct2-transformers-converter --model distilbert-base-uncased --output_dir distilbert-base-uncased
```

## Falcon

[Falcon](https://huggingface.co/tiiuae/falcon-7b) is a collection of generative language models trained by [TII](https://www.tii.ae/). The example below uses "Falcon-7B-Instruct" which is based on "Falcon-7B" and finetuned on a mixture of chat/instruct datasets.

```bash
ct2-transformers-converter --model tiiuae/falcon-7b-instruct --quantization float16 --output_dir falcon-7b-instruct --trust_remote_code
```

```python
import ctranslate2
import transformers

generator = ctranslate2.Generator("falcon-7b-instruct", device="cuda")
tokenizer = transformers.AutoTokenizer.from_pretrained("tiiuae/falcon-7b-instruct")

prompt = (
    "Girafatron is obsessed with giraffes, the most glorious animal on the face of this Earth. "
    "Giraftron believes all other animals are irrelevant when compared to the glorious majesty "
    "of the giraffe.\nDaniel: Hello, Girafatron!\nGirafatron:"
)

tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(prompt))

results = generator.generate_batch([tokens], sampling_topk=10, max_length=200, include_prompt_in_result=False)
output = tokenizer.decode(results[0].sequences_ids[0])

print(output)
```

## Gemma 3 (text only)

```{note}
Gemma 2 and Gemma 3 conversion was fixed in 4.9.1 to 4.9.4 (query scaling, logit softcapping, RoPE, attention windows). Use files converted with CTranslate2 4.9.4 or higher. Models converted with an earlier version should be reconverted.
```

[Gemma 3](https://ai.google.dev/gemma/docs/core) is Google's family of lightweight, open-weight AI models, built on the same technology as Gemini.

Gemma models come in two flavors: instruction tuned (it) models and base models.

Instruction tuned models expect a specific [prompt template format](https://ai.google.dev/gemma/docs/core/prompt-structure) which you should use.

When converting an instruction-tuned model, CTranslate2 sets `<end_of_turn>` as the default end-of-sequence token.

To convert the 12B instruction-tuned model:

```bash
ct2-transformers-converter --model google/gemma-3-12b-it --quantization float16 --output_dir gemma-3-12b-it
```

Usage sample:

```python
from transformers import AutoTokenizer
import ctranslate2

tok = AutoTokenizer.from_pretrained("google/gemma-3-12b-it")
gen = ctranslate2.Generator("gemma-3-12b-it", device="cuda")

prompt = "<start_of_turn>user\nGenerate a 200 word text talking about George Orwell.<end_of_turn>\n<start_of_turn>model\n"
tokens = tok.convert_ids_to_tokens(tok.encode(prompt))

res = gen.generate_batch([tokens], max_length=2048, sampling_temperature=0.1, include_prompt_in_result=False)
print(tok.convert_tokens_to_string(res[0].sequences[0]))
```

## Gemma 4 (text only)

[Gemma 4](https://ai.google.dev/gemma/docs/gemma4) is Google's next generation of lightweight open-weight models, featuring a hybrid attention architecture with interleaved global and sliding-window attention layers.

```{note}
Only the 31B and 12B dense models are currently supported. The MoE variants (E2B, E4B) are not supported.
```

Gemma 4 models come in two flavors: instruction tuned (it) models and pre-trained models.

Instruction tuned models use the same [prompt template format](https://ai.google.dev/gemma/docs/core/prompt-structure) as Gemma 3.

When converting an instruction-tuned model, CTranslate2 sets `<end_of_turn>` as the default end-of-sequence token.

To convert the 12B instruction-tuned model:

```bash
ct2-transformers-converter --model google/gemma-4-12B-it --quantization float16 --output_dir gemma-4-12b-it
```

Usage sample:

```python
from transformers import AutoTokenizer
import ctranslate2

tok = AutoTokenizer.from_pretrained("google/gemma-4-12B-it")
gen = ctranslate2.Generator("gemma-4-12b-it", device="auto")

prompt = "<start_of_turn>user\nGenerate a 200 word text talking about George Orwell.<end_of_turn>\n<start_of_turn>model\n"
tokens = tok.convert_ids_to_tokens(tok.encode(prompt))

res = gen.generate_batch([tokens], max_length=2048, sampling_temperature=0.1, include_prompt_in_result=False)
print(tok.convert_tokens_to_string(res[0].sequences[0]))
```


## Llama 2

```{note}
Llama 3.1, 3.2 and 3.3 conversion (RoPE scaling) was fixed in 4.9.3. Use files converted with CTranslate2 4.9.4 or higher. Models converted with an earlier version should be reconverted.
```

[Llama 2](https://ai.meta.com/llama/) is a collection of pretrained and fine-tuned generative text models ranging in scale from 7 billion to 70 billion parameters.

The models with the suffix "-hf" such as [meta-llama/Llama-2-7b-chat-hf](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf) can be converted with the Transformers converter. For example:

```bash
ct2-transformers-converter --model meta-llama/Llama-2-7b-chat-hf --quantization float16 --output_dir llama-2-7b-chat-ct2
```

```{important}
You need to request an access to the Llama 2 models before you can download them from the Hugging Face Hub. See the instructions on the [model page](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf). Once you have access to the model, you should login with `huggingface-cli login` before running the conversion command.
```

```{seealso}
The example [Chat with Llama 2](https://github.com/OpenNMT/CTranslate2/tree/master/examples/llama2) which demonstrates how to implement an interactive chat session using CTranslate2.
```

## MarianMT

This example uses the English-German model from [MarianMT](https://huggingface.co/docs/transformers/model_doc/marian).

```bash
ct2-transformers-converter --model Helsinki-NLP/opus-mt-en-de --output_dir opus-mt-en-de
```

```python
import ctranslate2
import transformers

translator = ctranslate2.Translator("opus-mt-en-de")
tokenizer = transformers.AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-de")

source = tokenizer.convert_ids_to_tokens(tokenizer.encode("Hello world!"))
results = translator.translate_batch([source])
target = results[0].hypotheses[0]

print(tokenizer.decode(tokenizer.convert_tokens_to_ids(target)))
```

## M2M-100

This example uses the [M2M-100](https://huggingface.co/docs/transformers/model_doc/m2m_100) multilingual model.

```bash
ct2-transformers-converter --model facebook/m2m100_418M --output_dir m2m100_418
```

```python
import ctranslate2
import transformers

translator = ctranslate2.Translator("m2m100_418")
tokenizer = transformers.AutoTokenizer.from_pretrained("facebook/m2m100_418M")
tokenizer.src_lang = "en"

source = tokenizer.convert_ids_to_tokens(tokenizer.encode("Hello world!"))
target_prefix = [tokenizer.lang_code_to_token["de"]]
results = translator.translate_batch([source], target_prefix=[target_prefix])
target = results[0].hypotheses[0][1:]

print(tokenizer.decode(tokenizer.convert_tokens_to_ids(target)))
```

## MPT

[MPT-7B](https://huggingface.co/mosaicml/mpt-7b) is a decoder-style transformer pretrained from scratch on 1T tokens of English text and code. This model was trained by [MosaicML](https://www.mosaicml.com/).

```{note}
The code is included in the model so you should pass `--trust_remote_code` to the conversion command.
```

```bash
ct2-transformers-converter --model mosaicml/mpt-7b --output_dir mpt-7b --quantization int8_float16 --trust_remote_code
```

```python
import ctranslate2
import transformers

generator = ctranslate2.Generator("mpt-7b")
tokenizer = transformers.AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")

prompt = "In a shocking finding, scientists"
tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(prompt))

results = generator.generate_batch([tokens], max_length=30, sampling_topk=10)

text = tokenizer.decode(results[0].sequences_ids[0])
print(text)
```

## NLLB

[NLLB](https://huggingface.co/docs/transformers/model_doc/nllb) is a collection of multilingual models trained by Meta and supporting 200 languages. See [here](https://github.com/facebookresearch/flores/blob/main/flores200/README.md#languages-in-flores-200) for the list of accepted language codes.

The example below uses the smallest version with 600M parameters.

```{important}
Converting NLLB models requires `transformers>=4.21.0`.
```

```bash
ct2-transformers-converter --model facebook/nllb-200-distilled-600M --output_dir nllb-200-distilled-600M
```

```python
import ctranslate2
import transformers

src_lang = "eng_Latn"
tgt_lang = "fra_Latn"

translator = ctranslate2.Translator("nllb-200-distilled-600M")
tokenizer = transformers.AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang=src_lang)

source = tokenizer.convert_ids_to_tokens(tokenizer.encode("Hello world!"))
target_prefix = [tgt_lang]
results = translator.translate_batch([source], target_prefix=[target_prefix])
target = results[0].hypotheses[0][1:]

print(tokenizer.decode(tokenizer.convert_tokens_to_ids(target)))
```

## GPT-2

This example uses the small [GPT-2](https://huggingface.co/docs/transformers/model_doc/gpt2) model.

```bash
ct2-transformers-converter --model gpt2 --output_dir gpt2_ct2
```

```python
import ctranslate2
import transformers

generator = ctranslate2.Generator("gpt2_ct2")
tokenizer = transformers.AutoTokenizer.from_pretrained("gpt2")

# Unconditional generation.
start_tokens = [tokenizer.bos_token]
results = generator.generate_batch([start_tokens], max_length=30, sampling_topk=10)
print(tokenizer.decode(results[0].sequences_ids[0]))

# Conditional generation.
start_tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode("It is"))
results = generator.generate_batch([start_tokens], max_length=30, sampling_topk=10)
print(tokenizer.decode(results[0].sequences_ids[0]))
```

## GPTBigCode

[GPTBigCode](https://huggingface.co/docs/transformers/model_doc/gpt_bigcode) model was first proposed in SantaCoder: don’t reach for the stars, and used by models like StarCoder.

```bash
ct2-transformers-converter --model bigcode/starcoder --revision main --quantization float16 --output_dir starcoder_ct2
```

```python
import ctranslate2
import transformers

generator = ctranslate2.Generator("starcoder_ct2")
tokenizer = transformers.AutoTokenizer.from_pretrained("bigcode/starcoder")

prompt = "<fim_prefix>def print_hello_world():\n    <fim_suffix>\n    print('Hello world!')<fim_middle>"
tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(prompt))

results = generator.generate_batch([tokens], max_length=30, include_prompt_in_result=False)

text = tokenizer.decode(results[0].sequences_ids[0])
print(text)
```

## GPT-J

[GPT-J](https://huggingface.co/docs/transformers/model_doc/gptj) is a GPT-2-like language model trained on the Pile dataset. The example below uses the version with 6B parameters:

```bash
ct2-transformers-converter --model EleutherAI/gpt-j-6B --revision float16 --quantization float16 --output_dir gptj_ct2
```

```{note}
To reduce the memory usage during conversion, the command above uses the [float16 branch](https://huggingface.co/EleutherAI/gpt-j-6b/tree/float16) of the model and saves the weights in FP16. Still, the conversion will use up to 24GB of memory.
```

```python
import ctranslate2
import transformers

generator = ctranslate2.Generator("gptj_ct2")
tokenizer = transformers.AutoTokenizer.from_pretrained("EleutherAI/gpt-j-6B")

prompt = "In a shocking finding, scientists"
tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(prompt))

results = generator.generate_batch([tokens], max_length=30, sampling_topk=10)

text = tokenizer.decode(results[0].sequences_ids[0])
print(text)
```

## GPT-NeoX

```{note}
Conversion with Transformers 5 was fixed in 4.9.x. Use files converted with CTranslate2 4.9.4 or higher. Models converted with an earlier version should be reconverted.
```

The [GPT-NeoX](https://huggingface.co/docs/transformers/model_doc/gpt_neox) architecture was first introduced by EleutherAI with "GPT-NeoX-20B", a 20 billion parameter autoregressive language model trained on the Pile.

```bash
ct2-transformers-converter --model EleutherAI/gpt-neox-20b --quantization float16 --output_dir gpt_neox_ct2
```

```python
import ctranslate2
import transformers

generator = ctranslate2.Generator("gpt_neox_ct2")
tokenizer = transformers.AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")

prompt = "GPTNeoX20B is a 20B-parameter autoregressive Transformer model developed by EleutherAI."
tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(prompt))

results = generator.generate_batch(
    [tokens],
    max_length=64,
    sampling_topk=20,
    sampling_temperature=0.9,
)

text = tokenizer.decode(results[0].sequences_ids[0])
print(text)
```

## OPT

This example uses Meta's [OPT](https://huggingface.co/docs/transformers/model_doc/opt) model with 350M parameters. The usage is similar to GPT-2 but all inputs should start with the special token `</s>` which is automatically added by `GPT2Tokenizer`.

```{important}
Converting OPT models requires `transformers>=4.20.1`.
```

```{tip}
If you plan to [quantize](../quantization.md) OPT models to 8-bit, it is recommended to download the corresponding activation scales from the [SmoothQuant repository](https://github.com/mit-han-lab/smoothquant/tree/main/act_scales) and pass them to the converter option `--activation_scales`. Some weights will be rescaled to smooth the intermediate activations and improve the quantization accuracy.
```

```bash
ct2-transformers-converter --model facebook/opt-350m --output_dir opt-350m-ct2
```

```python
import ctranslate2
import transformers

tokenizer = transformers.GPT2Tokenizer.from_pretrained("facebook/opt-350m")
generator = ctranslate2.Generator("opt-350m-ct2")

prompt = "Hey, are you conscious? Can you talk to me?"
start_tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(prompt))

results = generator.generate_batch([start_tokens], max_length=30)

output = tokenizer.decode(results[0].sequences_ids[0])
print(output)
```

## Phi-3 and Phi-4

```{note}
Phi-3 and Phi-4 conversion (partial rotary dimension, RoPE, LongRoPE factors) was fixed in 4.9.x. Use files converted with CTranslate2 4.9.4 or higher. Models converted with an earlier version should be reconverted.
```

[Phi-3 and Phi-4](https://huggingface.co/microsoft/Phi-4-mini-instruct) are Microsoft's family of small language models. They use the `Phi3ForCausalLM` architecture.

To convert a model:

```bash
ct2-transformers-converter --model microsoft/Phi-4-mini-instruct --quantization int8 --output_dir phi-4-mini-instruct-ct2
```

Usage sample:

```python
import ctranslate2
import transformers

generator = ctranslate2.Generator("phi-4-mini-instruct-ct2")
tokenizer = transformers.AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct")

messages = [{"role": "user", "content": "Translate to Catalan: Good morning, how are you?"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(prompt, add_special_tokens=False))

results = generator.generate_batch([tokens], max_length=256, sampling_topk=1, end_token="<|end|>", include_prompt_in_result=False)
print(tokenizer.decode(results[0].sequences_ids[0]))
```

## Qwen 3

[Qwen 3](https://github.com/QwenLM/Qwen3) is a collection of large language models developed by the Alibaba Group. A key feature is that it allows switching between "thinking mode" for complex reasoning and a "non-thinking mode" for efficient general chat.

To convert a model:

```bash
ct2-transformers-converter --model Qwen/Qwen3-4B --quantization float16 --output_dir qwen3-4b-ct2
```

Usage Sample

You can use the converted model for text generation with ctranslate2.Generator. For Qwen 3 instruction-tuned models, you should use the Hugging Face tokenizer's apply_chat_template method to correctly format your prompts, especially when dealing with the optional "thinking mode".

```{note}
Mixtral, Qwen2 MoE and Qwen3 MoE checkpoints use the same converter and
`ctranslate2.Generator` API. MoE decoder inference currently supports CPU with
`compute_type="float32"` or `"int8_float32"`, Apple Metal with `device="mps"`
(FP16 recommended), and NVIDIA (CUDA) or AMD (ROCm) GPUs with `device="cuda"`
and `compute_type="float32"`, `"float16"`, or `"bfloat16"` on compatible
hardware. GPU MoE requires floating-point expert weights, so set one of these
compute types explicitly: `"auto"` selects an INT8 type on GPUs that support it,
which is rejected. Tensor parallelism is unsupported.
Biased experts, group-limited routing and incompatible expert dimensions
are rejected. Sliding-window models retain their cache history.
```

```python
import ctranslate2
import transformers

generator = ctranslate2.Generator("qwen3-4b-ct2")
tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")

def generate(prompt):
    tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(prompt, add_special_tokens=False))
    results = generator.generate_batch([tokens], max_length=2048, sampling_temperature=0.7, include_prompt_in_result=False)
    return tokenizer.decode(results[0].sequences_ids[0])

prompt_base = """<|im_start|>user
A train leaves Station A at 60 mph heading towards Station B, 300 miles away. At the same time, another train leaves Station B at 40 mph heading towards Station A. When will they meet and how far from Station A?
<|im_end|>
<|im_start|>assistant"""

print("Non-thinking:\n" + "-"*60)
print(generate(prompt_base + "\n<think></think>\n"))

print("\nThinking:\n" + "="*60)
print(generate(prompt_base))
```

## T5

```{note}
T5 and mT5 decoder output scaling with Transformers 5 was fixed in 4.9.x. Use files converted with CTranslate2 4.9.4 or higher. Models converted with an earlier version should be reconverted.
```

[T5](https://huggingface.co/docs/transformers/model_doc/t5) is an encoder-decoder model pre-trained on a multi-task mixture of unsupervised and supervised tasks and for which each task is converted into a text-to-text format.

The example below uses the `t5-small` and machine translation input.

```{note}
The variants T5v1.1, mT5, and FLAN-T5 are also supported.
```

```bash
ct2-transformers-converter --model t5-small --output_dir t5-small-ct2
```

```python
import ctranslate2
import transformers

translator = ctranslate2.Translator("t5-small-ct2")
tokenizer = transformers.AutoTokenizer.from_pretrained("t5-small")

input_text = "translate English to German: The house is wonderful."
input_tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(input_text))

results = translator.translate_batch([input_tokens])

output_tokens = results[0].hypotheses[0]
output_text = tokenizer.decode(tokenizer.convert_tokens_to_ids(output_tokens))

print(output_text)
```

## T5Gemma

```{note}
T5Gemma conversion (RMSNorm, output logits, attention softcapping) was fixed in 4.9.x. Use files converted with CTranslate2 4.9.4 or higher. The RMSNorm fix computes the unit offset in FP32 before export; explicit FP16 or BF16 export can round the corrected weights again. Models converted with an earlier version should be reconverted.
```

[T5Gemma](https://deepmind.google/models/gemma/t5gemma/) is a collection of Google encoder-decoder models that provide a strong quality-inference efficiency tradeoff.

To convert a model:

```bash
ct2-transformers-converter --model google/t5gemma-b-b-prefixlm-it --output_dir t5gemma_b_b_prefixlm_it.ct2
```

Usage:

```python
import ctranslate2
import transformers

translator = ctranslate2.Translator("t5gemma_b_b_prefixlm_it.ct2")
tokenizer = transformers.AutoTokenizer.from_pretrained("google/t5gemma-b-b-prefixlm-it")

sentences = ["Question: Why is the sky blue? Answer:"]

# Tokenize each sentence
tokenized_sentences = [
    tokenizer.convert_ids_to_tokens(tokenizer.encode(sentence))
    for sentence in sentences
]

translated_batches = translator.translate_batch(tokenized_sentences, beam_size=1, repetition_penalty=1.2, max_decoding_length=50)


# Decode results
translations = [
    tokenizer.decode(tokenizer.convert_tokens_to_ids(t.hypotheses[0]))
    for t in translated_batches
]
final_translation = " ".join(translations)
print(final_translation)
```


## T5Gemma2

```{note}
T5Gemma2 conversion (RMSNorm, decoder embedding scale, wrapped output projections) was fixed in 4.9.x. Use files converted with CTranslate2 4.9.4 or higher. Models converted with an earlier version should be reconverted.
```

[T5Gemma2](https://huggingface.co/collections/google/t5gemma2-686038abe6c47de48d6d3aa4) is a collection of Google encoder-decoder models that combines the T5 encoder-decoder architecture with Gemma 2 decoder components, featuring sliding-window and full attention layers.

To convert a model:

```bash
ct2-transformers-converter --model google/t5gemma-2-270m-270m --output_dir t5gemma2_270m_270m.ct2
```

Usage:

```python
import ctranslate2
import transformers

translator = ctranslate2.Translator("t5gemma2_270m_270m.ct2")
tokenizer = transformers.AutoTokenizer.from_pretrained("google/t5gemma-2-270m-270m")

sentences = ["Question: Why is the sky blue? Answer:"]

tokenized_sentences = [
    tokenizer.convert_ids_to_tokens(tokenizer.encode(sentence))
    for sentence in sentences
]

translated_batches = translator.translate_batch(
    tokenized_sentences, beam_size=1, repetition_penalty=1.2, max_decoding_length=50
)

translations = [
    tokenizer.decode(tokenizer.convert_tokens_to_ids(t.hypotheses[0]))
    for t in translated_batches
]
print(translations[0])
```


## UMT5

[UMT5](https://huggingface.co/docs/transformers/model_doc/umt5) is a multilingual T5 variant
pretrained with the UniMax sampling strategy. Unlike T5 and mT5, each UMT5 self-attention layer
has its own relative attention bias.

```{note}
The `google/umt5-*` configurations were published before `model_type` became required by
`AutoConfig`, so the model must be saved locally with that key added before it can be converted.
Checkpoints that already declare `"model_type": "umt5"` can be converted directly.
```

```python
import json

import transformers

model_name = "google/umt5-small"
model_dir = "umt5-small"

transformers.UMT5ForConditionalGeneration.from_pretrained(model_name).save_pretrained(model_dir)
transformers.AutoTokenizer.from_pretrained(model_name).save_pretrained(model_dir)

config_path = "%s/config.json" % model_dir
with open(config_path) as config_file:
    config = json.load(config_file)
config["model_type"] = "umt5"
with open(config_path, "w") as config_file:
    json.dump(config, config_file, indent=2)
```

```bash
ct2-transformers-converter --model umt5-small --output_dir umt5-small-ct2
```

```python
import ctranslate2
import transformers

translator = ctranslate2.Translator("umt5-small-ct2")
tokenizer = transformers.AutoTokenizer.from_pretrained("umt5-small")

input_text = "Translate English to French: The house is wonderful."
input_tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(input_text))

results = translator.translate_batch([input_tokens])

output_tokens = results[0].hypotheses[0]
output_text = tokenizer.decode(tokenizer.convert_tokens_to_ids(output_tokens))

print(output_text)
```

```{note}
`google/umt5-*` are pretrained-only checkpoints: they were trained on span corruption and not
fine-tuned on any downstream task, so they respond to the prompt above with sentinel tokens
rather than a translation. Use a fine-tuned UMT5 checkpoint for meaningful output. The
CTranslate2 output matches Hugging Face for the same inputs in either case.
```

```{attention}
On GPU, large T5-family models can overflow the float16 dynamic range. Use
`compute_type="float32"` if the output degrades.
```


## Wav2Vec2

[Wav2Vec2](https://huggingface.co/docs/transformers/model_doc/wav2vec2) is a speech recognition model (CTC) published by Meta.

```{important}
Only checkpoints with `feat_extract_norm="layer"`, `do_stable_layer_norm=True` and `conv_bias=True` can be converted,
for example `facebook/wav2vec2-large-960h-lv60-self`. Checkpoints with a group-norm feature extractor, such as
`facebook/wav2vec2-base-960h`, and Wav2Vec2-Conformer models are not supported.
```

```bash
ct2-transformers-converter --model facebook/wav2vec2-large-960h-lv60-self --output_dir wav2vec2-ct2
```

The model takes the raw waveform with the shape `(batch, 1, time)` and returns the CTC logits:

```python
import ctranslate2
import librosa
import numpy as np
import transformers

audio, _ = librosa.load("audio.wav", sr=16000, mono=True)

processor = transformers.AutoProcessor.from_pretrained("facebook/wav2vec2-large-960h-lv60-self")
inputs = processor(audio, sampling_rate=16000, return_tensors="np")
features = ctranslate2.StorageView.from_array(inputs.input_values[:, None, :])

model = ctranslate2.models.Wav2Vec2("wav2vec2-ct2")
logits = model.encode(features)

# On GPU, copy the output to the CPU before using NumPy.
if logits.device != "cpu":
    logits = logits.to_device(ctranslate2.Device.cpu)

predicted_ids = np.array(logits).argmax(axis=-1)
print(processor.batch_decode(predicted_ids)[0])
```


## Whisper

[Whisper](https://huggingface.co/docs/transformers/model_doc/whisper) is a multilingual speech recognition model published by OpenAI.

```{important}
Converting Whisper models requires `transformers>=4.23.0`.
```

The example below uses the smallest model with 39M parameters. Consider using a [larger model](https://huggingface.co/models?other=whisper) to get better results.

```bash
ct2-transformers-converter --model openai/whisper-tiny --output_dir whisper-tiny-ct2
```

```python
import ctranslate2
import librosa
import transformers

# Load and resample the audio file.
audio, _ = librosa.load("audio.wav", sr=16000, mono=True)

# Compute the features of the first 30 seconds of audio.
processor = transformers.WhisperProcessor.from_pretrained("openai/whisper-tiny")
inputs = processor(audio, return_tensors="np", sampling_rate=16000)
features = ctranslate2.StorageView.from_array(inputs.input_features)

# Load the model on CPU.
model = ctranslate2.models.Whisper("whisper-tiny-ct2")

# Detect the language.
results = model.detect_language(features)
language, probability = results[0][0]
print("Detected language %s with probability %f" % (language, probability))

# Describe the task in the prompt.
# See the prompt format in https://github.com/openai/whisper.
prompt = processor.tokenizer.convert_tokens_to_ids(
    [
        "<|startoftranscript|>",
        language,
        "<|transcribe|>",
        "<|notimestamps|>",  # Remove this token to generate timestamps.
    ]
)

# Run generation for the 30-second window.
results = model.generate(features, [prompt])
transcription = processor.decode(results[0].sequences_ids[0])
print(transcription)
```

```{note}
This example only transcribes the first 30 seconds of audio. To transcribe longer files, you need to call `generate` on each 30-second window and aggregate the results. See the project [faster-whisper](https://github.com/guillaumekln/faster-whisper) for a complete transcription example using CTranslate2.
```
