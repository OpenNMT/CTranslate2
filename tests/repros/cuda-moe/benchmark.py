"""Measure standalone prefill and callback-timed decode on one CUDA GPU."""

import argparse
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import ctranslate2
import torch
from ctranslate2.converters.transformers import Qwen2MoeLoader
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM


def run(dtype, mode):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    config = Qwen2MoeConfig(
        vocab_size=1024,
        hidden_size=512,
        intermediate_size=1024,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=512,
        num_experts=16,
        num_experts_per_tok=2,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        pad_token_id=0,
        bos_token_id=0,
        eos_token_id=1,
    )
    source = Qwen2MoeForCausalLM(config).eval()
    spec = Qwen2MoeLoader().get_model_spec(source)
    spec.config.layer_norm_epsilon = config.rms_norm_eps
    spec.config.bos_token = "t0"
    spec.config.eos_token = "t1"
    spec.config.unk_token = "t2"
    spec.register_vocabulary([f"t{i}" for i in range(config.vocab_size)])
    spec.validate()
    spec.optimize(dtype)
    prompt = list(range(3, 259))
    output_tokens = 64
    with TemporaryDirectory(prefix="ct2-moe-bench-") as tmp:
        spec.save(Path(tmp))
        generator = ctranslate2.Generator(
            tmp, device="cuda", compute_type=dtype, inter_threads=1
        )
        if mode == "prefill":

            def step():
                start = perf_counter()
                output = generator.forward_batch([prompt])
                assert output.shape == [1, len(prompt), config.vocab_size]
                output.to_device(ctranslate2.Device.cpu)
                return (perf_counter() - start,)
        else:
            input_tokens = [[f"t{token_id}" for token_id in prompt]]

            def step():
                timestamps = []

                def record_token(_):
                    timestamps.append(perf_counter())
                    return False

                start = perf_counter()
                result = generator.generate_batch(
                    input_tokens,
                    max_length=output_tokens,
                    min_length=output_tokens,
                    end_token=[],
                    include_prompt_in_result=False,
                    beam_size=1,
                    callback=record_token,
                )[0]
                total = perf_counter() - start
                assert len(result.sequences_ids[0]) == len(timestamps) == output_tokens
                return timestamps[0] - start, timestamps[-1] - timestamps[0], total

        for _ in range(3):
            step()
        measurements = [median(samples) for samples in zip(*(step() for _ in range(12)))]
        if mode == "prefill":
            (duration,) = measurements
            print(
                f"{dtype} prefill pid={os.getpid()} input={len(prompt)} "
                f"median={duration * 1000:.3f} ms "
                f"throughput={len(prompt) / duration:.1f} tokens/s",
                flush=True,
            )
        else:
            first, cached, total = measurements
            cached_tokens = output_tokens - 1
            print(
                f"{dtype} generate pid={os.getpid()} input={len(prompt)} "
                f"output={output_tokens} cached={cached_tokens} ttft={first * 1000:.3f} ms "
                f"cached_duration={cached * 1000:.3f} ms "
                f"cached_throughput={cached_tokens / cached:.1f} tokens/s "
                f"cached_tpot={cached * 1000 / cached_tokens:.3f} ms/token "
                f"total={total * 1000:.3f} ms",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dtype", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("mode", choices=["prefill", "decode"])
    args = parser.parse_args()
    run(args.dtype, args.mode)
