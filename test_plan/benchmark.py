#!/usr/bin/env python3
"""Run the MoE English-to-French matrix in plan.html on Linux."""

import argparse
import json
import multiprocessing
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "franken": (
        "DrRiceIO7/Franken-MoE-Large-SFT-Preview",
        "805f39885fceab538215c75282a68ada73d9647f",
    ),
    "qwen": ("Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"),
    "mixtral": (
        "mistralai/Mixtral-8x7B-Instruct-v0.1",
        "602298b38fe326f77cfaa480a57cd0494aaf3bfb",
    ),
}
BASELINES = ("hf-cpu", "ct2-cpu")
CPU = (*BASELINES, "ct2-int8")
PROMPT = "Translate into French. Return only the translation.\n"
LIMIT = 256
SAMPLE_COUNT = 400


def command(*args):
    try:
        return subprocess.check_output(
            args, text=True, stderr=subprocess.DEVNULL, timeout=10
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def corpus():
    import sacrebleu as sb

    src = sb.get_source_file("wmt14", "en-fr")
    ref = sb.get_reference_files("wmt14", "en-fr")[0]
    data = [Path(p).read_text(encoding="utf8").splitlines() for p in (src, ref)]
    if len(data[0]) != len(data[1]) or len(data[0]) < SAMPLE_COUNT:
        raise ValueError("Incomplete WMT14 corpus")
    return [lines[:SAMPLE_COUNT] for lines in data]


def worker(fn, args, errors):
    try:
        fn(*args)
    except Exception as exc:
        errors.send(f"{type(exc).__name__}: {exc}"[:900])
        raise


def isolated(fn, *args):
    # Never retain the converter or a preceding model in benchmark memory.
    ctx = multiprocessing.get_context("spawn")
    receive, send = ctx.Pipe(duplex=False)
    p = ctx.Process(target=worker, args=(fn, args, send))
    p.start()
    p.join()
    if p.exitcode:
        message = receive.recv() if receive.poll() else f"exit code {p.exitcode}"
        raise RuntimeError(f"{fn.__name__}: {message}")


def convert(path, target, precision):
    from ctranslate2.converters import TransformersConverter

    TransformersConverter(path).convert(str(target), quantization=precision)


def gpu_info(backend, precision):
    import ctranslate2 as ct
    import torch

    if not torch.cuda.is_available() or not ct.get_cuda_device_count():
        raise RuntimeError(f"No {backend} device visible to both PyTorch and CT2")
    if backend != ("rocm" if torch.version.hip else "cuda"):
        raise RuntimeError("PyTorch backend does not match requested GPU")
    if precision not in ct.get_supported_compute_types("cuda"):
        raise RuntimeError(f"CT2 does not support {precision} on this GPU")
    free, total = torch.cuda.mem_get_info()
    return dict(
        gpu=torch.cuda.get_device_name(),
        free_bytes=free,
        total_bytes=total,
        runtime=torch.version.hip or torch.version.cuda,
        driver=(
            command("rocm-smi", "--showdriverversion")
            if torch.version.hip
            else command(
                "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"
            )
        ),
    )


def prompt_ids(tokenizer, text):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT + text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(prompt, add_special_tokens=False)


def measure(job, sources, references, result):
    import ctranslate2 as ct
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(job["threads"])
    gpu = job["run"] in ("cuda", "rocm")
    hf = job["run"] == "hf-cpu"
    path = job["path"]
    tokenizer = AutoTokenizer.from_pretrained(path)
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Missing EOS token")
    if gpu:
        job.update(gpu_info(job["run"], job["precision"]))
        weights = (Path(job["converted"]) / "model.bin").stat().st_size
        if weights >= job["free_bytes"]:
            raise RuntimeError("Converted weights exceed free GPU memory")
    if hf:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    else:
        device = "cuda" if gpu else "cpu"
        model = ct.Generator(
            job["converted"],
            device=device,
            compute_type=job["precision"],
            intra_threads=job["threads"] if not gpu else 1,
        )
        if model.device != device or model.compute_type != job["precision"]:
            raise RuntimeError(
                f"Unexpected CT2 placement {model.device}/{model.compute_type}"
            )

    phase_times = []

    @torch.inference_mode()
    def translate(text):
        ids = prompt_ids(tokenizer, text)
        inputs = torch.tensor([ids]) if hf else [tokenizer.convert_ids_to_tokens(ids)]
        timestamps = []

        def record_token(_):
            timestamps.append(time.perf_counter())
            return False

        start = time.perf_counter()
        if hf:
            output = model.generate(
                inputs,
                attention_mask=torch.ones_like(inputs),
                do_sample=False,
                num_beams=1,
                max_new_tokens=LIMIT,
                eos_token_id=eos,
                pad_token_id=eos,
            )[0, len(ids) :].tolist()
        else:
            output = model.generate_batch(
                inputs,
                beam_size=1,
                sampling_topk=1,
                end_token=tokenizer.eos_token,
                return_end_token=True,
                include_prompt_in_result=False,
                max_length=LIMIT,
                callback=record_token,
            )[0].sequences_ids[0]
        if gpu:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if not hf:
            if not timestamps or len(timestamps) != len(output):
                raise RuntimeError("CT2 token callbacks do not match generated tokens")
            phase_times.append((timestamps[0] - start, timestamps[-1] - timestamps[0]))
        text = tokenizer.decode(
            output, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        truncated = len(output) >= LIMIT and output[-1] != eos
        return text, len(output), elapsed, truncated, len(ids)

    evaluate(
        job, sources, references, translate, torch.cuda.mem_get_info if gpu else None
    )
    if phase_times:
        prompt_times, decode_times = zip(*phase_times[1:])
        job.update(
            prompt_seconds=sum(prompt_times),
            decode_seconds=sum(decode_times),
            phase_timing="CT2 host callbacks. Prompt time includes the first output token.",
        )
    result.write_text(json.dumps(job), encoding="utf8")


def evaluate(job, sources, references, translate, memory, rss=None):
    import sacrebleu

    translate(sources[0])
    stop = threading.Event()
    peak_gpu = 0

    def sample():
        free, total = memory()
        nonlocal peak_gpu
        peak_gpu = max(peak_gpu, total - free)

    def monitor():
        while not stop.wait(0.05):
            sample()

    if memory:
        sample()
        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
    rows = []
    try:
        for i, source in enumerate(sources, 1):
            rows.append(translate(source))
            if i % 50 == 0:
                print(
                    f"{job['model']}/{job['run']}: {i}/{len(sources)} translations",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        if memory:
            stop.set()
            thread.join()
            sample()
    peak = (
        rss() if rss else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    )
    outputs, tokens, seconds, truncated, prompts = zip(*rows)
    metric = sacrebleu.metrics.BLEU(tokenize="13a", lowercase=False)
    score = metric.corpus_score(list(outputs), [references]).score
    job.update(
        bleu=score,
        signature=str(metric.get_signature()),
        translations=outputs,
        empty=[i for i, t in enumerate(outputs) if not t.strip()],
        truncated=[i for i, t in enumerate(truncated) if t],
        tokens=sum(tokens),
        prefill_tokens=sum(prompts),
        decode_tokens=sum(max(n - 1, 0) for n in tokens),
        seconds=sum(seconds),
        tokens_s=sum(tokens) / sum(seconds),
        rss_gib=peak,
        gpu_gib=peak_gpu / 2**30 if memory else None,
    )


def execute(job, sources, references, work):
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        result = Path(tmp) / "result.json"
        if job["run"] != "hf-cpu":
            target = Path(tmp) / "ct2"
            isolated(convert, job["path"], target, job["precision"])
            job["converted"] = str(target)
        isolated(measure, job, sources, references, result)
        row = json.loads(result.read_text())
        row.pop("converted", None)
        row.pop("path")
        return row


def result_table(data):
    rows = data["runs"]
    table = [
        [
            "Model",
            "Run",
            "Device",
            "Type",
            "BLEU",
            "Prefill tokens",
            "Decode tokens",
            "Output tokens",
            "Prompt s",
            "Decode s",
            "Tok/s",
            "Max RSS (GiB)",
            "GPU GiB",
            "Baseline",
            "Delta",
            "Match %",
            "Speedup",
            "Status",
        ]
    ]
    for r in rows:
        r["comparisons"] = []
        if "error" in r:
            r["status"] = "ERROR"
        else:
            backend = r["run"].removeprefix("llama-")
            llama = backend != r["run"]
            targets = (*BASELINES, backend) if llama else BASELINES
            for b in rows:
                if (
                    r["run"] == "hf-cpu"
                    or b is r
                    or b["model"] != r["model"]
                    or b["run"] not in targets
                    or "error" in b
                    or b["revision"] != r["revision"]
                ):
                    continue
                match = sum(
                    x.strip() == y.strip()
                    for x, y in zip(r["translations"], b["translations"])
                )
                r["comparisons"].append(
                    dict(
                        baseline=b["run"],
                        delta=r["bleu"] - b["bleu"],
                        exact_pct=100 * match / len(data["sources"]),
                        speedup=(
                            r["tokens_s"] / b["tokens_s"]
                            if b.get("tokens_s")
                            and r.get("tokens_s")
                            and r["host"] == b["host"]
                            and r["threads"] == b["threads"]
                            and (b["run"] in BASELINES or r.get("gpu") == b.get("gpu"))
                            else None
                        ),
                    )
                )
            hf = next((c for c in r["comparisons"] if c["baseline"] == "hf-cpu"), None)
            if r["empty"] or r["truncated"]:
                r["status"] = "FAIL"
            elif r["run"] == "hf-cpu":
                r["status"] = "REF"
            elif llama and hf is None:
                r["status"] = "MEASURED"
            elif hf is None or (
                not llama
                and len(r["comparisons"]) < (1 if r["run"] == "ct2-cpu" else 2)
            ):
                r["status"] = "UNSCORED"
            else:
                r["status"] = "PASS" if hf["delta"] >= -0.5 else "FAIL"
        for c in r["comparisons"] or [{}]:
            table.append(
                [
                    r["model"],
                    r["run"],
                    "CPU" if r["run"] in CPU else "GPU",
                    r["precision"],
                    r.get("bleu"),
                    r.get("prefill_tokens"),
                    r.get("decode_tokens"),
                    r.get("tokens"),
                    r.get("prompt_seconds"),
                    r.get("decode_seconds"),
                    r.get("tokens_s"),
                    r.get("rss_gib"),
                    r.get("gpu_gib"),
                    c.get("baseline"),
                    c.get("delta"),
                    c.get("exact_pct"),
                    c.get("speedup"),
                    r["status"],
                ]
            )
    return [
        [
            "-" if x is None else f"{x:.2f}" if isinstance(x, float) else str(x)
            for x in row
        ]
        for row in table
    ]


def publish(files):
    """Replace the marked result section from one or more final JSON reports."""
    plan = Path(__file__).with_name("plan.html")
    before, start, rest = plan.read_text(encoding="utf8").partition("<!-- results -->")
    _, end, after = rest.partition("<!-- /results -->")
    if not start or not end:
        raise ValueError("Missing result markers in plan.html")
    sections = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf8"))
        if (
            data["dataset"] != "wmt14/en-fr"
            or len(data["sources"]) != SAMPLE_COUNT
            or len(data["references"]) != SAMPLE_COUNT
            or data["prompt"] != PROMPT
            or data["max_new_tokens"] != LIMIT
            or data["decoding"] != "greedy"
            or data["batch_size"] != 1
            or not data["runs"]
        ):
            raise ValueError(f"Incompatible benchmark report: {path}")
        hardware = set()
        for r in data["runs"]:
            if r["model"] not in MODELS or (
                "error" not in r and len(r["translations"]) != SAMPLE_COUNT
            ):
                raise ValueError(f"Unexpected model or sample count in {path}")
            v = r["versions"]
            if r["run"] == "hf-cpu":
                engine = "PyTorch " + v["torch"]
            elif "llama_commit" in v:
                engine = "llama.cpp " + v["llama_commit"][:12]
            else:
                engine = "CT2 " + str(v["commit"])[:12]
            if "build" in v and r["run"] != "hf-cpu":
                engine += " · " + v["build"]["configuration"]
            hardware.add(
                f"{r['host']} · {r.get('gpu') or 'CPU'} · {r['threads']} threads · {engine} · Transformers {v['transformers']}"
            )
        sections.append(
            f"<h3>{escape(path.stem)}</h3><p>"
            + "<br>".join(map(escape, sorted(hardware)))
            + "</p><div><table>"
        )
        for i, row in enumerate(result_table(data)):
            tag = "th" if i == 0 else "td"
            sections.append(
                "<tr>"
                + "".join(f"<{tag}>{escape(value)}</{tag}>" for value in row)
                + "</tr>"
            )
        sections.append("</table></div>")
        methods = {r["phase_timing"] for r in data["runs"] if r.get("phase_timing")}
        for method in sorted(methods):
            sections.append(f"<p><strong>Phase timing method</strong> {escape(method)}</p>")
    plan.write_text(
        before + start + "\n" + "\n".join(sections) + "\n" + end + after,
        encoding="utf8",
    )
    print(plan)


def report(data, dest):
    rows = data["runs"]
    formatted = result_table(data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    tmp.replace(dest)
    widths = [max(map(len, col)) for col in zip(*formatted)]
    for row in formatted:
        print("  ".join(x.ljust(w) for x, w in zip(row, widths)))
    print(dest)
    return int(any(r["status"] in ("FAIL", "ERROR", "UNSCORED") for r in rows))


def snapshot(repo, rev):
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo,
        revision=rev,
        allow_patterns=[
            "*.json",
            "*.jinja",
            "*.txt",
            "tokenizer.model*",
            "model*.safetensors",
        ],
    )


def dataset():
    sources, refs = corpus()
    return dict(
        dataset="wmt14/en-fr",
        sources=sources,
        references=refs,
        prompt=PROMPT,
        max_new_tokens=LIMIT,
        decoding="greedy",
        batch_size=1,
        runs=[],
    )


def wheel_environment(backend):
    # Keep the native configuration in the wheel recipes used by CI. Never
    # expose the host root to the CI runner's /host disk cleanup commands.
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIBW_")}
    suffix = "_rocm" if backend == "rocm" else ""
    env.update(
        CIBW_CONTAINER_ENGINE="docker; disable_host_mount: true",
        CIBW_BUILD=f"cp{sys.version_info.major}{sys.version_info.minor}-manylinux_x86_64",
        CIBW_ARCHS="auto64",
        CIBW_MANYLINUX_X86_64_IMAGE="manylinux_2_28",
        CIBW_BEFORE_ALL_LINUX=f"python/tools/prepare_build_environment_linux{suffix}.sh",
        CIBW_BEFORE_BUILD="pip install -r python/install_requirements.txt",
    )
    if backend == "rocm":
        env.update(
            CIBW_ENVIRONMENT_LINUX="ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib/llvm/lib:$LD_LIBRARY_PATH",
            CIBW_REPAIR_WHEEL_COMMAND_LINUX='auditwheel repair -w {dest_dir} --exclude "/opt/rocm/lib/lib*" {wheel}',
        )
    else:
        env["CIBW_ENVIRONMENT_PASS_LINUX"] = "CIBW_ARCHS"
    return env


def build_wheel(backend, work):
    from importlib.metadata import version

    if version("cibuildwheel") != "4.2.1":
        raise RuntimeError(
            "Install the CI version with pip install cibuildwheel==4.2.1"
        )
    source = work / "source"
    # Copy only source files, including initialized submodules. Avoid copying
    # local models, build directories, machine credentials or previous extensions.
    paths = subprocess.check_output(
        ["git", "ls-files", "--recurse-submodules", "-z"], cwd=ROOT
    )
    for raw in paths.split(b"\0"):
        if not raw:
            continue
        path = Path(os.fsdecode(raw))
        target = source / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, target, follow_symlinks=False)
    output = work / "dist"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "cibuildwheel",
            "python",
            "--platform",
            "linux",
            "--output-dir",
            str(output),
        ],
        cwd=source,
        env=wheel_environment(backend),
        check=True,
    )
    (wheel,) = output.glob("ctranslate2-*.whl")
    target = work / "installed"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--target",
            str(target),
            str(wheel),
        ],
        check=True,
    )
    sys.path.insert(0, str(target))
    return {
        "configuration": f"production wheel ({backend})",
        "wheel": wheel.name,
        "cibuildwheel": version("cibuildwheel"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--backend", choices=["cuda", "rocm", "cpu"])
    mode.add_argument(
        "--publish",
        nargs="+",
        type=Path,
        metavar="JSON",
        help="Update plan.html with the supplied benchmark reports",
    )
    parser.add_argument(
        "--model", choices=MODELS, help="Default: all models for the selected backend"
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "results.json")
    parser.add_argument(
        "--work",
        type=Path,
        default=ROOT / "build",
        help="Temporary converted weights",
    )
    parser.add_argument(
        "--baselines",
        type=Path,
        help="Import CPU results from an earlier JSON instead of rerunning CPU tests",
    )
    parser.add_argument(
        "--ct2-commit", help="Commit of installed build, defaults to checkout HEAD"
    )
    parser.add_argument(
        "--build-wheel",
        choices=["cuda", "rocm"],
        help="Build and run the production Linux wheel in a temporary directory",
    )
    args = parser.parse_args()
    if args.publish:
        return publish(args.publish)
    if args.threads < 1:
        parser.error("Threads must be positive")
    if args.backend == "cuda" and args.model not in (None, "franken"):
        parser.error("CUDA is restricted to Franken")
    if args.baselines and (
        args.backend == "cpu" or args.baselines.resolve() == args.output.resolve()
    ):
        parser.error("Use --baselines with a GPU backend and a different output path")
    if args.build_wheel and (
        args.backend not in (args.build_wheel, "cpu") or args.ct2_commit
    ):
        parser.error(
            "Choose the matching wheel backend and omit --ct2-commit for a local build"
        )
    args.work.mkdir(parents=True, exist_ok=True)
    if args.build_wheel:
        with tempfile.TemporaryDirectory(dir=args.work) as tmp:
            build = build_wheel(args.build_wheel, Path(tmp).resolve())
            return benchmark(args, parser, build)
    return benchmark(args, parser, {"configuration": "preinstalled (unverified)"})


def benchmark(args, parser, build):
    import transformers, torch, ctranslate2, sacrebleu

    if transformers.__version__.split(".")[0] != "5":
        parser.error("Install the latest stable Transformers 5.x")
    names = (
        [args.model]
        if args.model
        else (["franken"] if args.backend == "cuda" else list(MODELS))
    )
    data = dataset()
    sources, refs = data["sources"], data["references"]
    rows = data["runs"]
    versions = dict(
        transformers=transformers.__version__,
        torch=torch.__version__,
        ctranslate2=ctranslate2.__version__,
        build=build,
        sacrebleu=sacrebleu.__version__,
        commit=args.ct2_commit
        or command(
            "git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"
        ),
    )
    if args.baselines:
        saved = json.loads(args.baselines.read_text(encoding="utf8"))
        if any(saved.get(k) != v for k, v in data.items() if k != "runs"):
            parser.error("Baseline dataset or decoding settings differ")
        for name in names:
            for run in CPU:
                matches = [
                    r for r in saved["runs"] if r["model"] == name and r["run"] == run
                ]
                if (
                    len(matches) != 1
                    or "error" in matches[0]
                    or any(
                        matches[0]["versions"][key] != versions[key]
                        for key in (
                            "transformers",
                            "sacrebleu",
                            "commit",
                            "ctranslate2",
                        )
                    )
                ):
                    parser.error(
                        f"Missing, failed or incompatible baseline {name}/{run}"
                    )
                rows.extend(matches)
    for name in names:
        repo, rev = MODELS[name]
        if args.baselines:
            rev = next(r["revision"] for r in rows if r["model"] == name)
        runs = (
            {}
            if args.baselines
            else dict(zip(CPU, ("float32", "float32", "int8_float32")))
        )
        if args.backend != "cpu":
            runs[args.backend] = "int8_float16" if name == "mixtral" else "float16"
        path = None
        for run, precision in runs.items():
            job = dict(
                model=name,
                repo=repo,
                revision=rev,
                run=run,
                precision=precision,
                threads=args.threads,
                host=platform.node(),
                platform=platform.platform(),
                cpu=platform.processor() or command("lscpu"),
                versions=versions,
            )
            print(f"Running {name}/{run} ({precision})", file=sys.stderr, flush=True)
            try:
                if run not in CPU:
                    isolated(gpu_info, run, precision)
                if path is None:
                    path = snapshot(repo, rev)
                    rev = Path(path).name
                job.update(path=path, revision=rev)
                rows.append(execute(job.copy(), sources, refs, args.work))
            except Exception as exc:
                print(exc, file=sys.stderr)
                job.pop("path", None)
                rows.append(dict(job, error=str(exc)))
    return report(data, args.output)


if __name__ == "__main__":
    sys.exit(main())
