#!/usr/bin/env python3
"""Build upstream llama.cpp HEAD and benchmark the plan's GPU configurations."""

import argparse
import contextlib
import ctypes
import ctypes.util
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True
import benchmark as bench

UPSTREAM = "https://github.com/ggml-org/llama.cpp.git"


def run(*args, **kw):
    subprocess.run(args, check=True, stdout=sys.stderr, **kw)


def detect():
    """Probe device zero of each installed runtime with a usable compiler."""
    candidates = []
    for backend, compiler, library, prefix in (
        ("cuda", "nvcc", "cudart", "cuda"),
        ("rocm", "hipcc", "amdhip64", "hip"),
    ):
        executable = shutil.which(compiler)
        if not executable:
            continue
        try:
            root = Path(executable).resolve().parents[1]
            soname = f"lib{library}.so"
            candidates_on_disk = [root / subdir / soname for subdir in ("lib64", "lib")]
            library_path = next(
                (str(p) for p in candidates_on_disk if p.is_file()), None
            )
            lib = ctypes.CDLL(
                library_path or ctypes.util.find_library(library) or soname
            )
            get_memory = getattr(lib, prefix + "MemGetInfo")

            def memory(fn=get_memory):
                free, total = ctypes.c_size_t(), ctypes.c_size_t()
                rc = fn(ctypes.byref(free), ctypes.byref(total))
                if rc:
                    raise RuntimeError(f"{fn.__name__} failed ({rc})")
                return free.value, total.value

            free, _ = memory()
            version = ctypes.c_int()
            getattr(lib, prefix + "RuntimeGetVersion")(ctypes.byref(version))
            if backend == "rocm":
                name = ctypes.create_string_buffer(256)
                lib.hipDeviceGetName(name, len(name), 0)
                gpu = name.value.decode()
            else:
                gpu = bench.command(
                    "nvidia-smi", "--query-gpu=name", "--format=csv,noheader"
                )
                gpu = gpu.splitlines()[0] if gpu else None
            candidates.append((free, backend, memory, gpu, version.value))
        except (OSError, AttributeError, RuntimeError) as exc:
            print(f"{backend}: {exc}", file=sys.stderr)
    if not candidates:
        raise RuntimeError(
            "No usable GPU and compiler found. Check CUDA (nvcc) or ROCm (hipcc) and device access."
        )
    return max(candidates, key=lambda c: c[0])[1:]


def build(root, backend, jobs, commit=None):
    source = root / "llama.cpp"
    if commit:
        run("git", "init", source)
        run("git", "-C", source, "fetch", "--depth", "1", UPSTREAM, commit)
        run("git", "-C", source, "checkout", "--detach", "FETCH_HEAD")
    else:
        run("git", "clone", "--depth", "1", UPSTREAM, source)
    revision = bench.command("git", "-C", str(source), "rev-parse", "HEAD")
    out = root / "build"
    env = os.environ.copy()
    options = ["-DGGML_CUDA=ON"] if backend == "cuda" else ["-DGGML_HIP=ON"]
    if backend == "rocm":
        info = bench.command("rocminfo") or ""
        target = re.search(r"Name:\s+(gfx[0-9a-f]+)\b", info)
        if target:
            options.append("-DGPU_TARGETS=" + target[1])
        clang = bench.command("hipconfig", "-l")
        if clang:
            env.setdefault("HIPCXX", str(Path(clang) / "clang++"))
            env.setdefault("HIP_PATH", bench.command("hipconfig", "-R") or "/opt/rocm")
    run(
        "cmake",
        "-S",
        source,
        "-B",
        out,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_UI=OFF",
        "-DLLAMA_USE_PREBUILT_UI=OFF",
        "-DLLAMA_OPENSSL=OFF",
        *options,
        env=env,
    )
    run(
        "cmake",
        "--build",
        out,
        "--target",
        "llama-server",
        "--parallel",
        str(jobs),
        env=env,
    )
    return source, out / "bin" / "llama-server", revision


def request(url, body=None):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300 if body else 2) as response:
        return json.load(response)


@contextlib.contextmanager
def server(binary, gguf, threads, device, log):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = [
        binary,
        "-m",
        gguf,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-np",
        "1",
        "-t",
        str(threads),
        "-tb",
        str(threads),
        "-c",
        "2048",
        "--fit",
        "off",
        "--no-warmup",
        "--no-ui",
        "-lv",
        "4",
        "--cache-ram",
        "0",
        "--no-context-shift",
        "--device",
        device,
        "-ngl",
        "999" if device != "none" else "0",
    ]
    with log.open("w") as stream:
        proc = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 900
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    if request(url + "/health").get("status") == "ok":
                        break
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError(
                    "llama-server startup failed: "
                    + log.read_text(errors="replace")[-800:]
                )
            if device != "none":
                offload = re.search(
                    r"offloaded (\d+)/(\d+) layers to GPU",
                    log.read_text(errors="replace"),
                )
                if not offload or int(offload[1]) == 0 or offload[1] != offload[2]:
                    raise RuntimeError("Could not confirm full GPU layer offload")
            yield url, proc.pid
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def measure(job, tokenizer, url, pid, data, memory):
    timings = []

    def translate(text):
        ids = bench.prompt_ids(tokenizer, text)
        reply = request(
            url + "/completion",
            dict(
                prompt=ids,
                n_predict=bench.LIMIT,
                temperature=0,
                top_k=1,
                cache_prompt=False,
                return_tokens=True,
                stream=False,
            ),
        )
        timing = reply["timings"]
        if timing["prompt_n"] != len(ids) or reply.get("truncated"):
            raise RuntimeError("Prompt truncated, modified or cached by llama-server")
        timings.append((timing["prompt_ms"], timing["predicted_ms"]))
        output = tokenizer.decode(
            reply["tokens"],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return (
            output,
            timing["predicted_n"],
            sum(timings[-1]) / 1000,
            reply["stop_type"] == "limit",
            timing["prompt_n"],
        )

    def peak_rss():
        status = Path(f"/proc/{pid}/status").read_text()
        return int(re.search(r"VmHWM:\s+(\d+)", status)[1]) / 1024**2

    bench.evaluate(
        job, data["sources"], data["references"], translate, memory, peak_rss
    )
    # Exclude the warm-up and the HTTP round trip.
    job.update(
        prompt_seconds=sum(p for p, _ in timings[1:]) / 1000,
        decode_seconds=sum(d for _, d in timings[1:]) / 1000,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, help="CT2 JSON from benchmark.py")
    parser.add_argument("--output", type=Path, default=bench.ROOT / "llama.json")
    parser.add_argument("--model", choices=bench.MODELS)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--jobs", type=int, default=4, help="Parallel build jobs")
    parser.add_argument("--work", type=Path, default=bench.ROOT / "build")
    parser.add_argument(
        "--llama-commit",
        help="Replay an upstream commit instead of building latest HEAD",
    )
    args = parser.parse_args()
    if args.llama_commit and not re.fullmatch("[a-fA-F0-9]{40}", args.llama_commit):
        parser.error("Use the full 40-character llama.cpp commit SHA")
    if min(args.jobs, args.threads) < 1:
        parser.error("Threads and jobs must be positive")
    if args.compare and args.compare.resolve() == args.output.resolve():
        parser.error("Choose an output distinct from the CT2 JSON")
    import sacrebleu
    import torch
    import transformers

    if not transformers.__version__.startswith("5."):
        parser.error("Install the latest stable Transformers 5.x")
    try:
        backend, memory, gpu_name, runtime = detect()
    except RuntimeError as exc:
        parser.error(str(exc))
    print(f"Using {backend} on {gpu_name}", file=sys.stderr)
    device = "ROCm0" if backend == "rocm" else "CUDA0"
    if backend == "cuda" and args.model not in (None, "franken"):
        parser.error("CUDA is restricted to Franken")
    names = (
        [args.model]
        if args.model
        else (["franken"] if backend == "cuda" else list(bench.MODELS))
    )
    data = bench.dataset()
    versions = dict(
        build={"configuration": f"Release ({backend})"},
        transformers=transformers.__version__,
        torch=torch.__version__,
        sacrebleu=sacrebleu.__version__,
    )
    if args.compare:
        saved = json.loads(args.compare.read_text(encoding="utf8"))
        if any(saved.get(k) != v for k, v in data.items() if k != "runs"):
            parser.error("CT2 dataset or decoding settings differ")
        for r in saved["runs"]:
            if r["model"] in names and r["run"] in (*bench.CPU, backend):
                if r["repo"] != bench.MODELS[r["model"]][0] or any(
                    r["versions"][k] != versions[k]
                    for k in ("transformers", "sacrebleu")
                ):
                    parser.error(
                        "Incompatible model, Transformers or SacreBLEU version"
                    )
                data["runs"].append(r)
        names = [
            name for name in names if any(row["model"] == name for row in data["runs"])
        ]
        if not names:
            parser.error("No matching CT2 results for this backend and model")
    args.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        root = Path(tmp)
        source, binary, versions["llama_commit"] = build(
            root, backend, args.jobs, args.llama_commit
        )
        for name in names:
            repo, rev = bench.MODELS[name]
            print(
                f"Running {repo} with llama.cpp {versions['llama_commit']}",
                file=sys.stderr,
            )
            previous = [
                r for r in data["runs"] if r["model"] == name and "error" not in r
            ]
            if previous:
                rev = previous[0]["revision"]
            fmt = "q8_0" if name == "mixtral" else "f16"
            job = dict(
                model=name,
                repo=repo,
                revision=rev,
                run="llama-" + backend,
                precision=fmt,
                threads=args.threads,
                host=platform.node(),
                platform=platform.platform(),
                versions=versions,
                gpu=gpu_name,
                runtime=runtime,
                driver=(
                    bench.command("rocm-smi", "--showdriverversion")
                    if backend == "rocm"
                    else bench.command(
                        "nvidia-smi",
                        "--query-gpu=driver_version",
                        "--format=csv,noheader",
                    )
                ),
            )
            try:
                path = bench.snapshot(repo, rev)
                job["revision"] = Path(path).name
                tokenizer = transformers.AutoTokenizer.from_pretrained(path)
                with tempfile.TemporaryDirectory(dir=root) as folder:
                    gguf = Path(folder) / "model.gguf"
                    run(
                        sys.executable,
                        source / "convert_hf_to_gguf.py",
                        path,
                        "--outfile",
                        gguf,
                        "--outtype",
                        fmt,
                    )
                    job["free_bytes"], job["total_bytes"] = memory()
                    if gguf.stat().st_size >= job["free_bytes"]:
                        raise RuntimeError("GGUF exceeds free GPU memory")
                    with server(
                        binary, gguf, args.threads, device, root / "server.log"
                    ) as (url, pid):
                        measure(job, tokenizer, url, pid, data, memory)
            except Exception as exc:
                job["error"] = str(exc)
                print(f"{name}: {exc}", file=sys.stderr)
            data["runs"].append(job)
    return bench.report(data, args.output)


if __name__ == "__main__":
    sys.exit(main())
