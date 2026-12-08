"""Evaluate a local llama.cpp GGUF server on the same held-out splits."""

import argparse
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import psutil
from transformers import AutoTokenizer

from .data import SEED, read_split, sha
from .evaluation import sliced, stratified, structured, timings
from .model import environment, prompt_text, write_summary
from .schema import Proposal, canonical


@contextmanager
def server(args):
    executable = args.server.resolve()
    version = subprocess.run([str(executable), "--version"], capture_output=True, text=True, check=True)
    with socket.socket() as socket_for_port:
        socket_for_port.bind(("127.0.0.1", 0))
        port = socket_for_port.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with (args.output / "server.log").open("w", encoding="utf-8") as log:
        start = time.perf_counter()
        process = subprocess.Popen([
            str(executable), "--model", str(args.gguf.resolve()), "--host", "127.0.0.1", "--port", str(port),
            "--n-gpu-layers", "0", "--parallel", "1", "--threads", str(args.threads),
            "--threads-batch", str(args.threads), "--ctx-size", str(args.context), "--batch-size", str(args.batch),
        ], cwd=executable.parent, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited with {process.returncode}; see server.log")
                try:
                    with client.open(base_url + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                if time.perf_counter() - start > 120:
                    raise TimeoutError("llama-server did not become ready within 120 seconds")
                time.sleep(0.10)
            yield client, base_url, process.pid, time.perf_counter() - start, (version.stdout + version.stderr).strip()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def complete(client, url, tokenizer, text, args):
    start = time.perf_counter()
    prompt = prompt_text(tokenizer, text)
    request = {
        "prompt": prompt, "n_predict": args.max_new_tokens, "temperature": 0, "seed": SEED,
        "cache_prompt": False, "stream": True,
    }
    if args.constrained:
        request["json_schema"] = Proposal.model_json_schema()
    request = urllib.request.Request(
        url + "/completion", data=canonical(request).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    first = None
    chunks, server_times = [], {}
    with client.open(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(f"llama.cpp completion failed: {event['error']}")
            content = event.get("content")
            if content:
                if first is None:
                    first = time.perf_counter()
                chunks.append(content)
            server_times = event.get("timings") or server_times
    end = time.perf_counter()
    return "".join(chunks).strip(), {
        "time_to_first_text_seconds": first - start if first else None, "total_seconds": end - start,
        "prompt_tokens": server_times.get("prompt_n"), "generated_tokens": server_times.get("predicted_n"),
        "prompt_tokens_per_second": server_times.get("prompt_per_second"),
        "generation_tokens_per_second": server_times.get("predicted_per_second"),
    }


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    rows = stratified(read_split(args.data, args.split), args.limit, SEED)
    if not rows:
        raise ValueError("selected split has no rows")
    values, durations = [], []
    env = environment()
    with server(args) as (client, url, pid, load_seconds, version):
        process = psutil.Process(pid)
        with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as predictions:
            for row in rows:
                raw, measured = complete(client, url, tokenizer, row["text"], args)
                measured["working_set_bytes"] = process.memory_info().rss
                values.append(raw)
                durations.append(measured)
                predictions.write(canonical({"id": row["id"], "language": row["language"],
                                            "raw": raw, "performance": measured}) + "\n")
                predictions.flush()
    summary = {
        "llama_cpp_version": version, "model_bytes": args.gguf.stat().st_size,
        "gguf_sha256": sha(args.gguf), "evaluation": args.split, "environment": env,
        "data_manifest_sha256": sha(args.data / "manifest.json"),
        "generation": {"max_new_tokens": args.max_new_tokens, "threads": args.threads, "constrained": args.constrained,
                       "sampling": False, "thinking": False, "seed": SEED, "context": args.context, "batch": args.batch},
        "load_seconds": load_seconds, "first_request": durations[0],
        "warm": {key: timings([item[key] for item in durations[1:] if item[key] is not None])
                 for key in durations[0]},
        "slices": sliced(rows, values, structured),
    }
    write_summary(args.output / "evaluation.json", summary)
    print(json.dumps({"n": len(rows), "load_seconds": load_seconds,
                      "schema_validity": summary["slices"]["all"]["schema_validity"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "gguf", "tokenizer", "data", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--context", type=int, default=768)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=112)
    parser.add_argument("--constrained", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.context, args.batch, args.max_new_tokens, args.limit or 1) < 1 or args.limit == 0:
        parser.error("counts must be positive")
    try:
        run(args)
    except urllib.error.HTTPError as error:
        raise SystemExit(f"llama.cpp HTTP {error.code}: {error.read().decode('utf-8', errors='replace')}") from error


if __name__ == "__main__":
    main()
