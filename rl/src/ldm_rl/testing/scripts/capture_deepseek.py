"""Capture six DeepSeek wire responses through the recording gateway on H20.

The gateway alone reads the key file. Run from rl/ with the development environment
installed. Output is a JSON package of response bytes and usage for copying back
from the remote run; the key and request bodies are never printed.
"""

import argparse
import asyncio
import base64
import json
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import aiohttp

MODEL = "deepseek-v4-flash"


def usage_from_wire(body):
    usage = None
    for line in body.splitlines():
        if line.startswith(b"data: {"):
            event = json.loads(line[6:])
            usage = event.get("usage") or event.get("response", {}).get("usage") or usage
    return usage


async def capture(key_file, out_dir, kinds):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    model = {"context_window": 262144, "max_output_tokens": 32768, "thinking": "high",
             "reasoning_visibility": "plaintext", "capabilities": {}, "pi": {}}
    providers = {"providers": {api: {"api": api, "base_url": "https://api.deepseek.com/v1",
                 "auth": {"scheme": "bearer", "key_file": str(key_file)},
                 "retry": {"max": 0}, "models": {MODEL: model}}
                 for api in ("openai-responses", "openai-completions")}}
    providers_path = out_dir / "providers.json"
    providers_path.write_text(json.dumps(providers))
    deploy = {"data_root": str(out_dir), "providers": str(providers_path), "storage": {"backend": "local"},
              "gateway": {"listen": f"127.0.0.1:{port}", "url": base, "state_dir": str(out_dir / "gateway")}}
    deploy_path = out_dir / "deploy.json"
    deploy_path.write_text(json.dumps(deploy))
    gateway = subprocess.Popen(
        [sys.executable, "-m", "ldm_rl.gateway", "--deploy", str(deploy_path)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    results = []
    try:
        timeout = aiohttp.ClientTimeout(total=600)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for _ in range(100):
                try:
                    async with session.get(base + "/_status"):
                        break
                except aiohttp.ClientConnectionError:
                    await asyncio.sleep(0.1)
            else:
                raise RuntimeError("Recording gateway did not start")
            for api, path in (("openai-responses", "responses"), ("openai-completions", "chat/completions")):
                route = {"route": api, "provider": api, "model": MODEL, "record_prefix": "records/" + api,
                         "record": "full", "output_cap": None,
                         "tags": {"run_id": "capture", "kind": "episode", "task_id": "capture:" + api}}
                async with session.post(base + "/_routes", json=route) as response:
                    response.raise_for_status()
                for kind in kinds:
                    prompt = "x " * 1300000 if kind == "overflow" else (
                        "Write a long numbered list of one hundred distinct animals." if kind == "truncated"
                        else "Reply with exactly: hello")
                    limit = 16 if kind == "truncated" else 64
                    if api == "openai-responses":
                        body = {"model": MODEL, "input": [{"role": "user", "content": prompt}],
                                "max_output_tokens": limit, "stream": True}
                    else:
                        body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                                "max_tokens": limit, "stream": True,
                                "stream_options": {"include_usage": True}}
                    async with session.post(f"{base}/r/{api}/{path}", json=body) as response:
                        wire = await response.read()
                        result = {"api": api, "kind": kind, "status": response.status,
                                  "content_type": response.headers.get("Content-Type", ""),
                                  "usage": usage_from_wire(wire),
                                  "bytes_base64": base64.b64encode(wire).decode()}
                        results.append(result)
                        print("CAPTURE=" + json.dumps(result), flush=True)
                async with session.delete(f"{base}/_routes/{api}") as response:
                    response.raise_for_status()
    finally:
        gateway.terminate()
        gateway.wait(timeout=10)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--only", choices=("text", "truncated", "overflow"))
    args = parser.parse_args()
    kinds = [args.only] if args.only else ["text", "truncated", "overflow"]
    with tempfile.TemporaryDirectory(prefix="ldmrl-capture-") as directory:
        results = asyncio.run(capture(args.key_file, Path(directory), kinds))
    print("CAPTURE_COUNT=" + str(len(results)))


if __name__ == "__main__":
    main()
