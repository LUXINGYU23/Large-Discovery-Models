"""Capture six DeepSeek wire responses through the recording proxy on H20.

The proxy alone reads the key file. Run from rl/ with the development environment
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


async def capture(key_file, out_dir):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proxy = subprocess.Popen(
        [sys.executable, "-m", "ldm_rl.proxy.record_proxy", "--listen", f"127.0.0.1:{port}",
         "--upstream", "https://api.deepseek.com", "--key-file", str(key_file)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    results = []
    try:
        timeout = aiohttp.ClientTimeout(total=600)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for _ in range(100):
                try:
                    async with session.get(base + "/"):
                        break
                except aiohttp.ClientConnectionError:
                    await asyncio.sleep(0.1)
            else:
                raise RuntimeError("Recording proxy did not start")
            async with session.post(base + "/_routes", json={"route": "capture", "out_dir": str(out_dir)}) as r:
                r.raise_for_status()
            for api, path in (("openai-responses", "responses"), ("openai-completions", "chat/completions")):
                for kind in ("text", "truncated", "overflow"):
                    prompt = "x " * 450000 if kind == "overflow" else (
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
                    async with session.post(f"{base}/capture/v1/{path}", json=body) as response:
                        wire = await response.read()
                        results.append({"api": api, "kind": kind, "status": response.status,
                                        "content_type": response.headers.get("Content-Type", ""),
                                        "usage": usage_from_wire(wire),
                                        "bytes_base64": base64.b64encode(wire).decode()})
    finally:
        proxy.terminate()
        proxy.wait(timeout=10)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="ldmrl-capture-") as directory:
        results = asyncio.run(capture(args.key_file, Path(directory)))
    print("CAPTURES=" + json.dumps(results))


if __name__ == "__main__":
    main()
