"""Record three real Pi requests on H20; stdout is a JSON object of request bodies."""
import asyncio
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from aiohttp import web

from ldm_rl.testing.fake_model import create_app


async def main():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        record = root / "records"
        agent = root / "agent"
        agent.mkdir()
        workspace = root / "workspace"
        workspace.mkdir()
        runner = web.AppRunner(create_app({"turns": [{"text": "Done."}] * 3}, record), access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        (agent / "models.json").write_text(json.dumps({"providers": {"fake": {
            "baseUrl": f"http://127.0.0.1:{port}/v1", "api": "openai-responses", "apiKey": "unused",
            "models": [{"id": "fake", "name": "Fake", "reasoning": False, "input": ["text"],
                        "contextWindow": 262144, "maxTokens": 32768,
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}],
        }}}))
        pi = "/Aidata/shared/xingyulu/ldm-rl/cache/node/pi-0.85.1/node_modules/.bin/pi"
        try:
            for prompt in ("Shared instruction.", "Shared instruction.", "Changed instruction."):
                process = await asyncio.create_subprocess_exec(
                    pi, "--print", "--no-session", "--model", "fake/fake", "--append-system-prompt", prompt,
                    "Investigate the task.", cwd=workspace, stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    env={**os.environ, "PI_CODING_AGENT_DIR": str(agent)},
                )
                stdout, stderr = await process.communicate()
                if process.returncode:
                    raise RuntimeError((stdout + stderr).decode())
            requests = [json.loads(path.read_bytes()) for path in sorted(record.iterdir())]
            assert len(requests) == 3
            print("PI_FIXTURES=" + json.dumps(requests))
        finally:
            await runner.cleanup()


asyncio.run(main())
