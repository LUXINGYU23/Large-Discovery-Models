"""H20 integration of Pi sidecar turns with the protocol fake upstream."""

import multiprocessing
import os
import socket
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest


def _serve(api, port):
    from aiohttp import web
    from ldm_rl.testing.fake_upstream import create_app

    script = {"turns": [
        {"function_calls": [{"name": "bash", "arguments": {"command": "echo sidecar-ready"}}]},
        {"function_calls": [{"name": "submit_result", "arguments": {"value": "done"}}]},
        {"text": "Done."},
    ]}
    web.run_app(create_app(api, script), host="127.0.0.1", port=port, print=None, access_log=None)


@pytest.mark.skipif(os.environ.get("LDM_SIDECAR_PROVIDER_E2E") != "1", reason="H20 sidecar integration only")
@pytest.mark.parametrize("api", ["anthropic-messages", "google-generative-ai"])
def test_protocol_sidecar_turn(tmp_path, api):
    pytest.importorskip("ldm_rl.testing.fake_upstream")
    from ldm_rl.cases.config import load_case
    from ldm_rl.profile import load_profile
    from ldm_rl.tts.runtime import TeacherPi
    from ldm_tts.harness import HarnessSubmissionContract, HarnessSubmissionValidation, HarnessTurn, canonical_sha256

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    process = multiprocessing.Process(target=_serve, args=(api, port))
    process.start()
    try:
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("fake upstream failed to start")
        case = load_case(Path("src/ldm_rl/cases/dev_d085/case.yaml"))
        case = replace(case, campaign={**case.campaign, "leaves": 1})
        profile = load_profile()
        suffix = "/v1beta" if api == "google-generative-ai" else ""
        endpoint = SimpleNamespace(base_url=f"http://localhost:{port}{suffix}", model="fake")
        inputs = tmp_path / "inputs"
        inputs.mkdir()
        key = tmp_path / "key"
        key.write_text("fake-key")
        contract = HarnessSubmissionContract(
            contract_id="result", tool_name="submit_result",
            payload_schema={"type": "object", "properties": {"value": {"type": "string"}},
                            "required": ["value"], "additionalProperties": False},
        )
        with TeacherPi(case, profile, endpoint, tmp_path / "run", key_file=key,
                       sidecar_image=os.environ["LDM_TTS_SIDECAR_IMAGE"],
                       guest_dir=os.environ["LDM_TTS_GUEST_DIR"], guest_cache=os.environ["LDM_TTS_GUEST_CACHE"],
                       cpus=1, guest_memory_mb=2048, sidecar_cpu_overhead=0) as runtime:
            client = runtime.client(tmp_path / "run/harness", inputs, runtime.profiles(ids=("research_01",)), contract)
            client.config = replace(client.config, api=api, provider_request_body={}, thinking="off", pi_model={
                "reasoning": False, "input": ["text"], "contextWindow": 131072, "maxTokens": 4096,
            })
            turn = HarnessTurn("research_01", "turn_1", 1, 0, 0, canonical_sha256([]), "Run bash and submit.")
            with client:
                result, = client.run_turn((turn,), submission_validator=lambda _: HarnessSubmissionValidation(),
                                          provider_authorizer=lambda _: True)
            assert result.submission_status == "accepted"
            assert result.submission == {"value": "done"}
            assert result.usage["providerCalls"] == 3
            assert result.usage["toolCalls"].get("bash") == 1
    finally:
        process.terminate()
        process.join(timeout=10)
