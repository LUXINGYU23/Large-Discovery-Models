"""Long-lived JSONL subprocess client for research harness sidecars."""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ldm_tts.harness import responses
from ldm_tts.harness.protocol import (
    HARNESS_LEGACY_PROTOCOL_VERSIONS,
    HARNESS_PROTOCOL_VERSION,
    HarnessError,
    HarnessInfraError,
    HarnessPoolConfig,
    HarnessProviderAuthorizationRequest,
    HarnessSubmissionRequest,
    HarnessSubmissionValidation,
    HarnessToolError,
    HarnessToolRequest,
    HarnessTurn,
    HarnessTurnResult,
    ToolHandler,
)

SubmissionValidator = Callable[[HarnessSubmissionRequest], HarnessSubmissionValidation]
ProviderAuthorizer = Callable[[HarnessProviderAuthorizationRequest], bool]


class HarnessClient:
    def __init__(
        self,
        command: Sequence[str],
        *,
        api_key: str,
        config: HarnessPoolConfig,
        named_secrets: Mapping[str, str] | None = None,
        response_timeout_seconds: float = 2100,
        tool_handler: ToolHandler | None = None,
        tool_workers: int = 16,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        if not command:
            raise ValueError("harness command must not be empty")
        if not api_key:
            raise ValueError("harness API key must not be empty")
        if response_timeout_seconds <= 0:
            raise ValueError("harness response timeout must be positive")
        if isinstance(tool_workers, bool) or not isinstance(tool_workers, int) or tool_workers < 1:
            raise ValueError("harness tool_workers must be a positive integer")
        self.command = tuple(str(part) for part in command)
        self._api_key = api_key
        self._named_secrets = dict(named_secrets or {})
        if any(not name or not value for name, value in self._named_secrets.items()):
            raise ValueError("harness named secrets require non-empty names and values")
        self.config = config
        self.response_timeout_seconds = float(response_timeout_seconds)
        self._tool_handler = tool_handler
        self._tool_workers = tool_workers
        self._on_close = on_close
        self._process: subprocess.Popen[str] | None = None
        self._responses: queue.Queue[str | None] = queue.Queue()
        self._stderr: deque[str] = deque(maxlen=40)
        self._request_index = 0
        self._protocol_version: str | None = None
        self._active_request_id: str | None = None
        self._send_lock = threading.Lock()
        self._tools_lock = threading.Lock()
        self._proc_gen = 0
        self._active_tool_gen = 0
        self._in_flight_tools: dict[tuple[int, str], threading.Event] = {}
        self._tool_executor: ThreadPoolExecutor | None = None

    def start(self) -> None:
        if self._process is not None:
            raise HarnessError("harness client is already started")
        self._start_process()

    def _start_process(self) -> None:
        if not self._api_key:
            raise HarnessError("harness client is closed")
        named_secrets = {**self._named_secrets, **self.config.bootstrap_secrets()}
        self._responses = queue.Queue()
        self._stderr = deque(maxlen=40)
        scrubbed_names = {"DEEPSEEK_API_KEY", *named_secrets}
        secret_values = {self._api_key, *named_secrets.values()}
        process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env={
                name: value
                for name, value in os.environ.items()
                if name not in scrubbed_names and value not in secret_values
            },
        )
        with self._send_lock:
            self._proc_gen += 1
            proc_gen = self._proc_gen
            self._process = process
        with self._tools_lock:
            self._active_tool_gen = proc_gen
        assert process.stdout is not None and process.stderr is not None
        threading.Thread(
            target=self._read_stdout,
            args=(
                process.stdout,
                self._responses,
                lambda: self._cancel_in_flight_tools(proc_gen),
                lambda line: self._try_dispatch_tool_exec_line(line, process, proc_gen),
            ),
            daemon=True,
        ).start()
        threading.Thread(target=self._read_stderr, args=(process.stderr, self._stderr), daemon=True).start()
        try:
            version = self._wait_for_ready()
            with self._send_lock:
                self._protocol_version = version
            initialize_payload = self._prepare_initialize_payload(version)
            self._request(
                "bootstrap_secret",
                {"apiKey": self._api_key, "namedSecrets": named_secrets},
                "secret_bootstrapped",
            )
            self._request(
                "initialize",
                initialize_payload,
                "initialized",
            )
        except BaseException:
            self._stop_process()
            raise

    def run_turn(
        self,
        turns: Sequence[HarnessTurn],
        *,
        submission_validator: SubmissionValidator,
        provider_authorizer: ProviderAuthorizer | None = None,
        recovery_timeout_seconds: float = 0,
    ) -> tuple[HarnessTurnResult, ...]:
        if not math.isfinite(recovery_timeout_seconds) or recovery_timeout_seconds < 0:
            raise ValueError("harness recovery timeout must be finite and non-negative")
        recovery_deadline = time.monotonic() + recovery_timeout_seconds
        if not turns:
            raise ValueError("harness turn batch must not be empty")
        expected = {turn.profile_id: turn for turn in turns}
        if len(expected) != len(turns):
            raise ValueError("harness turn profile IDs must be unique")
        terminal_validations: dict[str, tuple[str, str]] = {}
        validation_submissions: dict[str, int] = {}

        def validate(request: HarnessSubmissionRequest) -> HarnessSubmissionValidation:
            turn = expected.get(request.profile_id)
            if turn is None or request.turn_id != turn.turn_id:
                raise HarnessError(
                    "harness submission validation request does not match the turn batch"
                )
            validation_submissions[request.profile_id] = request.attempt_index
            validation = submission_validator(request)
            maximum = self.config.submission_contract.max_validation_attempts
            if (
                validation.decision == "retry"
                and maximum is not None
                and request.attempt_index >= maximum
            ):
                validation = HarnessSubmissionValidation("reject_turn", validation.errors)
            if validation.decision != "retry":
                status = "accepted" if validation.decision == "accept" else "rejected"
                terminal_validations[request.profile_id] = (status, request.digest)
            return validation

        def authorize(request: HarnessProviderAuthorizationRequest) -> bool:
            if (request.campaign_id != self.config.campaign_id
                    or request.profile_id not in expected
                    or request.turn_id != expected[request.profile_id].turn_id):
                raise HarnessError("harness provider authorization request does not match the turn batch")
            decision = True if provider_authorizer is None else provider_authorizer(request)
            if type(decision) is not bool:
                raise HarnessError("harness provider authorizer must return a boolean")
            return decision

        known_usage: dict[str, dict[str, Any]] = {}
        retry_delay = 1.0
        restart_required = False
        while True:
            try:
                if restart_required:
                    self._stop_process()
                    self._start_process()
                    restart_required = False
                payload = self._request(
                    "run_turn",
                    {"turns": [turn.to_dict() for turn in turns]},
                    "turn_committed",
                    submission_validator=validate,
                    provider_authorizer=authorize,
                )
                break
            except HarnessError as exc:
                # Sidecar usage is cumulative per turn, including partial recovery.
                known_usage.update(exc.turn_usage)
                for profile in expected:
                    known_usage.setdefault(profile, {})["validationSubmissions"] = (
                        validation_submissions.get(profile, 0)
                    )
                exc.turn_usage = {profile: dict(usage) for profile, usage in known_usage.items()}
                remaining = recovery_deadline - time.monotonic()
                if not exc.retryable or remaining <= 0:
                    raise
                restart_required = self._process is None or self._process.poll() is not None
                logging.getLogger(__name__).warning(
                    "Continuing unfinished Harness sessions; committed turns are replayed: %s", exc,
                )
                time.sleep(min(retry_delay, remaining))
                retry_delay = min(30.0, retry_delay * 2)
                if time.monotonic() >= recovery_deadline:
                    raise
        raw_turns = payload.get("turns")
        if not isinstance(raw_turns, list):
            raise HarnessError("harness response is missing committed turns")
        results = tuple(responses.parse_turn_result(item) for item in raw_turns)
        if (
            {result.profile_id for result in results} != set(expected)
            or len(results) != len(turns)
        ):
            raise HarnessError("harness response does not match the requested profiles")
        for result in results:
            turn = expected[result.profile_id]
            result.usage["validationSubmissions"] = validation_submissions.get(
                result.profile_id,
                0,
            )
            if (
                result.turn_id != turn.turn_id
                or result.round_index != turn.round_index
                or result.history_from_seq != turn.history_from_seq
                or result.history_to_seq != turn.history_to_seq
                or result.history_digest != turn.history_digest
                or result.input_digest != turn.input_digest
            ):
                raise HarnessError("harness response does not match the requested turn")
            validation = terminal_validations.get(result.profile_id)
            if not result.replayed and validation != (
                result.submission_status,
                result.submission_digest,
            ):
                raise HarnessError(
                    "harness committed a submission without matching task validation: "
                    + result.profile_id
                )
        return results

    def close(self) -> None:
        process = self._process
        proc_gen = self._proc_gen
        try:
            if process is not None and process.poll() is None:
                if self._protocol_version is None:
                    self._terminate_process(process, proc_gen)
                else:
                    try:
                        self._request("close", {}, "closed", timeout_seconds=30)
                    except HarnessError:
                        self._terminate_process(process, proc_gen)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self._cancel_in_flight_tools(proc_gen)
                        process.kill()
                        process.wait(timeout=10)
        finally:
            try:
                self._stop_process()
            finally:
                self._api_key = ""
                self._named_secrets.clear()
                if self._on_close is not None:
                    self._on_close()
                    self._on_close = None

    def _stop_process(self) -> None:
        process = self._process
        proc_gen = self._proc_gen
        with self._tools_lock:
            if self._active_tool_gen == proc_gen:
                self._active_tool_gen = 0
            keys = [key for key in self._in_flight_tools if key[0] == proc_gen]
            events = [self._in_flight_tools.pop(key) for key in keys]
            executor = self._tool_executor
            self._tool_executor = None
        for event in events:
            event.set()
        if process is not None:
            _terminate(process)
        with self._send_lock:
            if self._process is process:
                self._process = None
            self._protocol_version = None
            self._active_request_id = None
            if process is not None and process.stdin is not None:
                try:
                    process.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def _terminate_process(self, process: subprocess.Popen[str], proc_gen: int) -> None:
        self._cancel_in_flight_tools(proc_gen)
        _terminate(process)

    def _cancel_in_flight_tools(self, proc_gen: int | None = None) -> None:
        with self._tools_lock:
            if proc_gen is None:
                events = list(self._in_flight_tools.values())
                self._in_flight_tools.clear()
            else:
                keys = [key for key in self._in_flight_tools if key[0] == proc_gen]
                events = [self._in_flight_tools.pop(key) for key in keys]
        for event in events:
            event.set()

    def __enter__(self) -> HarnessClient:
        self.start()
        return self

    def __exit__(self, exc_type, _value, _traceback) -> None:
        if exc_type is None:
            self.close()
            return
        try:
            self.close()
        except Exception:  # noqa: BLE001
            logging.getLogger(__name__).exception(
                "Ignoring error while closing HarnessClient after active exception",
            )

    def _request(
        self,
        frame_type: str,
        fields: dict[str, Any],
        expected_type: str,
        *,
        timeout_seconds: float | None = None,
        submission_validator: SubmissionValidator | None = None,
        provider_authorizer: ProviderAuthorizer | None = None,
    ) -> dict[str, Any]:
        frame = self._frame(self._next_request_id(), frame_type, fields)
        with self._send_lock:
            process = self._process
            proc_gen = self._proc_gen
            self._active_request_id = frame["requestId"]
        if process is None or process.stdin is None:
            with self._send_lock:
                if self._active_request_id == frame["requestId"]:
                    self._active_request_id = None
            raise HarnessError("harness client is not started")
        try:
            if process.poll() is not None:
                raise self._process_error("harness sidecar exited")
            self._send_frame(frame)
            timeout = self.response_timeout_seconds if timeout_seconds is None else timeout_seconds
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._terminate_process(process, proc_gen)
                    raise self._process_error("harness sidecar response timed out")
                try:
                    line = self._responses.get(timeout=remaining)
                except queue.Empty as exc:
                    self._terminate_process(process, proc_gen)
                    raise self._process_error("harness sidecar response timed out") from exc
                if line is None:
                    self._terminate_process(process, proc_gen)
                    raise self._process_error("harness sidecar output closed")
                try:
                    response = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise HarnessError("harness sidecar returned invalid JSON") from exc
                if not isinstance(response, dict) or response.get("requestId") != frame["requestId"]:
                    raise HarnessError("harness sidecar response requestId mismatch")
                if (
                    response.get("protocolVersion") != self._protocol_version
                    or response.get("campaignId") != self.config.campaign_id
                ):
                    raise HarnessError("harness sidecar response protocol identity mismatch")
                frame_kind = response.get("type")
                if frame_kind == "tool_exec_request":
                    if self._tool_handler is None:
                        self._terminate_process(process, proc_gen)
                        raise HarnessError("harness requested tool execution without a tool_handler")
                    try:
                        self._handle_tool_exec_request(response, process, proc_gen)
                    except BaseException:
                        self._terminate_process(process, proc_gen)
                        raise
                    continue
                if frame_kind == "provider_authorization_requested":
                    if provider_authorizer is None:
                        self._terminate_process(process, proc_gen)
                        raise HarnessError("harness requested provider authorization outside run_turn")
                    try:
                        self._answer_provider_authorization(response, provider_authorizer)
                    except BaseException:
                        self._terminate_process(process, proc_gen)
                        raise
                    continue
                if frame_kind != "submission_validation_requested":
                    break
                if submission_validator is None:
                    self._terminate_process(process, proc_gen)
                    raise HarnessError("harness requested submission validation outside run_turn")
                try:
                    self._answer_submission_validation(response, submission_validator)
                except BaseException:
                    self._terminate_process(process, proc_gen)
                    raise
        finally:
            with self._send_lock:
                if self._active_request_id == frame["requestId"]:
                    self._active_request_id = None
        if response.get("type") == "error":
            responses.assert_response_keys(response, {"type", "requestId", "protocolVersion", "campaignId", "error"})
            error = response.get("error")
            message = error.get("message") if isinstance(error, dict) else "unknown sidecar error"
            turn_usage = {}
            expected = {turn["profileId"]: turn["turnId"] for turn in frame.get("turns", [])}
            raw_usage = error.get("turnUsage", []) if isinstance(error, dict) else []
            if not isinstance(raw_usage, list):
                raise HarnessError("harness error turnUsage must be an array")
            for item in raw_usage:
                responses.assert_response_keys(item, {"profileId", "turnId", "usage"})
                profile = responses.required_string(item["profileId"], "profileId")
                if profile in turn_usage or profile not in expected or item["turnId"] != expected[profile]:
                    raise HarnessError("harness error usage does not match the requested turn")
                turn_usage[profile] = responses.parse_usage(item["usage"])
            code = error.get("code") if isinstance(error, dict) else None
            if code == "infra_error":
                raise HarnessInfraError(
                    str(message),
                    turn_usage=turn_usage,
                    retryable=False,
                )
            raise HarnessError(
                str(message),
                turn_usage=turn_usage,
                retryable=code == "recoverable_turn_error",
            )
        if response.get("type") != expected_type:
            raise HarnessError(f"expected harness response {expected_type!r}")
        expected_keys = {
            "secret_bootstrapped": {"type", "requestId", "protocolVersion", "campaignId"},
            "initialized": {
                "type", "requestId", "protocolVersion", "campaignId", "profiles", "manifest",
            },
            "turn_committed": {
                "type", "requestId", "protocolVersion", "campaignId", "turns",
            },
            "closed": {"type", "requestId", "protocolVersion", "campaignId"},
        }
        responses.assert_response_keys(response, expected_keys[expected_type])
        return response

    def _try_dispatch_tool_exec_line(
        self,
        line: str,
        process: subprocess.Popen[str],
        proc_gen: int,
    ) -> bool:
        if self._tool_handler is None:
            return False
        try:
            response = json.loads(line)
        except json.JSONDecodeError:
            return False
        if not isinstance(response, dict) or response.get("type") != "tool_exec_request":
            return False
        with self._send_lock:
            protocol_version = self._protocol_version
            active_request_id = self._active_request_id
            current = process is self._process and proc_gen == self._proc_gen
        if (
            not current
            or protocol_version is None
            or active_request_id is None
            or response.get("requestId") != active_request_id
            or response.get("protocolVersion") != protocol_version
            or response.get("campaignId") != self.config.campaign_id
        ):
            return False
        try:
            tool_request_id, profile_id, turn_id, op, args = responses.parse_tool_exec_request(response)
            target_id = (
                responses.required_string(args.get("toolRequestId"), "toolRequestId")
                if op == "cancel"
                else None
            )
        except HarnessError:
            return False
        self._dispatch_tool_exec(
            process=process,
            proc_gen=proc_gen,
            request_id=active_request_id,
            protocol_version=protocol_version,
            tool_request_id=tool_request_id,
            profile_id=profile_id,
            turn_id=turn_id,
            op=op,
            args=args,
            cancel_target_id=target_id,
        )
        return True

    def _handle_tool_exec_request(
        self,
        response: dict[str, Any],
        process: subprocess.Popen[str],
        proc_gen: int,
    ) -> None:
        tool_request_id, profile_id, turn_id, op, args = responses.parse_tool_exec_request(response)
        assert self._protocol_version is not None
        self._dispatch_tool_exec(
            process=process,
            proc_gen=proc_gen,
            request_id=response["requestId"],
            protocol_version=self._protocol_version,
            tool_request_id=tool_request_id,
            profile_id=profile_id,
            turn_id=turn_id,
            op=op,
            args=args,
        )

    def _dispatch_tool_exec(
        self,
        *,
        process: subprocess.Popen[str],
        proc_gen: int,
        request_id: str,
        protocol_version: str,
        tool_request_id: str,
        profile_id: str,
        turn_id: str | None,
        op: str,
        args: dict[str, Any],
        cancel_target_id: str | None = None,
    ) -> None:
        if op == "cancel":
            target_id = (
                cancel_target_id
                if cancel_target_id is not None
                else responses.required_string(args.get("toolRequestId"), "toolRequestId")
            )
            with self._tools_lock:
                event = self._in_flight_tools.get((proc_gen, target_id))
            if event is not None:
                event.set()
            payload = json.dumps(
                {
                    "type": "tool_exec_response",
                    "requestId": request_id,
                    "protocolVersion": protocol_version,
                    "campaignId": self.config.campaign_id,
                    "toolRequestId": tool_request_id,
                    "ok": True,
                    "result": {},
                },
                separators=(",", ":"),
            ) + "\n"
            self._send_tool_payload(process, proc_gen, payload)
            return
        assert self._tool_handler is not None
        cancelled = threading.Event()
        request = HarnessToolRequest(
            profile_id=profile_id,
            turn_id=turn_id,
            op=op,
            args=args,
            cancelled=cancelled,
        )
        with self._tools_lock:
            if self._active_tool_gen != proc_gen:
                return
            self._in_flight_tools[(proc_gen, tool_request_id)] = cancelled
            if self._tool_executor is None:
                self._tool_executor = ThreadPoolExecutor(
                    max_workers=self._tool_workers,
                    thread_name_prefix=f"harness-tool-g{proc_gen}",
                )
            self._tool_executor.submit(
                self._run_tool_request,
                process,
                proc_gen,
                request_id,
                protocol_version,
                tool_request_id,
                request,
                self._tool_handler,
            )

    def _run_tool_request(
        self,
        process: subprocess.Popen[str],
        proc_gen: int,
        request_id: str,
        protocol_version: str,
        tool_request_id: str,
        request: HarnessToolRequest,
        handler: ToolHandler,
    ) -> None:
        error_path = request.args.get("path") if isinstance(request.args.get("path"), str) else ""
        base = {
            "type": "tool_exec_response",
            "requestId": request_id,
            "protocolVersion": protocol_version,
            "campaignId": self.config.campaign_id,
            "toolRequestId": tool_request_id,
        }
        try:
            try:
                result = handler(request)
                if not isinstance(result, dict):
                    raise TypeError("tool handler must return a dict")
                frame = {**base, "ok": True, "result": result}
                payload = json.dumps(frame, separators=(",", ":")) + "\n"
            except HarnessToolError as exc:
                frame = {**base, "ok": False, "error": exc.to_dict()}
                payload = json.dumps(frame, separators=(",", ":")) + "\n"
            except Exception as exc:  # noqa: BLE001
                frame = {
                    **base,
                    "ok": False,
                    "error": {
                        "code": "EIO",
                        "syscall": request.op,
                        "path": error_path,
                        "message": str(exc) or type(exc).__name__,
                    },
                }
                payload = json.dumps(frame, separators=(",", ":")) + "\n"
            self._send_tool_payload(process, proc_gen, payload)
        finally:
            with self._tools_lock:
                self._in_flight_tools.pop((proc_gen, tool_request_id), None)

    def _send_tool_payload(
        self,
        process: subprocess.Popen[str],
        proc_gen: int,
        payload: str,
    ) -> None:
        with self._send_lock:
            if (
                process is not self._process
                or proc_gen != self._proc_gen
                or process.stdin is None
                or process.poll() is not None
            ):
                return
            try:
                process.stdin.write(payload)
                process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                return

    def _answer_provider_authorization(
        self,
        response: dict[str, Any],
        authorizer: ProviderAuthorizer,
    ) -> None:
        responses.assert_response_keys(response, {
            "type", "requestId", "protocolVersion", "campaignId", "authorizationId",
            "profileId", "turnId", "providerRequestId", "requestDigest",
        })
        request = HarnessProviderAuthorizationRequest(
            campaign_id=responses.required_string(response["campaignId"], "campaignId"),
            profile_id=responses.required_string(response["profileId"], "profileId"),
            turn_id=responses.required_string(response["turnId"], "turnId"),
            provider_request_id=responses.required_string(response["providerRequestId"], "providerRequestId"),
            request_digest=responses.required_digest(response["requestDigest"], "requestDigest"),
        )
        self._send_frame({
            **self._frame(response["requestId"], "provider_authorization_result"),
            "authorizationId": responses.required_string(response["authorizationId"], "authorizationId"),
            "providerRequestId": request.provider_request_id,
            "requestDigest": request.request_digest,
            "authorized": authorizer(request),
        })

    def _answer_submission_validation(
        self,
        response: dict[str, Any],
        validator: SubmissionValidator,
    ) -> None:
        responses.assert_response_keys(response, {
            "type", "requestId", "protocolVersion", "campaignId", "validationId",
            "profileId", "turnId", "attemptIndex", "submission", "artifacts",
            "submissionJson", "submissionDigest",
        })
        submission = response["submission"]
        if not isinstance(submission, dict):
            raise HarnessError("harness submission validation request has invalid payload")
        artifacts = responses.parse_submitted_artifacts(response["artifacts"])
        submission_digest = responses.required_digest(response["submissionDigest"], "submissionDigest")
        responses.verify_submission_json(
            response["submissionJson"],
            submission_digest,
            submission,
            response["artifacts"],
        )
        request = HarnessSubmissionRequest(
            profile_id=responses.required_string(response["profileId"], "profileId"),
            turn_id=responses.required_string(response["turnId"], "turnId"),
            attempt_index=responses.required_positive_int(response["attemptIndex"], "attemptIndex"),
            submission=dict(submission),
            artifacts=artifacts,
            submission_digest=submission_digest,
        )
        validation = validator(request)
        if not isinstance(validation, HarnessSubmissionValidation):
            raise HarnessError("submission validator returned an invalid result")
        self._send_frame({
            **self._frame(response["requestId"], "submission_validation_result"),
            "validationId": responses.required_string(response["validationId"], "validationId"),
            "submissionDigest": submission_digest,
            **validation.to_dict(),
        })

    def _frame(
        self,
        request_id: str,
        frame_type: str,
        fields: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._protocol_version is None:
            raise HarnessError("harness sidecar did not declare a release version")
        return {
            "type": frame_type,
            "requestId": request_id,
            "protocolVersion": self._protocol_version,
            "campaignId": self.config.campaign_id,
            **dict(fields or {}),
        }

    def _prepare_initialize_payload(self, protocol_version: str) -> dict[str, Any]:
        tool_backend = getattr(self.config, "tool_backend", "gondolin")
        if tool_backend == "remote" and self._tool_handler is None:
            raise HarnessError("remote tool_backend requires a tool_handler")
        payload = dict(self.config.initialize_payload())
        if protocol_version == "0.3.0":
            api = getattr(self.config, "api", "openai-responses")
            pi_model = getattr(self.config, "pi_model", None)
            alignment = getattr(self.config, "alignment", None)
            if api != "openai-responses" or pi_model is not None or alignment is not None:
                raise HarnessError(
                    "harness sidecar protocol 0.3.0 requires api='openai-responses' "
                    "with pi_model=None and alignment=None; rebuild the sidecar image"
                )
            payload.pop("api", None)
        elif hasattr(self.config, "api") and "api" not in payload:
            payload["api"] = self.config.api
        return payload

    def _wait_for_ready(self) -> str:
        process = self._process
        if process is None:
            raise HarnessError("harness client is not started")
        timeout = min(self.response_timeout_seconds, 30)
        try:
            line = self._responses.get(timeout=timeout)
        except queue.Empty as exc:
            raise self._process_error("harness sidecar did not declare a release version") from exc
        if line is None:
            raise self._process_error("harness sidecar exited before declaring a release version")
        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HarnessError("harness sidecar returned invalid JSON") from exc
        responses.assert_response_keys(response, {"type", "protocolVersion"})
        if response.get("type") != "ready":
            raise HarnessError("harness sidecar did not declare a release version")
        version = response.get("protocolVersion")
        tool_backend = getattr(self.config, "tool_backend", "gondolin")
        accepted = (
            (HARNESS_PROTOCOL_VERSION,)
            if tool_backend == "remote"
            else (HARNESS_PROTOCOL_VERSION, *HARNESS_LEGACY_PROTOCOL_VERSIONS)
        )
        if not isinstance(version, str) or version not in accepted:
            expected = " or ".join(accepted)
            raise HarnessError(
                f"harness sidecar protocol version mismatch: expected {expected}, "
                f"received {version!r}; rebuild the sidecar image"
            )
        return version

    def _send_frame(self, frame: dict[str, Any]) -> None:
        payload = json.dumps(frame, separators=(",", ":")) + "\n"
        with self._send_lock:
            process = self._process
            if process is None or process.stdin is None or process.poll() is not None:
                raise self._process_error("harness sidecar is not running")
            try:
                process.stdin.write(payload)
                process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                raise self._process_error("harness sidecar input failed") from exc

    def _next_request_id(self) -> str:
        self._request_index += 1
        return f"python-{self._request_index:06d}"

    def _process_error(self, message: str) -> HarnessError:
        detail = "".join(self._stderr).strip()
        return HarnessError(f"{message}: {detail}" if detail else message, retryable=True)

    @staticmethod
    def _read_stdout(
        stream,
        responses: queue.Queue[str | None],
        on_eof: Callable[[], None] | None = None,
        on_line: Callable[[str], bool] | None = None,
    ) -> None:
        try:
            with stream:
                for line in stream:
                    if not line.strip():
                        continue
                    if on_line is not None and on_line(line):
                        continue
                    responses.put(line)
        finally:
            if on_eof is not None:
                on_eof()
            responses.put(None)

    @staticmethod
    def _read_stderr(stream, stderr: deque[str]) -> None:
        with stream:
            for line in stream:
                stderr.append(line)


def _terminate(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


__all__ = ["HarnessClient", "HarnessInfraError", "HarnessToolError", "HarnessToolRequest", "ToolHandler"]
