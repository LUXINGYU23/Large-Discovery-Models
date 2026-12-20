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
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ldm_tts.harness import responses
from ldm_tts.harness.protocol import (
    HARNESS_PROTOCOL_VERSION,
    HarnessError,
    HarnessPoolConfig,
    HarnessProviderAuthorizationRequest,
    HarnessSubmissionRequest,
    HarnessSubmissionValidation,
    HarnessTurn,
    HarnessTurnResult,
    canonical_sha256,
)

if TYPE_CHECKING:
    from ldm_tts.harness.history_host import HistoryService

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
        history: HistoryService | None = None,
    ) -> None:
        if not command:
            raise ValueError("harness command must not be empty")
        if (history is None) != (config.history is None):
            raise ValueError("a harness history service requires history configuration and vice versa")
        if not api_key:
            raise ValueError("harness API key must not be empty")
        if response_timeout_seconds <= 0:
            raise ValueError("harness response timeout must be positive")
        self.command = tuple(str(part) for part in command)
        self._api_key = api_key
        self._named_secrets = dict(named_secrets or {})
        if any(not name or not value for name, value in self._named_secrets.items()):
            raise ValueError("harness named secrets require non-empty names and values")
        self.config = config
        self.response_timeout_seconds = float(response_timeout_seconds)
        self._process: subprocess.Popen[str] | None = None
        self._responses: queue.Queue[str | None] = queue.Queue()
        self._stderr: deque[str] = deque(maxlen=40)
        self._request_index = 0
        self._protocol_version: str | None = None
        self.history = history
        self._write_lock = threading.Lock()
        self._active_turn: tuple[str, frozenset[tuple[str, str]]] | None = None

    def publish_history_head(self, head_seq: int) -> bool:
        """Send the one-way "log head advanced" hint to a sidecar that is running a turn (thread-safe).

        Returns False when no turn is running: idle sessions learn the head from the next turn input."""
        if self.history is None or isinstance(head_seq, bool) or not isinstance(head_seq, int) or head_seq < 0:
            raise ValueError("history head hints require a history service and a non-negative seq")
        with self._write_lock:
            active = self._active_turn
            if active is None or self._process is None or self._process.poll() is not None:
                return False
            frame = self._frame(active[0], "history_head_advanced", {"headSeq": head_seq})
            try:
                self._write(frame)
            except HarnessError:
                return False  # a hint; the sidecar recovers the head from queries and submission CAS
        return True

    def publish_task_message(self, message_id: str, text: str, *, source: str = "task") -> bool:
        """Send a task message (design 5.9 ``notify_agents``) to a sidecar that is running a turn (thread-safe).

        A separate frame, never part of the history log, queries or submission checks. The sidecar ignores an
        id it has already queued or delivered, so resending is safe; delivery is confirmed only by the turn
        result (``HarnessTurnResult.task_messages``). Returns False when no turn is running."""
        if self.history is None:
            raise ValueError("task messages require the history protocol")
        if not isinstance(message_id, str) or not message_id or not isinstance(text, str) or not text.strip() \
                or not isinstance(source, str):
            raise ValueError("task messages require a non-empty id and text")
        with self._write_lock:
            active = self._active_turn
            if active is None or self._process is None or self._process.poll() is not None:
                return False
            try:
                self._write(self._frame(active[0], "task_message",
                                        {"messageId": message_id, "text": text, "source": source}))
            except HarnessError:
                return False  # the host resends undelivered messages, or puts them in the next turn input
        for profile_id, turn_id in sorted(active[1]):
            self.history.record(profile_id, turn_id, "task_message_sent", message_id=message_id,
                                text_sha256=canonical_sha256(text))
        return True

    def start(self) -> None:
        if self._process is not None:
            raise HarnessError("harness client is already started")
        self._start_process()

    def _start_process(self) -> None:
        if not self._api_key:
            raise HarnessError("harness client is closed")
        self._named_secrets.update(self.config.bootstrap_secrets())
        self._responses = queue.Queue()
        self._stderr = deque(maxlen=40)
        secret_values = {self._api_key, *self._named_secrets.values()}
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
                if name not in self._named_secrets and value not in secret_values
            },
        )
        self._process = process
        assert process.stdout is not None and process.stderr is not None
        threading.Thread(target=self._read_stdout, args=(process.stdout, self._responses), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(process.stderr, self._stderr), daemon=True).start()
        try:
            self._protocol_version = self._wait_for_ready()
            self._request(
                "bootstrap_secret",
                {"apiKey": self._api_key, "namedSecrets": self._named_secrets},
                "secret_bootstrapped",
            )
            self._request(
                "initialize", self.config.initialize_payload(),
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
                if self.history is not None:
                    # Durable before the answer leaves: without this record the sidecar cannot have committed
                    # the turn (the asynchronous lane uses it after abandoning a generation).
                    self.history.record(request.profile_id, request.turn_id, "decision",
                                        attempt=request.attempt_index, decision=validation.decision,
                                        submission_digest=request.digest)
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
            if (self.history is None) != (result.visible_seq is None) or (
                    result.visible_seq is not None
                    and not result.history_to_seq <= result.visible_seq <= self.history.log.head):
                raise HarnessError("harness turn result has an invalid final visibility watermark")
        if self.history is not None:
            for result in results:
                self.history.turn_end(result.profile_id, result.turn_id, result.visible_seq, replayed=result.replayed,
                                      task_messages=result.task_messages)
        return results

    def close(self) -> None:
        process = self._process
        try:
            if process is not None and process.poll() is None:
                if self._protocol_version is None:
                    _terminate(process)
                else:
                    try:
                        self._request("close", {}, "closed", timeout_seconds=30)
                    except HarnessError:
                        _terminate(process)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)
        finally:
            self._stop_process()
            self._api_key = ""
            self._named_secrets.clear()

    def _stop_process(self) -> None:
        if self._process is not None:
            _terminate(self._process)
            if self._process.stdin is not None:
                try:
                    self._process.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
        self._process = None
        self._protocol_version = None

    def __enter__(self) -> "HarnessClient":
        self.start()
        return self

    def __exit__(self, _type, _value, _traceback) -> None:
        self.close()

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
        if frame_type != "run_turn":
            return self._exchange(frame, expected_type, timeout_seconds, submission_validator, provider_authorizer)
        with self._write_lock:
            self._active_turn = (frame["requestId"], frozenset(
                (turn["profileId"], turn["turnId"]) for turn in frame["turns"]))
        try:
            return self._exchange(frame, expected_type, timeout_seconds, submission_validator, provider_authorizer)
        finally:
            with self._write_lock:
                self._active_turn = None

    def _exchange(
        self,
        frame: dict[str, Any],
        expected_type: str,
        timeout_seconds: float | None,
        submission_validator: SubmissionValidator | None,
        provider_authorizer: ProviderAuthorizer | None,
    ) -> dict[str, Any]:
        process = self._process
        if process is None or process.stdin is None:
            raise HarnessError("harness client is not started")
        if process.poll() is not None:
            raise self._process_error("harness sidecar exited")
        self._send_frame(frame)
        timeout = self.response_timeout_seconds if timeout_seconds is None else timeout_seconds
        from .turn_timeout import response_deadline_seconds
        timeout = response_deadline_seconds(frame['type'], timeout)
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                _terminate(process)
                raise self._process_error("harness sidecar response timed out")
            try:
                line = self._responses.get(timeout=remaining)
            except queue.Empty as exc:
                _terminate(process)
                raise self._process_error("harness sidecar response timed out") from exc
            if line is None:
                _terminate(process)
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
            if response.get("type") == "provider_authorization_requested":
                if provider_authorizer is None:
                    _terminate(process)
                    raise HarnessError("harness requested provider authorization outside run_turn")
                try:
                    self._answer_provider_authorization(response, provider_authorizer)
                except BaseException:
                    _terminate(process)
                    raise
                continue
            if response.get("type") == "history_query_requested":
                if self.history is None or submission_validator is None:
                    _terminate(process)
                    raise HarnessError("harness requested experiment history outside a history-enabled run_turn")
                try:
                    self._answer_history_query(response)
                except BaseException:
                    _terminate(process)
                    raise
                continue
            if response.get("type") != "submission_validation_requested":
                break
            if submission_validator is None:
                _terminate(process)
                raise HarnessError("harness requested submission validation outside run_turn")
            try:
                self._answer_submission_validation(response, submission_validator)
            except BaseException:
                _terminate(process)
                raise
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
            raise HarnessError(
                str(message), turn_usage=turn_usage,
                retryable=isinstance(error, dict) and error.get("code") == "recoverable_turn_error",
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
            *(("visibleSeq", "casRetries") if self.history is not None else ()),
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
        validation_id = responses.required_string(response["validationId"], "validationId")
        history_fields: dict[str, Any] = {}
        if self.history is not None:
            visible = _nonnegative_int(response["visibleSeq"], "visibleSeq")
            admission = self.history.admit(request.profile_id, request.turn_id, request.attempt_index, visible,
                                           _nonnegative_int(response["casRetries"], "casRetries"))
            if admission.stale:
                # Look first, then submit: no validator call, not counted as a validation attempt.
                self._send_frame({
                    **self._frame(response["requestId"], "submission_validation_result"),
                    "validationId": validation_id, "submissionDigest": submission_digest,
                    "decision": "stale", "errors": [], "headSeq": admission.head_seq,
                    "notice": dict(admission.notice or {}),
                })
                return
            request = replace(request, visible_seq=visible, history_seq=admission.history_seq)
            history_fields = {"historySeq": admission.history_seq}
        validation = validator(request)
        if not isinstance(validation, HarnessSubmissionValidation):
            raise HarnessError("submission validator returned an invalid result")
        decision = validation.to_dict()
        if self.history is None:
            # Receipts belong to the history protocol; sidecars without it reject unknown keys.
            decision.pop("receipt", None)
        self._send_frame({
            **self._frame(response["requestId"], "submission_validation_result"),
            "validationId": validation_id,
            "submissionDigest": submission_digest,
            **decision,
            **history_fields,
        })

    def _answer_history_query(self, response: dict[str, Any]) -> None:
        responses.assert_response_keys(response, {
            "type", "requestId", "protocolVersion", "campaignId", "queryId", "profileId", "turnId",
            "operation", "query", "visibleSeq",
        })
        active = self._active_turn
        identity = (response["profileId"], response["turnId"])
        if active is None or response["requestId"] != active[0] or identity not in active[1]:
            raise HarnessError("harness history query does not match the turn batch")
        query = response["query"]
        if query is not None and not isinstance(query, dict):
            raise HarnessError("harness history query must be an object or null")
        answer = self.history.handle(identity[0], identity[1], responses.required_string(
            response["operation"], "operation"), query, _nonnegative_int(response["visibleSeq"], "visibleSeq"))
        self._send_frame({
            **self._frame(response["requestId"], "history_query_result"),
            "queryId": responses.required_string(response["queryId"], "queryId"),
            **answer,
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
        if version != HARNESS_PROTOCOL_VERSION:
            raise HarnessError(
                f"harness sidecar protocol version mismatch: expected {HARNESS_PROTOCOL_VERSION}, "
                f"received {version!r}; rebuild the sidecar image"
            )
        return version

    def _send_frame(self, frame: dict[str, Any]) -> None:
        with self._write_lock:
            self._write(frame)

    def _write(self, frame: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None or process.poll() is not None:
            raise self._process_error("harness sidecar is not running")
        try:
            process.stdin.write(json.dumps(frame, separators=(",", ":")) + "\n")
            process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise self._process_error("harness sidecar input failed") from exc

    def _next_request_id(self) -> str:
        self._request_index += 1
        return f"python-{self._request_index:06d}"

    def _process_error(self, message: str) -> HarnessError:
        detail = "".join(self._stderr).strip()
        return HarnessError(f"{message}: {detail}" if detail else message, retryable=True)

    @staticmethod
    def _read_stdout(stream, responses: queue.Queue[str | None]) -> None:
        try:
            with stream:
                for line in stream:
                    if line.strip():
                        responses.put(line)
        finally:
            responses.put(None)

    @staticmethod
    def _read_stderr(stream, stderr: deque[str]) -> None:
        with stream:
            for line in stream:
                stderr.append(line)


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise HarnessError(f"harness frame has invalid {name}")
    return value


def _terminate(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


__all__ = ["HarnessClient"]
