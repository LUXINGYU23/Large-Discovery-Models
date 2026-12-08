from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from ldm_tts.optimization.records import (
    BOObservation,
    BOPrediction,
    BOSelectionResult,
    SurrogateVector,
)
from tasks.nanogpt.core.expansion_schema import (
    initial_active_operation_schema,
    load_operation_schema,
    operation_representation_dimension,
    validate_operation_payload,
)
from ldm_tts.transport.parsing import load_json_object, reject_keys
from ldm_tts.contracts.evaluation import (
    best_item,
    finite_or_none,
    is_finite_number,
    ranked_items,
)
from ldm_tts.engine.run_store import JsonlTrajectoryRecorder, load_jsonl
from ldm_tts.registration.dependencies import (
    check_plan,
    cli_args_to_map,
    has_failures,
)
from ldm_tts.cli.runner import YAML_SANDBOX_ENV, build_plan, expand_experiments, main as runner_main, plan_for_json, redact_environment
from tasks.small_molecule.core.dependencies import (
    check_model_artifact,
    check_reasyn,
    check_vina,
)


class LDMScoringTests(unittest.TestCase):
    def test_finite_helpers_reject_nan_and_missing_values(self) -> None:
        self.assertTrue(is_finite_number("1.25"))
        self.assertEqual(finite_or_none(3), 3.0)
        self.assertIsNone(finite_or_none(float("nan")))
        self.assertIsNone(finite_or_none(None))

    def test_ranking_ignores_nonfinite_scores(self) -> None:
        rows = [
            {"name": "bad", "score": None},
            {"name": "middle", "score": 2.0},
            {"name": "best", "score": 1.0},
        ]
        ranked = ranked_items(rows, lambda row: row["score"], minimize=True)
        self.assertEqual([row["name"] for row in ranked], ["best", "middle"])
        self.assertEqual(best_item(rows, lambda row: row["score"])["name"], "best")


class LDMTrajectoryTests(unittest.TestCase):
    def test_jsonl_recorder_writes_config_and_rounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            recorder = JsonlTrajectoryRecorder(
                run_dir,
                config_snapshot={"task": "smoke"},
                rounds_filename="events.jsonl",
                sort_keys=True,
            )
            recorder.append_round({"b": 2, "a": 1})
            recorder.write_json("summary.json", {"ok": True})

            self.assertEqual(json.loads((run_dir / "config.json").read_text()), {"task": "smoke"})
            self.assertEqual(load_jsonl(run_dir / "events.jsonl"), [{"a": 1, "b": 2}])
            self.assertEqual(json.loads((run_dir / "summary.json").read_text()), {"ok": True})


class LDMRunnerConfigTests(unittest.TestCase):
    def test_registered_tasks_resolve_under_unified_tasks_directory(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        expected_modules = {
            "nanogpt": "tasks.nanogpt.ldm_task.procedure",
            "small_molecule": "tasks.small_molecule.ldm_task.procedure",
            "antibody": "tasks.antibody.ldm_task.procedure",
        }

        for task, module in expected_modules.items():
            plan = build_plan(
                {"name": f"{task}_layout", "task": task, "args": {}},
                Path(f"config/{task}/layout.yaml"),
            )

            self.assertEqual(plan["module"], module)
            self.assertEqual(Path(plan["cwd"]), repo_root / "tasks" / task)

    def test_args_can_reference_config_env_values(self) -> None:
        config = {
            "name": "small_molecule_env_refs",
            "task": "small_molecule",
            "env": {
                "G12D": "tasks/small_molecule/resources/models/best_g12d_model.joblib",
                "VINA_BIN": "/opt/vina/bin/vina",
            },
            "args": {
                "nn-model-path": "${G12D}",
                "vina-bin": "${VINA_BIN}",
            },
        }

        plan = build_plan(config, Path("config/small_molecule/test.yaml"))

        self.assertIn("--nn-model-path", plan["argv"])
        nn_path_index = plan["argv"].index("--nn-model-path") + 1
        self.assertTrue(
            plan["argv"][nn_path_index].endswith(
                "tasks/small_molecule/resources/models/best_g12d_model.joblib"
            )
        )
        self.assertIn("--vina-bin", plan["argv"])
        self.assertEqual(plan["argv"][plan["argv"].index("--vina-bin") + 1], "/opt/vina/bin/vina")

    def test_negatable_boolean_false_emits_no_flag(self) -> None:
        config = {
            "name": "small_molecule_boolean_flags",
            "task": "small_molecule",
            "args": {
                "allow-early-stop": False,
                "mock": False,
            },
        }

        plan = build_plan(config, Path("config/small_molecule/test.yaml"))

        self.assertIn("--no-allow-early-stop", plan["argv"])
        self.assertNotIn("--mock", plan["argv"])
        self.assertNotIn("--no-mock", plan["argv"])

    def test_top_level_sandbox_absent_produces_zero_regression_plan(self) -> None:
        config = {"name": "no_sandbox", "task": "small_molecule", "args": {"mock": True}}
        plan = build_plan(config, Path("config/small_molecule/test.yaml"))
        self.assertNotIn(YAML_SANDBOX_ENV, plan["env_overrides"])
        self.assertNotIn("LDM_HARNESS_RUNTIME_CONFIG", plan["env_overrides"])

    def test_top_level_sandbox_path_inline_and_redaction(self) -> None:
        from ldm_tts.harness.runtime import HarnessRuntime

        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp)
            cfg_path = cfg_dir / "exp.yaml"
            sb_file = cfg_dir / "custom_sandbox.json"
            sb_payload = {
                "mode": "remote_sandbox",
                "sidecar": {"transport": "process", "harness_dir": "{repo_root}/harnesses/pi"},
                "sandbox": {
                    "provider": "delta",
                    "profile": "task-cpu",
                    "ledger": "{run_dir}/sandbox_ledger.jsonl",
                    "providers": {"delta": {"type": "delta_cli"}},
                    "profiles": {"task-cpu": {"cpu": 2, "memory": "4Gi"}},
                    "images": {"delta": {"default": "img:v1"}},
                },
            }
            sb_file.write_text(json.dumps(sb_payload), encoding="utf-8")

            path_plan = build_plan(
                {
                    "name": "sandbox_path",
                    "task": "small_molecule",
                    "sandbox": "{config_dir}/custom_sandbox.json",
                    "args": {"api-key": "super-secret-value"},
                },
                cfg_path,
            )
            self.assertEqual(path_plan["env_overrides"][YAML_SANDBOX_ENV], str(sb_file))
            self.assertNotIn("LDM_HARNESS_RUNTIME_CONFIG", path_plan["env_overrides"])
            self.assertNotIn("super-secret-value", path_plan["command_display"])
            self.assertNotIn("super-secret-value", json.dumps(plan_for_json(path_plan)))

            repo_rel_plan = build_plan(
                {"name": "sandbox_repo_rel", "task": "small_molecule", "sandbox": "config/sandbox/delta.example.yaml"},
                cfg_path,
            )
            self.assertTrue(
                repo_rel_plan["env_overrides"][YAML_SANDBOX_ENV].endswith("config/sandbox/delta.example.yaml")
            )

            rel_cfg_plan = build_plan(
                {"name": "sandbox_rel", "task": "small_molecule", "sandbox": "custom_sandbox.json"},
                cfg_path,
            )
            self.assertEqual(rel_cfg_plan["env_overrides"][YAML_SANDBOX_ENV], str(sb_file))

            inline_plan = build_plan(
                {"name": "sandbox_inline", "task": "small_molecule", "sandbox": sb_payload},
                cfg_path,
            )
            parsed_inline = json.loads(inline_plan["env_overrides"][YAML_SANDBOX_ENV])
            self.assertNotIn("{repo_root}", parsed_inline["sidecar"]["harness_dir"])
            self.assertEqual(parsed_inline["sandbox"]["ledger"], "{run_dir}/sandbox_ledger.jsonl")
            rt = HarnessRuntime.from_args(env={
                "LDM_HARNESS_RUNTIME_CONFIG": "/does/not/matter.yaml",
                **inline_plan["env_overrides"],
            })
            self.assertTrue(rt.is_remote_sandbox)
            self.assertEqual(rt.config.sandbox.images["delta"]["default"], "img:v1")

            for bad_sandbox in ("", 123):
                with self.assertRaises(SystemExit):
                    build_plan({"task": "small_molecule", "sandbox": bad_sandbox}, cfg_path)

    def test_suite_inherits_top_level_sandbox_and_allows_child_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "sub"
            sub.mkdir()
            suite_sb = root / "suite_sb.yaml"
            child_sb = sub / "child_sb.yaml"
            suite_sb.write_text("mode: local_gondolin\n", encoding="utf-8")
            child_sb.write_text("mode: local_gondolin\n", encoding="utf-8")
            inherited_child = sub / "inherited.json"
            inherited_child.write_text(json.dumps({"task": "small_molecule", "args": {"mock": True}}), encoding="utf-8")
            override_child = sub / "override.json"
            override_child.write_text(
                json.dumps({"task": "small_molecule", "sandbox": "child_sb.yaml", "args": {"mock": True}}),
                encoding="utf-8",
            )
            suite_cfg = {
                "sandbox": "suite_sb.yaml",
                "experiments": [
                    "sub/inherited.json",
                    {"config": "sub/override.json"},
                    {"config": "sub/inherited.json", "sandbox": "{config_dir}/suite_sb.yaml"},
                    {"name": "inline_exp", "task": "small_molecule", "args": {"mock": True}},
                ],
            }
            expanded = expand_experiments(suite_cfg, root / "suite.yaml")
            plans = [build_plan(exp, p) for exp, p in expanded]
            self.assertEqual(plans[0]["env_overrides"][YAML_SANDBOX_ENV], str(suite_sb))
            self.assertEqual(plans[1]["env_overrides"][YAML_SANDBOX_ENV], str(child_sb))
            self.assertEqual(plans[2]["env_overrides"][YAML_SANDBOX_ENV], str(suite_sb))
            self.assertEqual(plans[3]["env_overrides"][YAML_SANDBOX_ENV], str(suite_sb))

            inline_suite = {
                "sandbox": {"mode": "local_gondolin", "sidecar": {"harness_dir": "{config_dir}/pi"}},
                "experiments": [{"name": "inline_obj", "task": "small_molecule"}],
            }
            inline_exp, inline_path = expand_experiments(inline_suite, root / "suite.yaml")[0]
            inline_plan = build_plan(inline_exp, inline_path)
            self.assertEqual(
                json.loads(inline_plan["env_overrides"][YAML_SANDBOX_ENV])["sidecar"]["harness_dir"],
                str(root / "pi"),
            )

    def test_h7_suite_env_var_sandbox_and_brace_placeholder_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "sub"
            sub.mkdir()
            suite_rt = root / "runtime.json"
            suite_rt.write_text(json.dumps({"mode": "local_gondolin"}), encoding="utf-8")
            child = sub / "child.json"
            child.write_text(json.dumps({"task": "small_molecule", "args": {"mock": True}}), encoding="utf-8")
            suite_cfg = {"sandbox": "$CFG", "experiments": ["sub/child.json"]}
            with patch.dict(os.environ, {"CFG": "runtime.json"}):
                expanded = expand_experiments(suite_cfg, root / "suite.yaml")
                plan = build_plan(expanded[0][0], expanded[0][1])
            self.assertEqual(plan["env_overrides"][YAML_SANDBOX_ENV], str(suite_rt))

            # Top-level {run_dir}/runtime.yaml is treated as a file path, never JSON.
            brace_plan = build_plan(
                {"name": "brace_path", "task": "small_molecule", "sandbox": "{run_dir}/runtime.yaml"},
                root / "exp.yaml",
            )
            self.assertEqual(
                brace_plan["env_overrides"][YAML_SANDBOX_ENV],
                str(root / "{run_dir}" / "runtime.yaml"),
            )

    def test_h8_dry_run_redacts_sandbox_passwords_while_execution_expands(self) -> None:
        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "exp.json"
            cfg_payload = {
                "name": "secret_sandbox",
                "task": "small_molecule",
                "mode": "mock",
                "sandbox": {
                    "mode": "local_gondolin",
                    "sidecar": {
                        "docker_host": "ssh://runner:$REVIEW_PASSWORD@docker.example",
                    },
                    "sandbox": {
                        "providers": {
                            "local_docker": {
                                "type": "docker",
                                "docker_host": "tcp://$DOCKER_SECRET_HOST:2375",
                            }
                        }
                    },
                },
            }
            cfg_path.write_text(json.dumps(cfg_payload), encoding="utf-8")
            with patch.dict(
                os.environ,
                {"REVIEW_PASSWORD": "super-secret-pw-999", "DOCKER_SECRET_HOST": "private-host-42"},
            ):
                plan = build_plan(cfg_payload, cfg_path)
                public = plan_for_json(plan)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = runner_main([str(cfg_path), "--dry-run"])
                self.assertEqual(rc, 0)
                dry_run_text = buf.getvalue()

            # Execution plan has expanded values.
            exec_sb = json.loads(plan["env_overrides"][YAML_SANDBOX_ENV])
            self.assertEqual(
                exec_sb["sidecar"]["docker_host"],
                "ssh://runner:super-secret-pw-999@docker.example",
            )
            self.assertEqual(
                exec_sb["sandbox"]["providers"]["local_docker"]["docker_host"],
                "tcp://private-host-42:2375",
            )

            # Public plan and --dry-run JSON never leak expanded secrets.
            self.assertNotIn("super-secret-pw-999", json.dumps(public))
            self.assertNotIn("private-host-42", json.dumps(public))
            self.assertNotIn("super-secret-pw-999", dry_run_text)
            self.assertNotIn("private-host-42", dry_run_text)
            public_sb = json.loads(public["env_overrides"][YAML_SANDBOX_ENV])
            self.assertEqual(
                public_sb["sidecar"]["docker_host"],
                "ssh://runner:***@docker.example",
            )
            self.assertEqual(
                public_sb["sandbox"]["providers"]["local_docker"]["docker_host"],
                "tcp://$DOCKER_SECRET_HOST:2375",
            )

            # Direct redact_environment also redacts URL passwords and sensitive keys inside sandbox JSON.
            direct = redact_environment(plan["env_overrides"])
            self.assertNotIn("super-secret-pw-999", direct[YAML_SANDBOX_ENV])
            self.assertIn("ssh://runner:***@docker.example", direct[YAML_SANDBOX_ENV])


class LDMDependencyCheckTests(unittest.TestCase):
    def test_cli_args_to_map_handles_flags_values_and_negation(self) -> None:
        parsed = cli_args_to_map([
            "--mock",
            "--budget",
            "8",
            "--no-allow-early-stop",
            "--seed",
            "-1",
        ])

        self.assertTrue(parsed["mock"])
        self.assertEqual(parsed["budget"], "8")
        self.assertFalse(parsed["allow-early-stop"])
        self.assertEqual(parsed["seed"], "-1")

    def test_cli_args_to_map_parses_equals_form(self) -> None:
        parsed = cli_args_to_map([
            "--harness-runtime-config=/tmp/delta.yaml",
            "--harness-sidecar-transport=process",
            "--extra=a=b",
        ])
        self.assertEqual(parsed["harness-runtime-config"], "/tmp/delta.yaml")
        self.assertEqual(parsed["harness-sidecar-transport"], "process")
        self.assertEqual(parsed["extra"], "a=b")

    def test_mock_small_molecule_dependency_check_skips_external_tools(self) -> None:
        config = {
            "name": "small_molecule_mock_deps",
            "task": "small_molecule",
            "mode": "mock",
            "args": {
                "mock": True,
                "gp-device": "cpu",
                "llm-model-name": "mock-model",
            },
        }
        checks = check_plan(build_plan(config, Path("config/small_molecule/test.yaml")))
        by_name = {check.name: check for check in checks}

        self.assertFalse(has_failures(checks))
        self.assertEqual(by_name["Vina"].status, "skip")
        self.assertEqual(by_name["G12D activity model"].status, "skip")
        self.assertEqual(by_name["ReaSyn"].status, "skip")

    def test_real_small_molecule_dependency_check_reports_missing_external_tools(self) -> None:
        config = {
            "name": "small_molecule_real_deps",
            "task": "small_molecule",
            "mode": "real",
            "args": {
                "method": "m1_stratified_direct_llm_oversample_sir",
                "gp-device": "cpu",
                "llm-url": "http://127.0.0.1:52308/v1",
                "llm-model-name": "mock-model",
                "api-key": "EMPTY",
                "vina-bin": "/definitely/missing/vina",
                "nn-model-path": "missing_activity_model.joblib",
            },
        }
        checks = check_plan(
            build_plan(config, Path("config/small_molecule/test.yaml")),
            include_optional=False,
        )
        failed = {check.name for check in checks if check.status == "fail"}

        self.assertIn("Vina", failed)
        self.assertIn("G12D activity model", failed)

    def test_skip_eval_nanogpt_plan_skips_optional_data_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_file = root / "train.py"
            operation_schema = root / "operation-schema.json"
            train_file.write_text("", encoding="utf-8")
            operation_schema.write_text("{}", encoding="utf-8")
            config = {
                "name": "nanogpt_real_light_check",
                "task": "nanogpt",
                "mode": "real",
                "args": {
                    "train-file": str(train_file),
                    "operation-schema": str(operation_schema),
                    "generator": "operation_tool",
                    "llm-url": "https://llm.example.test/v1",
                    "llm-model-name": "served-model",
                    "api-key": "test-key",
                    "iterations": 0,
                    "skip-eval": True,
                },
            }
            plan = build_plan(config, Path("config/nanogpt/test.yaml"))

            with (
                patch("tasks.nanogpt.core.dependencies.NANOGPT_DATA_DIR", root / "missing-data"),
                patch("tasks.nanogpt.core.dependencies.NANOGPT_TOKENIZER_DIR", root / "missing-tokenizer"),
            ):
                checks = check_plan(plan, include_optional=False)

        by_name = {check.name: check for check in checks}
        self.assertEqual(by_name["prepare.py data"].status, "skip")
        self.assertEqual(by_name["prepare.py tokenizer"].status, "skip")
        self.assertEqual(by_name["CUDA"].status, "skip")

    def test_skip_eval_nanogpt_plan_checks_data_without_no_optional(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_file = root / "train.py"
            operation_schema = root / "operation-schema.json"
            train_file.write_text("", encoding="utf-8")
            operation_schema.write_text("{}", encoding="utf-8")
            config = {
                "name": "nanogpt_real_strict_check",
                "task": "nanogpt",
                "mode": "real",
                "args": {
                    "train-file": str(train_file),
                    "operation-schema": str(operation_schema),
                    "generator": "operation_tool",
                    "llm-url": "https://llm.example.test/v1",
                    "llm-model-name": "served-model",
                    "api-key": "test-key",
                    "skip-eval": True,
                },
            }
            plan = build_plan(config, Path("config/nanogpt/test.yaml"))

            with (
                patch("tasks.nanogpt.core.dependencies.NANOGPT_DATA_DIR", root / "missing-data"),
                patch("tasks.nanogpt.core.dependencies.NANOGPT_TOKENIZER_DIR", root / "missing-tokenizer"),
            ):
                checks = check_plan(plan)

        by_name = {check.name: check for check in checks}
        self.assertEqual(by_name["prepare.py data"].status, "fail")
        self.assertEqual(by_name["prepare.py tokenizer"].status, "fail")

    def test_vina_check_rejects_executable_with_failing_help(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vina = Path(tmp) / "vina"
            vina.write_text("#!/bin/sh\necho broken >&2\nexit 2\n", encoding="utf-8")
            vina.chmod(0o755)

            check = check_vina("small_molecule", str(vina), {})

        self.assertEqual(check.status, "fail")
        self.assertIn("status 2", check.message)
        self.assertIn("broken", check.detail)

    def test_model_artifact_check_verifies_declared_digest(self) -> None:
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.joblib"
            metadata = Path(tmp) / "model_metadata.json"
            model.write_bytes(b"trusted model bytes")
            digest = hashlib.sha256(model.read_bytes()).hexdigest()
            metadata.write_text(
                json.dumps({"artifact": {"sha256": digest}}),
                encoding="utf-8",
            )

            self.assertEqual(check_model_artifact("small_molecule", model).status, "ok")
            model.write_bytes(b"tampered model bytes")
            failed = check_model_artifact("small_molecule", model)

        self.assertEqual(failed.status, "fail")
        self.assertIn("checksum mismatch", failed.message)

    def test_model_artifact_check_warns_without_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "custom.joblib"
            model.write_bytes(b"caller-trusted")
            check = check_model_artifact("small_molecule", model)

        self.assertEqual(check.status, "warn")
        self.assertIn("caller's responsibility", check.message)

    def test_reasyn_check_probes_configured_interpreter_imports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "ReaSyn"
            (repo / "reasyn" / "chem").mkdir(parents=True)
            (repo / "reasyn" / "sampler").mkdir(parents=True)
            (repo / "data" / "trained_model").mkdir(parents=True)
            for package in (
                repo / "reasyn",
                repo / "reasyn" / "chem",
                repo / "reasyn" / "sampler",
            ):
                (package / "__init__.py").write_text("", encoding="utf-8")
            (repo / "reasyn" / "chem" / "mol.py").write_text(
                "class Molecule:\n    def __init__(self, smiles):\n        self.smiles = smiles\n",
                encoding="utf-8",
            )
            (repo / "reasyn" / "sampler" / "parallel.py").write_text(
                "READY = True\n", encoding="utf-8"
            )
            ar = repo / "data" / "trained_model" / "ar.ckpt"
            eb = repo / "data" / "trained_model" / "eb.ckpt"
            ar.write_text("ar", encoding="utf-8")
            eb.write_text("eb", encoding="utf-8")

            checks = check_reasyn(
                {
                    "reasyn-repo": str(repo),
                    "reasyn-python": sys.executable,
                    "reasyn-model-path": f"{ar},{eb}",
                    "reasyn-devices": "",
                },
                dict(os.environ),
                Path(tmp),
            )

        by_name = {check.name: check for check in checks}
        self.assertEqual(by_name["ReaSyn repo"].status, "ok")
        self.assertEqual(by_name["ReaSyn Python"].status, "ok")
        self.assertEqual(by_name["ReaSyn import"].status, "ok")
        self.assertEqual(by_name["ReaSyn checkpoints"].status, "ok")

    def test_reasyn_check_reports_broken_runtime_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "ReaSyn"
            (repo / "reasyn" / "chem").mkdir(parents=True)
            (repo / "reasyn" / "sampler").mkdir(parents=True)
            (repo / "reasyn" / "chem" / "mol.py").write_text(
                "class Molecule:\n    pass\n", encoding="utf-8"
            )
            (repo / "reasyn" / "sampler" / "parallel.py").write_text(
                "import dependency_that_is_not_installed\n", encoding="utf-8"
            )

            checks = check_reasyn(
                {
                    "reasyn-repo": str(repo),
                    "reasyn-python": sys.executable,
                    "reasyn-devices": "",
                },
                dict(os.environ),
                Path(tmp),
            )

        import_check = next(
            check for check in checks if check.name == "ReaSyn import"
        )
        self.assertEqual(import_check.status, "fail")
        self.assertIn("dependency_that_is_not_installed", import_check.detail)


class LDMResponseContractTests(unittest.TestCase):
    def test_json_object_loader_accepts_markdown_fenced_objects(self) -> None:
        self.assertEqual(load_json_object('```json\n{"a": 1}\n```'), {"a": 1})

    def test_nested_banned_keys_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "score"):
            reject_keys({"items": [{"score": 1.0}]}, {"score"})


class LDMOperationSpaceTests(unittest.TestCase):
    def test_shared_operation_schema_reports_full_and_active_dimensions(self) -> None:
        project_root = Path(__file__).resolve().parents[1] / "tasks" / "nanogpt"
        schema = load_operation_schema(
            Path("resources/schemas/mock_operations.json"),
            project_root,
        )
        active_schema = initial_active_operation_schema(
            schema,
            Namespace(initial_operation_features="5"),
        )

        self.assertEqual(operation_representation_dimension(schema), 27)
        self.assertEqual(operation_representation_dimension(active_schema), 16)
        self.assertEqual(list(active_schema.parameters), [
            "DEPTH",
            "WIDTH",
            "MATRIX_LR",
            "EMBEDDING_LR",
            "WEIGHT_DECAY",
        ])

    def test_shared_operation_payload_validation_canonicalizes_values(self) -> None:
        project_root = Path(__file__).resolve().parents[1] / "tasks" / "nanogpt"
        schema = load_operation_schema(
            Path("resources/schemas/mock_operations.json"),
            project_root,
        )

        operations = validate_operation_payload(
            {
                "operations": [
                    {"name": "depth", "op": "set_numeric", "value": 4.0},
                    {"name": "width", "op": "set_choice", "value": "512"},
                ],
            },
            schema,
            max_operations=2,
        )

        self.assertEqual([(op.name, op.op, op.value) for op in operations], [
            ("DEPTH", "set_numeric", 4),
            ("WIDTH", "set_choice", 512),
        ])


class LDMBOTraceContractTests(unittest.TestCase):
    def test_bo_records_serialize_nested_feature_vectors(self) -> None:
        feature = SurrogateVector(
            values=(0.1, 0.9),
            version="mock:v1",
            source_id="candidate-1",
            metadata={"space": "toy"},
        )
        observation = BOObservation(
            candidate_id="candidate-1",
            objectives=(-1.0,),
            feature=feature,
        )
        prediction = BOPrediction(
            candidate_id="candidate-1",
            mean=(-1.2,),
            std=(0.3,),
            acquisition_score=0.42,
        )
        selection = BOSelectionResult(
            selected_candidate_ids=("candidate-1",),
            predictions=(prediction,),
        )

        self.assertEqual(feature.to_dict()["values"], (0.1, 0.9))
        self.assertEqual(observation.to_dict()["feature"]["source_id"], "candidate-1")
        self.assertEqual(selection.to_dict()["predictions"][0]["candidate_id"], "candidate-1")
        json.dumps(selection.to_dict())

class LDMTaskSpecTests(unittest.TestCase):
    def test_nanogpt_operation_spec_reports_active_and_full_dimensions(self) -> None:
        from tasks.nanogpt.core import workflow as nanogpt_procedure

        project_root = Path(__file__).resolve().parents[1] / "tasks" / "nanogpt"
        args = nanogpt_procedure.parse_args([
            "--generator",
            "operation_mock",
            "--operation-schema",
            "resources/schemas/mock_operations.json",
            "--train-file",
            "resources/train/mock_train.py",
            "--method",
            "best_of_n",
        ])
        args.project_root = project_root
        schema = nanogpt_procedure.load_operation_schema(
            Path("resources/schemas/mock_operations.json"),
            project_root,
        )
        active_schema = nanogpt_procedure.initial_active_operation_schema(schema, args)

        spec = nanogpt_procedure.describe_ldm_task(
            args,
            schema,
            active_schema,
            effective_method="best_of_n",
        )

        self.assertEqual(spec.task, "nanogpt")
        self.assertEqual(spec.candidate_domain.kind, "structured_python_program")
        self.assertIsNone(spec.candidate_domain.dimension)
        self.assertEqual(spec.surrogate.dimension, 16)
        self.assertEqual(spec.surrogate.dimension_policy, "evolving")
        self.assertEqual(spec.surrogate.metadata["full_representation_dimension"], 27)
        self.assertIn(
            "train_operations",
            {response_space.name for response_space in spec.response_spaces},
        )
        self.assertIn(
            "reservoir_schema_update",
            {response_space.name for response_space in spec.response_spaces},
        )
        self.assertEqual(
            [item.action_kind for item in spec.reservoir.expansions],
            ["edit_candidate", "update_expansion_schema"],
        )
        self.assertEqual(spec.proposal_search.name, "best_of_n")
        self.assertEqual(spec.proposal_search.breadth, 2)

    def test_small_molecule_spec_reports_two_objective_space(self) -> None:
        from tasks.small_molecule.ldm_task import procedure as molecule_procedure

        args = molecule_procedure.parse_args(["--mock"])

        spec = molecule_procedure.describe_ldm_task(args)

        self.assertEqual(spec.task, "small_molecule")
        self.assertEqual(
            [(objective.name, objective.direction) for objective in spec.objectives],
            [("vina", "minimize"), ("activity", "maximize")],
        )
        self.assertEqual(spec.candidate_domain.constraints["max_smiles_len"], 80)
        self.assertEqual(spec.reservoir.deduplication_key, "canonical SMILES")
        self.assertEqual(
            {item.action_kind for item in spec.reservoir.expansions},
            {"emit_candidate", "configure_generator"},
        )
        self.assertEqual(spec.proposal_search.name, "single_turn")

    def test_antibody_spec_reports_categorical_sequence_space(self) -> None:
        from tasks.antibody.ldm_task import procedure as antibody_procedure

        args = antibody_procedure.parse_args(
            ["--mock", "--antigen", "SMOKE_ANTIGEN", "--device", "cpu"]
        )

        spec = antibody_procedure.describe_ldm_task(args, {"seq_len": 11}, ["SMOKE_ANTIGEN"])

        self.assertEqual(args.device, "cpu")
        self.assertEqual(spec.task, "antibody")
        self.assertEqual(spec.candidate_domain.dimension, 11)
        self.assertEqual(spec.candidate_domain.constraints["alphabet_size"], 20)
        self.assertEqual(spec.reservoir.deduplication_key, "amino-acid sequence")
        self.assertEqual(spec.surrogate.dimension, 11)
        self.assertEqual(spec.objectives[0].direction, "minimize")
        self.assertEqual(spec.proposal_search.name, "single_turn")


if __name__ == "__main__":
    unittest.main()
