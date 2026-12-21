"""Host-only OpenLambda checks. No optional framework or released weights required."""

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jittor_starvla import openlambda as adapter
from tools import checkout, run_openlambda as runner


class OpenLambdaContracts(unittest.TestCase):
    def test_reject_backend_fallback_even_if_pytest_passes(self):
        args = SimpleNamespace(backend="jittor", source=Path.cwd(), k=None)
        probe = SimpleNamespace(core=SimpleNamespace(backend_fallback_count=lambda: 4))
        evidence = SimpleNamespace(results=lambda *a: dict(full_suite_passed=True, selection_passed=True))
        record = {"fallback_before": 3}
        with patch.dict(sys.modules, {"jittor": probe}), patch("pytest.main", return_value=0), \
                patch.object(adapter, "expected_nodes", return_value={"example"}), \
                patch.object(runner.upstream, "Evidence", return_value=evidence):
            self.assertEqual(runner.run_tests(args, record), 1)
        self.assertEqual(record["fallback_delta"], 1)
        self.assertFalse(record["full_suite_passed"])
        self.assertFalse(record["selection_passed"])

    def test_import_never_activates_a_backend(self):
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                "-c",
                "import sys; from jittor_starvla import openlambda; "
                "assert not set(sys.modules).intersection({'jittor','torch','lambda0','starVLA','transformers'})",
            ],
            cwd=runner.ROOT,
            check=True,
        )

    def test_backend_and_mode_selection(self):
        args = runner.parse_args(["--backend", "jittor", "--checkpoint", "native"])
        self.assertEqual(args.bundle, args.checkpoint / "data_bundle")
        self.assertIsNone(args.k)
        for invalid in (
            ["--input", "sample.npz"],
            ["--steps", "0", "--checkpoint", "model"],
            ["--checkpoint", "model", "-k", "tiny"],
            ["--bundle", "metadata"],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                runner.parse_args(["--backend", "pytorch", *invalid])

    def test_no_mixed_or_skipped_optional_backends(self):
        with patch.object(sys, "version_info", (3, 11)), patch.dict(sys.modules):
            sys.modules.pop("torch", None)
            sys.modules.pop("lambda0", None)
            with patch.object(adapter.metadata, "version", return_value="2.6.0"):
                with self.assertRaisesRegex(RuntimeError, "Native torch"):
                    adapter.check_dependencies("jittor")
            with patch.object(adapter.metadata, "version", side_effect=adapter.metadata.PackageNotFoundError):
                with self.assertRaisesRegex(RuntimeError, "Missing lambda0-vla"):
                    adapter.check_dependencies("jittor")
            with patch.object(adapter.metadata, "version", return_value="0.0.1"):
                with self.assertRaisesRegex(RuntimeError, "Expected lambda0-vla"):
                    adapter.check_dependencies("pytorch")

    def test_failure_is_recorded_and_reports_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "record.json"
            args = ["--backend", "jittor", "--report", str(path)]
            with (
                patch.object(runner, "execute", side_effect=RuntimeError("dependency missing")),
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(runner.main(args), 1)
            record = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(record["exit_code"], 1)
            self.assertIn("dependency missing", record["error"])
            with self.assertRaises(FileExistsError):
                runner.main(args)

    def test_official_suite_and_model_implementation_are_pinned(self):
        source = checkout.location()
        if not (source / adapter.SUITE).is_file():
            self.skipTest("Full db52b2a checkout required")
        adapter.check_files(source, adapter.STAR_FILES)
        nodes = adapter.expected_nodes(source)
        self.assertEqual(len(nodes), 35)
        self.assertEqual(sum("::test_forward_gradients_and_upstream_prediction[" in n for n in nodes), 2)
        self.assertEqual(sum("::test_native_trainer_step_and_artifacts[" in n for n in nodes), 2)
        self.assertEqual(sum("::test_dimension_mismatches_fail_before_model_loading[" in n for n in nodes), 6)

    def test_invalid_source_rejected_before_backend_import(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            target = root / adapter.SUITE
            target.parent.mkdir(parents=True)
            target.write_bytes(b"pass")
            with self.assertRaisesRegex(RuntimeError, "source mismatch"):
                adapter.check_files(root, adapter.STAR_FILES)

    def test_model_uses_explicit_module_and_local_bundle(self):
        captured = []
        policy = type("Lambda0Framework", (), {"__module__": adapter.MODULE, "eval": lambda self: self})()

        def build(config):
            captured.append(config)
            return policy

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            with self.assertRaisesRegex(FileNotFoundError, "training bundle"):
                adapter.build_model(root, root / "data_bundle", 1)
            (root / "train").mkdir()
            (root / "manifest.json").write_text("{}", encoding="utf-8")
            fake = {
                "omegaconf": SimpleNamespace(OmegaConf=SimpleNamespace(create=lambda cfg: cfg)),
                "starVLA.model.framework.base_framework": SimpleNamespace(build_framework=build),
            }
            with patch.dict(sys.modules, fake):
                self.assertIs(adapter.build_model(root, root, 3), policy)
            self.assertEqual(captured[0]["framework"]["module"], adapter.MODULE)
            self.assertEqual(captured[0]["framework"]["lambda0"]["inference_steps"], 3)
            self.assertEqual(captured[0]["datasets"]["vla_data"]["bundle"], str(root))

    def test_model_prediction_calls_the_policy_with_one_normalized_example(self):
        import numpy as np

        def predict_action(items):
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["normalization"], "lambda0_q01_q99")
            self.assertEqual(items[0]["state"].shape, (32,))
            self.assertEqual(len(items[0]["image"]), 2)
            return {"normalized_actions": np.ones((1, 50, 36), dtype=np.float32)}

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "obs.npz"
            np.savez(
                path,
                images=np.zeros((2, 8, 8, 3), dtype=np.uint8),
                state=np.zeros(32, np.float32),
                lang="lift",
                action_space_id=3,
                embodiment_id=7,
                normalization="lambda0_q01_q99",
            )
            model = SimpleNamespace(predict_action=predict_action)
            self.assertEqual(adapter.predict(model, path).shape, (1, 50, 36))


if __name__ == "__main__":
    unittest.main()
