"""Offline tests for prepare_sim_weights.py, using tiny in-memory responses."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from hashlib import sha256
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from tools import prepare_sim_weights as sim


META = ["--benchmark", "MetaWorld", "--variant", "la_finetune"]


class Response(io.BytesIO):
    def __init__(self, data, status=200, **headers):
        super().__init__(data)
        self.status = status
        self.headers = headers


class SimWeights(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name).resolve() / "assets" / "mt50-la"
        self.options = META + ["--directory", str(self.dest)]
        self.db = sim.read(sim.ROOT / "models.json")
        self.catalog = sim.read(sim.ROOT / "catalog.json")
        opener = patch.object(sim, "build_opener")
        self.create = opener.start()
        self.addCleanup(opener.stop)
        self.get = self.create.return_value.open
        self.get.side_effect = AssertionError("Unplanned network request")
        sleep = patch.object(sim.time, "sleep")
        sleep.start()
        self.addCleanup(sleep.stop)
        self.data = b"small-test-checkpoint"
        self.item = dict(path="checkpoints/model.pt", size_bytes=len(self.data),
                         sha256=sha256(self.data).hexdigest())
        self.target = self.dest / self.item["path"]
        self.part = sim.staging(self.target, self.item)

    def run_cli(self, args):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            sim.main(args)
        return out.getvalue()

    def tiny(self):
        db = deepcopy(self.db)
        model = db["benches"]["MetaWorld"]["checkpoints"][0]
        model["weights"] = [dict(self.item)]
        model["support_files"] = [dict(path="config.yaml", size_bytes=2, sha256=sha256(b"ok").hexdigest())]
        return db

    def fake_db(self, db):
        return patch.object(sim, "read", side_effect=lambda p: db if p.name == "models.json" else self.catalog)

    def get_test_file(self, *responses, retries=2):
        self.get.side_effect = list(responses)
        sim.download(self.target, self.item, "https://example.invalid/model.pt",
                     self.create.return_value, retries, 20)

    def test_inventory_and_offline_preview(self):
        for key, bench in self.db["benches"].items():
            for entry in bench["checkpoints"]:
                with self.subTest(key=key, variant=entry["variant"]):
                    out = self.run_cli(["--benchmark", key, "--variant", entry["variant"]])
                    self.assertIn(entry["revision"], out)
                    self.assertIn("PREVIEW", out)
                    for f in entry["weights"]:
                        self.assertIn(f["sha256"], out)
        out = self.run_cli(self.options + ["--plan", "MT50", "--endpoint", "https://hf-mirror.com"])
        self.assertIn("4 files", out)
        self.assertIn("checkpoints/steps_60000_pytorch_model.pt", out)
        self.assertIn("https://hf-mirror.com/MINT-SJTU/", out)
        self.assertNotIn("BLOCKED", out)
        self.assertFalse(self.dest.exists())
        self.create.assert_not_called()

    def test_explicit_mode_variant_destination(self):
        for args in ([], META[:2], META+["--verify"], self.options+["--download", "--verify"]):
            with self.assertRaises(SystemExit):
                self.run_cli(args)
        for args in (META[:-1]+["*"], META+["--plan","other"]):
            with self.assertRaises(ValueError):
                self.run_cli(args)
        self.create.assert_not_called()

    def test_unreviewed_and_partial_variants_stay_blocked(self):
        for key, variant in (("Behavior", "qwendual_task1"),
                             ("Behavior", "qwendual_rgp_task6"),
                             ("Robocasa_365", "third_party_atomic_nostate"),
                             ("EvoDexBench", "wan-single"),
                             ("RoboDojo", "vlact_oft")):
            args = ["--benchmark", key, "--variant", variant, "--directory", str(self.dest)]
            self.assertIn("BLOCKED", self.run_cli(args))
            for mode in ("--download", "--verify"):
                with self.assertRaisesRegex(ValueError, "requires review"):
                    self.run_cli(args+[mode])
        self.assertFalse(self.dest.exists())
        self.create.assert_not_called()

    def test_confirmed_policies_and_action_processors(self):
        policies = (
            ("Robocasa_tabletop", "qwen3_oft", 3),
            ("SimplerEnv", "qwen3_oft", 3),
            ("Robotwin", "qwen3_oft", 3),
            ("RoboDojo", "oft", 4),
            ("DOMINO", "vlact_oft", 3),
            ("EvoDexBench", "qwenoft-single", 3),
            ("EvoDexBench", "qwenoft-dual", 3),
            ("calvin", "gr00t_d_d_30000", 3),
            ("VLN-CE", "qwen3vl_navigation", 14),
            ("Behavior", "qwendual_taskall", 3),
            ("Robocasa_365", "qwenpi_seen34_50k", 4),
        )
        for name, variant, count in policies:
            options = ["--benchmark", name, "--variant", variant, "--directory", str(self.dest)]
            for base in (False, True) if name in ("DOMINO", "calvin") else (False,):
                args = options + (["--base", "--assets-only"] if base else [])
                size = 13 if base else count
                with self.subTest(benchmark=name, variant=variant, base=base):
                    with patch.object(sim, "download") as fetch, patch.object(sim, "verify") as verify:
                        output = self.run_cli(args + ["--download"])
                        self.assertNotIn("UNPINNED", output)
                        self.assertEqual(fetch.call_count, size)
                        if base:
                            self.assertIn("-Instruct-Action/resolve/", output)
                            self.assertFalse(any(c.args[1]["path"].endswith(".safetensors")
                                                 for c in fetch.call_args_list))
                        self.create.reset_mock()
                        self.run_cli(args + ["--verify"])
                        self.create.assert_not_called()
                        self.assertEqual(verify.call_count, size)
                        self.assertEqual([c.args[:2] for c in fetch.call_args_list],
                                         [c.args for c in verify.call_args_list])
        self.get.assert_not_called()
        self.assertFalse(self.dest.exists())

    def test_modelscope_50k_uses_pinned_source_and_hf_backbone(self):
        args = ["--benchmark", "Robocasa_365", "--variant", "qwenpi_seen34_50k", "--plan", "target50"]
        url = ("https://www.modelscope.cn/models/"
               "yuxinchen/robocasa365_seen34_QwenPI_v3_h50_20261015_153033_steps50000/"
               "resolve/1acea911d2f46de5adca46675c7458526d2b0d22/")
        output = self.run_cli(args)
        self.assertIn(url, output)
        self.assertIn("150k", output)
        self.assertIn("steps_50000_pytorch_model.pt", output)
        self.assertIn("cacf2b33ea02a3ddd8e500f19322c2ac31ab58170bb34b944c4e0587db38d1fa", output)
        base = self.run_cli(args + ["--base", "--assets-only"])
        self.assertIn("https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/resolve/", base)
        self.assertNotIn("BLOCKED", base)
        self.create.assert_not_called()
        db = deepcopy(self.db)
        model = next(c for c in db["benches"]["Robocasa_365"]["checkpoints"] if c["variant"] == args[3])
        model["weights"] = [dict(self.item)]
        model["support_files"] = [dict(path="config.yaml", size_bytes=2, sha256=sha256(b"ok").hexdigest())]
        args += ["--directory", str(self.dest)]
        with self.fake_db(db):
            self.get.side_effect = [Response(b"ok"), Response(self.data)]
            self.run_cli(args + ["--download"])
            self.assertEqual([c.args[0].full_url for c in self.get.call_args_list],
                             [url + "config.yaml", url + self.item["path"]])
            self.create.reset_mock()
            self.assertIn("VERIFIED 2", self.run_cli(args + ["--verify"]))
            self.create.assert_not_called()
            model["source"] = "unknown"
            with self.assertRaisesRegex(ValueError, "Unknown model provider"):
                self.run_cli(args + ["--download"])
            self.create.assert_not_called()

    def test_backbone_selection_and_unpinned_support_file(self):
        preview = self.run_cli(META + ["--base"])
        self.assertIn("Qwen/Qwen2.5-VL-3B-Instruct", preview)
        self.assertNotIn("steps_60000", preview)
        db = self.tiny()
        db["benches"]["MetaWorld"]["checkpoints"][0]["support_files"][0]["sha256"] = None
        with self.fake_db(db), self.assertRaisesRegex(ValueError, "requires review"):
            self.run_cli(self.options + ["--download"])
        with patch.object(sim, "read", side_effect=[db, self.catalog, {"config.yaml": sha256(b"ok").hexdigest()}]):
            self.assertNotIn("BLOCKED", self.run_cli(META + ["--checksums", "test.json"]))
        for side in ({"checkpoints/model.pt": "f"*64}, {"unknown": "0"*64}):
            with patch.object(sim, "read", side_effect=[db, self.catalog, side]), self.assertRaises(ValueError):
                self.run_cli(META + ["--checksums","test.json"])
        self.create.assert_not_called()

    def test_bad_paths_and_http(self):
        for path in (".", "a/b", "https://example.invalid", "//server/share", str(self.dest / ".." / "other")):
            with self.assertRaises(ValueError):
                self.run_cli(META+["--directory",path,"--download"])
        for name in ("../model","C:/tmp/file","/tmp/x","dir\\file","NUL","abc//xyz","dir/./file"):
            with self.assertRaises(ValueError):
                sim.safe_relative(name)
        for url in ("http://example.invalid", "file:///tmp", "https://a:b@host", "https://host/foo"):
            with self.assertRaises(ValueError):
                self.run_cli(self.options+["--endpoint",url,"--download"])
        with self.assertRaises(ValueError):
            sim.SecureRedirect().redirect_request(Request("https://example.invalid"), None, 302,
                                                 "", {}, "http://example.invalid")
        self.create.assert_not_called()

    def test_existing_link_refused(self):
        self.dest.parent.mkdir()
        external = self.dest.parent / "outside"
        external.mkdir()
        try:
            self.dest.symlink_to(external, target_is_directory=True)
        except OSError:
            if os.name != "nt":
                raise
            # Windows can create directory junctions without symlink privileges.
            import _winapi
            _winapi.CreateJunction(str(external), str(self.dest))
        with self.assertRaisesRegex(ValueError, "linked path"):
            self.run_cli(self.options+["--download"])
        self.assertFalse(list(external.iterdir()))
        self.create.assert_not_called()

    def test_full_workflow_and_offline_verification(self):
        with self.fake_db(self.tiny()):
            self.get.side_effect = [Response(b"ok"), Response(self.data)]
            self.assertIn("VERIFIED 2", self.run_cli(self.options+["--download","--endpoint","https://hf-mirror.com"]))
            self.assertEqual(self.target.read_bytes(), self.data)
            self.assertTrue(self.get.call_args.args[0].full_url.startswith("https://hf-mirror.com/MINT-SJTU/"))
            self.assertFalse(self.part.exists())
            self.create.reset_mock()
            self.assertIn("VERIFIED 2", self.run_cli(self.options+["--verify"]))
            self.target.write_bytes(b"X"*len(self.data))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.run_cli(self.options+["--verify"])
            self.create.assert_not_called()
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.run_cli(self.options+["--download"])
            self.assertEqual(self.target.read_bytes(), b"X"*len(self.data))
            self.get.assert_not_called()

    def test_restart_after_short_body_and_transient_errors(self):
        n = len(self.data)
        rest = Response(self.data[5:],206,**{"Content-Range":f"bytes 5-{n-1}/{n}"})
        self.get_test_file(Response(self.data[:5]), TimeoutError(), rest)
        self.assertEqual(self.get.call_args.args[0].get_header("Range"), "bytes=5-")
        self.assertEqual(self.target.read_bytes(), self.data)

    def test_interruption_and_safe_restart_when_range_ignored(self):
        with self.assertRaises(EOFError):
            self.get_test_file(Response(self.data[:5]), retries=0)
        self.assertEqual(self.part.read_bytes(), self.data[:5])
        self.assertFalse(self.target.exists())
        self.get_test_file(Response(self.data))
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertEqual(self.get.call_args.args[0].get_header("Range"), "bytes=5-")

    def test_bad_responses_never_published(self):
        for response in (Response(b"ok",206,**{"Content-Range":"bytes 1-2/3"}),
                         Response(b"ok",200,**{"Content-Length":"2"}),
                         Response(b"no",206), Response(b"X"*len(self.data))):
            with self.assertRaises(ValueError):
                self.get_test_file(response)
            self.assertFalse(self.target.exists())
        self.assertTrue(self.part.exists())

    def test_hardlinked_partial_untouched(self):
        self.part.parent.mkdir(parents=True)
        outside = self.dest / "original"
        outside.write_bytes(b"keep")
        os.link(outside, self.part)
        with self.assertRaisesRegex(ValueError, "unshared"):
            self.get_test_file(Response(self.data))
        self.assertEqual(outside.read_bytes(), b"keep")
        self.get.assert_not_called()

    def test_non_retryable_and_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            self.run_cli(self.options+["--verify"])
        self.assertFalse(self.dest.exists())
        with self.assertRaises(HTTPError):
            self.get_test_file(HTTPError("https://example.invalid",404,"missing",{},None))
        self.assertEqual(self.get.call_count,1)
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
