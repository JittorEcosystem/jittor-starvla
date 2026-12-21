"""Regression checks for the difference between selecting tests and executing them."""
from copy import deepcopy
import os
import subprocess
import sys
import unittest

from tools import review_evidence as audit, run_upstream_tests as runner


class EvidenceAudit(unittest.TestCase):
    def setUp(self):
        index = runner.inventory.check()
        self.suites = runner.suite_files(index)
        node = next(n for record in index['entries'] for n in record.get('nodes', [])
                    if n.startswith('tests/test_model_tools.py::'))
        lock = audit.support.pins(audit.support.read(runner.ROOT / 'compatibility.json'))
        self.record = {
            'backend': 'jittor', 'source_verified': True, 'phase': 'pytest',
            'exit_code': 0, 'pytest_exit_code': 0, 'device': 'cpu', 'requested_device': 'cpu',
            'hardware': 'Test CPU', 'entry_point': 'jittor_starvla:register',
            'jittor_var_verified': True, 'native_tensor_verified': False,
            'torch_file': '/src/jittor/compat/shim/resources/torch/__init__.py',
            'adapter_sha256': runner.adapter_hash(), 'source_commit': runner.inventory.COMMIT,
            'jittor_commit': lock['framework_source']['commit'], 'compat_commit': lock['framework_source']['compat_commit'],
            'fallback_before': 0, 'fallback_after': 0, 'fallback_delta': 0,
            'suite': 'all', 'filter': 'selector', 'collection_errors': [],
            'expected': index['counts']['test_cases'], 'selection_size': index['counts']['test_cases'],
            'collected': [node], 'selection_passed': True, 'full_suite_passed': False,
            'passed': 1, 'reports': [
                {'nodeid': node, 'phase': phase, 'outcome': 'passed'} for phase in ('setup', 'call', 'teardown')
            ],
        }

    def test_only_a_candidate_and_only_the_selected_scope(self):
        row = audit.candidate(self.record, 'Test CPU', '1' * 64)
        self.assertEqual(row['status'], 'partial')
        self.assertFalse(row['reviewed'])

    def test_no_promotion_from_incomplete_or_stale_reports(self):
        for key, value in (
            ('device', 'cuda'), ('hardware', 'Other'), ('adapter_sha256', 'a' * 64),
            ('torch_file', 'torch/__init__.py'), ('native_tensor_verified', True),
            ('jittor_var_verified', False), ('fallback_after', 1), ('fallback_delta', 1),
            ('collected', ['unrelated']), ('reports', self.record['reports'][:2]),
            ('collection_errors', ['failed']), ('filter', None), ('full_suite_passed', True)
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.candidate(dict(self.record, **{key: value}), 'Test CPU', '1' * 64)
        changed = deepcopy(self.record)
        changed['reports'][1]['outcome'] = 'xfail'
        with self.assertRaises(ValueError):
            audit.candidate(changed, 'Test CPU', '1' * 64)

    def test_launch_environment_is_private(self):
        # Do not let an externally selected checkpoint break the official missing-file case.
        code = """from tools import run_upstream_tests as r
import os,sys
from pathlib import Path
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    (root / 'starVLA').mkdir()
    (root / 'starVLA' / '__init__.py').touch()
    cwd = Path.cwd()
    try:
        r.prepare(root)
        assert not any(key in os.environ for key in ('CKPT', 'ROBOSCOPE_BIN', 'TASK_SUITE_NAME'))
        assert os.environ['STARVLA_DIR'] == str(root)
    finally:
        os.chdir(cwd)
"""
        subprocess.run([sys.executable, '-B', '-c', code], cwd=runner.ROOT, check=True,
                       env=dict(os.environ, CKPT='/preselected.pt', ROBOSCOPE_BIN='other', TASK_SUITE_NAME='other'))
