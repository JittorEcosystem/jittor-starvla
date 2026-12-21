"""Run the eight pinned UMI acquisition tests offline, with the standard library only."""
import argparse
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path, PureWindowsPath
import sys
from types import FunctionType
import unittest
from unittest.mock import patch

if __package__:
    from . import checkout
else:
    import checkout


SCRIPT = Path("examples/human2robots/UMI4Pretraining/tools/tests/test_umi_pipeline.py")
EXPECTED = 8


def _relative_name(value):
    return value.as_posix() if isinstance(value, PureWindowsPath) else str(value)


@contextmanager
def portable_matches(pipeline):
    """Keep StarVLA's matcher and normalize only its Windows path strings."""
    if os.name != "nt":
        yield
        return
    original = pipeline.matches_exist
    # The pinned function uses str(path.relative_to(base)) followed by
    # startswith("task_001/"). Give only this function its own str binding.
    namespace = dict(original.__globals__, str=_relative_name)
    matcher = FunctionType(original.__code__, namespace, original.__name__,
                           original.__defaults__, original.__closure__)
    with patch.object(pipeline, "matches_exist", matcher):
        yield


def run(source):
    if not __debug__:
        raise RuntimeError("Run without -O or PYTHONOPTIMIZE to preserve upstream assertions")
    script = checkout.validate(source) / SCRIPT
    spec = importlib.util.spec_from_file_location("starvla_umi_pipeline_tests", script)
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "dont_write_bytecode", True):
        spec.loader.exec_module(module)
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(module.PipelineTest)
        if suite.countTestCases() != EXPECTED:
            raise RuntimeError(f"Expected {EXPECTED} pinned UMI pipeline tests, found {suite.countTestCases()}")
        with portable_matches(module.PIPELINE):
            result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    return (result.testsRun == EXPECTED and result.wasSuccessful()
            and not result.skipped and not result.expectedFailures)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, default=checkout.location(),
                        help="Clean StarVLA checkout (STARVLA_DIR or .sources/starVLA)")
    args = parser.parse_args(argv)
    print(f"UMI pipeline | StarVLA {checkout.SHA} | {SCRIPT.as_posix()}")
    if os.name == "nt":
        print("Windows: using forward slashes for relative names inside matches_exist.")
    if not run(args.source.expanduser()):
        return 1
    print(f"UMI pipeline: {EXPECTED}/{EXPECTED} passed (standalone host suite)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
