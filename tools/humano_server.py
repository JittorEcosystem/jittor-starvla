"""HUMANO's managed model process, started with python -m tools.humano_server."""

import os
import sys

from . import run_sim_benchmark


def main():
    env = os.environ
    # HUMANO owns --policy, --run-dir, --device, --port and --seed.
    run_sim_benchmark.main([
        "HUMANO", "--role", "server", "--backend", env["STARVLA_HUMANO_BACKEND"],
        "--variant", env["STARVLA_HUMANO_VARIANT"], "--source", env["STARVLA_DIR"],
        "--runtime", env["STARVLA_HUMANO_RUNTIME"], "--", *sys.argv[1:],
    ])


if __name__ == "__main__":
    main()
