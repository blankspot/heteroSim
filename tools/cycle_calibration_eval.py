#!/usr/bin/env python3
"""Backward-compatibility shim forwarding to `modules.microarch.tests.cycle_calibration_eval`."""
import os
import runpy
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

if __name__ == "__main__":
    runpy.run_module("modules.microarch.tests.cycle_calibration_eval", run_name="__main__")
else:
    from modules.microarch.tests.cycle_calibration_eval import *  # noqa: F401,F403
