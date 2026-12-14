#!/usr/bin/env python3
"""Backward-compatibility shim forwarding to `modules.microarch.tests.cal_sensitivity`."""
import os
import runpy
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

if __name__ == "__main__":
    runpy.run_module("modules.microarch.tests.cal_sensitivity", run_name="__main__")
else:
    from modules.microarch.tests.cal_sensitivity import *  # noqa: F401,F403
