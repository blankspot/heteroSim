#!/usr/bin/env python3
"""Backward-compatibility shim forwarding to `modules.framework_graph.src.adapter`."""
import os
import runpy
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

if __name__ == "__main__":
    runpy.run_module("modules.framework_graph.src.adapter", run_name="__main__")
else:
    from modules.framework_graph.src.adapter import *  # noqa: F401,F403
