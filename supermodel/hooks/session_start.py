#!/usr/bin/env python3
"""Supermodel managed hook: session_start. Installed root-owned by `sudo supermodel install`."""
import os
import sys

_LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")
if os.path.isdir(_LIB):
    sys.path.insert(0, _LIB)  # the root-owned copy of the supermodel package wins

from supermodel.guards import main_session_start  # noqa: E402

if __name__ == "__main__":
    sys.exit(main_session_start())
