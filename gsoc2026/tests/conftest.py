"""
conftest.py - pytest configuration for GSoC 2026 SOFIE parser tests.
"""

import os
import sys

TESTS_DIR = os.path.dirname(__file__)
REPO_DIR  = os.path.dirname(TESTS_DIR)

sys.path.insert(0, REPO_DIR)
sys.path.insert(0, os.path.join(REPO_DIR, "exercise4_pytorch_parser"))
sys.path.insert(0, os.path.join(REPO_DIR, "exercise5_keras_parser"))