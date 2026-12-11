"""Ensure the repository root is importable during tests (belt-and-braces)."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
