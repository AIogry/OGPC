"""Compatibility import for frozen historical diagnostics."""
from importlib import import_module
import sys
sys.modules[__name__] = import_module('impls.runtime.artifacts')
