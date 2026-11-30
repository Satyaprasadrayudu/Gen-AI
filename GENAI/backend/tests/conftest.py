"""conftest.py — pytest configuration."""

import sys
import os

# Ensure backend/ is in the Python path so imports like `app.ml.cvae` work
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

