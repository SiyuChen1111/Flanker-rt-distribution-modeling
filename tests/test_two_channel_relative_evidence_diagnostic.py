import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code' / 'scripts'))
import run_two_channel_relative_evidence_diagnostic as mod

def test_relative_input_is_antisymmetric():
    x = np.array([[1., 0., 0., 0.], [0., 2., 0., 0.]], dtype=np.float32)
    y = mod.two_input(x, 0, 1, 'relative')
    np.testing.assert_allclose(y[:, 0], -y[:, 1])

def test_background_preserves_relative_difference():
    x = np.array([[1., 0., 0., 0.]], dtype=np.float32)
    a = mod.two_input(x, 0, 1, 'relative')
    b = mod.two_input(x, 0, 1, 'relative_background')
    np.testing.assert_allclose(b[:, 0] - b[:, 1], a[:, 0] - a[:, 1])

def test_mode_rejects_unknown_value():
    x = np.zeros((2, 4), dtype=np.float32)
    try:
        mod.two_input(x, 0, 1, 'unknown')
    except ValueError:
        return
    raise AssertionError('unknown mode was accepted')
