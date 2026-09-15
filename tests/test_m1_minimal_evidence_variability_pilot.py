import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/scripts"))

from run_m1_minimal_evidence_variability_pilot import (  # noqa: E402
    centered_evidence_noise,
    pareto_flags,
    perturb_effective_evidence,
)


def test_zero_sigma_is_exact_identity():
    base = torch.arange(48, dtype=torch.float32).reshape(3, 4, 4)
    assert torch.equal(base, perturb_effective_evidence(base, 0.0, 123))


def test_nonzero_noise_preserves_each_time_channel_mean():
    base = torch.randn(101, 8, 4)
    changed = perturb_effective_evidence(base, 0.02, 123)
    assert not torch.equal(base, changed)
    assert np.allclose(base.numpy().mean(axis=0), changed.numpy().mean(axis=0), atol=2e-7)
    assert np.allclose(centered_evidence_noise((101, 8, 4), 0.02, 123).mean(axis=0), 0.0, atol=2e-8)


def test_pareto_flags_identify_nondominated_rows():
    frame = pd.DataFrame({"x": [1.0, 2.0, 1.5, 0.5], "y": [1.0, 0.5, 1.5, 2.0]})
    assert pareto_flags(frame, "x", "y").tolist() == [True, True, False, True]
