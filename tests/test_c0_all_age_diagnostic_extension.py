import json
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "code/scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from validate_c0_all_age_diagnostic_extension import MANIFEST, validate


def test_c0_all_age_extension_identity_and_contract():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    result = validate()
    assert manifest["parent_model"] == "C0v2_causal_commitment_baseline"
    assert "NOT A SEPARATE PARENT MODEL" in manifest["status"]
    assert result["n_trials"] == 35000
    assert result["n_age_groups"] == 7
    assert result["choice_readout_consistency"] == 1.0
    assert result["n_censored"] == 1
    assert result["shared_decision_time_scale"] == 0.27
    assert result["passed"] is True
