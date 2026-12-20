import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/scripts'))
import numpy as np
import pytest
from session_readiness import prequential


def test_future_and_current_session_outcomes_do_not_change_predictions():
    a=np.array([.1,.2,.3,.4]); v=np.full(4,.002); s=np.array([1,2,5,9])
    original,_=prequential(a,v,s,.0001)
    a[2:]=20
    changed,_=prequential(a,v,s,.0001)
    assert np.array_equal(original[:3],changed[:3])
    assert original[0]==0


def test_new_participant_starts_at_prior_not_previous_person():
    first,_=prequential([.2,.3],[.001,.001],[1,2],.001)
    second,_=prequential([-.2],[.001],[1],.001)
    assert first[1]>0 and second[0]==0


def test_session_duplicates_rejected():
    with pytest.raises(ValueError):prequential([.1,.2],[.001,.001],[1,1],.001)
