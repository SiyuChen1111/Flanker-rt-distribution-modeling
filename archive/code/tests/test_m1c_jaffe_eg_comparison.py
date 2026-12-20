"""Statistical safeguards for matched-trial E/G comparisons."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/hvenet"))
import plot_m1c_jaffe_eg_comparison as plots


def sample_frames():
    # Unequal older-bin sizes expose accidental averaging of age-bin means.
    ages = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "70-79", "80-89"]
    rows = []
    for uid, age in enumerate(ages):
        for trial, rt in enumerate([.3, .8, .5, 1.1]):
            rows.append({"user_id": uid, "row_index": trial, "age_group": age,
                         "condition": "congruent" if trial < 2 else "incongruent",
                         "target_label": 0, "flanker_label": 0 if trial < 2 else 1,
                         "human_correct": trial < 3, "human_rt": rt + uid * .1,
                         "crossed": True, "pred_rt": rt + uid * .1})
    base = pd.DataFrame(rows)
    models = []
    for seed in [1, 2]:
        m = base.rename(columns={"condition": "congruency", "target_label": "target",
                                 "flanker_label": "flanker", "pred_rt": "observed_rt_s"}).copy()
        m["seed"] = seed
        m["model"] = "M1-C"
        m["observed_correct"] = m.row_index.lt(3) & ~(m.row_index.eq(1) & (seed == 2))
        m["observed_choice"] = np.where(m.observed_correct, 0, 1)
        models.append(m.drop(columns=["human_correct", "human_rt"]))
    return base, pd.concat(models, ignore_index=True)


def test_censoring_excludes_both_sources_even_if_saved_correctness_is_true():
    base, model = sample_frames()
    key = base.user_id.eq(5) & base.row_index.eq(3)
    base.loc[key, ["crossed", "human_correct"]] = [False, True]
    base.loc[key, "pred_rt"] = 999.
    mkey = model.user_id.eq(5) & model.row_index.eq(3)
    model.loc[mkey, "crossed"] = False
    model.loc[mkey, "observed_rt_s"] = 999.
    model.loc[mkey, "observed_correct"] = True
    model.loc[mkey, "observed_choice"] = 0
    paired, excluded = plots.pair_trials(base, model)
    assert len(excluded) == 1
    assert not (paired.user_id.eq(5) & paired.row_index.eq(3)).any()
    participants, _ = plots.participant_tables(paired)
    person = participants.set_index("user_id").loc[5]
    assert person.human_n_incongruent == person.model_n_incongruent == 1
    assert person.human_correct_mean_rt_s < 2


@pytest.mark.parametrize("fault", ["missing", "duplicate", "metadata", "rt", "choice", "wrong_model"])
def test_pairing_rejects_silent_data_mismatches(fault):
    base, model = sample_frames()
    if fault == "missing":
        model = model.iloc[1:]
    elif fault == "duplicate":
        model = pd.concat([model, model.iloc[[0]]])
    elif fault == "metadata":
        model.loc[0, "age_group"] = "80-89"
    elif fault == "rt":
        model.loc[0, "observed_rt_s"] += .1
    elif fault == "choice":
        model.loc[0, "observed_choice"] = 1
    else:
        model.loc[0, "model"] = "M1-C-Uniform"
    with pytest.raises(ValueError):
        plots.pair_trials(base, model)


def test_mean_correct_rt_averages_seed_means_instead_of_pooling_correct_trials():
    base, model = sample_frames()
    paired, _ = plots.pair_trials(base, model)
    participants, by_seed = plots.participant_tables(paired)
    person = participants.set_index("user_id").loc[0]
    expected = (np.mean([.3, .8, .5]) + np.mean([.3, .5])) / 2
    assert person.model_correct_mean_rt_s == pytest.approx(expected)
    pooled = paired.loc[paired.user_id.eq(0) & paired.observed_correct, "observed_rt_s"].mean()
    assert not np.isclose(expected, pooled)
    assert person.model_accuracy_effect == pytest.approx(.25)
    assert person.human_accuracy_effect == pytest.approx(.5)
    assert len(participants) == 8
    assert len(by_seed) == 16


def test_age_merge_weights_people_and_bootstrap_pairs_sources():
    base, model = sample_frames()
    paired, _ = plots.pair_trials(base, model)
    participants, _ = plots.participant_tables(paired)
    # Exact source identity should produce identical intervals under paired resampling.
    participants["model_correct_mean_rt_s"] = participants.human_correct_mean_rt_s
    summary = plots.age_summary(participants)
    older = participants[participants.age_bin.eq("70-89")]
    row = summary[(summary.age_bin == "70-89") & (summary.source == "Human")].iloc[0]
    assert row.n_participants == 3
    assert row.mean_correct_rt_s == pytest.approx(older.human_correct_mean_rt_s.mean())
    wrong_equal_bin_mean = (older.iloc[:2].human_correct_mean_rt_s.mean()
                           + older.iloc[2].human_correct_mean_rt_s) / 2
    assert not np.isclose(row.mean_correct_rt_s, wrong_equal_bin_mean)
    for metric in ["mean_correct_rt_s", "ci95_low_s", "ci95_high_s"]:
        wide = summary.pivot(index="age_bin", columns="source", values=metric)
        np.testing.assert_array_equal(wide.Human, wide["M1-C"])
    pd.testing.assert_frame_equal(summary, plots.age_summary(participants))
