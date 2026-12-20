#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from project_paths import PROJECT_ROOT  # noqa: E402


BASE_DIR = (
    PROJECT_ROOT
    / "artifacts/results/model/diagnostics/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000"
)
OUT_DIR = BASE_DIR / "error_rt_length_decomposition"
GROUP_MAP = {"young_20_29": "young", "older_80_89": "older"}
GROUP_ORDER = ["young", "older"]
GROUP_LABELS = {"young": "Young", "older": "Older"}
FIG_DPI = 600
PALETTE = {
    "correct": "#6C757D",
    "error": "#C44E52",
    "human": "#4472C4",
    "model": "#ED7D31",
}


def ensure_dirs() -> Dict[str, Path]:
    dirs = {
        "root": OUT_DIR,
        "metrics": OUT_DIR / "metrics",
        "figures": OUT_DIR / "figures",
        "figures_publication": OUT_DIR / "figures_publication",
        "summaries": OUT_DIR / "summaries",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def write_markdown(path: Path, lines: Iterable[str]) -> None:
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def safe_mean(values: pd.Series | np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trial = pd.read_csv(BASE_DIR / "fitting/representative_trial_level_predictions.csv")
    readout = pd.read_csv(BASE_DIR / "error_rt_coupling_diagnostic/metrics/readout_state_error_diagnostic.csv")
    params = pd.read_csv(BASE_DIR / "error_rt_coupling_diagnostic/metrics/epoch_or_parameter_sensitivity_summary.csv")

    trial["analysis_group_raw"] = trial["analysis_group"].astype(str)
    trial["analysis_group"] = trial["analysis_group"].map(GROUP_MAP)
    trial["congruency_label"] = trial["congruency"].map({0: "congruent", 1: "incongruent"})
    trial["model_error"] = ~trial["model_correct"].astype(bool)
    trial["human_error"] = ~trial["human_correct"].astype(bool)
    trial["trial_instance"] = trial.groupby(["analysis_group", "row_index"]).cumcount()
    trial["merge_key"] = (
        trial["analysis_group"].astype(str)
        + "|"
        + trial["row_index"].astype(str)
        + "|"
        + trial["trial_instance"].astype(str)
    )

    readout["analysis_group"] = readout["analysis_group"].astype(str)
    readout["trial_instance"] = readout.groupby(["analysis_group", "trial_id"]).cumcount()
    readout["merge_key"] = (
        readout["analysis_group"].astype(str)
        + "|"
        + readout["trial_id"].astype(str)
        + "|"
        + readout["trial_instance"].astype(str)
    )
    merged = trial.merge(
        readout.rename(columns={"rt": "readout_rt"}),
        on=["merge_key", "analysis_group"],
        how="inner",
        suffixes=("", "_readout"),
    )
    if len(merged) != len(trial):
        raise RuntimeError("Trial/readout merge did not preserve all trials.")
    merged["late_readout"] = (
        merged.groupby("analysis_group", group_keys=False)
        .apply(lambda g: g["readout_rt"] >= g["readout_rt"].quantile(0.75))
        .reset_index(level=0, drop=True)
    )
    merged["before_target_recovery"] = (
        merged["target_recovery_time"].isna()
        | (merged["target_recovery_time"].astype(float) > merged["readout_rt"].astype(float))
    )
    return merged, readout, params


def composition_diagnostic(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for group in GROUP_ORDER:
        part = df[df["analysis_group"].eq(group)].copy()
        err = part[part["model_error"]]
        cor = part[~part["model_error"]]
        p_err_incong = float(err["congruency"].mean())
        p_cor_incong = float(cor["congruency"].mean())
        err_rt = safe_mean(err["pred_rt"])
        cor_rt = safe_mean(cor["pred_rt"])
        err_rt_cong = safe_mean(err.loc[err["congruency"].eq(0), "pred_rt"])
        err_rt_incong = safe_mean(err.loc[err["congruency"].eq(1), "pred_rt"])
        cor_rt_cong = safe_mean(cor.loc[cor["congruency"].eq(0), "pred_rt"])
        cor_rt_incong = safe_mean(cor.loc[cor["congruency"].eq(1), "pred_rt"])
        counterfactual_err_rt = (
            p_cor_incong * err_rt_incong + (1.0 - p_cor_incong) * err_rt_cong
            if np.isfinite(err_rt_incong) and np.isfinite(err_rt_cong)
            else float("nan")
        )
        rows.append(
            {
                "analysis_group": group,
                "model_error_rt": err_rt,
                "model_correct_rt": cor_rt,
                "error_minus_correct_rt": err_rt - cor_rt,
                "p_error_incongruent": p_err_incong,
                "p_correct_incongruent": p_cor_incong,
                "error_incongruent_composition_gap": p_err_incong - p_cor_incong,
                "error_rt_congruent": err_rt_cong,
                "error_rt_incongruent": err_rt_incong,
                "correct_rt_congruent": cor_rt_cong,
                "correct_rt_incongruent": cor_rt_incong,
                "counterfactual_error_rt_if_error_used_correct_incongruent_mix": counterfactual_err_rt,
                "composition_explained_rt": err_rt - counterfactual_err_rt if np.isfinite(counterfactual_err_rt) else float("nan"),
                "no_congruent_model_error": not np.isfinite(err_rt_cong),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def readout_diagnostic(df: pd.DataFrame, out_path: Path, logit_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    fit = df.copy()
    fit["model_error_num"] = fit["model_error"].astype(int)
    fit["analysis_group"] = pd.Categorical(fit["analysis_group"], GROUP_ORDER)
    fit["congruency_label"] = pd.Categorical(fit["congruency_label"], ["congruent", "incongruent"])
    for group in GROUP_ORDER:
        part = fit[fit["analysis_group"].eq(group)]
        err = part[part["model_error"]]
        cor = part[~part["model_error"]]
        rows.append(
            {
                "analysis_group": group,
                "error_readout_rt": safe_mean(err["readout_rt"]),
                "correct_readout_rt": safe_mean(cor["readout_rt"]),
                "error_minus_correct_readout_rt": safe_mean(err["readout_rt"]) - safe_mean(cor["readout_rt"]),
                "error_delta_s_at_readout": safe_mean(err["delta_s_at_readout"]),
                "correct_delta_s_at_readout": safe_mean(cor["delta_s_at_readout"]),
                "error_target_recovery_time": safe_mean(err["target_recovery_time"]),
                "correct_target_recovery_time": safe_mean(cor["target_recovery_time"]),
                "error_flanker_dominance_duration": safe_mean(err["flanker_dominance_duration"]),
                "correct_flanker_dominance_duration": safe_mean(cor["flanker_dominance_duration"]),
                "p_error_late_readout": float(err["late_readout"].mean()),
                "p_correct_late_readout": float(cor["late_readout"].mean()),
                "p_error_before_target_recovery": float(err["before_target_recovery"].mean()),
                "p_correct_before_target_recovery": float(cor["before_target_recovery"].mean()),
                "incongruent_error_readout_rt": safe_mean(err.loc[err["congruency"].eq(1), "readout_rt"]),
                "incongruent_correct_readout_rt": safe_mean(cor.loc[cor["congruency"].eq(1), "readout_rt"]),
                "incongruent_error_minus_correct_readout_rt": safe_mean(err.loc[err["congruency"].eq(1), "readout_rt"])
                - safe_mean(cor.loc[cor["congruency"].eq(1), "readout_rt"]),
                "incongruent_error_late_readout": float(err.loc[err["congruency"].eq(1), "late_readout"].mean()),
                "incongruent_correct_late_readout": float(cor.loc[cor["congruency"].eq(1), "late_readout"].mean()),
            }
        )
    diag = pd.DataFrame(rows)
    diag.to_csv(out_path, index=False)

    formula = "model_error_num ~ readout_rt + C(congruency_label) + delta_s_at_readout + flanker_dominance_duration + C(analysis_group)"
    fit_note = "logit"
    try:
        model = smf.logit(formula=formula, data=fit).fit(disp=False, maxiter=200)
        conf = model.conf_int()
        params = model.params
        bse = model.bse
        tvalues = model.tvalues
        pvalues = model.pvalues
        pseudo_r2 = float(model.prsquared)
        aic = float(model.aic)
        nobs = int(model.nobs)
    except Exception:
        fit_note = "glm_binomial_fallback"
        glm_model = smf.glm(formula=formula, data=fit, family=sm.families.Binomial()).fit()
        conf = glm_model.conf_int()
        params = glm_model.params
        bse = glm_model.bse
        tvalues = glm_model.tvalues
        pvalues = glm_model.pvalues
        pseudo_r2 = float("nan")
        aic = float(glm_model.aic)
        nobs = int(glm_model.nobs)
    logit_rows = []
    for term in params.index:
        logit_rows.append(
            {
                "model_scope": "all_trials",
                "term": term,
                "coef": float(params[term]),
                "se": float(bse[term]),
                "z": float(tvalues[term]),
                "p_value": float(pvalues[term]),
                "odds_ratio": float(np.exp(params[term])),
                "ci_low": float(conf.loc[term, 0]),
                "ci_high": float(conf.loc[term, 1]),
                "pseudo_r2": pseudo_r2,
                "aic": aic,
                "nobs": nobs,
                "fit_note": fit_note,
            }
        )
    incong = fit[fit["congruency_label"].eq("incongruent")].copy()
    inc_formula = "model_error_num ~ readout_rt + delta_s_at_readout + flanker_dominance_duration + C(analysis_group)"
    inc_fit_note = "logit"
    try:
        inc_model = smf.logit(formula=inc_formula, data=incong).fit(disp=False, maxiter=200)
        inc_conf = inc_model.conf_int()
        inc_params = inc_model.params
        inc_bse = inc_model.bse
        inc_tvalues = inc_model.tvalues
        inc_pvalues = inc_model.pvalues
        inc_pseudo_r2 = float(inc_model.prsquared)
        inc_aic = float(inc_model.aic)
        inc_nobs = int(inc_model.nobs)
    except Exception:
        inc_fit_note = "glm_binomial_fallback"
        inc_glm = smf.glm(formula=inc_formula, data=incong, family=sm.families.Binomial()).fit()
        inc_conf = inc_glm.conf_int()
        inc_params = inc_glm.params
        inc_bse = inc_glm.bse
        inc_tvalues = inc_glm.tvalues
        inc_pvalues = inc_glm.pvalues
        inc_pseudo_r2 = float("nan")
        inc_aic = float(inc_glm.aic)
        inc_nobs = int(inc_glm.nobs)
    for term in inc_params.index:
        logit_rows.append(
            {
                "model_scope": "incongruent_only",
                "term": term,
                "coef": float(inc_params[term]),
                "se": float(inc_bse[term]),
                "z": float(inc_tvalues[term]),
                "p_value": float(inc_pvalues[term]),
                "odds_ratio": float(np.exp(inc_params[term])),
                "ci_low": float(inc_conf.loc[term, 0]),
                "ci_high": float(inc_conf.loc[term, 1]),
                "pseudo_r2": inc_pseudo_r2,
                "aic": inc_aic,
                "nobs": inc_nobs,
                "fit_note": inc_fit_note,
            }
        )
    logit_df = pd.DataFrame(logit_rows)
    logit_df.to_csv(logit_path, index=False)
    return diag, logit_df


def parameter_family_diagnostic(params: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    out = params[
        [
            "model_name",
            "rank",
            "score_total",
            "score_accuracy",
            "score_caf",
            "score_rt_quantile",
            "t0_mean",
            "t0_sd",
            "evidence_gain",
            "threshold",
            "sustained_k",
            "margin",
            "error_minus_correct_rt",
            "target_recovery_time_error_minus_correct",
            "checkpoint_found",
            "checkpoint_note",
        ]
    ].copy()
    out["parameter_family"] = np.where(
        out["model_name"].eq("R5_combined_best"),
        "combined_best",
        np.where(
            out["model_name"].str.contains("R2"),
            "t0_only_family",
            np.where(
                out["model_name"].str.contains("R3"),
                "group_readout_family",
                np.where(out["model_name"].str.contains("R4"), "noise_family", "baseline_family"),
            ),
        ),
    )
    out.to_csv(out_path, index=False)
    return out


def variance_decomposition(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for group in GROUP_ORDER:
        part = df[df["analysis_group"].eq(group)].copy()
        full = smf.ols(
            "pred_rt ~ model_error + C(congruency_label) + readout_rt + delta_s_at_readout + flanker_dominance_duration",
            data=part,
        ).fit()
        no_comp = smf.ols(
            "pred_rt ~ model_error + readout_rt + delta_s_at_readout + flanker_dominance_duration",
            data=part,
        ).fit()
        no_readout = smf.ols(
            "pred_rt ~ model_error + C(congruency_label)",
            data=part,
        ).fit()
        base = smf.ols("pred_rt ~ model_error", data=part).fit()
        rows.append(
            {
                "analysis_group": group,
                "base_model_error_coef": float(base.params.get("model_error[T.True]", base.params.get("model_error", np.nan))),
                "with_composition_and_readout_model_error_coef": float(full.params.get("model_error[T.True]", full.params.get("model_error", np.nan))),
                "without_composition_model_error_coef": float(no_comp.params.get("model_error[T.True]", no_comp.params.get("model_error", np.nan))),
                "without_readout_model_error_coef": float(no_readout.params.get("model_error[T.True]", no_readout.params.get("model_error", np.nan))),
                "full_r2": float(full.rsquared),
                "no_comp_r2": float(no_comp.rsquared),
                "no_readout_r2": float(no_readout.rsquared),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def apply_apa_style(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(direction="out", length=3, width=0.8, labelsize=10)


def save_figure(fig: plt.Figure, out_base: Path) -> None:
    for ext in [".pdf", ".png", ".svg"]:
        fig.savefig(out_base.with_suffix(ext), dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_component_summary(comp: pd.DataFrame, readout: pd.DataFrame, out_base: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    x = np.arange(len(GROUP_ORDER))

    ax = axes[0]
    vals = comp.set_index("analysis_group").loc[GROUP_ORDER]
    ax.bar(x, vals["error_incongruent_composition_gap"], color="#5DA5DA", width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels([GROUP_LABELS[g] for g in GROUP_ORDER])
    ax.set_title("Incongruent composition gap")
    ax.set_ylabel("P(error is incongruent) - P(correct is incongruent)")
    apply_apa_style(ax)

    ax = axes[1]
    vals2 = readout.set_index("analysis_group").loc[GROUP_ORDER]
    ax.bar(x - 0.18, vals2["error_minus_correct_readout_rt"], width=0.36, color="#B276B2", label="Readout RT gap")
    ax.bar(x + 0.18, vals2["error_flanker_dominance_duration"] - vals2["correct_flanker_dominance_duration"], width=0.36, color="#60BD68", label="Dominance gap")
    ax.set_xticks(x)
    ax.set_xticklabels([GROUP_LABELS[g] for g in GROUP_ORDER])
    ax.set_title("Late-readout signature")
    ax.set_ylabel("Seconds")
    apply_apa_style(ax)
    ax.legend(frameon=False, fontsize=9)

    ax = axes[2]
    ax.bar(params_x := np.arange(len(comp)), comp["composition_explained_rt"], width=0.5, color="#F17CB0")
    ax.set_xticks(params_x)
    ax.set_xticklabels([GROUP_LABELS[g] for g in comp["analysis_group"]])
    ax.set_title("Composition-explained RT")
    ax.set_ylabel("Seconds")
    apply_apa_style(ax)

    fig.suptitle("Why model error RT is longer", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, out_base)


def figure_parameter_family(params: pd.DataFrame, out_base: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    plot_df = params.sort_values("rank")
    ax.bar(plot_df["model_name"], plot_df["error_minus_correct_rt"], color="#4C78A8", width=0.6)
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9)
    ax.set_title("Error-minus-correct RT across existing model families")
    ax.set_ylabel("Error RT - Correct RT (s)")
    ax.tick_params(axis="x", rotation=25)
    apply_apa_style(ax)
    fig.tight_layout()
    save_figure(fig, out_base)


def build_summary(
    comp: pd.DataFrame,
    readout: pd.DataFrame,
    logit_df: pd.DataFrame,
    params: pd.DataFrame,
    decomp: pd.DataFrame,
    out_path: Path,
) -> None:
    comp_idx = comp.set_index("analysis_group")
    readout_idx = readout.set_index("analysis_group")
    decomp_idx = decomp.set_index("analysis_group")
    readout_term = logit_df[(logit_df["model_scope"].eq("all_trials")) & (logit_df["term"].eq("readout_rt"))].iloc[0]
    incong_term = logit_df[(logit_df["model_scope"].eq("all_trials")) & (logit_df["term"].eq("C(congruency_label)[T.incongruent]"))].iloc[0]
    inc_readout_term = logit_df[(logit_df["model_scope"].eq("incongruent_only")) & (logit_df["term"].eq("readout_rt"))].iloc[0]
    best = params.sort_values("rank").iloc[0]
    lines = [
        "# Error RT Length Decomposition",
        "",
        "## Goal",
        "",
        "This diagnostic separates three explanations for longer model error RT: incongruent composition, late readout, and threshold/noise parameter family effects.",
        "",
        "## 1. Incongruent composition",
        "",
    ]
    for group in GROUP_ORDER:
        row = comp_idx.loc[group]
        lines.append(
            f"- {GROUP_LABELS[group]}: model errors are {row['p_error_incongruent']:.3f} incongruent, while model correct trials are {row['p_correct_incongruent']:.3f} incongruent; composition gap = {row['error_incongruent_composition_gap']:.3f}."
        )
        if bool(row["no_congruent_model_error"]):
            lines.append(
                f"- {GROUP_LABELS[group]}: there are no congruent model-error trials, so the longer overall error RT is structurally tied to errors being confined to incongruent trials."
            )
        else:
            lines.append(
                f"- {GROUP_LABELS[group]}: if model errors used the same congruent/incongruent mix as model correct trials, mean error RT would move from {row['model_error_rt']:.3f}s to {row['counterfactual_error_rt_if_error_used_correct_incongruent_mix']:.3f}s; composition explains about {row['composition_explained_rt']:.3f}s."
            )
    lines.extend(
        [
            "",
            "## 2. Late readout",
            "",
            f"- Logistic coefficient for readout RT predicting model error: {readout_term['coef']:.3f} (odds ratio = {readout_term['odds_ratio']:.3f}, p = {readout_term['p_value']:.3g}).",
            f"- Logistic coefficient for incongruent condition: {incong_term['coef']:.3f} (odds ratio = {incong_term['odds_ratio']:.3f}, p = {incong_term['p_value']:.3g}).",
            f"- Within incongruent trials only, readout RT coefficient for model error is {inc_readout_term['coef']:.3f} (odds ratio = {inc_readout_term['odds_ratio']:.3f}, p = {inc_readout_term['p_value']:.3g}).",
        ]
    )
    for group in GROUP_ORDER:
        row = readout_idx.loc[group]
        lines.append(
            f"- {GROUP_LABELS[group]}: error readout RT = {row['error_readout_rt']:.3f}s, correct readout RT = {row['correct_readout_rt']:.3f}s, gap = {row['error_minus_correct_readout_rt']:.3f}s."
        )
        lines.append(
            f"- {GROUP_LABELS[group]}: within incongruent trials, error readout RT = {row['incongruent_error_readout_rt']:.3f}s and correct readout RT = {row['incongruent_correct_readout_rt']:.3f}s, gap = {row['incongruent_error_minus_correct_readout_rt']:.3f}s."
        )
        lines.append(
            f"- {GROUP_LABELS[group]}: late-readout share within incongruent is {row['incongruent_error_late_readout']:.3f} for errors vs {row['incongruent_correct_late_readout']:.3f} for correct trials."
        )
    lines.extend(["", "## 3. Threshold / noise family", ""])
    lines.append(
        f"- Best current model is {best['model_name']} with error-minus-correct RT = {best['error_minus_correct_rt']:.3f}s."
    )
    lines.append(
        f"- Across existing fitted model families, error-minus-correct RT ranges from {params['error_minus_correct_rt'].min():.3f}s to {params['error_minus_correct_rt'].max():.3f}s."
    )
    lines.append(
        f"- Checkpoint note: {best['checkpoint_note']}"
    )
    lines.extend(["", "## 4. Combined interpretation", ""])
    for group in GROUP_ORDER:
        row = decomp_idx.loc[group]
        lines.append(
            f"- {GROUP_LABELS[group]}: raw model-error RT coefficient is {row['base_model_error_coef']:.3f}. After adding congruency and readout variables together it becomes {row['with_composition_and_readout_model_error_coef']:.3f}."
        )
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            "- If the error RT gap shrinks strongly after adding congruency composition, then mixed trial content is a major driver.",
            "- If readout RT is itself a strong predictor of model error and errors show more late readout, then late readout is an additional driver.",
            "- If existing parameter families move the gap only modestly and no trainable checkpoint exists, the remaining issue is more likely readout-choice coupling than undertraining.",
            "",
            "## 中文结论",
            "",
            "更长的 model error RT 不是单一原因。第一，它确实被 ‘错误几乎都落在冲突试次里’ 这件事往上拉了一部分。第二，错误试次本身也更晚被读出，而且更长时间受干扰项主导，所以晚读出也是一个独立来源。第三，现有不同参数家族虽然会让这个差值变动，但没有证据表明只要继续训练就能自然消失，因此更像是读出规则、阈值与噪声共同作用出来的机制问题。",
        ]
    )
    write_markdown(out_path, lines)


def main() -> None:
    dirs = ensure_dirs()
    merged, readout_raw, params = load_data()
    _ = readout_raw

    comp = composition_diagnostic(
        merged, dirs["metrics"] / "error_rt_incongruent_composition_diagnostic.csv"
    )
    readout, logit_df = readout_diagnostic(
        merged,
        dirs["metrics"] / "error_rt_late_readout_diagnostic.csv",
        dirs["metrics"] / "error_rt_late_readout_logistic_model.csv",
    )
    param_diag = parameter_family_diagnostic(
        params, dirs["metrics"] / "error_rt_parameter_family_diagnostic.csv"
    )
    decomp = variance_decomposition(
        merged, dirs["metrics"] / "error_rt_variance_decomposition.csv"
    )

    figure_component_summary(
        comp, readout, dirs["figures_publication"] / "error_rt_length_component_summary"
    )
    figure_parameter_family(
        param_diag, dirs["figures_publication"] / "error_rt_parameter_family_summary"
    )
    build_summary(
        comp,
        readout,
        logit_df,
        param_diag,
        decomp,
        dirs["summaries"] / "error_rt_length_decomposition_summary.md",
    )


if __name__ == "__main__":
    main()
