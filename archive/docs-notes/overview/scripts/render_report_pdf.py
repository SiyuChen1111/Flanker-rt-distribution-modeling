#!/usr/bin/env python3
from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[2]
OVERVIEW = ROOT / "overview"
FIT_DIR = ROOT / "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/fitting"
SKEW_DIR = ROOT / "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/rt_skewness_diagnostic/metrics"


def esc(text: object) -> str:
    return html.escape("" if text is None else str(text))


def p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(esc(text), style)


def md(text: str, style: ParagraphStyle) -> Paragraph:
    # Minimal inline cleanup for the report copy.
    clean = text.replace("**", "").replace("`", "")
    return Paragraph(esc(clean), style)


def table_from_rows(rows: list[list[object]], widths: list[float] | None = None, font_size: int = 7) -> Table:
    data = [[Paragraph(esc(cell), ParagraphStyle("cell", fontName="Helvetica", fontSize=font_size, leading=font_size + 2)) for cell in row] for row in rows]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E5E7EB")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#111827")),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def bullet_list(items: list[str], style: ParagraphStyle) -> ListFlowable:
    return ListFlowable([ListItem(md(item, style), leftIndent=12) for item in items], bulletType="bullet", leftIndent=16)


def add_image(story: list, path: Path, width: float = 6.6 * inch) -> None:
    if path.exists():
        img = Image(str(path))
        ratio = img.imageHeight / float(img.imageWidth)
        img.drawWidth = width
        img.drawHeight = width * ratio
        story.append(img)
        story.append(Spacer(1, 0.14 * inch))


def build_pdf() -> None:
    styles = getSampleStyleSheet()
    title = ParagraphStyle("Title2", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22, leading=26, spaceAfter=14)
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=15, leading=19, spaceBefore=14, spaceAfter=8, textColor=colors.HexColor("#0F172A"))
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12, leading=15, spaceBefore=10, spaceAfter=5, textColor=colors.HexColor("#1F2937"))
    body = ParagraphStyle("Body2", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.2, leading=13, spaceAfter=6)
    small = ParagraphStyle("Small", parent=body, fontSize=8, leading=10)

    comp = pd.read_csv(FIT_DIR / "representative_model_comparison.csv")
    group = pd.read_csv(FIT_DIR / "representative_model_group_metrics.csv")
    params = pd.read_csv(FIT_DIR / "representative_parameter_estimates.csv")
    skew = pd.read_csv(SKEW_DIR / "rt_skewness_by_group.csv")

    doc = SimpleDocTemplate(
        str(OVERVIEW / "model_overview_report.pdf"),
        pagesize=A4,
        leftMargin=0.62 * inch,
        rightMargin=0.62 * inch,
        topMargin=0.62 * inch,
        bottomMargin=0.62 * inch,
        title="Model Overview Report",
    )
    story: list = []

    story.append(p("Model Overview Report", title))
    story.append(md("Traceable, first-principles overview of the LIM / Flanker RT modeling project. PPT generation was intentionally skipped in this pass.", body))
    story.append(Spacer(1, 0.12 * inch))

    story.append(p("Executive Summary", h1))
    story.append(
        bullet_list(
            [
                "The overview identifies 16 substantive model-version entries: 10 historical mechanism families and 6 directly comparable representative-subset ablations.",
                "The current retained best diagnostic model is V15 / R5_combined_best: group-specific t0_mean+t0_sd plus group-specific Wong-Wang/readout.",
                "R5 improves RT location and quantile fit, but it does not solve the core behavioral generator: right-tail skewness is still too weak and choice/error patterns remain mismatched.",
                "The strongest next step is not another broad search. The accumulator must first pass simplified DDM-like sanity tests.",
            ],
            body,
        )
    )

    story.append(p("Project Objective", h1))
    story.append(md("The model target is P(choice, RT | stimulus, condition, age/subject). Matching mean RT alone is insufficient; the model must explain choices, correct/error RT, congruency effects, fast errors, RT distribution shape, and age differences.", body))

    story.append(p("Four-Layer Diagnosis", h1))
    story.append(
        table_from_rows(
            [
                ["Layer", "Question", "Current diagnosis"],
                ["Evidence representation", "What evidence does the image produce?", "Layer-to-time VGG evidence is useful and should be retained, but evidence direction/scale still needs independent validation."],
                ["Accumulation dynamics", "How does evidence evolve?", "WW dynamics are mechanistically rich, but DDM-like generative capacity is not yet proven."],
                ["Stopping/readout", "When and how does the model decide?", "Time/gap readout and gates improve pieces but can cause CAF or error-pattern failures."],
                ["Execution/non-decision", "How does decision become observed RT?", "t0_mean and t0_sd strongly improve RT location/spread but may be descriptive compensation."],
            ],
            widths=[1.35 * inch, 2.05 * inch, 3.25 * inch],
            font_size=7,
        )
    )

    story.append(p("Unified R0-R5 Benchmark", h1))
    rows = [["Model", "Total", "RT quantile", "CAF", "Accuracy"]]
    for _, r in comp.sort_values("score_total").iterrows():
        rows.append([r["model_name"], f"{r['score_total']:.4f}", f"{r['score_rt_quantile']:.4f}", f"{r['score_caf']:.4f}", f"{r['score_accuracy']:.4f}"])
    story.append(table_from_rows(rows, widths=[2.35 * inch, 0.85 * inch, 0.95 * inch, 0.75 * inch, 0.8 * inch], font_size=7.2))
    add_image(story, OVERVIEW / "figures/unified_benchmark_scores.png", width=6.2 * inch)

    story.append(p("Current Best Model: What Improved and What Did Not", h1))
    best = group[group["model_name"].eq("R5_combined_best")].copy()
    rows = [["Group", "Human acc", "Model acc", "Human mean RT", "Model mean RT", "Human incong err", "Model incong err"]]
    for _, r in best.iterrows():
        rows.append(
            [
                r["analysis_group"],
                f"{r['human_accuracy']:.3f}",
                f"{r['model_accuracy']:.3f}",
                f"{r['human_mean_rt']:.3f}",
                f"{r['model_mean_rt']:.3f}",
                f"{r['human_incongruent_error_rate']:.3f}",
                f"{r['model_incongruent_error_rate']:.3f}",
            ]
        )
    story.append(table_from_rows(rows, widths=[1.15 * inch, 0.75 * inch, 0.75 * inch, 0.95 * inch, 0.95 * inch, 0.95 * inch, 0.95 * inch], font_size=7))
    story.append(md("Important correction: current R5 CSVs show model accuracy lower than human and model incongruent error rates higher than human. Older prose claiming over-high model accuracy is treated as documentation drift.", body))
    add_image(story, OVERVIEW / "figures/r5_mean_rt_and_error_gap.png", width=6.2 * inch)

    story.append(PageBreak())
    story.append(p("RT Shape Failure", h1))
    rows = [["Group", "Source", "Mean RT", "SD", "Skewness", "q10", "q50", "q90"]]
    for _, r in skew.iterrows():
        rows.append([r["analysis_group"], r["source"], f"{r['mean_rt']:.3f}", f"{r['sd_rt']:.3f}", f"{r['fisher_pearson_skewness']:.3f}", f"{r['q10']:.3f}", f"{r['q50']:.3f}", f"{r['q90']:.3f}"])
    story.append(table_from_rows(rows, widths=[0.8 * inch, 0.7 * inch, 0.75 * inch, 0.65 * inch, 0.8 * inch, 0.6 * inch, 0.6 * inch, 0.6 * inch], font_size=7.2))
    story.append(md("R5 is right-skewed, but far less than human data. This is the strongest evidence that the remaining problem is generative, not just a small calibration issue.", body))
    add_image(story, OVERVIEW / "figures/r5_skewness_gap.png", width=5.8 * inch)

    story.append(p("Model Genealogy", h1))
    add_image(story, OVERVIEW / "model_genealogy.png", width=6.7 * inch)

    story.append(p("Version Registry Summary", h1))
    version_items = [
        "V00 Original VAM/LBA: retain as conceptual baseline.",
        "V01 Static VGG->WW: retain as accumulator/readout baseline.",
        "V02 Variational evidence->WW: retain as evidence-uncertainty ablation.",
        "V03 DMC+Var->WW: retain as mechanism evidence, reject as final scale-up path.",
        "V04 Premature readout variants: retain as diagnostic, not main explanation.",
        "V05 Layer-to-time evidence: retain as current evidence backbone.",
        "V06 Time+gap readout-choice uncertainty: retain as candidate mechanism.",
        "V07 WR2 schedule search: retain as controlled comparator.",
        "V08 G2 evidence-gap gate: reject as main, retain as ablation.",
        "V09 Execution variation: diagnostic only until accumulator capacity is verified.",
        "V10-R15 Representative R0-R5: keep as comparable benchmark and ablation ladder.",
    ]
    story.append(bullet_list(version_items, small))

    story.append(p("Recommended Next Experiments", h1))
    story.append(
        table_from_rows(
            [
                ["Test", "Purpose", "Success criterion"],
                ["Accumulator sanity test", "Remove VGG/WR2/gate/t0 variation and test constant evidence + Gaussian noise.", "Drift, boundary, and noise produce monotonic DDM-like effects and right-skewed first-passage RT."],
                ["Fit synthetic DDM data", "Check whether the model can recover known DDM manipulations.", "Correct rank recovery for drift/boundary/t0/noise and acceptable quantile RMSE."],
                ["Module ablation", "Localize whether failure is evidence, accumulator, stopping, or execution.", "Each module improves its target metric without breaking CAF/error gates."],
            ],
            widths=[1.35 * inch, 2.75 * inch, 2.55 * inch],
            font_size=7.1,
        )
    )

    story.append(p("Reproducibility", h1))
    story.append(md("The full traceable registry is in overview/model_registry.xlsx. The complete Markdown report remains in overview/model_overview_report.md. This PDF is a print-friendly rendering with wide registry tables summarized rather than squeezed into unreadable pages.", body))

    doc.build(story)


if __name__ == "__main__":
    build_pdf()
