#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.platypus import Image as RLImage
from reportlab.platypus import LongTable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, TableStyle


ROOT = Path(__file__).resolve().parents[2]
OVERVIEW = ROOT / "overview"
FIT_DIR = ROOT / "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/fitting"
SKEW_DIR = ROOT / "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/rt_skewness_diagnostic/metrics"

DOCX = OVERVIEW / "model_version_review.docx"
MD = OVERVIEW / "model_version_review.md"
PDF = OVERVIEW / "model_version_review.pdf"


BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 77, 120)
GRAY = RGBColor(90, 90, 90)
BODY_FONT = "Arial Unicode MS"
PDF_FONT_PATHS = [
    Path("/Library/Fonts/Arial Unicode.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
]
R5_FIGURE_DIR = ROOT / "artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/best_model_R5_combined_best"
R5_RESULTS_DIR = R5_FIGURE_DIR / "results"
R5_EMBED_DIR = OVERVIEW / "figures/r5_embedded"
R5_CONTACT_SHEET = R5_EMBED_DIR / "r5_results_contact_sheet.png"
R5_CAF_CRF_FIGURE = R5_EMBED_DIR / "r5_caf_crf_corrected.png"
R5_CAF_CRF_SVG = R5_EMBED_DIR / "r5_caf_crf_corrected.svg"
R5_FIGURES = [
    {
        "title": "R5 CAF + CRF 校正版",
        "path": R5_CAF_CRF_SVG,
        "caption": "CAF 现在画的是各 RT 分箱上的正确率；CRF 画的是 incongruent trials 中 target、flanker、other 反应键比例随 RT 分箱的变化。",
    },
    {
        "title": "R5 RT 分布：人类 vs 模型",
        "path": R5_FIGURE_DIR / "figures/representative_rt_distribution_kde_human_vs_model.png",
        "caption": "关键问题是 RT 形状：模型有右偏，但慢反应尾部仍不像人类那样强。",
    },
    {
        "title": "R5 RT 分位数对比",
        "path": R5_FIGURE_DIR / "figures/representative_rt_quantile_profile_human_vs_model.png",
        "caption": "分位数显示 R5 比早期版本更接近人类，但这主要说明描述性拟合变好，不等于生成机制已经成立。",
    },
    {
        "title": "R5 正确/错误 RT 与年龄组对比",
        "path": R5_FIGURE_DIR / "figures_publication/representative_mean_rt_error_correct_by_age_human_model.png",
        "caption": "这张图暴露 choice/error 关系仍不稳：正确和错误反应的快慢关系、年龄组差异还不是一个清楚的机制解释。",
    },
]


def apply_font(run, size: float | None = None) -> None:
    run.font.name = BODY_FONT
    run._element.rPr.rFonts.set(qn("w:ascii"), BODY_FONT)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), BODY_FONT)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    if size is not None:
        run.font.size = Pt(size)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_text(cell, text: object, bold: bool = False, size: float = 8.5) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run("" if text is None else str(text))
    apply_font(run, size)
    run.bold = bold
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_table(doc: Document, rows: list[list[object]], widths: list[float], font_size: float = 8.5) -> None:
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = False
    for row_idx, row in enumerate(rows):
        for col_idx, value in enumerate(row):
            cell = table.cell(row_idx, col_idx)
            cell.width = Inches(widths[col_idx])
            set_cell_text(cell, value, bold=(row_idx == 0), size=font_size)
            if row_idx == 0:
                set_cell_shading(cell, "F2F4F7")
    doc.add_paragraph()


def add_heading(doc: Document, text: str, level: int) -> None:
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        apply_font(run)
        run.font.color.rgb = BLUE if level <= 2 else DARK_BLUE


def add_para(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.1
    if bold_prefix and text.startswith(bold_prefix):
        r1 = p.add_run(bold_prefix)
        r1.bold = True
        r2 = p.add_run(text[len(bold_prefix):])
        runs = [r1, r2]
    else:
        runs = [p.add_run(text)]
    for run in runs:
        apply_font(run, 11)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        run = p.add_run(item)
        apply_font(run, 10.5)


def add_docx_image(doc: Document, path: Path, width: float = 6.3) -> None:
    if path.exists():
        doc.add_picture(str(path), width=Inches(width))
        doc.add_paragraph()


def embedded_r5_path(fig: dict[str, object]) -> Path:
    source = Path(fig["path"])
    return R5_EMBED_DIR / source.name


def assign_rt_bins(frame: pd.DataFrame, rt_col: str, n_bins: int = 5) -> pd.Series:
    bins = pd.Series(index=frame.index, dtype="Int64")
    for _, sub in frame.groupby("analysis_group", sort=False):
        ranks = sub[rt_col].rank(method="first")
        bins.loc[sub.index] = pd.qcut(ranks, q=n_bins, labels=False, duplicates="drop").astype(int) + 1
    return bins.astype(int)


def response_type(response: object, target: object, flanker: object) -> str:
    if response == target:
        return "target"
    if response == flanker:
        return "flanker"
    return "other"


def caf_crf_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    trial_path = R5_RESULTS_DIR / "best_model_mechanism_trial_level.csv"
    if not trial_path.exists():
        return pd.DataFrame(), pd.DataFrame()
    raw = pd.read_csv(trial_path)
    sources = [
        ("Human", "human_rt", "human_correct", "human_response"),
        ("Model", "model_rt", "model_correct", "model_response"),
    ]

    caf_parts = []
    crf_parts = []
    for label, rt_col, correct_col, response_col in sources:
        part = raw[["analysis_group", "congruency", "target_label", "flanker_label", rt_col, correct_col, response_col]].copy()
        part = part.dropna(subset=[rt_col, correct_col, response_col])
        part["source"] = label
        part["rt_bin"] = assign_rt_bins(part, rt_col)
        caf_parts.append(
            part.groupby(["analysis_group", "source", "rt_bin"], as_index=False)
            .agg(accuracy=(correct_col, "mean"), mean_rt=(rt_col, "mean"), n=(correct_col, "size"))
        )

        incong = part[part["congruency"].eq(1)].copy()
        incong["response_type"] = [
            response_type(resp, target, flanker)
            for resp, target, flanker in zip(incong[response_col], incong["target_label"], incong["flanker_label"])
        ]
        counts = (
            incong.groupby(["analysis_group", "source", "rt_bin", "response_type"], as_index=False)
            .size()
            .rename(columns={"size": "n"})
        )
        totals = counts.groupby(["analysis_group", "source", "rt_bin"])["n"].transform("sum")
        counts["proportion"] = counts["n"] / totals
        crf_parts.append(counts)

    caf = pd.concat(caf_parts, ignore_index=True)
    crf = pd.concat(crf_parts, ignore_index=True)
    return caf, crf


def write_caf_crf_svg(caf: pd.DataFrame, crf: pd.DataFrame) -> None:
    if caf.empty or crf.empty:
        return

    width, height = 1080, 700
    panels = {
        ("older_80_89", "caf"): (95, 120, 330, 205),
        ("older_80_89", "crf"): (540, 120, 330, 205),
        ("young_20_29", "caf"): (95, 405, 330, 205),
        ("young_20_29", "crf"): (540, 405, 330, 205),
    }
    group_labels = {"young_20_29": "Young 20-29", "older_80_89": "Older 80-89"}
    caf_source_colors = {"Human": "#222222", "Model": "#D55E00"}
    response_colors = {"target": "#0072B2", "flanker": "#D55E00", "other": "#666666"}

    def sx(x0: int, w: int, bin_id: float) -> float:
        return x0 + (bin_id - 1) / 4 * w

    def sy(y0: int, h: int, value: float, ymin: float = 0.0, ymax: float = 1.0) -> float:
        return y0 + h - (value - ymin) / (ymax - ymin) * h

    def line_points(rows: pd.DataFrame, x0: int, y0: int, w: int, h: int, ycol: str) -> str:
        pts = []
        for _, row in rows.sort_values("rt_bin").iterrows():
            pts.append(f"{sx(x0, w, row['rt_bin']):.1f},{sy(y0, h, row[ycol]):.1f}")
        return " ".join(pts)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="42" y="40" font-family="Arial, sans-serif" font-size="22" font-weight="700">R5 Conditional Accuracy and Response Functions</text>',
        '<text x="42" y="64" font-family="Arial, sans-serif" font-size="13" fill="#333">CAF: accuracy by RT quantile. CRF: response-key proportions within incongruent trials.</text>',
    ]

    for (group, kind), (x0, y0, w, h) in panels.items():
        title = f"{group_labels.get(group, group)}: {'CAF' if kind == 'caf' else 'CRF, incongruent only'}"
        parts.append(f'<text x="{x0}" y="{y0 - 18}" font-family="Arial, sans-serif" font-size="15" font-weight="700">{title}</text>')
        for frac in [0, 0.25, 0.5, 0.75, 1.0]:
            y = sy(y0, h, frac)
            parts.append(f'<text x="{x0 - 34}" y="{y + 4:.1f}" font-family="Arial, sans-serif" font-size="11" fill="#555">{frac:.2g}</text>')
        parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + h}" stroke="#222" stroke-width="1.2"/>')
        parts.append(f'<line x1="{x0}" y1="{y0 + h}" x2="{x0 + w}" y2="{y0 + h}" stroke="#222" stroke-width="1.2"/>')
        for bin_id in [1, 2, 3, 4, 5]:
            x = sx(x0, w, bin_id)
            parts.append(f'<text x="{x - 4:.1f}" y="{y0 + h + 20}" font-family="Arial, sans-serif" font-size="11">{bin_id}</text>')
        parts.append(f'<text x="{x0 + w / 2 - 38:.1f}" y="{y0 + h + 40}" font-family="Arial, sans-serif" font-size="11">RT quantile bin</text>')
        y_label = "Accuracy" if kind == "caf" else "Response proportion"
        parts.append(
            f'<text x="{x0 - 62}" y="{y0 + h / 2:.1f}" font-family="Arial, sans-serif" font-size="11" '
            f'text-anchor="middle" transform="rotate(-90 {x0 - 62} {y0 + h / 2:.1f})">{y_label}</text>'
        )

        if kind == "caf":
            g = caf[caf["analysis_group"].eq(group)]
            for source in ["Human", "Model"]:
                rows = g[g["source"].eq(source)]
                dash = "" if source == "Human" else ' stroke-dasharray="7 5"'
                color = caf_source_colors[source]
                parts.append(f'<polyline points="{line_points(rows, x0, y0, w, h, "accuracy")}" fill="none" stroke="{color}" stroke-width="3"{dash}/>')
                for _, row in rows.iterrows():
                    x = sx(x0, w, row["rt_bin"])
                    y = sy(y0, h, row["accuracy"])
                    if source == "Human":
                        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="white" stroke="{color}" stroke-width="2.5"/>')
                    else:
                        parts.append(f'<rect x="{x - 4.2:.1f}" y="{y - 4.2:.1f}" width="8.4" height="8.4" fill="{color}"/>')
        else:
            g = crf[crf["analysis_group"].eq(group)]
            for source in ["Human", "Model"]:
                for resp in ["target", "flanker", "other"]:
                    rows = g[g["source"].eq(source) & g["response_type"].eq(resp)]
                    if rows.empty:
                        continue
                    dash = "" if source == "Human" else ' stroke-dasharray="7 5"'
                    parts.append(f'<polyline points="{line_points(rows, x0, y0, w, h, "proportion")}" fill="none" stroke="{response_colors[resp]}" stroke-width="2.2"{dash}/>')
                    for _, row in rows.iterrows():
                        x = sx(x0, w, row["rt_bin"])
                        y = sy(y0, h, row["proportion"])
                        color = response_colors[resp]
                        if source == "Human":
                            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="white" stroke="{color}" stroke-width="2.2"/>')
                        else:
                            parts.append(f'<rect x="{x - 3.8:.1f}" y="{y - 3.8:.1f}" width="7.6" height="7.6" fill="{color}"/>')

    legend_x, legend_y = 900, 145
    legend_items = [
        ("Human", "#111111", "human"),
        ("Model", "#111111", "model"),
        ("target", response_colors["target"], "color"),
        ("flanker", response_colors["flanker"], "color"),
        ("other", response_colors["other"], "color"),
    ]
    for idx, (label, color, style) in enumerate(legend_items):
        y = legend_y + idx * 22
        dash = ' stroke-dasharray="7 5"' if style == "model" else ""
        parts.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 26}" y2="{y}" stroke="{color}" stroke-width="3"{dash}/>')
        if style == "human":
            parts.append(f'<circle cx="{legend_x + 13}" cy="{y}" r="4" fill="white" stroke="{color}" stroke-width="2"/>')
        elif style == "model":
            parts.append(f'<rect x="{legend_x + 9}" y="{y - 4}" width="8" height="8" fill="{color}"/>')
        parts.append(f'<text x="{legend_x + 34}" y="{y + 4}" font-family="Arial, sans-serif" font-size="12">{label}</text>')

    parts.append("</svg>")
    R5_CAF_CRF_SVG.write_text("\n".join(parts), encoding="utf-8")


def caf_crf_drawing(width: float = 500, height: float = 345) -> Drawing | None:
    caf, crf = caf_crf_data()
    if caf.empty or crf.empty:
        return None

    drawing = Drawing(width, height)
    drawing.add(Rect(0, 0, width, height, fillColor=colors.white, strokeColor=None))
    drawing.add(String(6, height - 16, "R5 Conditional Accuracy and Response Functions", fontName="Helvetica-Bold", fontSize=11, fillColor=colors.HexColor("#111111")))
    drawing.add(String(6, height - 31, "CAF: accuracy by RT quantile. CRF: response-key proportions within incongruent trials.", fontName="Helvetica", fontSize=7.5, fillColor=colors.HexColor("#333333")))

    group_labels = {
        "young_20_29": "Young 20-29",
        "older_80_89": "Older 80-89",
    }
    panels = {
        ("older_80_89", "caf"): (36, 188, 172, 105),
        ("older_80_89", "crf"): (278, 188, 172, 105),
        ("young_20_29", "caf"): (36, 48, 172, 105),
        ("young_20_29", "crf"): (278, 48, 172, 105),
    }
    caf_source_colors = {"Human": colors.HexColor("#222222"), "Model": colors.HexColor("#D55E00")}
    response_colors = {"target": colors.HexColor("#0072B2"), "flanker": colors.HexColor("#D55E00"), "other": colors.HexColor("#666666")}

    def sx(x0: float, w: float, bin_id: float) -> float:
        return x0 + (bin_id - 1) / 4 * w

    def sy(y0: float, h: float, value: float) -> float:
        return y0 + value * h

    def add_series(
        rows: pd.DataFrame,
        x0: float,
        y0: float,
        w: float,
        h: float,
        ycol: str,
        color,
        source: str,
        radius: float = 2.3,
    ) -> None:
        rows = rows.sort_values("rt_bin")
        points = [(sx(x0, w, row["rt_bin"]), sy(y0, h, row[ycol])) for _, row in rows.iterrows()]
        for (x1, y1), (x2, y2) in zip(points[:-1], points[1:]):
            drawing.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=1.35, strokeDashArray=[4, 3] if source == "Model" else None))
        for x, y in points:
            if source == "Human":
                drawing.add(Circle(x, y, radius, fillColor=colors.white, strokeColor=color, strokeWidth=1.15))
            else:
                drawing.add(Rect(x - radius, y - radius, radius * 2, radius * 2, fillColor=color, strokeColor=color))

    for (group, kind), (x0, y0, w, h) in panels.items():
        drawing.add(String(x0, y0 + h + 10, f"{group_labels.get(group, group)}: {'CAF' if kind == 'caf' else 'CRF, incongruent'}", fontName="Helvetica-Bold", fontSize=8.5))
        for frac in [0, 0.25, 0.5, 0.75, 1.0]:
            y = sy(y0, h, frac)
            drawing.add(String(x0 - 22, y - 3, f"{frac:.2g}", fontName="Helvetica", fontSize=6.5, fillColor=colors.HexColor("#555555")))
        drawing.add(Line(x0, y0, x0, y0 + h, strokeColor=colors.black, strokeWidth=0.8))
        drawing.add(Line(x0, y0, x0 + w, y0, strokeColor=colors.black, strokeWidth=0.8))
        for bin_id in [1, 2, 3, 4, 5]:
            drawing.add(String(sx(x0, w, bin_id) - 2, y0 - 11, str(bin_id), fontName="Helvetica", fontSize=6.5))

        if kind == "caf":
            g = caf[caf["analysis_group"].eq(group)]
            for source in ["Human", "Model"]:
                add_series(g[g["source"].eq(source)], x0, y0, w, h, "accuracy", caf_source_colors[source], source)
        else:
            g = crf[crf["analysis_group"].eq(group)]
            for source in ["Human", "Model"]:
                for resp in ["target", "flanker", "other"]:
                    rows = g[g["source"].eq(source) & g["response_type"].eq(resp)]
                    if not rows.empty:
                        add_series(rows, x0, y0, w, h, "proportion", response_colors[resp], source, radius=1.8)

    legend_x, legend_y = 455, 264
    legend_items = [("Human", colors.black, "human"), ("Model", colors.black, "model"), ("target", response_colors["target"], "color"), ("flanker", response_colors["flanker"], "color"), ("other", response_colors["other"], "color")]
    for idx, (label, color, style) in enumerate(legend_items):
        y = legend_y - idx * 13
        drawing.add(Line(legend_x, y, legend_x + 16, y, strokeColor=color, strokeWidth=1.2, strokeDashArray=[4, 3] if style == "model" else None))
        if style == "human":
            drawing.add(Circle(legend_x + 8, y, 1.8, fillColor=colors.white, strokeColor=color, strokeWidth=0.9))
        elif style == "model":
            drawing.add(Rect(legend_x + 6.2, y - 1.8, 3.6, 3.6, fillColor=color, strokeColor=color))
        drawing.add(String(legend_x + 20, y - 3, label, fontName="Helvetica", fontSize=6.7))

    return drawing


def prepare_caf_crf_figure() -> None:
    R5_EMBED_DIR.mkdir(parents=True, exist_ok=True)
    caf, crf = caf_crf_data()
    write_caf_crf_svg(caf, crf)


def prepare_r5_embedded_figures() -> None:
    R5_EMBED_DIR.mkdir(parents=True, exist_ok=True)
    prepare_caf_crf_figure()
    thumbnails = []
    for fig in R5_FIGURES:
        source = Path(fig["path"])
        target = embedded_r5_path(fig)
        if not source.exists() or source.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        with Image.open(source) as im:
            im = im.convert("RGB")
            im.thumbnail((1800, 1400), Image.Resampling.LANCZOS)
            im.save(target, format="PNG", optimize=True)
            thumbnails.append((target, im.copy()))

    if not thumbnails:
        return

    cell_w, cell_h = 1100, 900
    pad = 36
    label_h = 0
    sheet = Image.new("RGB", (cell_w * 2 + pad * 3, (cell_h + label_h) * 2 + pad * 3), "white")
    selected = thumbnails[:4]
    for idx, (_target, im) in enumerate(selected):
        im.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
        row, col = divmod(idx, 2)
        if len(selected) == 3 and idx == 2:
            x0 = (sheet.width - im.width) // 2
        else:
            x0 = pad + col * (cell_w + pad) + (cell_w - im.width) // 2
        y0 = pad + row * (cell_h + label_h + pad) + (cell_h - im.height) // 2
        sheet.paste(im, (x0, y0))
    sheet.save(R5_CONTACT_SHEET, format="PNG", optimize=True)


def version_cards() -> list[dict[str, object]]:
    return [
        {
            "id": "V00",
            "name": "Original VAM: CNN -> LBA/ELBO",
            "family": "历史基础模型",
            "architecture": "图像进入 CNN，CNN 输出每个反应方向的 drift rate；LBA 用边界、起点范围、t0 和漂移噪声生成 choice 与 RT；训练目标是 ELBO。",
            "problem": "需要一个能同时解释选择和反应时的原始认知模型，而不是只做图像分类。",
            "result": "提供了项目最早的概率建模框架和 LBA 参考实现。",
            "limitations": "后续 Flanker fast-error 和时间化冲突机制不容易直接从这个路径展开。",
            "verdict": "保留为概念和复现基线。",
            "evidence": "code/vam/vam/models.py; code/vam/vam/lba.py; docs/project/REPRODUCE_VAM.md",
        },
        {
            "id": "V01",
            "name": "Static VGG -> Wong-Wang baseline",
            "family": "WW 决策主干",
            "architecture": "VGG 输出四方向证据；证据经 softplus/relu 变换后进入四群体 Wong-Wang 竞争网络；通过 threshold crossing 与 soft-index readout 读出 RT 和 choice。",
            "problem": "原始 CNN/LBA 不够突出神经竞争动力学，需要一个可解释的 recurrent decision layer。",
            "result": "早期 B3 配置能接近人类 RT 均值和若干分位数。",
            "limitations": "模型几乎不自然犯错；error RT 方向错误，fast-error 机制不足。",
            "verdict": "保留为 accumulator/readout baseline。",
            "evidence": "code/scripts/vgg_wongwang_lim.py; docs/architecture/best_model_architecture_and_results.md",
        },
        {
            "id": "V02",
            "name": "Variational evidence -> Wong-Wang",
            "family": "证据不确定性",
            "architecture": "Stage-1 输出随时间采样的 variational evidence；证据序列重采样到 WW 时间网格；WW noise 和 threshold 共同影响 crossing。",
            "problem": "静态证据缺少 trial-to-trial variability，GRU 类 accumulator 又容易丢失证据信息。",
            "result": "提高了证据保留能力，并能产生一定右偏 RT。",
            "limitations": "系统扫参显示 symmetric noise 的 error-correct ΔRT 很难稳定变成负值。",
            "verdict": "保留为 evidence uncertainty ablation，不作为单独主解释。",
            "evidence": "artifacts/results/rt_model_variational_ww_synthesis/var_ww_mechanism_memo.md",
        },
        {
            "id": "V03",
            "name": "DMC + variational evidence -> Wong-Wang",
            "family": "早期干扰捕获",
            "architecture": "在 variational evidence 基础上加入 DMC-like early flanker capture，让早期证据偏向 flanker，后期逐步转向 target recovery。",
            "problem": "纯噪声不能解释 fast errors，需要方向性的早期错误证据。",
            "result": "smoke run 中出现右偏和负的 error-correct RT，说明方向性冲突机制有价值。",
            "limitations": "RT scale hard gates 未通过，不能直接扩展为主模型。",
            "verdict": "保留为机制证据，拒绝作为最终模型。",
            "evidence": "artifacts/results/rt_model_dmc_var_ww/summary_smoke.md",
        },
        {
            "id": "V04",
            "name": "Premature readout / time-gap stopping variants",
            "family": "停止规则",
            "architecture": "测试 time-only、gap-only、time+gap、urgency、stochastic readout 等规则，让模型在证据尚未充分分离时提前承诺。",
            "problem": "WW attractor 太稳定，晚期状态过度确定，难以产生早期错误。",
            "result": "部分候选改善 fast-error 或局部 RT 指标。",
            "limitations": "最佳 readout 候选仍出现 CAF failed 或 excessive conflict errors。",
            "verdict": "保留为诊断，不作为主解释。",
            "evidence": "artifacts/results/premature_readout_evidence_schedule_optimization/summaries/00_overall_summary.md",
        },
        {
            "id": "V05",
            "name": "Natural layer-to-time evidence",
            "family": "当前证据主干",
            "architecture": "把 VGG conv3、conv4、conv5、pooled、final evidence 映射到不同时间段，形成自然的 layer-to-time evidence sequence。",
            "problem": "单一 final logits 无法自然表达早期 flanker 与后期 target 的时间差。",
            "result": "支撑了代表性极端年龄组分析、target recovery、WW trajectory 等机制诊断。",
            "limitations": "证据时间化本身没有解决 choice/error 与 RT right-tail 问题。",
            "verdict": "保留为当前 evidence backbone，但需要独立验证 evidence 的方向和尺度。",
            "evidence": "best_model_R5_combined_best/summaries/current_model_training_architecture_testing_summary.md",
        },
        {
            "id": "V06",
            "name": "Readout-choice uncertainty: time + evidence-gap",
            "family": "choice readout uncertainty",
            "architecture": "在内部证据状态到最终反应的映射中加入不确定性；不确定性由 readout 时间和 winner-runner-up gap 共同决定。",
            "problem": "deterministic readout 一旦某方向领先，就几乎不会产生自然 congruent errors。",
            "result": "M3 time+gap 优于 time-only 和 gap-only；年轻组 congruent error 更接近人类。",
            "limitations": "老年组 congruent error 仍不稳定，age-specific 解释不能过度外推。",
            "verdict": "保留为候选机制，需更大样本验证。",
            "evidence": "readout_choice_uncertainty_mechanism_comparison_summary.md",
        },
        {
            "id": "V07",
            "name": "WR2 uncertainty schedule fine search",
            "family": "WR2 权重/时程",
            "architecture": "在 Word-compatible WR2 backbone 上搜索 uncertainty schedule，调整证据权重随时间和冲突状态的变化。",
            "problem": "当前 seed 未达到 strict matching，需要更好的 uncertainty schedule。",
            "result": "找到 main survivor，并降低 young incongruent error。",
            "limitations": "没有 strict survivor，不能称为最终稳定模型。",
            "verdict": "保留为 stage candidate 和受控对照。",
            "evidence": "wr2_uncertainty_schedule_fine_search/summaries/wr2_fine_search_summary.md",
        },
        {
            "id": "V08",
            "name": "WR2 + evidence-gap gate (G2)",
            "family": "gate / stopping",
            "architecture": "使用早期冲突和当前领先证据差距决定是否 gate readout；正式门控不使用真实 target 身份。",
            "problem": "需要一个不作弊的 gate 来延迟低可靠性决策。",
            "result": "最佳 G2 候选 CAF 方向匹配率为 0.78。",
            "limitations": "重复通过率 0.00，未达到主模型升级标准。",
            "verdict": "拒绝为主模型，保留为消融和负结果。",
            "evidence": "wr2_evidence_gate_and_execution_validation/summaries/wr2_evidence_gate_and_execution_summary.md",
        },
        {
            "id": "V09",
            "name": "WR2 + gate + execution-time variation",
            "family": "执行时间/非决策尾部",
            "architecture": "在决策后加入 lognormal execution-time variation 或 tail component，用于解释观察到的 RT 长尾。",
            "problem": "当前 accumulator/gate 不足以产生人类右尾。",
            "result": "某些候选改善 older tail。",
            "limitations": "简单 RT variability grid 未明确超过原 WR2；可能掩盖 accumulator 问题。",
            "verdict": "仅作为诊断，不能先于 accumulator sanity test 成为主解释。",
            "evidence": "wr2_rt_variability_extension_summary.md; wr2_evidence_gate_and_execution_summary.md",
        },
        {
            "id": "V10/R0",
            "name": "R0 fixed current",
            "family": "代表性子集消融",
            "architecture": "固定 evidence_gain、threshold、sustained crossing、margin 和全局 t0=0.25。",
            "problem": "作为代表性子集上的可比基线。",
            "result": "总分 1.3697，RT 位置严重偏早。",
            "limitations": "不能解释 RT center 或 spread。",
            "verdict": "只保留为 ablation anchor。",
            "evidence": "fitting/representative_model_comparison.csv",
        },
        {
            "id": "V11/R1",
            "name": "R1 group t0_mean",
            "family": "代表性子集消融",
            "architecture": "允许 young 和 older 有不同 t0_mean。",
            "problem": "修正 R0 的 RT 位置错误。",
            "result": "总分从 1.3697 降至 0.6637，主要改善均值/中位数位置。",
            "limitations": "RT spread 和 CAF 没有根本改善；choice/error 不变。",
            "verdict": "保留为 t0_mean ablation，不单独作为模型。",
            "evidence": "fitting/representative_parameter_estimates.csv",
        },
        {
            "id": "V12/R2",
            "name": "R2 group t0_mean + t0_sd",
            "family": "代表性子集消融",
            "architecture": "在 group t0_mean 基础上加入 group-specific t0_sd；young=0.12，older=0.20。",
            "problem": "R1 修正位置但不能修正分布宽度。",
            "result": "总分 0.4334，RT quantile score 0.0471，是 R5 之前最强贡献。",
            "limitations": "错误率和 choice pattern 没有随之改善；机制可能偏执行/描述性。",
            "verdict": "保留，是当前 R5 的关键模块。",
            "evidence": "fitting/representative_model_comparison.csv",
        },
        {
            "id": "V13/R3",
            "name": "R3 group WW/readout",
            "family": "代表性子集消融",
            "architecture": "允许每个年龄组使用不同 WW/readout 参数，包括 threshold、sustained_k、margin、min_decision_time。",
            "problem": "测试年龄差异是否位于 decision/readout 层。",
            "result": "总分 0.5716，优于 R1，但不如 R2。",
            "limitations": "CAF 分数不如 R2，accuracy score 基本不变。",
            "verdict": "保留为可合并模块，不能单独胜出。",
            "evidence": "fitting/representative_parameter_estimates.csv",
        },
        {
            "id": "V14/R4",
            "name": "R4 variational evidence noise",
            "family": "代表性子集消融",
            "architecture": "在代表性子集上加入 variational evidence noise；最佳为 conflict-dependent sigma。",
            "problem": "测试 evidence noise alone 是否能带来 human-like variability。",
            "result": "总分 0.6616，没有超过 R2/R3。",
            "limitations": "noise alone 没有解决主要拟合问题，accuracy score 还略差。",
            "verdict": "拒绝为 standalone，保留为消融。",
            "evidence": "fitting/representative_model_comparison.csv",
        },
        {
            "id": "V15/R5",
            "name": "R5 combined best",
            "family": "当前保留最佳",
            "architecture": "组合 R2 的 group-specific t0_mean+t0_sd 与 R3 的 group-specific WW/readout；最终未采用 R4 noise。",
            "problem": "单独 t0 variability 和单独 WW/readout 都不够，需要合并真正有贡献的模块。",
            "result": "总分 0.4036，RT quantile score 0.0316；young mean RT 0.603/0.612，older mean RT 0.941/0.919。",
            "limitations": "模型右偏仍远弱于人类；当前 CSV 显示模型 accuracy 低于人类，incongruent error 偏高。",
            "verdict": "当前保留最佳诊断模型；下一步先做 accumulator/DDM sanity test。",
            "evidence": "best_model_R5_combined_best/README_best_model_R5_combined_best.md; rt_skewness_by_group.csv",
        },
    ]


def add_card(doc: Document, card: dict[str, object]) -> None:
    add_heading(doc, f"{card['id']}  {card['name']}", 2)
    rows = [
        ["类别", card["family"]],
        ["架构概括", card["architecture"]],
        ["试图解决的问题", card["problem"]],
        ["实际结果", card["result"]],
        ["主要不足", card["limitations"]],
        ["当前判断", card["verdict"]],
        ["主要证据", card["evidence"]],
    ]
    add_table(doc, rows, widths=[1.15, 5.15], font_size=8.4)


def md_value(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    text = str(value)
    return text.replace("|", "\\|").replace("\n", "<br>")


def df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No data found._"
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(md_value(row[col]) for col in df.columns) + " |")
    return "\n".join(lines)


def development_logic_paragraphs() -> list[str]:
    return [
        "这项工作的目标不是只把反应时拟合得更接近人类，而是解释图像中的目标和干扰信息如何随时间影响选择。一个可信的模型至少要同时解释四件事：选择是否正确、反应时分布的形状、错误通常发生在什么时间，以及年轻组和老年组为什么不同。",
        "项目最初使用 CNN 加 LBA。这个版本能够把图像证据与选择、反应时联系起来，因此保留为基础参照。但它没有直接呈现目标与干扰信息如何在决策过程中竞争，也不容易解释冲突试次中的快速错误。基于这个不足，后续版本把决策部分换成了 Wong-Wang 竞争网络。",
        "引入 Wong-Wang 网络后，每个反应方向都有一条随时间变化的内部状态轨迹。外部视觉证据推动这些状态变化，通道之间同时发生自激励和相互抑制；某条轨迹越过阈值时，模型据此读出决策时间。这一步使“证据如何积累并形成反应”变得可以检查，而不再只是比较最终预测。",
        "随后加入 variational evidence、DMC、layer-to-time、提前读出和噪声等机制，是因为基础 Wong-Wang 模型虽然能生成决策时间，却不能稳定再现人类的错误结构和慢反应尾部。这些修改分别尝试解释证据的不确定性、早期干扰捕获、不同视觉层的时间顺序，以及证据尚未充分分离时的提前反应。它们在局部指标上有帮助，但没有一个机制能够单独解决所有问题。",
        "R0-R5 的消融进一步区分了两类贡献。调整 t0 的均值和变异主要改善反应时的位置和宽度；调整 Wong-Wang 与读出参数主要影响决策过程。R5 把两者结合后得到当前最低的综合误差，因此是现阶段最好的基线。不过，模型正确率仍低于人类、不一致试次错误偏多，反应时右尾也明显不足。这说明 R5 的拟合改善并不等于积累机制已经得到验证。",
        "因此，当前最稳妥的结论是：视觉证据包含有用信息，t0 变异能够改善反应时分布，Wong-Wang 读出也有贡献；但目前还不能确定这些改善是否来自正确的证据积累机制。下一步应先用受控输入检验 Wong-Wang 模块能否稳定产生合理的首次越界时间，再判断是否需要增加新的门控、噪声或读出规则。",
    ]


def diff_decision_mechanism_rows() -> list[list[str]]:
    return [
        ["放在哪里", "当前代码里有 DiffDecisionMultiClass，位于 code/scripts/vgg_wongwang_lim.py。它嵌在 WongWangMultiClassDecision 的 forward 和 inference 中。"],
        ["输入是什么", "每个时间点先有外部证据 I(t)，这个证据来自 VGG/layer-to-time。WW 再把 I(t)、上一时刻状态 S(t-1)、自激励、互抑制和噪声合在一起，递推出当前状态 S(t)。"],
        ["S(t) 是什么", "单个 S(t) 是证据积累过程在时刻 t 的内部状态。它由上一时刻的 S(t-1) 递推得到，因此既反映当前输入，也保留此前证据的影响。完整的 S(t) 轨迹才是证据随时间积累和竞争的过程。这里不是把证据简单相加，而是同时包含状态衰减、自激励、通道间抑制和噪声。"],
        ["DiffDecision 看到什么", "DiffDecisionMultiClass 看到的是 WW 已经生成好的 S(t) 轨迹。代码把 S(t) 减去 threshold，得到“离边界还差多少/是否过界”的轨迹。"],
        ["它怎么读时间", "对每个方向分别找第一次超过 0 的时间点。换句话说，它问的是：左、右、上、下四个通道各自在什么时候第一次越过决策边界。"],
        ["最终 RT 怎么来", "每个方向都有一个 crossing time；最早过阈值的方向给出初始 decision time。当前 R5 流程还会在后面叠加 readout 规则和 t0，因此最终 RT 不是只由这个类单独决定。"],
        ["为什么叫 Diff", "普通“第一次过阈值”是硬选择，本身不适合梯度训练。DiffDecisionMultiClass 在反向传播时用过阈值瞬间的斜率近似梯度，让 decision time 可以参与训练。"],
        ["它解决什么", "让 WW 不只是一个事后模拟器，而能把“轨迹何时过界”这个反应时信号接入训练目标或参数优化。"],
        ["它没解决什么", "它只负责把轨迹读成 crossing time；它不会自动保证 RT 分布足够右偏，也不会自动产生人类式错误率。这些仍取决于证据输入、WW 参数、噪声、readout 和 t0。"],
    ]


def diff_decision_without_rows() -> list[list[str]]:
    return [
        ["有 DiffDecisionMultiClass 的 WW", "WW 轨迹 -> 每个类别首次过阈值时间 -> 可微 decision time -> 可用于梯度训练和后续 readout。"],
        ["没有它的 WW", "WW 仍然可以模拟竞争积累轨迹，但过阈值时间通常只能作为硬规则/后处理读出，梯度很难从 RT 回传到 WW 参数。"],
        ["没有它时的常见读法", "可以取最终时刻最大激活作为 choice，或用不可微的 first crossing 作为分析指标；这更像“跑完再看结果”。"],
        ["科学含义差别", "有它时，模型更接近“以首次过界生成 RT”的机制模型；没有它时，WW 主要是动态状态生成器，RT 读出更依赖外部规则。"],
        ["当前模型判断", "当前模型有这个可微首次过阈值模块，但 R5 的最终表现说明：仅有这个模块还不够，后续仍需要检查 accumulator/readout 是否能生成 DDM-like 右偏 RT。"],
    ]


def r5_problem_rows() -> list[list[str]]:
    return [
        ["RT 形状", "R5 的平均 RT 和部分分位数比较接近人类，但 RT 右尾仍偏弱；这说明它还没有充分证明 accumulator/readout 能自然生成 DDM-like 慢反应尾部。"],
        ["choice/error", "当前 R5 的模型 accuracy 低于人类，incongruent error rate 明显高于人类；问题不是简单“模型太准”，而是错误生成结构不对。"],
        ["CAF/CRF", "校正后的 CAF 应读作各 RT 分箱上的正确率，CRF 应读作各 RT 分箱上的反应键比例。R5 在这些曲线上仍没有完全贴合人类，说明错误不是只发生在平均水平。"],
        ["correct/error RT", "正确和错误反应的快慢关系仍不稳定，fast-error 机制没有被稳定解释。"],
        ["年龄差异", "older 的 t0_mean、t0_sd、threshold、margin 更高，但这更像拟合出来的描述性差异，还不能证明老年组的真实机制就是边界更保守或执行时间更分散。"],
        ["机制定位", "R5 是当前最好诊断版本，但它把 t0 variability 和 WW/readout 合在一起；下一步必须拆开验证，否则不知道改善来自真正积累机制，还是来自非决策时间补偿。"],
    ]


def build_markdown(cards: list[dict[str, object]], comp: pd.DataFrame, r5: pd.DataFrame, skew: pd.DataFrame) -> None:
    lines = [
        "# Model Version Review",
        "",
        "这个文档专门用于回顾模型版本。它把历史机制家族和当前 R0-R5 代表性子集消融分开整理，重点回答每个版本的架构、结果、不足和当前判断。",
        "",
        "## 总思维框架",
        "",
        "| 层级 | 当前结论 | 暴露的问题 | 下一步含义 |",
        "|---|---|---|---|",
        "| 视觉证据 | VGG/layer-to-time 说明 target 与 flanker 信息存在。 | 证据方向和尺度仍需独立验证。 | 不先否定视觉层，但要控制证据输入。 |",
        "| WW 积累/readout | R5 通过 WW/readout 与 t0 改善 RT 拟合。 | RT 右尾、choice/error、CAF/CRF 仍不稳。 | 先做 accumulator/DDM sanity test。 |",
        "| 非决策时间 | t0_mean/t0_sd 是 R5 的关键贡献。 | 可能是描述性补偿。 | 必须拆开 t0 与 accumulator 的贡献。 |",
        "| 机制搜索 | WR2、gate、noise、DMC 都有局部价值。 | 没有稳定统一解释。 | 不再盲目加模块，先定位瓶颈。 |",
        "",
        "## 读这份文档的逻辑线",
        "",
        *sum(([paragraph, ""] for paragraph in development_logic_paragraphs()), []),
        "## 版本地图",
        "",
        "| ID | Model | Family | Verdict |",
        "|---|---|---|---|",
    ]
    for c in cards:
        lines.append(f"| {c['id']} | {c['name']} | {c['family']} | {c['verdict']} |")
    lines += [
        "",
        "## R0-R5 统一比较",
        "",
        df_to_markdown(comp),
        "",
        "## R5 当前关键指标",
        "",
        df_to_markdown(r5),
        "",
        "## R5 结果图与主要问题",
        "",
        "R5 是当前最好版本，但它暴露的问题也最值得看清楚：它改善了 RT 位置和分位数，却还没有稳定解决 RT 右尾、错误结构和年龄机制解释。",
        "",
        df_to_markdown(pd.DataFrame(r5_problem_rows(), columns=["问题", "说明"])),
        "",
    ]
    contact_rel = R5_CONTACT_SHEET.relative_to(ROOT)
    caf_crf_rel = R5_CAF_CRF_SVG.relative_to(ROOT)
    lines += [
        "### R5 CAF + CRF 校正版",
        "",
        f"![R5 CAF + CRF 校正版]({caf_crf_rel})",
        "",
        "CAF 的纵轴是各 RT 分箱里的正确率；CRF 的纵轴是 incongruent trials 中各反应键类型的比例。Human 使用实线和空心圆，Model 使用虚线和实心方块。",
        "",
        "### R5 四图总览",
        "",
        f"![R5 四图总览]({contact_rel})",
        "",
        df_to_markdown(pd.DataFrame(
            [[fig["title"], fig["caption"]] for fig in R5_FIGURES],
            columns=["图", "这张图说明什么"],
        )),
        "",
    ]
    lines += [
        "## RT 偏度诊断",
        "",
        df_to_markdown(skew),
        "",
        "## DiffDecisionMultiClass 运作机制",
        "",
        "这一节补充当前 WW 模型里最容易被忽略的一层：它不是新的视觉模型，也不是完整 DDM，而是把 WW 的多类别轨迹读成 decision time 的可微读出器。",
        "",
        df_to_markdown(pd.DataFrame(diff_decision_mechanism_rows(), columns=["问题", "说明"])),
        "",
        "### 如果没有 DiffDecisionMultiClass，原本 WW 会怎样",
        "",
        df_to_markdown(pd.DataFrame(diff_decision_without_rows(), columns=["情况", "含义"])),
        "",
        "## 版本卡片",
        "",
    ]
    for c in cards:
        lines += [
            f"### {c['id']} {c['name']}",
            "",
            f"- 类别：{c['family']}",
            f"- 架构概括：{c['architecture']}",
            f"- 试图解决的问题：{c['problem']}",
            f"- 实际结果：{c['result']}",
            f"- 主要不足：{c['limitations']}",
            f"- 当前判断：{c['verdict']}",
            f"- 主要证据：{c['evidence']}",
            "",
        ]
    MD.write_text("\n".join(lines), encoding="utf-8")


def pdf_text(text: object) -> str:
    value = "" if text is None else str(text)
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )


def register_pdf_font() -> str:
    for path in PDF_FONT_PATHS:
        if path.exists():
            pdfmetrics.registerFont(TTFont("OverviewCJK", str(path)))
            return "OverviewCJK"
    return "STSong-Light"


def add_pdf_table(story: list, rows: list[list[object]], widths: list[float], font: str, size: float = 7.2) -> None:
    cell_style = ParagraphStyle(
        "Cell",
        fontName=font,
        fontSize=size,
        leading=size + 2,
        alignment=TA_LEFT,
        wordWrap="CJK",
    )
    data = [[Paragraph(pdf_text(cell), cell_style) for cell in row] for row in rows]
    table = LongTable(data, colWidths=[w * inch for w in widths], repeatRows=1)
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#AAB2BD")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2F6")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#111827")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(table)
    story.append(Spacer(1, 0.16 * inch))


def add_pdf_image(story: list, path: Path, max_width: float, max_height: float) -> None:
    if not path.exists():
        return
    image = RLImage(str(path))
    width = image.drawWidth
    height = image.drawHeight
    scale = min((max_width * inch) / width, (max_height * inch) / height)
    image.drawWidth = width * scale
    image.drawHeight = height * scale
    story.append(image)
    story.append(Spacer(1, 0.10 * inch))


def build_pdf(cards: list[dict[str, object]], comp: pd.DataFrame, r5: pd.DataFrame, skew: pd.DataFrame) -> None:
    font = register_pdf_font()
    base = getSampleStyleSheet()
    title = ParagraphStyle("TitleCJK", parent=base["Title"], fontName=font, fontSize=24, leading=30, alignment=TA_LEFT)
    subtitle = ParagraphStyle("SubtitleCJK", parent=base["Normal"], fontName=font, fontSize=12, leading=16, textColor=colors.HexColor("#5B6472"))
    h1 = ParagraphStyle("H1CJK", parent=base["Heading1"], fontName=font, fontSize=16, leading=22, textColor=colors.HexColor("#2E74B5"), spaceBefore=12, spaceAfter=8)
    h2 = ParagraphStyle("H2CJK", parent=base["Heading2"], fontName=font, fontSize=12.5, leading=17, textColor=colors.HexColor("#1F4D78"), spaceBefore=8, spaceAfter=5)
    body = ParagraphStyle("BodyCJK", parent=base["BodyText"], fontName=font, fontSize=9.5, leading=13.5, wordWrap="CJK", spaceAfter=5)
    bullet = ParagraphStyle("BulletCJK", parent=body, leftIndent=14, firstLineIndent=-8, bulletIndent=0)

    doc = SimpleDocTemplate(
        str(PDF),
        pagesize=A4,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="Model Version Review",
    )
    story: list = [
        Paragraph("Model Version Review", title),
        Paragraph("模型版本回顾手册：架构、结果、不足与当前判断", subtitle),
        Spacer(1, 0.12 * inch),
        Paragraph("用途：这个文档专门补足总报告中 Version Registry Summary 太简略的问题。它先给出版本地图，再逐个回顾每个模型版本，最后用表格比较当前 R0-R5 的结果。", body),
        Paragraph("总思维框架", h1),
    ]
    framework_rows = [
        ["层级", "当前结论", "暴露的问题", "下一步含义"],
        ["视觉证据", "VGG/layer-to-time 说明 target 与 flanker 信息存在。", "证据方向和尺度仍需独立验证。", "不先否定视觉层，但要控制证据输入。"],
        ["WW 积累/readout", "R5 通过 WW/readout 与 t0 改善 RT 拟合。", "RT 右尾、choice/error、CAF/CRF 仍不稳。", "先做 accumulator/DDM sanity test。"],
        ["非决策时间", "t0_mean/t0_sd 是 R5 的关键贡献。", "可能是描述性补偿。", "必须拆开 t0 与 accumulator 的贡献。"],
        ["机制搜索", "WR2、gate、noise、DMC 都有局部价值。", "没有稳定统一解释。", "不再盲目加模块，先定位瓶颈。"],
    ]
    add_pdf_table(story, framework_rows, [1.0, 2.05, 2.05, 2.1], font, 7.2)
    story.append(Paragraph("一句话：R5 是当前最好基线，但它更像诊断结果；下一步要验证 WW/readout 的基本生成能力。", body))
    story.append(Paragraph("读这份文档的逻辑线", h1))
    for paragraph in development_logic_paragraphs():
        story.append(Paragraph(pdf_text(paragraph), body))
    story.append(PageBreak())
    story.append(Paragraph("1. 如何阅读这些版本", h1))
    for item in [
        "V00-V09 是历史机制家族，主要用于理解项目为什么一步步转向当前路线。",
        "V10/R0-V15/R5 是当前代表性 young_20_29 与 older_80_89 子集上的可比消融。",
        "R5 是当前保留最佳诊断模型，但它不是最终完成模型；它仍然有 RT 右尾和 choice/error mismatch。",
    ]:
        story.append(Paragraph(f"• {pdf_text(item)}", bullet))

    story.append(Paragraph("2. 版本地图", h1))
    overview_rows = [["ID", "模型", "类别", "当前判断"]]
    for c in cards:
        overview_rows.append([c["id"], c["name"], c["family"], c["verdict"]])
    add_pdf_table(story, overview_rows, [0.7, 2.2, 1.25, 3.15], font, 7.0)

    story.append(Paragraph("3. 当前 R0-R5 统一比较", h1))
    score_rows = [["Model", "Total", "RT quantile", "CAF", "Accuracy", "一句话解释"]]
    interpretation = {
        "R0_fixed_current": "固定基线；RT 位置严重偏早。",
        "R1_group_t0_mean": "修正 RT 位置，但 spread/choice 不足。",
        "R2_group_t0_mean_sd": "显著改善 RT spread，是关键贡献。",
        "R3_group_ww_readout": "决策读出有帮助，但单独不如 R2。",
        "R4_variational_noise": "noise alone 不够。",
        "R5_combined_best": "当前最佳；合并 t0 variability 与 WW/readout。",
    }
    for _, row in comp.sort_values("score_total").iterrows():
        score_rows.append([
            row["model_name"],
            f"{row['score_total']:.4f}",
            f"{row['score_rt_quantile']:.4f}",
            f"{row['score_caf']:.4f}",
            f"{row['score_accuracy']:.4f}",
            interpretation.get(row["model_name"], ""),
        ])
    add_pdf_table(story, score_rows, [1.55, 0.58, 0.78, 0.55, 0.68, 3.15], font, 6.9)

    story.append(Paragraph("4. R5 当前关键指标", h1))
    r5_rows = [["Group", "Human acc", "Model acc", "Human mean RT", "Model mean RT", "Human incong err", "Model incong err", "CAF RMSE"]]
    for _, row in r5.iterrows():
        r5_rows.append([
            row["analysis_group"],
            f"{row['human_accuracy']:.3f}",
            f"{row['model_accuracy']:.3f}",
            f"{row['human_mean_rt']:.3f}",
            f"{row['model_mean_rt']:.3f}",
            f"{row['human_incongruent_error_rate']:.3f}",
            f"{row['model_incongruent_error_rate']:.3f}",
            f"{row['caf_binwise_rmse']:.3f}",
        ])
    add_pdf_table(story, r5_rows, [0.9, 0.64, 0.64, 0.78, 0.78, 0.82, 0.82, 0.64], font, 6.4)
    story.append(Paragraph("注意：当前 R5 的 CSV 显示模型 accuracy 低于人类，并且 incongruent error rate 高于人类。因此这里把核心问题写作 choice/error mismatch，而不是简单说“模型正确率过高”。", body))

    story.append(PageBreak())
    story.append(Paragraph("5. R5 结果图与主要问题", h1))
    story.append(Paragraph("R5 是当前最好版本，但它暴露的问题也最值得看清楚：它改善了 RT 位置和分位数，却还没有稳定解决 RT 右尾、错误结构和年龄机制解释。", body))
    add_pdf_table(story, [["问题", "说明"]] + r5_problem_rows(), [1.1, 6.1], font, 7.0)
    story.append(PageBreak())
    story.append(Paragraph("R5 CAF + CRF 校正版", h2))
    story.append(Paragraph("CAF 的纵轴是各 RT 分箱里的正确率；CRF 的纵轴是 incongruent trials 中各反应键类型的比例。Human 使用实线和空心圆，Model 使用虚线和实心方块。", body))
    drawing = caf_crf_drawing()
    if drawing is not None:
        story.append(drawing)
        story.append(Spacer(1, 0.10 * inch))
    story.append(Paragraph("R5 四图总览", h2))
    add_pdf_image(story, R5_CONTACT_SHEET, max_width=7.2, max_height=9.0)
    caption_rows = [["图", "这张图说明什么"]]
    for fig in R5_FIGURES:
        caption_rows.append([str(fig["title"]), str(fig["caption"])])
    add_pdf_table(story, caption_rows, [1.9, 5.3], font, 6.8)

    story.append(PageBreak())
    story.append(Paragraph("6. RT 右偏问题", h1))
    skew_rows = [["Group", "Source", "Mean RT", "SD", "Skewness", "q10", "q50", "q90"]]
    for _, row in skew.iterrows():
        skew_rows.append([
            row["analysis_group"],
            row["source"],
            f"{row['mean_rt']:.3f}",
            f"{row['sd_rt']:.3f}",
            f"{row['fisher_pearson_skewness']:.3f}",
            f"{row['q10']:.3f}",
            f"{row['q50']:.3f}",
            f"{row['q90']:.3f}",
        ])
    add_pdf_table(story, skew_rows, [0.8, 0.7, 0.7, 0.55, 0.8, 0.55, 0.55, 0.55], font, 6.8)
    story.append(Paragraph("R5 的 RT 分布已经有右偏，但远弱于人类。这个结果说明当前瓶颈不是小调参，而是需要验证 accumulator/readout 是否具备基本的 first-passage 生成能力。", body))

    story.append(PageBreak())
    story.append(Paragraph("7. DiffDecisionMultiClass 运作机制", h1))
    story.append(Paragraph("这一节补充当前 WW 模型里最容易被忽略的一层：它不是新的视觉模型，也不是完整 DDM，而是把 WW 的多类别轨迹读成 decision time 的可微读出器。", body))
    add_pdf_table(story, [["问题", "说明"]] + diff_decision_mechanism_rows(), [1.25, 5.95], font, 7.0)
    story.append(Paragraph("如果没有 DiffDecisionMultiClass，原本 WW 会怎样", h2))
    add_pdf_table(story, [["情况", "含义"]] + diff_decision_without_rows(), [1.8, 5.4], font, 7.0)

    story.append(PageBreak())
    story.append(Paragraph("8. 模型版本卡片", h1))
    for idx, card in enumerate(cards):
        story.append(Paragraph(f"{card['id']}  {pdf_text(card['name'])}", h2))
        rows = [
            ["类别", card["family"]],
            ["架构概括", card["architecture"]],
            ["试图解决的问题", card["problem"]],
            ["实际结果", card["result"]],
            ["主要不足", card["limitations"]],
            ["当前判断", card["verdict"]],
            ["主要证据", card["evidence"]],
        ]
        add_pdf_table(story, rows, [1.05, 6.15], font, 7.0)
        if idx in {5, 10}:
            story.append(PageBreak())

    story.append(Paragraph("9. 横向结论", h1))
    for item in [
        "真正强的改进：R2 的 t0 variability 与 R5 的组合式改进。",
        "机制上有价值但不能直接作为最终模型：DMC+Var->WW、time+gap readout-choice uncertainty、WR2 schedule search。",
        "负结果但重要：symmetric noise、readout-only、G2 gate、execution variation 都说明局部修补不足以完成模型。",
        "下一步最优先：Accumulator sanity test 和 synthetic DDM fit，用来判断当前 WW/readout 是否能生成 DDM-like RT。",
    ]:
        story.append(Paragraph(f"• {pdf_text(item)}", bullet))

    story.append(Paragraph("10. 文件和证据位置", h1))
    for item in [
        "完整 registry: overview/model_registry.xlsx",
        "总报告: overview/model_overview_report.md",
        "谱系图: overview/model_genealogy.png",
        "统一比较来源: artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/fitting/",
        "RT 偏度诊断: artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/rt_skewness_diagnostic/",
    ]:
        story.append(Paragraph(f"• {pdf_text(item)}", bullet))

    doc.build(story)


def build_docx() -> None:
    comp = read_csv(FIT_DIR / "representative_model_comparison.csv")
    group = read_csv(FIT_DIR / "representative_model_group_metrics.csv")
    skew = read_csv(SKEW_DIR / "rt_skewness_by_group.csv")
    cards = version_cards()
    prepare_r5_embedded_figures()

    r5 = group[group["model_name"].eq("R5_combined_best")][[
        "analysis_group",
        "human_accuracy",
        "model_accuracy",
        "human_mean_rt",
        "model_mean_rt",
        "human_incongruent_error_rate",
        "model_incongruent_error_rate",
        "caf_binwise_rmse",
    ]].copy()

    build_markdown(cards, comp, r5, skew)
    build_pdf(cards, comp, r5, skew)

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin = Inches(1)
    sec.right_margin = Inches(1)

    styles = doc.styles
    styles["Normal"].font.name = BODY_FONT
    styles["Normal"]._element.rPr.rFonts.set(qn("w:ascii"), BODY_FONT)
    styles["Normal"]._element.rPr.rFonts.set(qn("w:hAnsi"), BODY_FONT)
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    styles["Normal"].font.size = Pt(11)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = title.add_run("Model Version Review")
    r.bold = True
    apply_font(r, 23)
    r.font.color.rgb = RGBColor(0, 0, 0)
    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(14)
    s = subtitle.add_run("模型版本回顾手册：架构、结果、不足与当前判断")
    apply_font(s, 13)
    s.font.color.rgb = GRAY

    add_para(doc, "用途：这个文档专门补足总报告中 Version Registry Summary 太简略的问题。它先给出版本地图，再逐个回顾每个模型版本，最后用表格比较当前 R0-R5 的结果。")

    add_heading(doc, "总思维框架", 1)
    add_table(doc, [
        ["层级", "当前结论", "暴露的问题", "下一步含义"],
        ["视觉证据", "VGG/layer-to-time 说明 target 与 flanker 信息存在。", "证据方向和尺度仍需独立验证。", "不先否定视觉层，但要控制证据输入。"],
        ["WW 积累/readout", "R5 通过 WW/readout 与 t0 改善 RT 拟合。", "RT 右尾、choice/error、CAF/CRF 仍不稳。", "先做 accumulator/DDM sanity test。"],
        ["非决策时间", "t0_mean/t0_sd 是 R5 的关键贡献。", "可能是描述性补偿。", "必须拆开 t0 与 accumulator 的贡献。"],
        ["机制搜索", "WR2、gate、noise、DMC 都有局部价值。", "没有稳定统一解释。", "不再盲目加模块，先定位瓶颈。"],
    ], widths=[1.0, 1.75, 1.75, 1.8], font_size=7.2)
    add_para(doc, "一句话：R5 是当前最好基线，但它更像诊断结果；下一步要验证 WW/readout 的基本生成能力。")
    add_heading(doc, "读这份文档的逻辑线", 1)
    for paragraph in development_logic_paragraphs():
        add_para(doc, paragraph)

    add_heading(doc, "1. 如何阅读这些版本", 1)
    add_bullets(doc, [
        "V00-V09 是历史机制家族，主要用于理解项目为什么一步步转向当前路线。",
        "V10/R0-V15/R5 是当前代表性 young_20_29 与 older_80_89 子集上的可比消融。",
        "R5 是当前保留最佳诊断模型，但它不是最终完成模型；它仍然有 RT 右尾和 choice/error mismatch。",
    ])

    add_heading(doc, "2. 版本地图", 1)
    overview_rows = [["ID", "模型", "类别", "当前判断"]]
    for c in cards:
        overview_rows.append([c["id"], c["name"], c["family"], c["verdict"]])
    add_table(doc, overview_rows, widths=[0.75, 2.15, 1.35, 2.1], font_size=7.5)

    add_heading(doc, "3. 当前 R0-R5 统一比较", 1)
    score_rows = [["Model", "Total", "RT quantile", "CAF", "Accuracy", "一句话解释"]]
    interpretation = {
        "R0_fixed_current": "固定基线；RT 位置严重偏早。",
        "R1_group_t0_mean": "修正 RT 位置，但 spread/choice 不足。",
        "R2_group_t0_mean_sd": "显著改善 RT spread，是关键贡献。",
        "R3_group_ww_readout": "决策读出有帮助，但单独不如 R2。",
        "R4_variational_noise": "noise alone 不够。",
        "R5_combined_best": "当前最佳；合并 t0 variability 与 WW/readout。",
    }
    for _, row in comp.sort_values("score_total").iterrows():
        score_rows.append([
            row["model_name"],
            f"{row['score_total']:.4f}",
            f"{row['score_rt_quantile']:.4f}",
            f"{row['score_caf']:.4f}",
            f"{row['score_accuracy']:.4f}",
            interpretation.get(row["model_name"], ""),
        ])
    add_table(doc, score_rows, widths=[1.55, 0.65, 0.8, 0.6, 0.7, 2.05], font_size=7.3)

    add_heading(doc, "4. R5 当前关键指标", 1)
    r5_rows = [["Group", "Human acc", "Model acc", "Human mean RT", "Model mean RT", "Human incong err", "Model incong err", "CAF RMSE"]]
    for _, row in r5.iterrows():
        r5_rows.append([
            row["analysis_group"],
            f"{row['human_accuracy']:.3f}",
            f"{row['model_accuracy']:.3f}",
            f"{row['human_mean_rt']:.3f}",
            f"{row['model_mean_rt']:.3f}",
            f"{row['human_incongruent_error_rate']:.3f}",
            f"{row['model_incongruent_error_rate']:.3f}",
            f"{row['caf_binwise_rmse']:.3f}",
        ])
    add_table(doc, r5_rows, widths=[1.0, 0.65, 0.65, 0.8, 0.8, 0.8, 0.8, 0.65], font_size=7.1)
    add_para(doc, "注意：当前 R5 的 CSV 显示模型 accuracy 低于人类，并且 incongruent error rate 高于人类。因此这里把核心问题写作 choice/error mismatch，而不是简单说“模型正确率过高”。")

    add_heading(doc, "5. R5 结果图与主要问题", 1)
    add_para(doc, "R5 是当前最好版本，但它暴露的问题也最值得看清楚：它改善了 RT 位置和分位数，却还没有稳定解决 RT 右尾、错误结构和年龄机制解释。")
    add_table(doc, [["问题", "说明"]] + r5_problem_rows(), widths=[1.2, 5.1], font_size=7.6)
    add_heading(doc, "R5 四图总览", 2)
    add_para(doc, "R5 CAF + CRF 校正版已经写入 Markdown，并以矢量图形式直接插入 PDF。CAF 的纵轴是各 RT 分箱里的正确率；CRF 的纵轴是 incongruent trials 中各反应键类型的比例。")
    add_docx_image(doc, R5_CONTACT_SHEET, width=6.2)
    caption_rows = [["图", "这张图说明什么"]]
    for fig in R5_FIGURES:
        caption_rows.append([str(fig["title"]), str(fig["caption"])])
    add_table(doc, caption_rows, widths=[1.7, 4.6], font_size=7.6)

    add_heading(doc, "6. RT 右偏问题", 1)
    skew_rows = [["Group", "Source", "Mean RT", "SD", "Skewness", "q10", "q50", "q90"]]
    for _, row in skew.iterrows():
        skew_rows.append([
            row["analysis_group"],
            row["source"],
            f"{row['mean_rt']:.3f}",
            f"{row['sd_rt']:.3f}",
            f"{row['fisher_pearson_skewness']:.3f}",
            f"{row['q10']:.3f}",
            f"{row['q50']:.3f}",
            f"{row['q90']:.3f}",
        ])
    add_table(doc, skew_rows, widths=[0.85, 0.75, 0.75, 0.6, 0.75, 0.6, 0.6, 0.6], font_size=7.2)
    add_para(doc, "R5 的 RT 分布已经有右偏，但远弱于人类。这个结果说明当前瓶颈不是小调参，而是需要验证 accumulator/readout 是否具备基本的 first-passage 生成能力。")

    add_heading(doc, "7. DiffDecisionMultiClass 运作机制", 1)
    add_para(doc, "这一节补充当前 WW 模型里最容易被忽略的一层：它不是新的视觉模型，也不是完整 DDM，而是把 WW 的多类别轨迹读成 decision time 的可微读出器。")
    add_table(doc, [["问题", "说明"]] + diff_decision_mechanism_rows(), widths=[1.25, 5.05], font_size=7.6)
    add_heading(doc, "如果没有 DiffDecisionMultiClass，原本 WW 会怎样", 2)
    add_table(doc, [["情况", "含义"]] + diff_decision_without_rows(), widths=[1.6, 4.7], font_size=7.6)

    add_heading(doc, "8. 模型版本卡片", 1)
    for idx, card in enumerate(cards):
        add_card(doc, card)
        if idx in {5, 10}:
            doc.add_page_break()

    add_heading(doc, "9. 横向结论", 1)
    add_bullets(doc, [
        "真正强的改进：R2 的 t0 variability 与 R5 的组合式改进。",
        "机制上有价值但不能直接作为最终模型：DMC+Var->WW、time+gap readout-choice uncertainty、WR2 schedule search。",
        "负结果但重要：symmetric noise、readout-only、G2 gate、execution variation 都说明局部修补不足以完成模型。",
        "下一步最优先：Accumulator sanity test 和 synthetic DDM fit，用来判断当前 WW/readout 是否能生成 DDM-like RT。",
    ])

    add_heading(doc, "10. 文件和证据位置", 1)
    add_bullets(doc, [
        "完整 registry: overview/model_registry.xlsx",
        "总报告: overview/model_overview_report.md",
        "谱系图: overview/model_genealogy.png",
        "统一比较来源: artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/fitting/",
        "RT 偏度诊断: artifacts/results/natural_layer_to_time_var_ww/representative_extreme_age_subset_5000/rt_skewness_diagnostic/",
    ])

    doc.save(DOCX)


if __name__ == "__main__":
    build_docx()
