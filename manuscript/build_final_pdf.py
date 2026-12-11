"""Final journal-style PDF builder (reportlab fallback, figures embedded).

Reads manuscript/manuscript.md, embeds key figures at section anchors,
renders markdown tables from outputs/tables/, adds page numbers.
Usage: python -m manuscript.build_final_pdf
Outputs: manuscript/final/BrainTumorDiagnosis_Final.pdf (+ copies md/docx handled by caller)
"""
from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, PageBreak
from reportlab.lib import colors

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "outputs/figures"
TABLES = ROOT / "outputs/tables"

FIG_AFTER_SECTION = {
    "## 5. Materials and Methods": [("fig1_architecture.png", "Figure 1. Proposed multitask architecture (verified implementation).")],
    "## 6. Results": [("fig3_confusion_roc_pr.png", "Figure 2. Confusion matrix, ROC and PR curves (reliability seed42, official test)."),
                      ("fig10_ablation.png", "Figure 3. Accuracy and Dice by arm (mean over seeds).")],
    "## 8. Robustness": [("fig9_robustness.png", "Figure 4. Accuracy under corruptions by severity (reliability, selective-eval sweep).")],
    "## 9. Uncertainty and Calibration": [("fig7_calibration_riskcoverage.png", "Figure 5. Reliability diagram and risk–coverage (reliability seed42)."),
                                          ("fig_research_riskcoverage_reliability42_val_gaussian_noise.png", "Figure 6. Risk–coverage by selective score under Gaussian noise (validation).")],
    "## 10. Explainability": [("fig11_gradcam.png", "Figure 7. Grad-CAM panel with ground-truth masks (reliability seed42).")],
    "## 12. Discussion": [("fig12_failure_analysis.png", "Figure 8. Lowest-confidence classification errors (reliability seed42).")],
}

TABLE_AFTER_SECTION = {
    "## 6. Results": [("table_main_results.md", "Table 1. Main results on official BRISC test (mean±SD over seeds).")],
}


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.drawCentredString(A4[0] / 2, 1.2 * cm, f"BrainTumorDiagnosis — final manuscript (2026-12-11)  |  page {doc.page}")
    canvas.restoreState()


def _md_table(path: Path, styles):
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip().startswith("|")]
    rows = []
    for l in lines:
        cells = [c.strip() for c in l.strip().strip("|").split("|")]
        if set(cells[0]) <= set("-: "):
            continue
        rows.append([Paragraph(re.sub(r"[*_`]", "", c).replace("&", "&amp;"), styles["Code"]) for c in cells])
    if not rows:
        return None
    t = Table(rows, repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.5),
    ]))
    return t


def _st(styles, name, fallback="BodyText"):
    return styles[name] if name in styles.byName else styles[fallback]


def build(md_path: Path, pdf_path: Path):
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm,
                            title="Reliability, Uncertainty, and Robustness Evaluation for Brain Tumor Classification and Segmentation under Dataset Contamination and Image Degradation")
    story = []
    section = None
    inserted_figs = set()
    inserted_tables = set()
    for line in md_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("## "):
            section = s
            # insert tables/figures anchored after this heading's section content start:
            if section in TABLE_AFTER_SECTION and section not in inserted_tables:
                # tables inserted at end of section instead (handled below via flag)
                pass
        if not s:
            story.append(Spacer(1, 4))
            continue
        clean = re.sub(r"[*_`]", "", s).replace("&", "&amp;")
        if s.startswith("# "):
            story.append(Paragraph(clean[2:], styles["Title"]))
        elif s.startswith("## "):
            # flush figures/tables for PREVIOUS section handled by anchor-after-heading insertion:
            story.append(Paragraph(clean[3:], styles["Heading1"]))
            story.append(Spacer(1, 4))
            if section in FIG_AFTER_SECTION and section not in inserted_figs:
                for fname, cap in FIG_AFTER_SECTION[section]:
                    fp = FIG / fname
                    if fp.exists():
                        story.append(RLImage(str(fp), width=16 * cm, height=16 * cm * 0.55, kind="proportional"))
                        story.append(Paragraph(cap, _st(styles, "Italic")))
                        story.append(Spacer(1, 6))
                inserted_figs.add(section)
            if section in TABLE_AFTER_SECTION and section not in inserted_tables:
                for tfile, cap in TABLE_AFTER_SECTION[section]:
                    story.append(Paragraph(cap, styles["Heading3"]))
                    tbl = _md_table(TABLES / tfile, styles)
                    if tbl is not None:
                        story.append(tbl)
                    story.append(Spacer(1, 8))
                inserted_tables.add(section)
        elif s.startswith("### "):
            story.append(Paragraph(clean[4:], styles["Heading2"]))
        elif s.startswith("- "):
            story.append(Paragraph(clean[2:], styles["Bullet"]))
        elif re.match(r"^\d+\.\s", s):
            story.append(Paragraph(re.sub(r"^\d+\.\s", "", clean), _st(styles, "ListNumber")))
        elif s.startswith("|"):
            continue  # markdown tables rendered from outputs/tables instead
        else:
            story.append(Paragraph(clean, styles["BodyText"]))
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(f"wrote {pdf_path} ({pdf_path.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    import sys
    md = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "manuscript/manuscript.md"
    pdf = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "manuscript/final/BrainTumorDiagnosis_Final.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    build(md, pdf)
