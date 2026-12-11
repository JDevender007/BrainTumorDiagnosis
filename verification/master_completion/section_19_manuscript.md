# Section 19 — Scientific Manuscript

Status: PARTIAL (content scientifically accurate; journal-template formatting pending owner journal selection).

Files: manuscript/final/BrainTumorDiagnosis_Final.{md,docx,pdf} (PDF 13 pp, 3.5 MB, figures embedded, page numbers; reportlab fallback — pandoc/LibreOffice absent).

## Audit (MANUSCRIPT_CLAIM_AUDIT + this phase re-check)
All 20 checklist areas reviewed in prior phase; quantitative claims traced to artifacts (19/19 recompute exact). Title = evaluation framing. Forbidden-phrase grep clean (no SOTA/clinical/patient-independent/deployment claims).

Explicitly reported (verified present):
- BraTS subset test n=4 ✓ · No external validation ✓ · BRISC no patient IDs ✓ · 40.2% contamination + dedup ✓ · reliability-gate negative ✓ · disagreement negative ✓ · calibration collapse ✓ (ECE .010→.632) · Grad-CAM limits (pituitary 0.94×) ✓ · MC raw-pass gap ✓ · BraTS licence unresolved ✓.

## Not yet in manuscript (new this-phase results — optional add at journal formatting)
ASSD BraTS (WT 6.99/TC 11.08/ET 4.20 mm, patch64), DeLong ceiling result (AUC=1.0 saturated, p=0.41 vs DenseNet-cls), GC++ lift 2.05× vs GC 3.01× (n=24). These STRENGTHEN honesty; recommend adding ASSD+DeLong sentences during template pass (owner/journal-dependent timing). Not silently inserted now to avoid unreviewed manuscript churn — recorded here + MANUSCRIPT_FINAL_AUDIT.md.

## Formatting pending
Journal template, reference style, word limits, title page/blinded variant (Section 20). Author block placeholders [TO CONFIRM] — never published as final.
