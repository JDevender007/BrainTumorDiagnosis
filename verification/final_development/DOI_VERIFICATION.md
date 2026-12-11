# DOI Verification (Phase F2 — direct Crossref records, 2026-12-11)

| Reference | DOI | Crossref record verified | Verdict |
|---|---|---|---|
| He et al. ResNet | 10.1109/CVPR.2016.90 | Title "Deep Residual Learning for Image Recognition"; authors He K., Zhang X., Ren S., Sun J.; CVPR 2016, pp. 770–778; publisher IEEE; IEEE Xplore arnumber 7780459 | **VERIFIED** — bib corrected (pages added) |
| Huang et al. DenseNet | 10.1109/CVPR.2017.243 | Title "Densely Connected Convolutional Networks"; authors Huang G., Liu Z., Van Der Maaten L., Weinberger K.Q.; CVPR 2017, pp. 2261–2269; IEEE arnumber 8099726 | **VERIFIED** — bib corrected (pages added) |
| Menze et al. BraTS benchmark | 10.1109/TMI.2014.2377694 | Title "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)"; IEEE Trans. Med. Imaging 34(10):1993–2024, Oct 2015; first author Bjoern H. Menze et al. | **VERIFIED** — bib already correct (vol/pages/year); author list abbreviated with "and others" retained |

Method: direct DOI lookup `api.crossref.org/works/<doi>` (not search snippets). All three DOIs resolve to publisher records matching the manuscript claims (encoder baselines / BraTS benchmark lineage). No bib entry was replaced with a different paper. Remaining indirect-provenance entries: none among these three (now direct). Other bib entries were verified via API records in the novelty phase (see literature/citation_verification.md).
