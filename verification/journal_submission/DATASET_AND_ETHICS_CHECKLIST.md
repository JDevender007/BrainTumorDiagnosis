# Dataset & Ethics Checklist (owner-action items marked ACTION)

| Item | Status | Evidence / action |
|---|---|---|
| BRISC source | Fateh et al., Sci Data 13:361 (2026) | Crossref-verified |
| BRISC licence | CC BY 4.0 VERIFIED (Crossref license field) | Cite + attribute ✓; do not redistribute dataset files in git (gitignored ✓) |
| BRISC access route/date | Not recorded at acquisition | ACTION owner: record download source+date for data-availability statement precision |
| BraTS edition/paper | BraTS 2024 post-treatment glioma, de Verdier arXiv:2405.18368 VERIFIED | ✓ |
| BraTS access route | Local copy inherited from predecessor project; route undocumented | ACTION owner: document Synapse/registration route + date |
| BraTS DUA/licence | UNRESOLVED in repo (normally registration + no-redistribution DUA; current text NOT fetched) | ACTION owner: confirm terms, citation requirement, redistribution prohibition; until then manuscript states unresolved (done) |
| BraTS redistribution | None in git/package ✓ | Keep |
| Patient privacy | Public de-identified datasets only; no new human data; no identifiers published | ✓ |
| Institutional/ethics approval | None held/invented. Work uses pre-existing de-identified public data | ACTION owner: confirm whether institution requires exemption letter for secondary public-data analysis; if journal asks, obtain/word correctly — never fabricate approval no. |
| Ethics declaration (draft) | "Public de-identified datasets only; no patient data collected; no clinical deployment claim." | Owner confirm final wording vs journal template |
| Informed consent | N/A secondary public data (per dataset terms) | Owner confirm |
| Data availability stmt | In manuscript (BRISC public CC-BY; BraTS restricted/unresolved; manifests in repo) | Update BraTS clause after ACTION above |
| Internal/Kaggle pools | Excluded, undocumented provenance | Keep excluded; never redistribute |

Owner-action checklist: (1) BRISC acquisition record, (2) BraTS route/date/DUA text, (3) institutional exemption determination if required, (4) final ethics/consent wording approval, (5) confirm no dataset files leave the machine.
