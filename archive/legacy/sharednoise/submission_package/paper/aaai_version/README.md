# AAAI 2027 Submission: SharedNoise

## Compilation

1. Clone Overleaf template:
   ```
   git clone https://www.overleaf.com/project/6574f1c8c1f3b4f4c3b4f4c3
   ```
   Or download from: https://www.overleaf.com/latex/templates/aaai-2026-press-formatting-instructions-for-authors-using-latex/qnpmwrzmddjj

2. Copy `aaai2026.sty` into this directory

3. Compile with PDFLaTeX:
   ```
   pdflatex paper.tex
   bibtex paper
   pdflatex paper.tex
   pdflatex paper.tex
   ```

## Files

- `paper.tex` — Main paper (7 pages + references)
- `references.bib` — Bibliography
- `aaai2026.sty` — AAAI style file (download from Overleaf)

## Pre-submission Checklist

- [ ] Add aaai2026.sty to directory
- [ ] Compile and verify 7-page limit (excluding references)
- [ ] Verify all figures render correctly
- [ ] Anonymize PDF metadata (pdftool or equivalent)
- [ ] Fill out AAAI reproducibility checklist
- [ ] Verify double-blind: no author names, affiliations, or identifying acknowledgments
- [ ] Run grammar/spell check

## Post-Acceptance

- [ ] Switch `\usepackage[submission]{aaai2026}` to `\usepackage{aaai2026}`
- [ ] Add author names, affiliations
- [ ] Add AAAI copyright footer
- [ ] Submit camera-ready

## Key Dates (Estimated for AAAI 2027)

| Milestone | Est. Date |
|-----------|-----------|
| Abstract | July 2026 |
| Full Paper | August 2026 |
| Author Feedback | October 2026 |
| Decision | November 2026 |
| Camera-Ready | November 2026 |
| Conference | January 2027 |
