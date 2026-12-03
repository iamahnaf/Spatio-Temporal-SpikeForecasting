# IEEE Report — Compilation Guide

## Files in this folder

| File | Description |
|---|---|
| `main.tex` | Main IEEE-format LaTeX source file |
| `references.bib` | BibTeX bibliography with all 16 citations |
| `figures/` | All 5 figures used in the paper |

## Figures

| Filename | Used in paper as | Source |
|---|---|---|
| `fig_eda.png` | Figure 1 (EDA collage) | `figures/collage_01_eda.png` |
| `fig_pipeline.jpg` | Figure 2 (System pipeline) | `figures/system_architecture_pipeline.jpg` |
| `fig_mining.png` | Figure 3 (Pattern mining) | `figures/collage_04_pattern_mining.png` |
| `fig_modeling.png` | Figure 4 (ROC and Precision-Recall curves on 2026 test set) | Generated from `notebooks/test_predictions/` |
| `fig_shap.png` | Figure 5 (TreeSHAP beeswarm + bar for t+1h) | `notebooks/shap_plots/shap_combined_t1.png` |

## Compilation (requires LaTeX)

### Option 1: Overleaf (Recommended, no install needed)
1. Zip the entire `IEEE_Report` folder
2. Go to https://overleaf.com -> New Project -> Upload Project
3. Upload the zip file
4. Overleaf compiles automatically

### Option 2: Local (TeX Live / MiKTeX)
```
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

### Option 3: latexmk (easiest local)
```
latexmk -pdf main.tex
```

## Requirements
- IEEEtran document class (included in TeX Live and MiKTeX)
- Packages: cite, amsmath, amssymb, amsfonts, graphicx, textcomp, xcolor, booktabs, multirow, microtype, url, hyperref, doi
