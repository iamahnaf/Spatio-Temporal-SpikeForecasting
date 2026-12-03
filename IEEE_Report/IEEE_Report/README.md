# IEEE Report — Compilation Guide

## Files in this folder

| File | Description |
|---|---|
| `main.tex` | Main IEEE-format LaTeX source file |
| `references.bib` | BibTeX bibliography with all 13 citations |
| `figures/` | All figures used in the paper |

## Figures

| Filename | Used in paper as | Source |
|---|---|---|
| `fig_eda.png` | Figure 1 (EDA collage) | collage_01_eda.png |
| `fig_pipeline.jpg` | Figure 2 (Pipeline) | system_architecture_pipeline.jpg |
| `fig_features.png` | Figure 3 (Feature Engineering) | collage_03_feature_engineering.png |
| `fig_mining.png` | Figure 4 (Pattern Mining) | collage_04_pattern_mining.png |
| `fig_modeling.png` | Figure 5 (PR/ROC + Confusion) | collage_05_modeling.png |
| `fig_results.png` | Figure 6 (Model comparison) | 05_model_performance_comparison.png |
| `fig_shap.png` | Figure 7 (SHAP beeswarm) | shap_combined_t1.png |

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
- Packages: cite, amsmath, graphicx, booktabs, multirow, microtype, hyperref
