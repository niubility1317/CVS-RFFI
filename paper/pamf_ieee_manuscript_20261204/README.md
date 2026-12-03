# PAMF manuscript

Working IEEE journal manuscript. See `EVIDENCE_AND_PENDING.md` for source identities, verification status, and items to complete before submission.

Compile in this directory with TeX Live or MiKTeX. The unmodified IEEEtran class
and bibliography style are included, with their original LPPL notices:

```text
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The PDF figures and bibliography are included. The ground-to-space overview also includes the selected editable SVG; its landscape and vehicle artwork are embedded raster layers, while its labels, boxes, waveforms, and connectors remain vector elements. The illustration is a conceptual deployment setting; the reported experiments use terrestrial measurements with simulated channels. The source data in `data/` support the tables and plots; rebuilding the quantitative figures additionally requires Python, pandas, and Matplotlib.
