# PAMF manuscript

Working IEEE journal manuscript. The current compiled draft is `main_revised.pdf`. See `EVIDENCE_AND_PENDING.md` for source identities, verification status, and items to complete before submission.

Compile in this directory with TeX Live or MiKTeX. The unmodified IEEEtran class
and bibliography style are included, with their original LPPL notices:

```text
pdflatex -jobname=main_revised -interaction=nonstopmode -halt-on-error main.tex
bibtex main_revised
pdflatex -jobname=main_revised -interaction=nonstopmode -halt-on-error main.tex
pdflatex -jobname=main_revised -interaction=nonstopmode -halt-on-error main.tex
```

The PDF figures and bibliography are included. The ground-to-space overview also includes the selected editable SVG; its landscape and vehicle artwork are embedded raster layers, while its labels, boxes, waveforms, and connectors remain vector elements. The illustration is a conceptual deployment setting; the reported experiments use terrestrial measurements with simulated channels. The source data in `data/` support the tables and plots; rebuilding the quantitative figures additionally requires Python, pandas, and Matplotlib.

The selected PAMF and DURA network figures are included as editable SVGs and publication PDFs. Run `python build_report_figures.py` to redraw the three report-derived figures from the included summaries. Their underlying numerical tables are preserved in `evidence/report_figure_source_tables.tex`. Run `python verify_results.py` and `python verify_phase1_expansion.py` to check the numerical results against the packaged source summaries.
