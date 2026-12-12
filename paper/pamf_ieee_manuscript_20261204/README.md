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

The PDF figures and bibliography are included. Figure 1 combines the intended satellite deployment with the ground training procedures for PAMF and DURA. The evaluation uses terrestrial measurements with simulated impairments. The self-contained source is `figures/ground_to_space_overview.svg`. The illustrated scene is an embedded bitmap. Labels, propagation paths, the receiver-by-transmitter matrix, and both training diagrams are editable vector objects. Edit the SVG, then run `python build_overview.py` with PyQt6, PyMuPDF, Arial, and Cambria Math available to export the PDF and PNG. The exporter leaves the SVG intact.

The source data in `data/` support the tables and plots. Rebuilding quantitative figures additionally requires Python, pandas, and Matplotlib.

The selected PAMF and DURA network figures are included as editable SVGs and publication PDFs. Run `python build_report_figures.py` to redraw the three report-derived figures from the included summaries. Their underlying numerical tables are preserved in `evidence/report_figure_source_tables.tex`. Run `python verify_results.py` and `python verify_phase1_expansion.py` to check the numerical results against the packaged source summaries.
