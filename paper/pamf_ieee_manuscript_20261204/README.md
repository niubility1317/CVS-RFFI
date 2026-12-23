# PAMF manuscript

The current paper is **main_revised.pdf**. Its IEEE journal source is **main.tex**.
The manuscript compares direct identification on WiSig and LoRa, tests two parameter-matched networks on WiSig and reports a five-row waveform-stage comparison with frozen PAMF. See EVIDENCE_AND_PENDING.md for the data provenance, figure sources and scope of each experiment.

## Build the paper

Run these commands from this directory using a standard TeX Live or MiKTeX installation. The IEEEtran class, bibliography style and PDF figures are included. Python is optional for compilation.

```text
pdflatex -jobname=main_revised -interaction=nonstopmode -halt-on-error main.tex
bibtex main_revised
pdflatex -jobname=main_revised -interaction=nonstopmode -halt-on-error main.tex
pdflatex -jobname=main_revised -interaction=nonstopmode -halt-on-error main.tex
```

## Figures and verification

- Figures 1 and 2 use the editable scene components and the system drawing in `build_overview.py`. Run it to regenerate the combined SVGs. The input artwork retains its historical labels. The composition step supplies the current inference labels.
- The block-level PAMF encoder is in `figures/pamf_network_selected.svg`. Run `python build_network_figures.py` to export the three SVGs with PyMuPDF and headless Chrome or Chromium. Pass the browser executable as the first argument when needed.
- Run `python build_report_figures.py` with NumPy, pandas and Matplotlib to rebuild the cross-dataset and source-receiver plots. The original architecture comparison PDF is paired with both the seed and summary tables.
- Run `python verify_pamf.py`, `python verify_phase1_expansion.py` and `python verify_complexity_table.py` in this directory to check the current tables and matched comparisons. The scripts use NumPy and pandas.
- `python package_project.py OUTPUT.zip` writes a portable copy of the active sources and evidence to a new archive.
