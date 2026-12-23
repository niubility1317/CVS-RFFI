# PAMF manuscript

The current paper is **PAMF_IEEE.pdf**. Its IEEE journal source is **main.tex**. The 13-page paper is self-contained. The optional four-page **supplement.pdf** provides additional derivations and implementation details.
The manuscript compares direct identification on WiSig and LoRa, tests two parameter-matched networks on WiSig and reports a five-row waveform-stage comparison with frozen PAMF. See EVIDENCE_AND_PENDING.md for the data provenance, figure sources and scope of each experiment.

## Build the paper

Run these commands from this directory using a standard TeX Live or MiKTeX installation. The IEEEtran class, bibliography style and PDF figures are included. Python is optional for compilation.

```text
pdflatex -jobname=PAMF_IEEE -interaction=nonstopmode -halt-on-error main.tex
bibtex PAMF_IEEE
pdflatex -jobname=PAMF_IEEE -interaction=nonstopmode -halt-on-error main.tex
pdflatex -jobname=PAMF_IEEE -interaction=nonstopmode -halt-on-error main.tex
```

To build the optional supplement, run `pdflatex -interaction=nonstopmode -halt-on-error supplement.tex` twice.

## Figures and verification

- Figure 1 combines the ground and satellite scene components. Run `python build_overview.py` to regenerate `figures/ground_to_space_overview.svg`.
- Figures 2 and 3 are the editable network drawings in `figures/pamf_network_selected.svg` and `figures/pagr_network.svg`. Run `python build_network_figures.py` to export the three SVGs with PyMuPDF and headless Chrome or Chromium. Pass the browser executable as the first argument when needed.
- Run `python build_report_figures.py` with NumPy, pandas and Matplotlib to rebuild Figures 4–6 and `data/architecture_joint.csv`. Figure 4 places the parameter-matched networks first and shows model size, counted operations, accuracy and macro-F1 for all 15 networks. Raw paired results remain in `data/matched_ce_seeds.csv`.
- Table II reports the 14 partition and training-budget settings, with receiver keys and cross-receiver counts. The underlying records are in `data/receiver_partitions.csv`. Table III separates the common LoRa IQ input from each method's preprocessing. Supplementary Table SII gives the 50-epoch training schedule.
- Run `python verify_pamf.py`, `python verify_phase1_expansion.py` and `python verify_complexity_table.py` in this directory to check the current tables and matched comparisons. The scripts use NumPy and pandas.
- `python package_project.py OUTPUT.zip` writes a portable copy of the active sources and evidence to a new archive.
