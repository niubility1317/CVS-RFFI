"""Create a portable source-and-PDF archive without build intermediates."""
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parent
if len(sys.argv) != 2:
    raise SystemExit("Usage: python package_project.py OUTPUT.zip")
destination = Path(sys.argv[1]).resolve()
files = [root / name for name in (
    "main.tex", "main_revised.pdf", "references.bib", "IEEEtran.cls", "IEEEtran.bst",
    "README.md", "EVIDENCE_AND_PENDING.md", "REVIEW_LOG.md", "build_figures.py", "build_report_figures.py", "build_overview.py", "build_network_figures.py",
    "verify_results.py", "verify_phase1_expansion.py", "verify_supplement_results.py", "verify_complexity_table.py", "verify_references.py", "package_project.py", "revise_figure_labels.py", "revise_pamf_figure.py", "revise_architecture_comparison.py"
)]
excluded_figures = {"pamf_training.pdf", "pamf_architecture.pdf", "dura_architecture.pdf",
                    "branch_scene_effects.pdf", "branch_scene_effects.png"}
for folder, pattern in (("figures", "*.pdf"), ("figures", "*.png"),
                        ("figures", "*.svg"),
                        ("data", "*.csv"), ("evidence", "*.json"), ("evidence", "*.tex"), ("evidence", "*.csv")):
    files.extend(sorted(path for path in (root / folder).glob(pattern)
                        if folder != "figures" or path.name not in excluded_figures))
missing = [str(path) for path in files if not path.is_file()]
if missing:
    raise SystemExit("Missing package inputs: " + ", ".join(missing))
with ZipFile(destination, "x", compression=ZIP_DEFLATED, compresslevel=9) as archive:
    for path in files:
        archive.write(path, Path(root.name) / path.relative_to(root))
print(f"Created {destination} with {len(files)} files")
