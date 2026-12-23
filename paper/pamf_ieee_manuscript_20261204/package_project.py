"""Package the current manuscript, editable figures and the tables used for checks."""
from pathlib import Path
import re
import sys
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parent
if len(sys.argv) != 2:
    raise SystemExit("Usage: python package_project.py OUTPUT.zip")
files = [
    "main.tex", "PAMF_IEEE.pdf", "supplement.tex", "supplement.pdf", "references.bib", "IEEEtran.cls", "IEEEtran.bst",
    "README.md", "EVIDENCE_AND_PENDING.md", "REFEREE_REVIEW.md", "package_project.py", "build_network_figures.py",
    "build_report_figures.py", "build_overview.py", "verify_pamf.py",
    "verify_phase1_expansion.py", "verify_complexity_table.py",
    "scene_components/ground-refinements/B1-contours.svg",
    "scene_components/single-leo/S2b-single-LEO.svg",
    "evidence/crossref_metadata.json", "evidence/architecture_efficiency_report_table28.csv",
    "evidence/supplement_heldrx24_scores.csv",
]
tex = (root/"main.tex").read_text(encoding="utf8")
files += re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}",tex)
for name in ("ground_to_space_overview","pamf_network_selected","pagr_network"):
    files.extend([f"figures/{name}.svg", f"figures/{name}.png"])
tables = [
    "architecture_joint.csv",
    "pamf_main.csv",
    "wisig_stages.csv",
    "lora_identifiers.csv",
    "lora_versions.csv",
    "lora_augmentation.csv",
    "lora_augmentation_pairs.csv",
    "lora_receiver_pairs.csv",
    "lora_training.csv",
    "matched_ce_summary.csv",
    "matched_ce_seeds.csv",
    "matched_ce_groups.csv",
    "wisig_main_seeds.csv",
    "lora_main_seeds.csv",
    "wisig_stage_seeds.csv",
    "wisig_subgroups.csv",
    "wisig_training.csv",
    "star_b_all_summary.csv",
    "data_settings.csv",
    "receiver_partitions.csv",
    "receiver_id_mapping.csv",
    "branch_summary.csv",
    "phase1_factorial.csv",
    "phase1_cross_setting.csv",
    "phase1_source_receiver_common6.csv",
    "phase1_u_exposure.csv",
    "report_architecture_crossrx.csv",
    "report_architecture_crossrx_seeds.csv",
]
files.extend("data/"+name for name in tables)
for name in files:
    if not (root/name).is_file():
        raise FileNotFoundError(name)
with ZipFile(Path(sys.argv[1]),"x",compression=ZIP_DEFLATED,compresslevel=9) as bundle:
    for name in files:
        bundle.write(root/name,Path(root.name)/name)
print("Created",sys.argv[1],"with",len(files),"files")
