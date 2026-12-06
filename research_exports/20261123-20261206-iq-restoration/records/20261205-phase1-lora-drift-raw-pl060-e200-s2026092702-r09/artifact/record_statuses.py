import subprocess
import sys
entries = [
 ('20261205-phase1-lora-riei-adamwd-pl-s2026092702-r07','RUNNING','release/submit.json','Verified source smoke and running training on GPU0; independent scorer started.'),
 ('20261205-phase1-lora-ibrff-lrschedule-pl-s2026092702-r08','RUNNING','release/submit.json','Verified source smoke and running training on GPU6; independent scorer started.'),
 ('20261205-phase1-lora-drift-raw-pl060-e200-s2026092702-r09','RUNNING','release/submit.json','Verified source smoke and running training on GPU4; independent scorer started.'),
 ('20261205-phase1-lora-drift-raw-pl-s2026092702-r05','ANALYZED','readout/scores-drift-2026092702.json','Frozen 30000-packet prediction independently scored; source health and PL recorded.'),
 ('20261205-phase1-lora-drift-raw-balanced-pl-s2026092702-r06','ANALYZED','readout/scores-drift-2026092702.json','Frozen 30000-packet prediction independently scored; source health and zero PL acceptance recorded.'),
 ('20261205-phase1-lora-star-b-warm40-pl-s2026092702-r04','ANALYZED','readout/scores-star_b-2026092702.json','Frozen 30000-packet prediction independently scored; source health and PL recorded.'),
]
for run,status,path,note in entries:
 evidence='project:/local_artifacts/'+run+'/'+path
 subprocess.run([sys.executable,'project:/tools/experiment_registry.py','record',run,'--status',status,'--evidence',evidence,'--note',note],cwd='project:',check=True,creationflags=subprocess.CREATE_NO_WINDOW)
 print('RECORDED',run,status,flush=True)
