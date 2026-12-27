"""Reference disagreement for matched source channel or independent propagation."""
import sys,os,json
os.environ["CUDA_VISIBLE_DEVICES"]=""
import torch
import frame_guard_run as source
torch.set_num_threads(2)
side=sys.argv[1]
if side=="wisig":
 import rx_run
 rx_run.bind()
ids,groups=source.assignment(side)
out=[]
for j in range(16):
 item=source.bank.source(side,j,ids)
 scores=item['data']['teacher_scores'][:3600]
 pairs=torch.arange(1800)
 ref=item['clean'][pairs//6].argmax(1)
 h=scores[:1800].argmax(1)
 for shift in range(6):
  other=1800+(pairs//6)*6+(pairs%6+shift)%6
  k=scores[other].argmax(1)
  out.append([j,shift,int((h!=k).sum()),int(((h==ref)&(k!=ref)).sum()),int(((k==ref)&(h!=ref)).sum()),int(((h!=ref)&(k!=ref)).sum())])
print(json.dumps(out))
