import io,sys
import contextlib
import numpy as np
import bindings as b
import physical_traces as q
import pairs
side=sys.argv[1]
if side not in b.SIDES:
    raise ValueError(side)
with contextlib.redirect_stdout(sys.stderr):
    if side=='wisig':
        b.PARENT=b.RUNS/b.RX_RUN
    pairs.api=b.sim_imports()
    x,rx,_=b.roles(side,'U_s')
    ids=b.held_ids(side).reshape(5,60)[:,:10].ravel()
    y_out=[]
    target=[]
    for view in b.VIEWS[1:]:
        old=np.load(b.PARENT/side/'R0'/(view+'.npy'),mmap_mode='r',allow_pickle=False)
        compare=old[np.arange(300).reshape(5,60)[:,:10].ravel()]
        for j,ref in zip(ids,compare):
            y,s,w,m,t=pairs.render(side,x[j],'held-'+str(j),rx[j],view,trace_only=True)
            np.testing.assert_allclose(y,ref[0],rtol=1e-5,atol=2e-6)
            np.testing.assert_allclose(s,ref[1],rtol=1e-5,atol=2e-6)
            y_out.append(y)
            target.append(q.summarize(w,m,t))
buf=io.BytesIO()
np.savez(buf,side=side,y=np.stack(y_out),trace=np.stack(target))
sys.stdout.buffer.write(buf.getvalue())