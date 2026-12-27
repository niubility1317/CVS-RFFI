"""Compare R110/R111 with the original R88 implementation on registered target supports only."""
import json
from pathlib import Path
import sys
import numpy as np


def compare(cfg):
    import experiments
    project=Path.cwd().parents[1]
    run=project/'runs'/cfg['run_id']
    ext=project/'runs'/cfg['classifier_ref']/'practical'
    release=project/'releases'/(cfg['r88_run']+'-release')
    if cfg['r88_commit']!='7b9fa1594d96b9d6394f2f081669e4c3a7d52959':
        raise ValueError('Unexpected R88 publication')
    experiments.__path__=[str(release/'experiments'),*experiments.__path__]
    from experiments.pamf_phase2_practical.milkr import scalr_renew as renew
    from experiments.pamf_phase2_practical.io import read,require
    from experiments.osr import named_neighbor as osr
    library=cfg['predictive_model']=='named_library'
    if library:
        from experiments.osr import named_library as lib
    require(Path(renew.__file__).resolve().is_relative_to(release.resolve()) and
            read(ext/'complete.json')['release']==str(release) and read(run/'summary/status.json')['complete'],
            'Unverified R88 reference or incomplete scoring')
    out=[]
    def error(x,y):
        return float(np.max(np.abs(x-y)))
    for n in cfg['stages']:
        i=n-6
        with np.load(run/'osr'/f'state-{n}.npz') as st,np.load(ext/f'local-{i}.npz') as loc, \
             np.load(ext/f'wave-{i}.npz') as wave,np.load(ext/f'neighbor-{i}.npz') as nb:
            require(str(st['version'])==(lib.VERSION if library else osr.VERSION) and str(loc['path'])=='S0Q0'
                    and str(wave['stage'])==str(nb['stage'])==str(loc['version'])
                    and np.array_equal(loc['names'],st['names']) and np.array_equal(loc['ids'],st['ids'])
                    and np.array_equal(loc['y'],np.arange(n*5)//5),'Unaligned support packets')
            mapped={k[2:]:loc[k] for k in loc.files if k.startswith('f_')}
            vec=renew.prism.pamf(mapped)
            raw=renew.Bank.kernel(wave['support'],wave['support'])[0]
            latent=renew.loc.affinity(vec,vec)
            wt=nb['native_weights']
            native=np.tensordot(wt,latent,axes=1)
            ref=renew.near.match(raw,native,loc['y'])[1]
            bank=st['support'].reshape(-1,osr.DEPTH,320)
            fields=osr.channels(bank,bank)
            if library:
                reference=renew.ex.Geometry(**{key:nb['spaces_2_'+key] for key in renew.ex.Geometry.__dataclass_fields__})
                dist=reference.distances(native)[-1]
                model=lib.Library(fields[1:],5)
                sq,_,_,gap=model.distances(fields[1:])
                ours=np.sqrt(sq)
                out.append(dict(n=n,packets=len(bank),pairs=n*len(bank),weight_max=error(wt,model.w),
                                native_distance_max=error(dist,ours),native_distance_mean=float(abs(dist-ours).mean()),
                                same_peak=int((dist.argmin(1)==ours.argmin(1)).sum()),max_opt_gap=float(gap.max())))
                continue
            ours=osr.matches(fields,st[f'native_{n}'],5)[:,1]
            out.append(dict(n=n,packets=len(bank),pairs=n*len(bank),
                            weight_max=error(wt,st[f'native_{n}']),raw_max=error(raw,fields[0]),
                            latent_max=error(latent,fields[1:]),joint_max=error(ref,ours),
                            joint_mean=float(np.mean(abs(ref-ours))),
                            same_peak=int((ref.argmax(1)==ours.argmax(1)).sum())))
    return out


if __name__=='__main__':
    print(json.dumps(compare(json.loads(Path(sys.argv[1]).read_text('utf8'))),allow_nan=False))
