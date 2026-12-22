"""Verify exported parameters, buffers and side-independent architecture after scoring."""
import json
from pathlib import Path
import torch
import rca5_decision_bridge_run as task


def inspect():
    root = task.ROOT
    assert (root/"finished.json").is_file()
    entries = []
    for k in task.q.KEYS:
        reference = None
        for side,n in (("wisig",256),("lora",8192)):
            row = root/side/k
            meta = json.loads((row/"frozen.json").read_text())
            model = task.restore(side,k)
            sig = [(name,p.shape,p.dtype) for name,p in model.named_parameters()]
            if reference is not None:
                assert sig==reference
            reference = sig
            raw = torch.load(str(row/"final.pt"),map_location="cpu",weights_only=True,mmap=True)
            assert raw.keys()==model.state_dict().keys()
            buffers = {name for name,_ in model.named_buffers()}
            count = sum(t.numel() for t in model.parameters())
            real = sum(v.numel()*(2 if v.is_complex() else 1) for v in raw.values())
            bytes_state = sum(v.element_size()*v.numel() for v in raw.values())
            assert count==meta["parameters"] and real==meta["real_scalars"] and count<12565827
            assert bytes_state==meta["state_bytes"]
            assert not any(".codes" in key or "parametrizations." in key for key in raw)
            geometry = {name for name,v in raw.items() if not (v.is_floating_point() or v.is_complex())}
            expected = {"decision.parent.library.dsp."+name for name in ("crop","edges")} if side=="lora" else set()
            assert geometry==expected and geometry<=buffers
            if geometry:
                teacher = torch.load(meta["parent"],map_location="cpu",weights_only=True,mmap=True)
                for name in geometry:
                    original = teacher[name.replace("decision.","base.",1)]
                    assert raw[name].dtype==torch.int64 and torch.equal(raw[name],original)
            y = torch.randn(2,n,dtype=torch.complex64)
            with torch.no_grad():
                out = model(y)
                assert out.shape==y.shape and out.isfinite().all()
                torch.testing.assert_close(out[:1],model(y[:1]),atol=.001,rtol=.001)
            entries.append(dict(side=side,key=k,parameters=count,parameter_tensors=len(sig),
                                fixed_tensors=len(buffers),state_scalars=real,state_bytes=bytes_state,
                                weight_indices=0,geometry_indices=sum(raw[g].numel() for g in geometry),
                                file_bytes=(row/"final.pt").stat().st_size,
                                input_length=n,teacher=meta["parent_key"],steps=meta["steps"]))
    return entries


if __name__=="__main__":
    torch.manual_seed(3279)
    torch.set_num_threads(2)
    print(json.dumps(inspect()))
