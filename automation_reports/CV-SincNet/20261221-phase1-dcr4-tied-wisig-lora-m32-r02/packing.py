"""Losslessly store TWC3's integer codes in bit planes. No dataset or fitting required."""
import argparse
import json
from pathlib import Path

import torch


def pack_codes(codes):
    if codes.dtype!=torch.int16 or int(codes.min())<0 or int(codes.max())>=512:
        raise ValueError("Expected nonnegative nine-bit TWC3 values")
    width = max(int(codes.max()).bit_length(),1)
    v = codes.flatten()
    padded = torch.nn.functional.pad(v,(0,(-len(v))%8)).reshape(-1,8)
    bit = torch.arange(8,dtype=torch.int16)
    return torch.stack([((((padded>>i)&1)<<bit).sum(1)).byte() for i in range(width)])


def unpack_codes(data,shape):
    n = shape.numel()
    if data.dtype!=torch.uint8 or data.ndim!=2 or not 1<=len(data)<=9 or data.size(1)!=(n+7)//8:
        raise ValueError("Incorrect packed index geometry")
    result = torch.zeros((data.size(1),8),dtype=torch.int16)
    bit = torch.arange(8,dtype=torch.int16)
    for i,plane in enumerate(data):
        result |= ((plane[:,None].short()>>bit)&1)<<i
    return result.flatten()[:n].reshape(shape).contiguous()


def decode(state,prototype):
    return {k:unpack_codes(v,prototype[k].shape) if k.endswith(".codes") else v
            for k,v in state.items()}


def convert(source,target):
    original = torch.load(source,map_location="cpu",weights_only=True)
    data = {k:pack_codes(t) if k.endswith(".codes") else t
            for k,t in original.items()}
    with target.open("xb") as f:
        torch.save(data,f)
    saved = torch.load(target,map_location="cpu",weights_only=True)
    recovered = decode(saved,original)
    assert set(original)==set(recovered)
    for k,x in original.items():
        y = recovered[k]
        assert (x.shape==y.shape and x.dtype==y.dtype and
                torch.equal(x.contiguous().reshape(-1).view(torch.uint8),
                            y.contiguous().reshape(-1).view(torch.uint8))),k
    def size(q,only_codes=False):
        return sum(t.element_size()*t.numel() for k,t in q.items()
                   if not only_codes or k.endswith(".codes"))
    return dict(entries=len(recovered),exact_entries=len(original),
                coefficient_tensors=sum(k.endswith(".codes") for k in data),
                index_entries=sum(v.numel() for k,v in original.items() if k.endswith(".codes")),
                raw_state_bytes=size(original),packed_state_bytes=size(data),
                raw_index_bytes=size(original,True),packed_index_bytes=size(data,True),
                original_file_bytes=source.stat().st_size,packed_file_bytes=target.stat().st_size)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("target",type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps({s:convert(a.source/f"{s}-TWC3.pt",a.target/f"{s}-TWC3.pt")
                      for s in ("wisig","lora")}))
