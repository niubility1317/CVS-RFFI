"""Replay an FP32 training step without changing the packet sampler or scheduler."""
import torch


class CapturedStep:
    """Capture forward, backward and gradient clipping. Check before every AdamW update."""
    def __init__(self, net, objective, batch):
        self.params = list(net.parameters())
        self.inputs = tuple(t.detach().clone() for t in batch)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        # N4/N5 have no running statistics, dropout, or other mutable forward state.
        # These calls use the first scheduled batch, and do not step or advance the sampler.
        with torch.cuda.stream(stream):
            for _ in range(3):
                net.zero_grad(set_to_none=True)
                self.forward_backward(objective)
            net.zero_grad(set_to_none=True)
            with torch.cuda.graph(self.graph,stream=stream):
                self.loss,self.norm,self.keep = self.forward_backward(objective)
        torch.cuda.current_stream().wait_stream(stream)

    def forward_backward(self, objective):
        loss, keep = objective(*self.inputs)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=False)
        return loss.detach(),norm,keep

    def __call__(self,batch):
        for dest,src in zip(self.inputs,batch,strict=True):
            dest.copy_(src)
        # Backward was captured with gradients initially None. Replay overwrites
        # the same gradient buffers, whose addresses must remain valid for AdamW.
        self.graph.replay()
        if not (self.norm.isfinite() & self.loss.isfinite()).item():
            raise FloatingPointError("Nonfinite captured training step")
        return self.loss,self.norm,self.keep
