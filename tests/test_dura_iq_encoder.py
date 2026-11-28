import torch
from experiments.pamf_lora_main.dura_real_gain_iq_encoder import IQPacketEncoder, embedding_pair_loss


def test_source_encoder_normalizes_and_backpropagates():
    torch.manual_seed(3)
    model=IQPacketEncoder()
    x=torch.randn(8,256,dtype=torch.complex64)
    y=x+0.1*torch.randn_like(x)
    z=model(x)
    assert z.shape==(8,64) and torch.allclose(z.norm(dim=1),torch.ones(8),atol=1e-5)
    loss=embedding_pair_loss(model,y,x);loss.backward()
    assert torch.isfinite(loss) and model.net[0].weight.grad.norm()>0
