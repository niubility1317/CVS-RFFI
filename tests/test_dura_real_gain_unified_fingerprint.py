import torch

from experiments.pamf_lora_main.dura_real_gain_unified_fingerprint import (
    FingerprintTeacher,
    feature_error,
    nuisance_coordinates,
    projected_features,
)


def test_remove_receiver_variation_without_erasing_within_receiver_feature():
    clean = torch.tensor([[-3.,-1.],[-3.,1.],[3.,-1.],[3.,1.]])
    coordinates = nuisance_coordinates(clean, per_group=2, rank=4)
    calibrated = projected_features(clean,*coordinates)
    assert coordinates[-1].shape == (1,2)
    torch.testing.assert_close(calibrated[:,0],torch.zeros(4))
    torch.testing.assert_close(calibrated[:,1],clean[:,1])
    torch.testing.assert_close(feature_error(calibrated,calibrated),torch.zeros(4))
    assert (feature_error(-calibrated,calibrated) > 0).all()


def test_packed_frozen_reader_reuses_exact_logits_and_input_gradient():
    def both(value):
        return 2.*value[:,:2],value.unflatten(-1,(2,2))
    teacher = FingerprintTeacher(both)
    waveform = torch.arange(12,dtype=torch.float32).view(3,4).requires_grad_(True)
    packed = teacher.packed(waveform)
    torch.testing.assert_close(packed[:,:2],teacher(waveform))
    torch.testing.assert_close(packed[:,2:],waveform)
    packed[:,2:].sum().backward()
    torch.testing.assert_close(waveform.grad,torch.ones_like(waveform))
