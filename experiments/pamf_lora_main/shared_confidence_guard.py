"""Packet-local, frozen-default-head selection of a restored IQ signal."""
import torch


def select_signal(anchor, restored, anchor_logits, restored_logits):
    if anchor.shape != restored.shape or anchor.ndim != 2 or not anchor.is_complex():
        raise ValueError('Matching complex current-packet signals required')
    if anchor_logits.ndim != 2 or anchor_logits.shape != restored_logits.shape or len(anchor_logits) != len(anchor):
        raise ValueError('Matching default-head logits required')
    if not torch.isfinite(anchor_logits).all() or not torch.isfinite(restored_logits).all():
        raise ValueError('Finite default-head logits required')
    anchor_conf = anchor_logits.softmax(-1).max(-1).values
    restored_conf = restored_logits.softmax(-1).max(-1).values
    choose_restored = restored_conf > anchor_conf
    return torch.where(choose_restored[:, None], restored, anchor)
