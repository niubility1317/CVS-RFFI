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


def select_among(signals, logits):
    """Select an actual IQ packet by per-packet confidence; first input wins a tie."""
    if not signals or len(signals) != len(logits):
        raise ValueError('Matching signal and logits lists required')
    shape = signals[0].shape
    if len(shape) != 2 or any(s.shape != shape or not s.is_complex() for s in signals):
        raise ValueError('Matching complex packet signals required')
    if any(v.ndim != 2 or len(v) != shape[0] or v.shape != logits[0].shape or not torch.isfinite(v).all() for v in logits):
        raise ValueError('Finite matching default-head logits required')
    confidence = torch.stack([v.softmax(-1).max(-1).values for v in logits], dim=1)
    chosen = confidence.argmax(1)
    return torch.stack(signals, dim=1)[torch.arange(shape[0], device=chosen.device), chosen]
