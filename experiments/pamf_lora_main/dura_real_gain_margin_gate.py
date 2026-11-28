"""Choose a restoration with a fixed packet-only frozen-reader margin rule."""


def choose_parent(baseline_logits, parent_logits):
    baseline=baseline_logits.softmax(-1).topk(2,dim=-1).values
    parent=parent_logits.softmax(-1).topk(2,dim=-1).values
    return (parent[:,0]-parent[:,1]) > (baseline[:,0]-baseline[:,1])
