"""Optional train-only objectives; no dataset access or implicit class mapping.

R-Drop is symmetric prediction KL under two independent dropout forwards.
Soft macro F1 is a differentiable batch surrogate, not the reported discrete F1.
Both are established regularizers; no novelty claim is made here.
"""
import torch
import torch.nn.functional as F


def symmetric_kl(logits_a, logits_b):
    if logits_a.ndim != 2 or logits_a.shape != logits_b.shape or not len(logits_a):
        raise ValueError('Expected two matching nonempty [N,C] logit tensors')
    log_a = F.log_softmax(logits_a.float(), dim=-1)
    log_b = F.log_softmax(logits_b.float(), dim=-1)
    a, b = log_a.exp(), log_b.exp()
    return .5 * ((a - b) * (log_a - log_b)).sum(-1).mean()


def soft_macro_f1_loss(logits, labels):
    if logits.ndim != 2 or labels.shape != logits.shape[:1] or not len(logits):
        raise ValueError('Expected logits[N,C] and valid unpadded labels[N]')
    probabilities = logits.float().softmax(-1)
    target = F.one_hot(labels, num_classes=logits.shape[-1]).to(probabilities.dtype)
    tp = (probabilities * target).sum(0)
    denominator = probabilities.sum(0) + target.sum(0)
    f1 = 2 * tp / denominator.clamp_min(1e-8)
    # Absent classes contribute a constant zero F1; CE remains responsible for
    # rejecting their false positives. Never treat this batch surrogate as eval F1.
    return 1 - f1.mean()
