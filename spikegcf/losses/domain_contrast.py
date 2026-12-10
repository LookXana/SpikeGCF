"""Established source-domain supervised contrastive objective (no target input).

Only same-label, different-domain pairs are positives. Comparisons include any
other-label OR different-domain sample, excluding self comparisons. Same-label,
same-domain pairs are neither positives nor negatives. Complexity is O(N**2).
"""
import math
from numbers import Real

import torch
import torch.nn.functional as F


_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def cross_domain_supcon(features, labels, domains, temperature=.1, anchor_weights=None):
    """Return a weighted mean of eligible anchors' mean positive log losses.

    Args:
        features: Finite floating tensor [N, D], with N and D positive.
        labels, domains: Nonnegative integer tensors [N] on features.device.
        temperature: Finite positive real scalar.
        anchor_weights: Optional finite nonnegative floating tensor [N], on the
            same device. Weights apply to anchors, not comparison samples; the
            denominator of the weighted mean uses eligible anchor weights only.

    Half/bfloat16 inputs compute in float32; float64 inputs stay float64. Zero
    feature rows normalize to zero. An empty positive set or zero total eligible
    weight returns a scalar connected to features with finite zero gradients.
    Padding must be removed by the caller; -1 labels/domains are rejected.
    No target-domain observations, adversarial head, or random state are used.
    """
    if not isinstance(features, torch.Tensor):
        raise TypeError('features must be a tensor')
    if features.ndim != 2 or features.shape[0] <= 0 or features.shape[1] <= 0:
        raise ValueError('features must have shape [N, D] with N and D positive')
    if features.dtype not in _FLOAT_DTYPES:
        raise TypeError('features must have a real floating dtype')
    if not torch.isfinite(features).all():
        raise ValueError('features must be finite')
    n = features.shape[0]
    for name, values in (('labels', labels), ('domains', domains)):
        if not isinstance(values, torch.Tensor):
            raise TypeError(name + ' must be a tensor')
        if values.ndim != 1 or values.shape[0] != n:
            raise ValueError(name + ' must have shape [N]')
        if values.device != features.device:
            raise ValueError(name + ' must be on features.device')
        if values.dtype not in _INTEGER_DTYPES:
            raise TypeError(name + ' must have an integer dtype (not bool)')
        if (values < 0).any():
            raise ValueError(name + ' must be nonnegative; remove padding first')
    if isinstance(temperature, bool) or not isinstance(temperature, Real):
        raise TypeError('temperature must be a finite positive real scalar')
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')
    if anchor_weights is not None:
        if not isinstance(anchor_weights, torch.Tensor):
            raise TypeError('anchor_weights must be a tensor')
        if anchor_weights.ndim != 1 or anchor_weights.shape[0] != n:
            raise ValueError('anchor_weights must have shape [N]')
        if anchor_weights.device != features.device:
            raise ValueError('anchor_weights must be on features.device')
        if anchor_weights.dtype not in _FLOAT_DTYPES:
            raise TypeError('anchor_weights must have a real floating dtype')
        if not torch.isfinite(anchor_weights).all() or (anchor_weights < 0).any():
            raise ValueError('anchor_weights must be finite and nonnegative')

    # Disable outer AMP as well: promoted half inputs must not be autocast back
    # to half during matrix multiplication. This works with torch 2.0 on CPU.
    with torch.autocast(device_type=features.device.type, enabled=False):
        x = features if features.dtype == torch.float64 else features.float()

        def connected_zero():
            # Multiplication before reduction avoids overflow for huge inputs.
            zero = (x * 0).sum()
            if anchor_weights is not None:
                zero = zero + (anchor_weights * 0).sum().to(dtype=x.dtype)
            return zero

        same_label = labels[:, None] == labels[None, :]
        different_domain = domains[:, None] != domains[None, :]
        positives = same_label & different_domain
        comparisons = (~same_label | different_domain)
        comparisons.fill_diagonal_(False)
        eligible = positives.any(dim=1)
        if anchor_weights is not None:
            eligible = eligible & (anchor_weights > 0)
        if not eligible.any():
            return connected_zero()

        # Scale first so L2 normalization cannot overflow on large finite rows.
        # The zero-row scale is one, preserving finite derivatives at zero.
        scale = x.abs().amax(dim=1, keepdim=True)
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        unit = F.normalize(x / scale, p=2, dim=1)
        logits = (unit[eligible] @ unit.T) / temperature
        comparisons = comparisons[eligible]
        positives = positives[eligible]
        # Center before logsumexp to retain small log probabilities when cosine
        # logits are large. Every selected row has at least one comparison.
        row_max = logits.masked_fill(~comparisons, -torch.inf).amax(dim=1, keepdim=True)
        logits = logits - row_max.detach()
        log_denominator = torch.logsumexp(logits.masked_fill(~comparisons, -torch.inf),
                                          dim=1, keepdim=True)
        log_probability = logits - log_denominator
        per_anchor = -log_probability.masked_fill(~positives, 0).sum(dim=1)
        per_anchor = per_anchor / positives.sum(dim=1)
        if anchor_weights is None:
            return per_anchor.mean()
        weights = anchor_weights[eligible]
        # Rescale in the weights' original precision before casting to avoid
        # overflow for finite float64 weights paired with float32 features.
        weights = (weights / weights.max()).to(dtype=x.dtype)
        return (per_anchor * weights).sum() / weights.sum()
