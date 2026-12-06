"""Explicit training-only regularizers for a reference-context SNN follow-up.

APIs:
    legacy_hgr(features_triplet): exact original SoftHGRLoss, no labels.
    legacy_dsc(logits, labels): exact original MultiDSCLoss default settings.
    centered_hgr(features_triplet): NEW centered, feature-covariance objective.

The parent supplies three aligned, valid [N, D] feature tensors. Stream features
[B, L, D] must be selected/flattened with a shared validity mask by the caller;
this module installs no hooks and does not select samples or run training.
HGR takes no labels. The caller chooses whether/when to add these training
objectives and may guard input finiteness before calling them.

Snapshot dependencies: this file, Loss/SoftHGRLoss.py, Loss/MultiDSCLoss.py,
and the PyTorch version. The legacy wrappers intentionally import those source
classes and preserve their math, reductions, errors, and numerical behavior.
There are no silent fixes, detachments, dtype conversions, or loss weights.

Actual legacy HGR for [N, D] inputs (nondegenerate sizes):
    C_i = torch.cov(X_i)  # default rowvar=True: [N, N], observations along D
    L = -sum_{i<j}(sum(X_i * X_j)/N - trace(C_i @ C_j)/(2*N))/N
It sums rather than averages the three pairs. Its covariance term has an extra
1/N before the final 1/N division. Its dot term is uncentered. Thus a globally
constant feature can have zero covariance but a nonzero dot contribution;
size/offset effects follow these equations, not a claimed downstream benefit.
Legacy degenerate-size behavior is deliberately left to the original class.

Centered HGR is NEW math and scale, not paper-identical or legacy-equivalent:
    Xc_i = X_i - mean(X_i, dim=0)
    S_i = Xc_i.T @ Xc_i / (N - 1)  # [D, D]
    L = mean_{i<j}[-sum(Xc_i * Xc_j)/(N*D)
                    + 0.5*sum(S_i * S_j)/D]
For symmetric S_i, sum(S_i*S_j) equals trace(S_i @ S_j). Division by D
normalizes both terms per feature dimension; it does not guarantee invariant
values under arbitrary changes in D or feature dependence. Constants along
samples yield zero (no negative alignment reward). Common feature rescaling
by a multiplies the alignment term by a**2 and covariance term by a**4.
N and N-1 normalization and sample covariance still permit sample-size effects.
No validation-gain or training-stability claim is made for this objective.

For three modalities, centered HGR forms each covariance once: O(N*D**2)
time and O(N*D + D**2) intermediate storage, plus O(D**2) per covariance
inner product. It forms neither an [N,N] covariance nor a covariance matrix
product, avoiding both the legacy O(N**3) trace-product computation and an
O(D**3) feature-covariance trace-product computation. It can still be costly
for large D; this is a computational form, not a measured speedup.
"""

from typing import Sequence, Tuple

import torch
from torch import Tensor

from .MultiDSCLoss import MultiDSCLoss
from .SoftHGRLoss import SoftHGRLoss

__all__ = ["legacy_hgr", "legacy_dsc", "centered_hgr"]


def legacy_hgr(features_triplet: Sequence[Tensor]) -> Tensor:
    """Delegate exactly to SoftHGRLoss()(text, audio, video).

    A fresh, parameter-free module isolates the original mutable num_samples
    attribute. No validation/centering changes the legacy implementation.
    """
    return SoftHGRLoss()(*features_triplet)


def legacy_dsc(logits: Tensor, labels: Tensor) -> Tensor:
    """Original DSC: alpha=1.5, smooth=0.5, reduction='mean'.

    Logits are [N, C]; labels are [N] integer class indices. Input handling
    and exceptions are delegated unchanged to the original implementation.
    """
    return MultiDSCLoss()(logits, labels)


def _validate_triplet(features_triplet: Sequence[Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
    if not isinstance(features_triplet, (tuple, list)) or len(features_triplet) != 3:
        raise ValueError("features_triplet must be a tuple or list of exactly three tensors")
    for index, feature in enumerate(features_triplet):
        if not isinstance(feature, Tensor):
            raise TypeError(f"feature {index} must be a torch.Tensor")
        if feature.ndim != 2:
            raise ValueError(f"feature {index} must have shape [N, D], got {tuple(feature.shape)}")
        if not feature.is_floating_point():
            raise TypeError(f"feature {index} must have a floating-point dtype")
        if feature.shape[0] == 0 or feature.shape[1] == 0:
            raise ValueError("N and D must both be positive; empty features are unsupported")
    first = features_triplet[0]
    for index, feature in enumerate(features_triplet[1:], start=1):
        if feature.shape != first.shape:
            raise ValueError(f"feature {index} must match [N, D]={tuple(first.shape)}")
        if feature.device != first.device:
            raise ValueError(f"feature {index} must share device {first.device}")
        if feature.dtype != first.dtype:
            raise TypeError(f"feature {index} must share dtype {first.dtype}")
    return tuple(features_triplet)


def centered_hgr(features_triplet: Sequence[Tensor]) -> Tensor:
    """Return the mean of three centered pair losses, normalized by D.

    Accepts a tuple/list of exactly three dense floating [N, D] tensors with
    matching shape, dtype, and device. N=0 or D=0 raises ValueError. N=1 returns
    a scalar zero connected to all three inputs, so backward gives zero
    gradients. Finite input checking is the caller's responsibility. No labels
    or implicit precision promotion are used; choose a suitable dtype upstream.
    """
    features = _validate_triplet(features_triplet)
    num_samples, num_features = features[0].shape
    if num_samples == 1:
        # Multiply before summing so finite, large inputs cannot overflow the sum.
        return sum((feature * 0.0).sum() for feature in features)

    centered = [feature - feature.mean(dim=0, keepdim=True) for feature in features]
    covariances = [feature.T @ feature / (num_samples - 1) for feature in centered]
    pair_losses = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        alignment = (centered[i] * centered[j]).sum() / (num_samples * num_features)
        covariance_penalty = 0.5 * (covariances[i] * covariances[j]).sum() / num_features
        pair_losses.append(-alignment + covariance_penalty)
    return torch.stack(pair_losses).mean()
