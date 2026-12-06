"""Shared multi-step LIF neuron operators for the reference SNN (PyTorch >= 1.13).

LIF state exists only inside a forward call, independently per modality,
utterance and example. No recurrent state is cached in the module.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class _BinarySpike(torch.autograd.Function):
    """Hard binary forward, arctangent surrogate derivative backward."""

    @staticmethod
    def forward(ctx, voltage):
        ctx.save_for_backward(voltage)
        return (voltage >= 0).to(voltage.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (voltage,) = ctx.saved_tensors
        return grad_output / (1.0 + (math.pi * voltage).square())


class MultiStepLIF(nn.Module):
    """Short, deterministic rate encoding with learnable signed input current.

    Hard spikes use a detached subtractive reset. Gradients still flow through
    each spike's surrogate, the membrane dynamics, current and threshold.
    No ReLU precedes thresholding: silent and active units can both occur.
    """

    def __init__(self, width, steps):
        super().__init__()
        self.steps = steps
        self.current = nn.Linear(width, width)
        nn.init.constant_(self.current.bias, 0.35)
        self.raw_threshold = nn.Parameter(torch.full((width,), math.log(math.expm1(1.0))))
        self.raw_decay = nn.Parameter(torch.full((width,), math.log(0.7 / 0.3)))

    def forward(self, x, mask, enabled=True):
        current = self.current(x)
        valid = mask.unsqueeze(-1)
        if not enabled:
            return F.gelu(current).masked_fill(~valid, 0), x.new_zeros(())
        threshold = F.softplus(self.raw_threshold) + 1e-4
        decay = self.raw_decay.sigmoid()
        membrane = torch.zeros_like(current)
        count = torch.zeros_like(current)
        for _ in range(self.steps):
            membrane = decay * membrane + current
            spike = _BinarySpike.apply(membrane - threshold)
            spike = spike.masked_fill(~valid, 0)
            count = count + spike
            membrane = membrane - spike.detach() * threshold
        rate = count / self.steps
        denominator = (mask.sum() * x.size(-1)).clamp_min(1).to(x.dtype)
        return rate, rate.sum() / denominator
