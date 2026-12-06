"""Reference-context hybrid SNN, implemented with PyTorch 2.0 operations.

Reference attribution: the global/party/emotion equations and fixed-source
post-norm stream design derive from the upstream SpikEmo baseline (MIT,
Copyright (c) 2024 Yu-xm; see the root LICENSE). This is a new implementation,
not a weight-compatible reproduction or a claim of improved validation performance.

This is explicitly a HYBRID analog/spiking, OFFLINE BIDIRECTIONAL classifier.
All modalities use the same bidirectional design on every dataset. The default
residual blend retains raw projection magnitude; optional convex_relu blends raw
projections with rectified recurrent context. Signed LayerNorm inputs still enter
existing MultiStepLIF neurons in both modes. Featurewise rate gates modulate the
analog signal: sigmoid by default, or optional masked temporal softmax. All neuron and
recurrent states are local to one forward call. No labels or calibration data
are inputs. There is no readiness/calibration prerequisite.

Runtime dependency: this file and the shared LIF operators in
efficient_snn.py; no other model module is imported.
Full global context only: positive context_window is rejected, since truncating
attention alone would leave global information in the recurrent states. Dense
cross attention costs O(B*heads*L^2); LIF uses only short local steps (default 4),
not a replicated step axis through the recurrent/attention backbone.
"""

import math
from collections.abc import Mapping
from numbers import Real

import torch
from torch import nn
from torch.nn import functional as F

from .efficient_snn import MultiStepLIF


class _SimpleAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scalar = nn.Linear(dim, 1, bias=False)

    def forward(self, history):
        weights = self.scalar(history).softmax(dim=0)
        return (weights * history).sum(dim=0)


class VectorizedDialogueRNNCell(nn.Module):
    """Reference cell equations, with batched gather/scatter for party updates.

    ``context`` is SimpleAttention over *past* global states (not current g).
    Unselected parties are retained exactly; invalid examples freeze all states.
    Dropout-zero parity with the literal reference is checked by the CPU suite.
    """

    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.g_cell = nn.GRUCell(2 * dim, dim)
        self.p_cell = nn.GRUCell(2 * dim, dim)
        self.e_cell = nn.GRUCell(dim, dim)
        self.attention = _SimpleAttention(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, u, party, g, q, e, context, valid):
        index = party[:, None, None].expand(-1, 1, q.size(-1))
        selected = q.gather(1, index).squeeze(1)
        next_g = self.dropout(self.g_cell(torch.cat((u, selected), -1), g))
        next_party = self.dropout(self.p_cell(torch.cat((u, context), -1), selected))
        next_e = self.dropout(self.e_cell(next_party, e))
        selected = torch.where(valid[:, None], next_party, selected)
        q = q.scatter(1, index, selected[:, None])
        return (torch.where(valid[:, None], next_g, g), q,
                torch.where(valid[:, None], next_e, e))


class _DialogueDirection(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.cell = VectorizedDialogueRNNCell(dim, dropout)

    def forward(self, x, parties, mask, party_count):
        b, length, dim = x.shape
        g, e = x.new_zeros(b, dim), x.new_zeros(b, dim)
        q = x.new_zeros(b, party_count, dim)
        context = x.new_zeros(b, dim)
        log_mass = x.new_full((b, 1), -float('inf'))
        outputs = []
        # SimpleAttention scores depend only on g. Its exact softmax-weighted
        # history can therefore be updated online in O(L), without L^2 history
        # copies or a Python loop over examples/parties. Context precedes g.
        for t in range(length):
            valid = mask[:, t]
            g, q, e = self.cell(x[:, t], parties[:, t], g, q, e, context, valid)
            score = self.cell.attention.scalar(g)
            next_mass = torch.logaddexp(log_mass, score)
            mix = torch.exp(score - next_mass)
            candidate = context + mix * (g - context)
            context = torch.where(valid[:, None], candidate, context)
            log_mass = torch.where(valid[:, None], next_mass, log_mass)
            outputs.append(e.masked_fill(~valid[:, None], 0))
        return torch.stack(outputs, dim=1)


def _layout(speakers, mask):
    """Compact holes and map arbitrary integer speaker IDs once per forward.

    IDs are mapped separately inside each dialogue; numeric values never enter
    learned operations. At most two shape scalars synchronize with the host,
    with no per-party/per-example Python scalar device indexing.
    """
    b, length = mask.shape
    lengths = mask.sum(1)
    size = max(1, int(lengths.max().item()))
    positions = torch.arange(length, device=mask.device).expand(b, -1)
    order = torch.argsort(positions + (~mask).long() * length, dim=1)[:, :size]
    compact_mask = torch.arange(size, device=mask.device)[None] < lengths[:, None]
    rows = torch.arange(b, device=mask.device)[:, None].expand_as(mask)
    pairs = torch.stack((rows[mask], speakers[mask].long()), dim=1)
    unique, inverse = torch.unique(pairs, dim=0, sorted=True, return_inverse=True)
    counts = torch.bincount(unique[:, 0], minlength=b)
    offsets = counts.cumsum(0) - counts
    slots = torch.zeros_like(speakers, dtype=torch.long)
    slots[mask] = inverse - offsets[rows[mask]]
    party_count = max(1, int(counts.max().item()))
    reverse = (lengths[:, None] - 1 - torch.arange(size, device=mask.device)[None]).clamp_min(0)
    return order, compact_mask, slots.gather(1, order), party_count, reverse


def _gather(x, order):
    return x.gather(1, order[:, :, None].expand(-1, -1, x.size(-1)))


class _ModalityEncoder(nn.Module):
    def __init__(self, input_dim, dim, steps, dropout, recurrent_dropout,
                 context_mode='residual', context_mix_init=-2.0, gate_mode='sigmoid'):
        super().__init__()
        self.context_mode = context_mode
        self.gate_mode = gate_mode
        self.project = nn.Linear(input_dim, dim)
        self.forward_rnn = _DialogueDirection(dim, recurrent_dropout)
        self.backward_rnn = _DialogueDirection(dim, recurrent_dropout)
        self.context_project = nn.Linear(2 * dim, dim)
        # Reuse the existing channelwise gate; mode adds no parameters/buffers.
        self.context_mix = nn.Parameter(torch.full((dim,), context_mix_init))
        self.context_dropout = nn.Dropout(dropout)
        self.neuron_norm = nn.LayerNorm(dim)
        self.lif = MultiStepLIF(dim, steps)
        self.rate_norm = nn.LayerNorm(dim)
        self.rate_project = nn.Linear(dim, dim)

    def forward(self, x, mask, layout):
        valid = mask[:, :, None]
        h = self.project(x.masked_fill(~valid, 0)).masked_fill(~valid, 0)
        if layout is not None:
            order, cmask, parties, count, reverse = layout
            compact = _gather(h, order)
            forward = self.forward_rnn(compact, parties, cmask, count)
            backward = self.backward_rnn(_gather(compact, reverse),
                                         parties.gather(1, reverse), cmask, count)
            backward = _gather(backward, reverse)
            contextual = self.context_project(torch.cat((forward, backward), -1))
            contextual = contextual.masked_fill(~cmask[:, :, None], 0)
            restored = torch.zeros_like(h).scatter(
                1, order[:, :, None].expand_as(contextual), contextual)
            if self.context_mode == 'residual':
                # Preserve the original arithmetic and dropout/RNG path exactly.
                h = h + self.context_mix.sigmoid() * self.context_dropout(restored)
            else:
                # Exact convex blend: context_dropout belongs to legacy residual
                # mode only. Both RNN directions run even for near-zero gates.
                g = self.context_mix.sigmoid()
                h = (1 - g) * h + g * F.relu(restored)
        # Signed normalization stays immediately before LIF, including when the
        # context is rectified.
        rate, activity = self.lif(self.neuron_norm(h), mask)
        rate_logits = self.rate_project(self.rate_norm(rate))
        if self.gate_mode == 'temporal_softmax' and layout is not None:
            # Normalize each feature over valid utterances. A finite sentinel
            # avoids NaN on all-pad rows; zero their gates after softmax.
            gate = rate_logits.masked_fill(~valid, torch.finfo(rate_logits.dtype).min).softmax(dim=1)
            gate = gate.masked_fill(~valid, 0)
        else:
            gate = rate_logits.sigmoid()
        return (h * (1 + gate)).masked_fill(~valid, 0), activity


class _CrossAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.output = nn.Linear(dim, dim)

    def forward(self, query, source, mask):
        b, length, dim = query.shape
        def split(value):
            return value.reshape(b, length, self.heads, dim // self.heads).transpose(1, 2)
        q, k, v = split(self.q(query)), split(self.k(source)), split(self.v(source))
        scores = (q @ k.transpose(-1, -2)) * ((dim // self.heads) ** -0.5)
        allowed = mask[:, None, None, :]
        weights = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min).softmax(-1)
        weights = weights * allowed.to(weights.dtype)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
        out = (weights @ v).transpose(1, 2).reshape(b, length, dim)
        return self.output(out).masked_fill(~mask[:, :, None], 0)


class _CrossLayer(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.attn_1 = _CrossAttention(dim, heads)
        self.attn_2 = _CrossAttention(dim, heads)
        self.norm_1 = nn.LayerNorm(dim)
        self.norm_2 = nn.LayerNorm(dim)
        self.norm_3 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.ReLU(),
                                nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, source_a, source_b, mask):
        query = self.norm_1(query + self.dropout(self.attn_1(query, source_a, mask)))
        query = query.masked_fill(~mask[:, :, None], 0)
        query = self.norm_2(query + self.dropout(self.attn_2(query, source_b, mask)))
        query = query.masked_fill(~mask[:, :, None], 0)
        query = self.norm_3(query + self.dropout(self.ff(query)))
        return query.masked_fill(~mask[:, :, None], 0)


class ReferenceContextSNN(nn.Module):
    """Common batch-first API; not weight-compatible with the original SpikEmo.

    context_mode='residual' and context_mix_init=-2.0 preserve this hybrid's
    previous default behavior bitwise: h = raw + sigmoid(mix) * dropout(context).
    context_mode='convex_relu' instead uses c = relu(restored_context) and
    h = (1 - sigmoid(mix)) * raw + sigmoid(mix) * c, with no context dropout.
    Signed LayerNorm still precedes LIF.
    Modes share all state_dict keys/shapes; select the mode again when loading
    weights, since it is a constructor option rather than checkpoint state.

    context_mix_init is a finite real scalar or a length-three list in
    text/audio/visual order; each value fills the existing channelwise parameter.
    For future experiments, [6, 6, 6] (IEMOCAP) or [-6, 6, 6] (MELD) can favor
    context or raw features without dataset branches or skipping either RNN in
    full mode. These are examples, not changed training defaults. The motivation
    is original SpikEmo's replacement of A/V and IEMOCAP text projections by ReLU
    recurrent context output, whereas the old residual gate starts near 0.119 and
    retains the full raw path. This optional hybrid blend is NOT an exact paper
    reproduction: finite gates, projection, signed normalization and LIF remain.

    gate_mode='sigmoid' preserves the original local feature gate (typically
    near 0.5). Optional 'temporal_softmax' normalizes rate_project(rate_norm(rate))
    over valid utterances independently for each batch row/feature, as motivated
    by original SpikEmo temporal recalibration. Gates sum to 1 (mean 1/L_valid),
    exclude padding, and are zero for all-pad rows; features remain h*(1+gate).
    At L_valid=1 the temporal gate is identically 1 and its spike-path gradient
    is zero, the expected softmax degeneracy. Gate mode adds
    no weights/state keys and must also be supplied again when loading weights.
    Temporal softmax cancels the shared rate-project bias; that parameter is
    retained for state_dict compatibility despite its zero analytical gradient.

    input_dims: three positive widths or mapping with text/audio/visual keys.
    forward(text, audio, visual, speakers, mask): floating [B,L,input_dim],
    integer [B,L] speaker identities and bool [B,L] validity. Returns logits
    [B,L,C], aux_logits [B,L,3,C] (text/audio/visual), scalar spike_rate (mean
    valid-unit activity over active modalities). Padded logits are exactly zero.

    layers=0 retains recurrent context but removes cross-attention/FFN stacks.
    context_window must be 0; positive values are explicitly unsupported.
    Padding, batch and speaker-renaming invariance apply with dropout disabled.
    """

    def __init__(self, input_dims, num_classes, dim=192, layers=4, steps=4,
                 dropout=.3, heads=4, context_window=0,
                 recurrent_dropout=.1, context_mode='residual', context_mix_init=-2.0,
                 gate_mode='sigmoid'):
        super().__init__()
        if isinstance(input_dims, Mapping):
            input_dims = tuple(input_dims[key] for key in ('text', 'audio', 'visual'))
        else:
            input_dims = tuple(input_dims)
        def integer(value, minimum):
            return isinstance(value, int) and not isinstance(value, bool) and value >= minimum
        if len(input_dims) != 3 or not all(integer(d, 1) for d in input_dims):
            raise ValueError('input_dims must contain three positive integer widths')
        if not integer(dim, 1) or not integer(heads, 1) or dim % heads:
            raise ValueError('positive dim must be divisible by positive heads')
        if not integer(layers, 0) or not integer(steps, 1) or not integer(num_classes, 1):
            raise ValueError('layers >= 0, steps >= 1, num_classes >= 1 must be integers')
        if not integer(context_window, 0) or context_window != 0:
            raise ValueError('context_window must be 0: global recurrent memory cannot be windowed')
        if not 0 <= dropout < 1 or not 0 <= recurrent_dropout < 1:
            raise ValueError('dropout and recurrent_dropout must be in [0, 1)')
        if not isinstance(context_mode, str) or context_mode not in ('residual', 'convex_relu'):
            raise ValueError("context_mode must be 'residual' or 'convex_relu'")
        if not isinstance(gate_mode, str) or gate_mode not in ('sigmoid', 'temporal_softmax'):
            raise ValueError("gate_mode must be 'sigmoid' or 'temporal_softmax'")
        mix_values = context_mix_init if isinstance(context_mix_init, list) else [context_mix_init] * 3
        if len(mix_values) != 3 or any(isinstance(v, bool) or not isinstance(v, Real) for v in mix_values):
            raise ValueError('context_mix_init must be a finite real scalar or length-three list of finite reals')
        try:
            mix_values = [float(v) for v in mix_values]
        except (OverflowError, ValueError) as exc:
            raise ValueError('context_mix_init values must be finite') from exc
        if not all(math.isfinite(v) for v in mix_values):
            raise ValueError('context_mix_init values must be finite')
        self.input_dims, self.num_classes = input_dims, num_classes
        self.context_mode = context_mode
        self.gate_mode = gate_mode
        self.encoders = nn.ModuleList([
            _ModalityEncoder(width, dim, steps, dropout, recurrent_dropout, context_mode, mix, gate_mode)
            for width, mix in zip(input_dims, mix_values)])
        self.streams = nn.ModuleList([nn.ModuleList([
            _CrossLayer(dim, heads, dropout) for _ in range(layers)]) for _ in range(3)])
        self.fusion = nn.Linear(3 * dim, dim)
        self.classifier = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(2 * dim, num_classes))
        self.aux_classifiers = nn.ModuleList([nn.Linear(dim, num_classes) for _ in range(3)])

    def forward(self, text, audio, visual, speakers, mask):
        if mask.ndim != 2 or mask.dtype != torch.bool or min(mask.shape) < 1:
            raise ValueError('mask must be nonempty bool [B,L] (True = valid)')
        if speakers.shape != mask.shape or speakers.dtype not in (
                torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError('speakers must be integer [B,L]')
        if speakers.device != mask.device:
            raise ValueError('speakers and mask must share a device')
        inputs = (text, audio, visual)
        for value, width in zip(inputs, self.input_dims):
            if value.ndim != 3 or value.shape[:2] != mask.shape or value.size(-1) != width:
                raise ValueError('each modality must have shape [B,L,its input_dim]')
            if not value.is_floating_point() or value.device != mask.device:
                raise ValueError('modalities must be floating point on the mask device')
        layout = _layout(speakers, mask)
        features, activity = [], []
        for i in range(3):
            h, rate = self.encoders[i](inputs[i], mask, layout)
            features.append(h)
            activity.append(rate)
        outputs, aux = [], []
        # Sources always refer to original encoder features, never other updated
        # queries. Each stream has independent parameters and two attentions.
        for i in range(3):
            query = features[i]
            others = [j for j in range(3) if j != i]
            for layer in self.streams[i]:
                query = layer(query, features[others[0]], features[others[1]], mask)
            outputs.append(query)
            aux.append(self.aux_classifiers[i](query))
        logits = self.classifier(self.finish_fusion(outputs, speakers, mask))
        return {'logits': logits.masked_fill(~mask[:, :, None], 0),
                'aux_logits': torch.stack(aux, dim=2).masked_fill(~mask[:, :, None, None], 0),
                'spike_rate': torch.stack(activity).mean()}

    def finish_fusion(self, outputs, speakers, mask):
        """Late concatenation of the three stream outputs."""
        return self.fusion(torch.cat(outputs, dim=-1))
