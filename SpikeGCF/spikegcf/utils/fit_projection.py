"""CPU-only, explicit-training-key projection fitting (torch >= 2.0).

The store contract is ONLY store.samples[key] == (text, audio, visual,
per_utterance_speakers, per_utterance_labels). No store construction, split
lookup, pool/test access, sample enumeration or target statistics occur here.
The caller is responsible for supplying genuinely training-only keys.

Equations for each modality (row vectors):
  z = (x - train_mean) / max(train_population_std, 1e-4)
  m_c = mean(z | class=c); Q = right_singular_vectors(m_c - mean_c(m_c))
  r_g = mean_{c present in g}(mean(z | g,c) - m_c)
  U = leading right_singular_vectors(r_g - (r_g Q) Q.T)
  clean = z - strength * (z U) U.T
  V = orthonormal[Q, residual_PCA(clean - (clean Q) Q.T), completion]
  B = V - strength * U (U.T V); inference: z B == clean V.
Class means are centered with equal class weights, and group residuals use
one vote per present class, not utterance counts. Q has rank <= C_present-1;
U is orthogonal to Q. At strength=1, V/completion are restricted to U-perp;
at partial strength V is orthonormal but B generally is not. Completion is
canonical coordinate-axis Gram-Schmidt; it does not invent training signal.

Rank is <= D, need not be <= N: empirical PCA rank and completion are reported
separately. Requested rank must contain Q and, at strength=1, fit within D-U.
Small SVDs use numerical-rank tolerance eps*max(shape)*reference_scale.
PCA uses torch.pca_lowrank(center=False, niter=4), oversampling by up to 8.
Only CPU generator state is seeded/restored, via fork_rng(devices=[]).

Memory: O(N sum(D) + N D + G C D + D r) in this in-memory implementation.
Per modality: O(ND + min(C,D)^2 max(C,D) + min(G,D)^2 max(G,D)
+ (niter+1) N D (r+8) + D r^2); no D-by-D covariance/style matrix.
G*C is an upper bound on present group/class cells. Group SVD may cease to be
small with dialogue grouping; this is an exploratory, not streaming fitter.
"""

import re

import torch


_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _cpu_array(value, name):
    if isinstance(value, torch.Tensor) and value.device.type != 'cpu':
        raise ValueError(name + ' must already be on CPU')
    try:
        result = torch.as_tensor(value).detach()
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(name + ' must be a numeric CPU array') from exc
    if result.device.type != 'cpu' or result.is_complex():
        raise ValueError(name + ' must be a real CPU array')
    return result


def _right_basis(matrix, limit, reference_scale=0.):
    if limit == 0 or matrix.numel() == 0:
        return matrix.new_empty((matrix.shape[1], 0))
    _, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    scale = max(float(singular[0]), float(reference_scale)) if singular.numel() else 0.
    tolerance = torch.finfo(matrix.dtype).eps * max(matrix.shape) * scale
    rank = min(limit, int((singular > tolerance).sum()))
    return vh[:rank].T.contiguous()


def _orthogonal_complete(candidates, count, forbidden):
    """Twice-reorthogonalized columns, then canonical axes; final reduced QR."""
    width = candidates.shape[0]
    columns = []
    accepted_candidates = 0
    tolerance = 32 * torch.finfo(candidates.dtype).eps

    def append(vector):
        vector = vector.clone()
        for _ in range(2):
            if forbidden.shape[1]:
                vector -= forbidden @ (forbidden.T @ vector)
            if columns:
                existing = torch.stack(columns, dim=1)
                vector -= existing @ (existing.T @ vector)
        norm = torch.linalg.vector_norm(vector)
        if norm > tolerance:
            columns.append(vector / norm)
            return True
        return False

    for vector in candidates.T:
        if len(columns) == count:
            break
        accepted_candidates += int(append(vector))
    for index in range(width):
        if len(columns) == count:
            break
        vector = candidates.new_zeros(width)
        vector[index] = 1
        append(vector)
    if len(columns) != count:
        raise ValueError('requested rank exceeds numerically available orthogonal dimension')
    basis = torch.linalg.qr(torch.stack(columns, dim=1), mode='reduced').Q
    return basis, count - accepted_candidates


def _fit_modality(x, labels, groups, num_present_classes, num_groups,
                  projection_rank, style_rank, style_strength):
    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=False).clamp_min(1e-4)
    z = (x - mean) / std
    if not torch.isfinite(z).all():
        raise ValueError('standardization overflowed float32')
    class_counts = torch.bincount(labels, minlength=num_present_classes)
    class_means = z.new_zeros((num_present_classes, z.shape[1]))
    class_means.index_add_(0, labels, z)
    class_means /= class_counts[:, None]
    centered = class_means - class_means.mean(dim=0, keepdim=True)
    q = _right_basis(centered, num_present_classes - 1)
    if q.shape[1] > projection_rank:
        raise ValueError('projection_rank is smaller than protected emotion rank')

    cell_ids, inverse, cell_counts = torch.unique(
        groups * num_present_classes + labels, sorted=True,
        return_inverse=True, return_counts=True)
    cells = z.new_zeros((len(cell_ids), z.shape[1]))
    cells.index_add_(0, inverse, z)
    cells /= cell_counts[:, None]
    cell_groups = cell_ids // num_present_classes
    cells -= class_means[cell_ids % num_present_classes]
    residuals = z.new_zeros((num_groups, z.shape[1]))
    residuals.index_add_(0, cell_groups, cells)
    residuals /= torch.bincount(cell_groups, minlength=num_groups)[:, None]
    reference = torch.linalg.vector_norm(residuals)
    residuals -= (residuals @ q) @ q.T
    u = _right_basis(residuals, min(style_rank, z.shape[1] - q.shape[1]), reference)
    # Reproject to suppress floating-point leakage into the protected subspace.
    if u.shape[1]:
        u = torch.linalg.qr(u - q @ (q.T @ u), mode='reduced').Q
    if style_strength == 1. and projection_rank > z.shape[1] - u.shape[1]:
        raise ValueError('projection_rank exceeds full-strength nuisance-free dimension; '
                         'reduce projection_rank/style_rank or use partial strength')
    clean = z - style_strength * (z @ u) @ u.T
    residual = clean - (clean @ q) @ q.T
    needed = projection_rank - q.shape[1]
    pca = z.new_empty((z.shape[1], 0))
    if needed:
        sample_rank = min(min(residual.shape), needed + 8)
        _, singular, vectors = torch.pca_lowrank(
            residual, q=sample_rank, center=False, niter=4)
        # Use pre-projection scale too: projection roundoff is not new variance.
        scale = max(float(singular[0]), float(torch.linalg.vector_norm(z)))
        tolerance = torch.finfo(z.dtype).eps * max(z.shape) * scale
        empirical_rank = min(needed, int((singular > tolerance).sum()))
        pca = vectors[:, :empirical_rank]
    forbidden = u if style_strength == 1. else z.new_empty((z.shape[1], 0))
    v, completion = _orthogonal_complete(torch.cat((q, pca), dim=1),
                                       projection_rank, forbidden)
    basis = v - style_strength * u @ (u.T @ v)
    if not torch.isfinite(basis).all():
        raise ValueError('projection contains nonfinite entries')
    metadata = dict(input_width=z.shape[1], projection_rank=projection_rank,
                    emotion_rank=q.shape[1], style_rank=u.shape[1],
                    residual_pca_rank=projection_rank - q.shape[1] - completion,
                    completion_rank=completion, group_class_cells=len(cell_ids))
    return mean, std, basis, metadata


@torch.no_grad()
def fit_projection_statistics(model, store, train_keys, seed=2023):
    """Fit atomically from explicit keys; return counts/ranks, never data rows.

    Session grouping requires a leading case-sensitive Ses\\d+ in every key;
    otherwise choose speaker or dialogue explicitly (no inferred dataset).
    Speakers may be hashable scalar IDs; labels must be integer [N] in range.
    Non-CPU feature/label/speaker tensors are rejected without device transfer.
    Duplicate/empty key lists, empty dialogues and invalid arrays are rejected.
    All work completes before the model's atomic setter is called.
    """
    if not getattr(model, 'projection_statistics_required', False):
        raise ValueError('model must declare projection_statistics_required=True')
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError('seed must be an integer')
    if isinstance(train_keys, (str, bytes)):
        raise ValueError('train_keys must be an explicit iterable of keys')
    keys = list(train_keys)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError('train_keys must be nonempty and unique')
    features = [[], [], []]
    all_labels, group_rows, group_lookup = [], [], {}
    for key in keys:
        sample = store.samples[key]  # The ONLY store access: no enumeration.
        if not isinstance(sample, (tuple, list)) or len(sample) != 5:
            raise ValueError('sample must be (text,audio,visual,speakers,labels)')
        labels = _cpu_array(sample[4], 'labels')
        if (labels.ndim != 1 or labels.numel() == 0 or labels.dtype not in _INTEGER_DTYPES
                or (labels < 0).any() or (labels >= model.num_classes).any()):
            raise ValueError('labels must be nonempty integer [N] in class range')
        all_labels.append(labels.to(torch.long))
        for index, (value, width) in enumerate(zip(sample[:3], model.input_dims)):
            x = _cpu_array(value, 'features')
            if x.shape != (len(labels), width) or not torch.isfinite(x).all():
                raise ValueError('features must be finite [N,input_width]')
            x = x.to(dtype=torch.float32)
            if not torch.isfinite(x).all():
                raise ValueError('features overflow float32')
            features[index].append(x)
        speakers = sample[3]
        if isinstance(speakers, torch.Tensor):
            if speakers.device.type != 'cpu' or speakers.ndim != 1:
                raise ValueError('speakers must be CPU [N] scalar IDs')
            speakers = speakers.tolist()
        else:
            speakers = list(speakers)
        if len(speakers) != len(labels):
            raise ValueError('speakers must align with utterances')
        session = None
        if model.group_strategy == 'session_speaker':
            match = re.match(r'^Ses\d+', str(key))
            if match is None:
                raise ValueError('session_speaker requires leading Ses<digits> keys; '
                                 'choose speaker or dialogue for other keys')
            session = match.group(0)
        for speaker in speakers:
            group = ((session, speaker) if model.group_strategy == 'session_speaker'
                     else speaker if model.group_strategy == 'speaker' else key)
            try:
                group_rows.append(group_lookup.setdefault(group, len(group_lookup)))
            except TypeError as exc:
                raise ValueError('speaker IDs and dialogue keys must be hashable scalars') from exc
    labels, counts = torch.unique(torch.cat(all_labels), sorted=True, return_counts=True)
    present_classes = labels.tolist()
    encoded_labels = torch.searchsorted(labels, torch.cat(all_labels))
    groups = torch.tensor(group_rows, dtype=torch.long)
    fitted = []
    # manual_seed() also seeds accelerators: use the CPU generator directly.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for chunks in features:
            fitted.append(_fit_modality(
                torch.cat(chunks, dim=0), encoded_labels, groups, len(labels),
                len(group_lookup), model.projection_rank, model.style_rank,
                model.style_strength))
    model.set_input_projection([row[0] for row in fitted], [row[1] for row in fitted],
                               [row[2] for row in fitted])
    return dict(fitted_on='train_only', dialogues=len(keys), utterances=len(groups),
                seed=seed, group_strategy=model.group_strategy, groups=len(group_lookup),
                group_counts=torch.bincount(groups).tolist(),
                class_counts=dict(zip(present_classes, counts.tolist())),
                requested_style_rank=model.style_rank, style_strength=model.style_strength,
                modalities=dict(zip(('text', 'audio', 'visual'), [row[3] for row in fitted])))
