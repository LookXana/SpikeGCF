"""Opt-in concatenation of released features and supplied metadata legacy slots.

The provenance of numeric slots 3/4/5 is unknown. Their inclusion is an extra
input source; neither their upstream supervision nor extractor identity is
established here. Calling load_legacy_store opts in; callers own enablement.
No labels are indexed by this helper and no statistics are fitted. The base
FeatureStore retains its own loading behavior; refitters may rebind this
module's FeatureStore to a pool-only store before invoking the helper.
"""
import hashlib
import pickle

import numpy as np
import torch

from .dataset import FeatureStore
from spikegcf.paths import DATA_ROOT


DEFAULT_PAD_DIMS = (600, 300, 512)


def _metadata_sha256(path):
    """Hash the supplied artifact bytes without interpreting any metadata field."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_legacy_store(config, require_test=False):
    """Return the base instance with augmented pool (and optionally test) inputs.

    Config keys: dataset, legacy_pad_dims (three fixed widths, default
    [600, 300, 512]), legacy_normalization ('per_source_layernorm' or 'none'),
    legacy_feature_scale (finite scalar, default 1.). Simultaneous text_features
    are unsupported. Width lists and samples use text/audio/visual order.

    Normalize each actual source per utterance with affine-free LayerNorm
    (eps=1e-5), then right-pad the legacy vector, scale it, and concatenate.
    The defaults give [1368, 812, 1512] for released widths [768, 512, 1000]
    regardless of dataset. No dataset-specific padding widths are inferred.

    Provenance fields other than processed_count and require_test are static
    for a fixed artifact, config, and source widths; compare those static fields
    when validating a checkpoint against an explicit test-enabled store.
    """
    if config.get('text_features'):
        raise ValueError('legacy slots cannot currently be combined with text_features')
    normalization = config.get('legacy_normalization', 'per_source_layernorm')
    if normalization not in ('per_source_layernorm', 'none'):
        raise ValueError('Unsupported legacy_normalization: ' + str(normalization))
    pad_dims = config.get('legacy_pad_dims', DEFAULT_PAD_DIMS)
    if (not isinstance(pad_dims, (list, tuple)) or len(pad_dims) != 3
            or any(isinstance(v, (bool, np.bool_))
                   or not isinstance(v, (int, np.integer)) or v <= 0 for v in pad_dims)):
        raise ValueError('legacy_pad_dims must contain three positive integer widths')
    pad_dims = [int(v) for v in pad_dims]
    try:
        scale = float(config.get('legacy_feature_scale', 1.))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('legacy_feature_scale must be a finite scalar') from exc
    if not np.isfinite(scale):
        raise ValueError('legacy_feature_scale must be a finite scalar')
    if not isinstance(require_test, bool):
        raise ValueError('require_test must be an explicit boolean')

    store = FeatureStore(config['dataset'])
    pool = list(store.pool)
    if not pool:
        raise ValueError('Cannot augment an empty training pool')
    keys = pool + list(store.test) if require_test else pool
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate or overlapping required dialogue IDs')
    if any(key not in store.samples for key in keys):
        raise ValueError('Base store is missing required dialogue samples')

    path = DATA_ROOT / config['dataset'] / 'Speakers.pkl'
    with path.open('rb') as stream:
        metadata = pickle.load(stream, encoding='latin1')
    # Deliberately never slice metadata, index its label field, enumerate slot
    # mappings, or index held-out vectors when require_test is False.
    slots = [metadata[i] for i in (3, 4, 5)]
    metadata_hash = _metadata_sha256(path)
    actual_widths = None
    released_widths = None
    transformed = {}
    for key in keys:
        original = store.samples[key]
        if len(original) != 5:
            raise ValueError('Expected three modalities, speaker, and y for ' + str(key))
        xs = []
        row_count = None
        current_actual, current_released = [], []
        for modality, (slot, pad_width) in enumerate(zip(slots, pad_dims)):
            released = original[modality]
            if (not isinstance(released, torch.Tensor) or released.ndim != 2
                    or released.shape[1] <= 0):
                raise ValueError('Invalid released feature dimensions for ' + str(key))
            if row_count is None:
                row_count = released.shape[0]
            if released.shape[0] != row_count:
                raise ValueError('Released feature row mismatch for ' + str(key))
            released = released.to(dtype=torch.float32)
            if not torch.isfinite(released).all():
                raise ValueError('Nonfinite released features for ' + str(key))
            try:
                legacy = np.asarray(slot[key], dtype=np.float32)
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError('Missing or invalid legacy slots for ' + str(key)) from exc
            if (legacy.ndim != 2 or legacy.shape[0] != row_count
                    or not 0 < legacy.shape[1] <= pad_width):
                raise ValueError('Legacy slots row/width/dimension mismatch for ' + str(key))
            if not np.isfinite(legacy).all():
                raise ValueError('Nonfinite legacy slots for ' + str(key))
            current_actual.append(int(legacy.shape[1]))
            current_released.append(int(released.shape[1]))
            new = torch.from_numpy(legacy.copy()).to(device=released.device)
            if normalization == 'per_source_layernorm':
                released = torch.nn.functional.layer_norm(
                    released, (released.shape[1],), weight=None, bias=None, eps=1e-5)
                new = torch.nn.functional.layer_norm(
                    new, (new.shape[1],), weight=None, bias=None, eps=1e-5)
            new = torch.nn.functional.pad(new, (0, pad_width - new.shape[1]))
            combined = torch.cat((released, new * scale), dim=-1)
            if not torch.isfinite(combined).all():
                raise ValueError('Nonfinite transformed features for ' + str(key))
            xs.append(combined)
        if actual_widths is None:
            actual_widths, released_widths = current_actual, current_released
        elif current_actual != actual_widths or current_released != released_widths:
            raise ValueError('Inconsistent per-source modality widths for ' + str(key))
        transformed[key] = (*xs, *original[3:])

    # Mutate the base instance only after validation; retain its audit attributes,
    # speaker/y objects, and any untouched test samples verbatim.
    store.samples.update(transformed)
    store.input_dims = [int(x.shape[-1]) for x in store.samples[pool[0]][:3]]
    store.feature_provenance = dict(
        feature_family='released_plus_legacy_slots',
        legacy_metadata_sha256=metadata_hash,
        mode='concat', normalization=normalization, scale=scale,
        pad_widths=pad_dims, actual_widths=actual_widths,
        released_widths=released_widths,
        processed_count=len(keys), require_test=require_test,
    )
    return store
