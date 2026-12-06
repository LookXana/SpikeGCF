"""Deterministic, opt-in transfer initialization; torch + standard library only.

Caller contract:
* Supply a TRUSTED LOCAL checkpoint selected using source TRAIN/VALID only.
  This helper neither selects a run nor reads metrics, datasets or sidecars; it
  cannot attest how the caller selected the source. SHA-256 pins bytes, not
  selection validity or trust. weights_only=False uses pickle and is NOT safe
  for untrusted input. No checkpoint-supplied source file is imported/executed
  by this helper; pickle itself retains its normal trusted-input semantics.
* Construct an exact local ReferenceContextSNN on CPU;
  call before moving it to an accelerator and before optimizer/EMA creation.
  Pass expected_architecture from the target configuration when available.
* Preserve returned provenance, this helper's source snapshot, and the pinned
  checkpoint hash. A later refit must explicitly reuse the same initializer.
  Input normalization/calibration/projections must be fitted on target TRAIN
  only. Architectures incorporating these fitted modules are unsupported.

Only selected, compatible existing parameters/buffers are copied. There is no
load_state_dict hook, replacement module, source-code loading, config update,
mode change, optimizer operation, training, or accuracy/novelty claim. CPU RNG
is restored even on failure. Accelerator generators are never touched.
"""

import hashlib
import io
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

import torch


class TransferInitializationError(ValueError):
    """Preflight rejection; target tensors have not been modified."""

    def __init__(self, message, rejected_names=()):
        super().__init__(message)
        self.rejected_names = list(rejected_names)


def _target_architecture(model):
    # Imports are fixed local implementation modules, never paths from a
    # checkpoint. Exact types deliberately reject subclasses.
    from spikegcf.models.reference_context_snn import ReferenceContextSNN
    if type(model) is ReferenceContextSNN:
        return 'reference'
    raise TransferInitializationError('Unsupported target class: ' + type(model).__name__)


def _skip_reason(name, scope, buffer_names):
    parts = name.lower().split('.')
    if parts[0] in {'classifier', 'aux_classifiers', 'text_classifier', 'text_head_logit'}:
        return 'target_dataset_output_head'
    # Also recognize source-only fitted state so it cannot be mistaken for a
    # missing transferable parameter. Learned LayerNorm and Linear parameters
    # are transferable; only their statistical buffers are excluded here.
    statistical = {'mean', 'std', 'variance', 'var', 'basis', 'running_mean',
                   'running_var', 'num_batches_tracked'}
    fitted_prefix = any(part.startswith(('calibration', 'input_calibration',
                                         'input_projection', 'input_standard',
                                         'normalization', 'statistics')) for part in parts)
    ready = any('ready' in part or 'fitted' in part for part in parts)
    statistical_buffer = (name in buffer_names and (
        parts[-1] in statistical or any(
            word in part for part in parts
            for word in ('norm', 'calibrat', 'projection', 'standardiz'))))
    if ready or fitted_prefix or parts[-1] in statistical or statistical_buffer:
        return 'target_dataset_fitted_state'
    if scope == 'text_encoder' and not name.startswith('encoders.0.'):
        return 'outside_text_encoder_scope'
    return None


def _check_core_config(model, config):
    source_model = config.get('model', {})
    if not isinstance(source_model, Mapping):
        raise TransferInitializationError('checkpoint config.model must be a mapping')
    known = {
        'dim': {encoder.project.out_features for encoder in model.encoders},
        'layers': {len(model.streams[0])},
        'heads': {layer.attn_1.heads for stream in model.streams for layer in stream},
        'steps': {encoder.lif.steps for encoder in model.encoders},
    }
    for name in known:
        direct = getattr(model, name, None)
        if isinstance(direct, int):
            known[name].add(direct)
        if name in source_model and known[name]:
            value = source_model[name]
            if type(value) is not int or known[name] != {value}:
                raise TransferInitializationError(
                    'Architecture core mismatch for {}: source={!r}, target={!r}'.format(
                        name, value, sorted(known[name])))


def initialize_from_checkpoint(model, path, scope='text_encoder',
                               expected_sha256=None, expected_architecture=None):
    """Copy a same-family backbone or text encoder and return JSON-safe provenance.

    Required checkpoint schema: dict with ``model`` mapping names to tensors.
    Optional ``config`` mapping: architecture defaults to reference; dataset and
    model dim/layers/heads/steps are recorded/checked when available. Source
    ``source_sha256`` records model-file hashes; absent hashes remain None.
    Source and target class counts may differ because heads are never copied.

    All target names selected by scope must exist in the source and vice versa;
    missing/extra selected names, shape/dtype mismatch, nonfinite values, and
    unsupported layouts fail before any mutation. Rejected tensor names/reasons
    are available on TransferInitializationError.rejected_names. Successful
    provenance has rejected_names=[] and skipped_names with explicit reasons.
    No model/config values are inferred from classification results.
    """
    if scope not in {'text_encoder', 'backbone'}:
        raise TransferInitializationError('scope must be text_encoder or backbone')
    architecture = _target_architecture(model)
    if expected_architecture is not None and expected_architecture != architecture:
        raise TransferInitializationError('expected_architecture does not match target class')
    target = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    target.update(buffers)
    if any(t.device.type != 'cpu' for t in target.values()):
        raise TransferInitializationError('Initialize the target on CPU before moving to an accelerator')
    if expected_sha256 is not None:
        if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
                or any(c not in '0123456789abcdefABCDEF' for c in expected_sha256)):
            raise TransferInitializationError('expected_sha256 must be a 64-character hexadecimal string')

    # Read once: the digest and deserializer see exactly the same immutable bytes.
    # Explicit devices=[] avoids CUDA discovery/initialization by fork_rng.
    with torch.random.fork_rng(devices=[]):
        source_path = Path(path).expanduser().resolve()
        with source_path.open('rb') as handle:
            payload = handle.read()
        digest = hashlib.sha256(payload).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256.lower():
            raise TransferInitializationError('Source checkpoint SHA-256 mismatch')
        checkpoint = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=False)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('model'), Mapping):
            raise TransferInitializationError('checkpoint must be a dict containing a model state mapping')
        state = checkpoint['model']
        if any(not isinstance(name, str) for name in state):
            raise TransferInitializationError('checkpoint model state names must be strings')
        config = checkpoint.get('config', {})
        if not isinstance(config, Mapping):
            raise TransferInitializationError('checkpoint config must be a mapping')
        source_architecture = config.get('architecture', 'reference')
        if source_architecture != architecture:
            raise TransferInitializationError(
                'Source/target architecture mismatch: {!r} versus {!r}'.format(
                    source_architecture, architecture))
        _check_core_config(model, config)

        copied, skipped, rejected = [], [], []
        for name in sorted(set(target) | set(state)):
            reason = _skip_reason(name, scope, buffers)
            if reason:
                skipped.append({'name': name, 'reason': reason})
                continue
            if name not in target:
                reason = 'selected_source_name_missing_in_target'
            elif name not in state:
                reason = 'selected_target_name_missing_in_source'
            else:
                source, destination = state[name], target[name]
                if type(source) not in (torch.Tensor, torch.nn.Parameter):
                    reason = 'selected_source_value_is_not_a_plain_tensor'
                elif source.device.type != 'cpu':
                    reason = 'selected_source_tensor_is_not_cpu'
                elif source.shape != destination.shape:
                    reason = 'selected_tensor_shape_mismatch'
                elif source.dtype != destination.dtype:
                    reason = 'selected_tensor_dtype_mismatch'
                elif source.layout != torch.strided or destination.layout != torch.strided:
                    reason = 'selected_tensor_layout_unsupported'
                elif not bool(torch.isfinite(source).all()):
                    reason = 'selected_source_tensor_is_nonfinite'
            if reason:
                rejected.append({'name': name, 'reason': reason})
            else:
                copied.append(name)
        if rejected:
            raise TransferInitializationError('Selected tensor preflight failed: ' + repr(rejected), rejected)
        if not copied:
            raise TransferInitializationError('No transferable tensors selected')

        source_hashes = checkpoint.get('source_sha256', {})
        if not isinstance(source_hashes, Mapping):
            raise TransferInitializationError('checkpoint source_sha256 must be a mapping when present')
        model_hashes = {name: value for name, value in source_hashes.items()
                        if isinstance(name, str) and name.replace('\\', '/').startswith('Model/')}
        if any(not isinstance(value, str) for value in model_hashes.values()):
            raise TransferInitializationError('Model source hashes must be strings')
        model_file = 'Model/{}_snn.py'.format(architecture)
        normalized_hashes = {name.replace('\\', '/'): value for name, value in model_hashes.items()}
        provenance = {
            'source_path': str(source_path),
            'checkpoint_sha256': digest,
            'scope': scope,
            'source_config': deepcopy(dict(config)),
            'source_dataset': deepcopy(config.get('dataset')),
            'source_architecture': source_architecture,
            'target_architecture': architecture,
            'source_model_sha256': normalized_hashes.get(model_file),
            'source_model_hashes': normalized_hashes,
            'copied_names': copied,
            'copied_count': len(copied),
            'skipped_names': skipped,
            'rejected_names': [],
            'selection_policy': 'caller_must_select_using_source_train_valid_only',
        }
        with torch.no_grad():
            for name in copied:
                target[name].copy_(state[name])
        return provenance
