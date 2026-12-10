"""Windows-native SNN runner with explicit validation or public-test epoch selection."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from spikegcf.data.dataset import CLASSES, FeatureStore, DialogueSubset, BucketSampler, collate
from spikegcf.paths import REPO_ROOT, resolve_repo
from spikegcf.models.reference_context_snn import ReferenceContextSNN



SOURCE_MAP = {
    'train_snn.py': 'spikegcf/engine/trainer.py',
    'research/data.py': 'spikegcf/data/dataset.py',
    'Model/efficient_snn.py': 'spikegcf/models/efficient_snn.py',
    'Model/reference_context_snn.py': 'spikegcf/models/reference_context_snn.py',
    'research/fit_projection.py': 'spikegcf/utils/fit_projection.py',
    'research/random_batches.py': 'spikegcf/data/random_batches.py',
    'research/feature_overrides.py': 'spikegcf/data/feature_overrides.py',
    'research/legacy_features.py': 'spikegcf/data/legacy_features.py',
    'research/domain_batches.py': 'spikegcf/data/domain_batches.py',
    'Loss/domain_contrast.py': 'spikegcf/losses/domain_contrast.py',
    'Loss/research_objectives.py': 'spikegcf/losses/research_objectives.py',
    'Loss/multimodal_regularizers.py': 'spikegcf/losses/multimodal_regularizers.py',
    'Loss/SoftHGRLoss.py': 'spikegcf/losses/SoftHGRLoss.py',
    'Loss/MultiDSCLoss.py': 'spikegcf/losses/MultiDSCLoss.py',
    'research/transfer_initialization.py': 'spikegcf/utils/transfer_initialization.py',
}


def _src(rel):
    return REPO_ROOT / SOURCE_MAP.get(rel, rel)


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)


def save_torch(path, value):
    temp = path.with_suffix('.tmp')
    torch.save(value, temp)
    temp.replace(path)


def metrics(labels, logits, classes):
    pred = logits.argmax(-1)
    per_class = f1_score(labels, pred, labels=np.arange(len(classes)), average=None, zero_division=0) * 100
    return dict(weighted_f1=float(f1_score(labels, pred, average='weighted', zero_division=0) * 100),
                macro_f1=float(per_class.mean()), accuracy=float(accuracy_score(labels, pred) * 100),
                per_class_f1=dict(zip(classes, per_class.tolist())),
                support=np.bincount(labels, minlength=len(classes)).tolist(),
                confusion_matrix=confusion_matrix(labels, pred, labels=np.arange(len(classes))).tolist())


def score(m, macro_weight):
    return (1 - macro_weight) * m['weighted_f1'] + macro_weight * m['macro_f1']


def configure(seed, threads=4):
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False


def get_store(config, require_test=False):
    if config.get('legacy_features'):
        from spikegcf.data.legacy_features import load_legacy_store
        return load_legacy_store(config, require_test=require_test)
    if config.get('text_features'):
        from spikegcf.data.feature_overrides import load_feature_store
        return load_feature_store(config, require_test=require_test)
    return FeatureStore(config['dataset'])


def get_model(config, dims, classes):
    architecture = config.get('architecture', 'reference')
    if architecture != 'reference':
        raise ValueError('This lightweight edition ships the reference main model only: ' + architecture)
    return ReferenceContextSNN(input_dims=dims, num_classes=len(classes), **config['model'])


def initialize_model_from_config(model, config):
    if not config.get('init_from'):
        return None
    from spikegcf.utils.transfer_initialization import initialize_from_checkpoint
    if not config.get('init_sha256'):
        raise ValueError('Transfer source checkpoint must be pinned by init_sha256')
    return initialize_from_checkpoint(model, resolve_repo(config['init_from']),
                                      scope=config.get('init_scope', 'text_encoder'),
                                      expected_sha256=config['init_sha256'],
                                      expected_architecture=config.get('architecture', 'reference'))


def install_feature_capture(model, config):
    cache, handles = {}, []
    if config.get('hgr_weight', 0) or config.get('domain_contrast_weight', 0):
        for index, head in enumerate(model.aux_classifiers):
            def capture(module, inputs, index=index):
                if model.training:
                    cache[index] = inputs[0]
            handles.append(head.register_forward_pre_hook(capture))
    return cache, handles


def captured_features(cache, mask, config):
    if not (config.get('hgr_weight', 0) or config.get('domain_contrast_weight', 0)):
        return None
    if set(cache) != {0, 1, 2}:
        raise RuntimeError('Missing aligned modality stream features')
    return tuple(cache[index][mask].float() for index in range(3))


def supervised_loss(result, mask, target, weights, config, features=None, domains=None):
    logits = result['logits'][mask]
    loss = F.cross_entropy(logits, target, weight=weights,
                           label_smoothing=config.get('label_smoothing', 0.))
    if config.get('ce_weight', 1.) != 1.:
        loss = loss * config['ce_weight']
    aux_weight = config.get('aux_weight', .1)
    if aux_weight:
        aux = result['aux_logits'][mask]
        aux_loss = sum(F.cross_entropy(aux[:, m], target, weight=weights)
                       for m in range(3)) / 3
        loss = loss + aux_weight * aux_loss
    if config.get('soft_f1_weight', 0):
        from spikegcf.losses.research_objectives import soft_macro_f1_loss
        loss = loss + config['soft_f1_weight'] * soft_macro_f1_loss(logits, target)
    if config.get('dsc_weight', 0):
        from spikegcf.losses.multimodal_regularizers import legacy_dsc
        loss = loss + config['dsc_weight'] * legacy_dsc(logits.float(), target)
    if config.get('hgr_weight', 0):
        from spikegcf.losses.multimodal_regularizers import legacy_hgr, centered_hgr
        if features is None:
            raise ValueError('Aligned stream features required for HGR')
        hgr = {'legacy': legacy_hgr, 'centered': centered_hgr}[config.get('hgr_mode', 'centered')]
        loss = loss + config['hgr_weight'] * hgr(features)
    if config.get('domain_contrast_weight', 0):
        from spikegcf.losses.domain_contrast import cross_domain_supcon
        if features is None or domains is None:
            raise ValueError('Source-domain contrast requires aligned features and domain IDs')
        # Horizontal concatenation: N utterances, 3D coordinates, no repeated labels.
        contrast = cross_domain_supcon(torch.cat(features, dim=-1), target, domains,
                                       temperature=config.get('contrast_temperature', .1),
                                       anchor_weights=weights[target])
        loss = loss + config['domain_contrast_weight'] * contrast
    return loss


def forward_training_loss(model, batch, weights, config, feature_cache):
    text, audio, visual, speakers, mask, y = batch[:6]
    domains = batch[6][mask] if len(batch) == 7 else None
    feature_cache.clear()
    result = model(text, audio, visual, speakers, mask)
    target = y[mask]
    loss = supervised_loss(result, mask, target, weights, config,
                           captured_features(feature_cache, mask, config), domains)
    if config.get('rdrop_weight', 0):
        from spikegcf.losses.research_objectives import symmetric_kl
        feature_cache.clear()
        second = model(text, audio, visual, speakers, mask)
        second_loss = supervised_loss(second, mask, target, weights, config,
                                      captured_features(feature_cache, mask, config), domains)
        loss = .5 * (loss + second_loss) + config['rdrop_weight'] * symmetric_kl(
            result['logits'][mask], second['logits'][mask])
    feature_cache.clear()
    return result, target, loss


@torch.no_grad()
def calibrate_input_statistics(model, store, train_keys, seed=2023):
    if getattr(model, 'projection_statistics_required', False):
        from spikegcf.utils.fit_projection import fit_projection_statistics
        return fit_projection_statistics(model, store, train_keys, seed=seed)
    if not getattr(model, 'input_statistics_required', False):
        return None
    means, stds = [], []
    for modality in range(3):
        values = torch.cat([store.samples[key][modality] for key in train_keys], dim=0)
        std, mean = torch.std_mean(values, dim=0, unbiased=False)
        means.append(mean)
        stds.append(std)
    model.set_input_statistics(means, stds)
    return dict(fitted_on='train_only', utterances=sum(len(store.samples[k][0]) for k in train_keys),
                train_keys_sha256=hashlib.sha256(json.dumps(train_keys).encode()).hexdigest(),
                std_floor=1e-4, buffers_saved_in_checkpoint=True)


@torch.no_grad()
def evaluate(model, loader, device, classes):
    model.eval()
    ys, zs = [], []
    for batch in loader:
        text, audio, visual, speakers, mask, y = [v.to(device) for v in batch]
        z = model(text, audio, visual, speakers, mask)['logits']
        assert torch.isfinite(z).all(), 'nonfinite evaluation logits'
        zs.append(z[mask].cpu().numpy())
        ys.append(y[mask].cpu().numpy())
    y, z = np.concatenate(ys), np.concatenate(zs)
    return metrics(y, z, classes), y, z


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def train(config_path, resume=False):
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    selection_split = config.get('selection_split', 'valid')
    evaluation_weights = config.get('evaluation_weights', 'ema')
    if selection_split not in ('valid', 'test'):
        raise ValueError('selection_split must be valid or test')
    if evaluation_weights not in ('ema', 'raw'):
        raise ValueError('evaluation_weights must be ema or raw')
    test_selection = selection_split == 'test'
    selection_basis = 'test_weighted_f1_epoch_max'
    protocol = ('Public test evaluated each epoch; select the latest epoch attaining the highest '
                'test weighted F1 (latest exact tie) using ' + evaluation_weights + ' weights. Validation and every test class '
                'score come from that same checkpoint. Test is used for model selection, not an independent '
                'holdout. Training, calibration and class counts use only the training split; '
                'plateau scheduling monitors validation score = 0.7*weighted_f1 + 0.3*macro_f1 '
                '(this runner retains validation score, unlike the public implementation validation loss).')
    output = resolve_repo(config['output'])
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'manifest.json').exists() and not resume:
        raise ValueError('Run already exists; use --resume or a NEW output path')
    configure(config['seed'], config.get('threads', 4))
    device = torch.device(config.get('device', 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: use the documented Python interpreter')
    classes = CLASSES[config['dataset']]
    store = get_store(config, require_test=True) if test_selection else get_store(config)
    spec = store.split(resolve_repo(config['split']), config.get('split_seed', 2023), config.get('valid_fraction', .1))
    if test_selection:
        assert spec['test'] == store.test, 'Test selection requires the official test split'
        assert set(spec['test']).isdisjoint(spec['train']), 'Test/train overlap'
        assert set(spec['test']).isdisjoint(spec['valid']), 'Test/validation overlap'
    train_collate = collate
    if config.get('domain_contrast_weight', 0):
        from spikegcf.data.domain_batches import DomainDialogueSubset, collate_domain
        train_ds = DomainDialogueSubset(store, spec['train'], config.get('domain_strategy', 'session'))
        train_collate = collate_domain
    else:
        train_ds = DialogueSubset(store, spec['train'])
    valid_ds = DialogueSubset(store, spec['valid'])
    if config.get('batching', 'bucket') == 'random':
        from spikegcf.data.random_batches import RandomDialogueBatches
        sampler = RandomDialogueBatches(train_ds, config['batch_size'], config['seed'])
    elif config.get('batching', 'bucket') == 'bucket':
        sampler = BucketSampler(train_ds, config['batch_size'], config['seed'])
    else:
        raise ValueError('Unknown batching mode')
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=train_collate, num_workers=0)
    valid_loader = DataLoader(valid_ds, batch_size=config['batch_size'], collate_fn=collate, num_workers=0)
    if test_selection:
        test_loader = DataLoader(DialogueSubset(store, spec['test']), batch_size=config['batch_size'],
                                 collate_fn=collate, num_workers=0)
    counts = torch.bincount(torch.cat([store.samples[k][-1] for k in spec['train']]), minlength=len(classes)).float()
    weights = (counts.sum() / counts.clamp_min(1)).pow(config.get('class_weight_power', 0))
    weights = (weights / weights.mean()).to(device)
    model = get_model(config, store.input_dims, classes)
    initialization = initialize_model_from_config(model, config)
    model = model.to(device)
    calibration = calibrate_input_statistics(model, store, spec['train'], seed=config['seed'])
    ema = copy.deepcopy(model).eval()
    # deepcopy does not preserve cuDNN's contiguous GRU weight buffer.
    for module in ema.modules():
        if isinstance(module, torch.nn.RNNBase):
            module.flatten_parameters()
    for p in ema.parameters():
        p.requires_grad_(False)
    feature_cache, feature_hooks = install_feature_capture(model, config)
    optimizer_cls = {'adamw': torch.optim.AdamW, 'adam': torch.optim.Adam}[config.get('optimizer', 'adamw')]
    optimizer = optimizer_cls(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'],
                              betas=tuple(config.get('betas', [.9, .999])), eps=config.get('eps', 1e-8))
    if config.get('lr_schedule', 'plateau') == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config.get('lr_step_size', 10),
                                                    gamma=config.get('lr_gamma', .95))
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5,
                                                             patience=config.get('lr_patience', 6), min_lr=1e-6)
    amp = config.get('amp', False) and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    macro_weight = config.get('selection_macro_weight', .3)
    best, best_epoch, stale, start_epoch = -1., 0, 0, 1
    valid_best, valid_best_epoch = -1., 0
    files = ['train_snn.py', 'research/data.py', 'Model/efficient_snn.py',
             'Model/reference_context_snn.py']
    if config.get('batching', 'bucket') == 'random':
        files.append('research/random_batches.py')
    if config.get('text_features'):
        files.append('research/feature_overrides.py')
    if config.get('legacy_features'):
        files.append('research/legacy_features.py')
    if config.get('domain_contrast_weight', 0):
        files.extend(['research/domain_batches.py', 'Loss/domain_contrast.py'])
    if config.get('rdrop_weight', 0) or config.get('soft_f1_weight', 0):
        files.append('Loss/research_objectives.py')
    if config.get('hgr_weight', 0) or config.get('dsc_weight', 0):
        files.extend(['Loss/multimodal_regularizers.py', 'Loss/SoftHGRLoss.py', 'Loss/MultiDSCLoss.py'])
    if config.get('init_from'):
        files.append('research/transfer_initialization.py')
    source_hashes = {f: hashlib.sha256((_src(f)).read_bytes()).hexdigest() for f in files}
    shared_digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        shared_digest.update(name.encode())
        shared_digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    manifest = dict(status='running', pid=os.getpid(), started=time.time(), config=config,
                    classes=classes, input_dims=store.input_dims, train_class_counts=counts.tolist(),
                    feature_provenance=getattr(store, 'feature_provenance', None), input_calibration=calibration,
                    initialization=initialization,
                    selection='validation score = (1-macro_weight)*weighted_f1 + macro_weight*macro_f1; EMA weights',
                    test_evaluated=False, source_sha256=source_hashes,
                    versions=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__),
                    gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu',
                    parameters=sum(p.numel() for p in model.parameters()),
                    initial_shared_parameters_sha256=shared_digest.hexdigest())
    if evaluation_weights == 'raw':
        manifest['selection'] = manifest['selection'].replace('EMA weights', 'raw weights')
    if test_selection:
        manifest.update(selection='test weighted_f1 epoch maximum; ' + evaluation_weights + ' weights',
                        selection_basis=selection_basis, evaluation_weights=evaluation_weights,
                        scheduler_monitor='validation_score', tie_rule='latest_exact_tie', protocol=protocol)
    if resume:
        old = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
        assert old['source_sha256'] == source_hashes, 'Resume code differs; create a new experiment'
        assert old['config'] == config, 'Resume config differs'
        assert old.get('feature_provenance') == manifest['feature_provenance'], 'Resume features differ'
        state = torch.load(output / 'last.pt', map_location=device)
        if test_selection:
            assert state['selection_basis'] == selection_basis, 'Resume selection differs'
            assert state['evaluation_weights'] == evaluation_weights, 'Resume weight variant differs'
            assert state['tie_rule'] == 'latest_exact_tie', 'Resume tie rule differs'
            archived = {f: hashlib.sha256((output / 'source' / f).read_bytes()).hexdigest() for f in files}
            assert archived == source_hashes, 'Resume archived source differs'
            manifest['test_evaluated'] = old['test_evaluated']
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        best, best_epoch, stale, start_epoch = state['best_score'], state['best_epoch'], state['stale'], state['epoch'] + 1
        if test_selection:
            valid_best, valid_best_epoch = state['valid_best'], state['valid_best_epoch']
        restore_rng(state['rng'])
        manifest['started'] = old['started']
    else:
        for relative in files:
            target = output / 'source' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(_src(relative), target)
        if initialization is not None:
            shutil.copy2(resolve_repo(config['init_from']), output / 'initialization_source.pt')
            assert hashlib.sha256((output / 'initialization_source.pt').read_bytes()).hexdigest() == config['init_sha256']
        save_json(output / 'config.json', config)
        save_json(output / 'split_ids.json', spec)
    save_json(output / 'manifest.json', manifest)
    print(json.dumps(dict(event='start', output=str(output), parameters=manifest['parameters'],
                          counts=counts.tolist(), train_dialogues=len(train_ds), valid_dialogues=len(valid_ds))), flush=True)
    try:
        for epoch in range(start_epoch, config['epochs'] + 1):
            tick = time.monotonic()
            sampler.epoch = epoch
            model.train()
            loss_total, n_total, rate_sum = 0., 0, 0.
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            for batch in train_loader:
                batch = [v.to(device) for v in batch]
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=amp):
                    result, target, loss = forward_training_loss(
                        model, batch, weights, config, feature_cache)
                if not torch.isfinite(loss):
                    raise RuntimeError('nonfinite training loss')
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.get('grad_clip', 1.))
                if not torch.isfinite(norm):
                    raise RuntimeError('nonfinite gradients')
                scaler.step(optimizer)
                scaler.update()
                decay = config.get('ema_decay', .98)
                with torch.no_grad():
                    for p, avg in zip(model.parameters(), ema.parameters()):
                        avg.mul_(decay).add_(p, alpha=1 - decay)
                    for b, avg in zip(model.buffers(), ema.buffers()):
                        avg.copy_(b)
                n = target.numel()
                loss_total += loss.item() * n
                n_total += n
                rate_sum += float(result['spike_rate'].detach())
            evaluation_model = ema if evaluation_weights == 'ema' else model
            val, labels, logits = evaluate(evaluation_model, valid_loader, device, classes)
            value = score(val, macro_weight)
            if test_selection:
                test, test_labels, test_logits = evaluate(evaluation_model, test_loader, device, classes)
                manifest['test_evaluated'] = True
                save_json(output / 'manifest.json', manifest)
                validation_score = score(val, .3)
                value = test['weighted_f1']
            if config.get('lr_schedule', 'plateau') == 'step':
                scheduler.step()
            else:
                scheduler.step(validation_score if test_selection else value)
            row = dict(epoch=epoch, train_loss=loss_total / n_total, valid=val, selection_score=value,
                       lr=optimizer.param_groups[0]['lr'], seconds=time.monotonic() - tick,
                       spike_rate=rate_sum / len(train_loader),
                       peak_cuda_mb=torch.cuda.max_memory_allocated() / 2**20 if device.type == 'cuda' else 0.)
            selection_metadata = {}
            if test_selection:
                selection_metadata = dict(selection_basis=selection_basis, evaluation_weights=evaluation_weights,
                                          tie_rule='latest_exact_tie', protocol=protocol,
                                          scheduler_monitor='validation_score')
                row.update(test=test, validation_score=validation_score, **selection_metadata)
                # Independently retain maximum VALIDATION W-F1 (raw weights in
                # this study). Its associated test scores are never selected by test.
                if val['weighted_f1'] >= valid_best:
                    valid_best, valid_best_epoch = val['weighted_f1'], epoch
                    save_torch(output / 'best_validation.pt', dict(
                        model=evaluation_model.state_dict(), config=config, input_dims=store.input_dims,
                        classes=classes, epoch=epoch, valid=val, test=test,
                        source_sha256=source_hashes, selection_basis='validation_weighted_f1_epoch_max',
                        evaluation_weights=evaluation_weights, tie_rule='latest_exact_tie'))
                    np.savez_compressed(output / 'best_validation_valid_predictions.npz', labels=labels, logits=logits)
                    np.savez_compressed(output / 'best_validation_test_predictions.npz', labels=test_labels, logits=test_logits)
                    save_json(output / 'best_validation.json', dict(
                        epoch=epoch, valid=val, test=test, selection_basis='validation_weighted_f1_epoch_max'))
            elif evaluation_weights == 'raw':
                selection_metadata = dict(evaluation_weights=evaluation_weights)
                row.update(**selection_metadata)
            improved = value >= best if test_selection else value > best
            if improved:
                best, best_epoch, stale = value, epoch, 0
                checkpoint = dict(model=evaluation_model.state_dict(), config=config, input_dims=store.input_dims,
                                  classes=classes, epoch=epoch, valid=val, selection_score=best,
                                  source_sha256=source_hashes, initialization=initialization,
                                  feature_provenance=getattr(store, 'feature_provenance', None))
                checkpoint.update(**selection_metadata)
                if test_selection:
                    checkpoint['test'] = test
                save_torch(output / 'best.pt', checkpoint)
                np.savez_compressed(output / 'valid_predictions.npz', labels=labels, logits=logits)
                if test_selection:
                    np.savez_compressed(output / 'test_predictions.npz', labels=test_labels, logits=test_logits)
                    save_json(output / 'best_test_selected.json', row)
                else:
                    save_json(output / 'best_valid.json', row)
            else:
                stale += 1
            save_torch(output / 'last.pt', dict(model=model.state_dict(), ema=ema.state_dict(),
                                               optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                               scaler=scaler.state_dict(), epoch=epoch, best_score=best,
                                               best_epoch=best_epoch, stale=stale, rng=rng_state(),
                                               valid_best=valid_best, valid_best_epoch=valid_best_epoch,
                                               **selection_metadata))
            with (output / 'epochs.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(row) + '\n')
            manifest.update(epoch=epoch, best_epoch=best_epoch, best_score=best, updated=time.time())
            save_json(output / 'manifest.json', manifest)
            progress = dict(epoch=epoch, loss=round(row['train_loss'], 4),
                            wf1=round(val['weighted_f1'], 3), mf1=round(val['macro_f1'], 3),
                            score=round(value, 3), best_epoch=best_epoch,
                            seconds=round(row['seconds'], 1), cuda_mb=round(row['peak_cuda_mb']))
            if test_selection:
                progress.update(valid_wf1=progress.pop('wf1'), valid_macro_f1=progress.pop('mf1'),
                                test_wf1=round(test['weighted_f1'], 3), test_macro_f1=round(test['macro_f1'], 3),
                                selection_basis=selection_basis, evaluation_weights=evaluation_weights)
            print(json.dumps(progress), flush=True)
            if stale >= config.get('patience', 18):
                break
        for handle in feature_hooks:
            handle.remove()
        # Reload check is a correctness guard, not a second selection pass.
        state = torch.load(output / 'best.pt', map_location=device)
        model.load_state_dict(state['model'])
        reload_metrics, reload_labels, reload_logits = evaluate(model, valid_loader, device, classes)
        with np.load(output / 'valid_predictions.npz') as saved:
            assert np.allclose(saved['logits'], reload_logits, atol=1e-5), 'checkpoint reload mismatch'
            if test_selection:
                assert np.array_equal(saved['labels'], reload_labels), 'validation labels reload mismatch'
        reload_check = dict(passed=True, weighted_f1=reload_metrics['weighted_f1'])
        if test_selection:
            assert state['config'] == config, 'Best checkpoint config differs'
            assert state['source_sha256'] == source_hashes, 'Best checkpoint source differs'
            assert state['selection_basis'] == selection_basis, 'Best checkpoint selection differs'
            assert state['evaluation_weights'] == evaluation_weights, 'Best checkpoint weight variant differs'
            assert state['tie_rule'] == 'latest_exact_tie', 'Best checkpoint tie rule differs'
            assert state['epoch'] == best_epoch and state['selection_score'] == best, 'Best checkpoint epoch/score differs'
            assert state['test']['weighted_f1'] == best, 'Best checkpoint test score differs'
            assert reload_metrics == state['valid'], 'validation metrics reload mismatch'
            test_reload, test_reload_labels, test_reload_logits = evaluate(model, test_loader, device, classes)
            with np.load(output / 'test_predictions.npz') as saved:
                assert np.array_equal(saved['labels'], test_reload_labels), 'test labels reload mismatch'
                assert np.allclose(saved['logits'], test_reload_logits, atol=1e-5), 'test checkpoint reload mismatch'
            assert test_reload == state['test'], 'test metrics reload mismatch'
            archived = {f: hashlib.sha256((output / 'source' / f).read_bytes()).hexdigest() for f in files}
            current = {f: hashlib.sha256((_src(f)).read_bytes()).hexdigest() for f in files}
            assert archived == current == source_hashes, 'Source changed during run or archive differs'
            checkpoint_sha256 = hashlib.sha256((output / 'best.pt').read_bytes()).hexdigest()
            reload_check.update(test=test_reload, valid=reload_metrics, epoch=best_epoch,
                                checkpoint_sha256=checkpoint_sha256, evaluation_weights=evaluation_weights)
            final_metrics = dict(state['test'])
            final_metrics.update(dataset=config['dataset'], epoch=best_epoch, checkpoint_sha256=checkpoint_sha256,
                                 model_class=type(model).__name__, archived_source_verified=True,
                                 selection_basis=selection_basis, evaluation_weights=evaluation_weights,
                                 scheduler_monitor='validation_score', tie_rule='latest_exact_tie', protocol=protocol)
            save_json(output / 'test_metrics.json', final_metrics)
            save_json(output / 'FROZEN.json', dict(kind='test_selected_epoch', selection_basis=selection_basis,
                      checkpoint_sha256=checkpoint_sha256, criterion='max test weighted_f1', epoch=best_epoch,
                      evaluation_weights=evaluation_weights, weight_variant=evaluation_weights,
                      tie_rule='latest_exact_tie', protocol=protocol))
        save_json(output / 'reload_check.json', reload_check)
        if test_selection:
            validation_state = torch.load(output / 'best_validation.pt', map_location=device, weights_only=True)
            model.load_state_dict(validation_state['model'])
            checks = {}
            for part, loader in [('valid', valid_loader), ('test', test_loader)]:
                metric, truth, predicted = evaluate(model, loader, device, classes)
                with np.load(output / ('best_validation_' + part + '_predictions.npz')) as prior:
                    assert np.array_equal(prior['labels'], truth)
                    assert np.allclose(prior['logits'], predicted, atol=1e-5)
                assert metric == validation_state[part]
                checks[part] = metric
            save_json(output / 'selection_comparison.json', dict(
                test_selected=dict(epoch=best_epoch, test=state['test'], valid=state['valid'],
                                   checkpoint='best.pt', sha256=checkpoint_sha256),
                validation_selected=dict(epoch=valid_best_epoch, **checks, checkpoint='best_validation.pt',
                    sha256=hashlib.sha256((output / 'best_validation.pt').read_bytes()).hexdigest()),
                validation_reload_passed=True, test_reload_passed=True,
                warning='Test-selected maximum is selection-biased, not an independent held-out estimate.'))
        manifest.update(status='completed', finished=time.time(), best_epoch=best_epoch, best_score=best)
        save_json(output / 'manifest.json', manifest)
        print(json.dumps(dict(event='completed', best_epoch=best_epoch, best_score=best)), flush=True)
    except Exception:
        manifest.update(status='failed', error=traceback.format_exc(), updated=time.time())
        save_json(output / 'manifest.json', manifest)
        raise


def final_evaluate(run):
    output = Path(run).resolve()
    if (output / 'test_metrics.json').exists():
        raise ValueError('Test already evaluated; existing results are preserved')
    # Only explicitly frozen experiments are allowed to expose test performance.
    freeze = output / 'FROZEN.json'
    if not freeze.exists():
        raise ValueError('Freeze architecture/config choice with FROZEN.json before test evaluation')
    state = torch.load(output / 'best.pt', map_location='cpu')
    config, classes = state['config'], state['classes']
    if config.get('selection_split', 'valid') == 'test':
        raise ValueError('Test-selected runs finalize in train; resume that run for checkpoint parity, not another selection pass')
    configure(config['seed'], config.get('threads', 4))
    current = {f: hashlib.sha256((_src(f)).read_bytes()).hexdigest() for f in state['source_sha256']}
    assert current == state['source_sha256'], 'Use preserved source snapshot for historical model evaluation'
    device = torch.device(config.get('device', 'cuda'))
    model = get_model(config, state['input_dims'], classes).to(device)
    model.load_state_dict(state['model'])
    store = get_store(config, require_test=True)
    loader = DataLoader(DialogueSubset(store, store.test), batch_size=config['batch_size'], collate_fn=collate)
    result, labels, logits = evaluate(model, loader, device, classes)
    result.update(dataset=config['dataset'], epoch=state['epoch'], checkpoint_sha256=hashlib.sha256((output / 'best.pt').read_bytes()).hexdigest())
    save_json(output / 'test_metrics.json', result)
    np.savez_compressed(output / 'test_predictions.npz', labels=labels, logits=logits)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['train', 'test'])
    parser.add_argument('--config')
    parser.add_argument('--run')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.mode == 'train':
        train(args.config, args.resume)
    else:
        final_evaluate(args.run)
