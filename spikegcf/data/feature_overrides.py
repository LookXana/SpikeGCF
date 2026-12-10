"""Optional train-selected contextual text features; original feature store is intact.
Text concatenation preserves the released EmoBERTa features as a separate source.
Test features can be absent during training; explicit test evaluation requires them.
"""
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
import torch
from .dataset import FeatureStore
from spikegcf.paths import resolve_repo


def load_feature_store(config, require_test=False, test_text_features=None, test_text_manifest=None):
    store=FeatureStore(config['dataset'])
    if not config.get('text_features'):
        return store
    path=resolve_repo(config['text_features'])
    with path.open('rb') as f:
        features=pickle.load(f)
    assert isinstance(features,dict)
    primary_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    provenance_manifest=None
    if config.get('text_feature_manifest'):
        provenance_manifest=json.loads((resolve_repo(config['text_feature_manifest'])).read_text(encoding='utf-8'))
        assert provenance_manifest['dataset']==config['dataset']
        assert provenance_manifest['feature_sha256']==primary_hash
    supplemental=None
    if test_text_features is not None:
        assert require_test and test_text_manifest is not None and provenance_manifest is not None
        test_path=resolve_repo(test_text_features)
        test_manifest=json.loads((resolve_repo(test_text_manifest)).read_text(encoding='utf-8'))
        assert test_manifest['dataset']==config['dataset'] and test_manifest['split']=='test'
        assert test_manifest['encoder_checkpoint_sha256']==provenance_manifest['encoder_checkpoint_sha256']
        assert test_manifest['feature_sha256']==hashlib.sha256(test_path.read_bytes()).hexdigest()
        with test_path.open('rb') as f:
            test_features=pickle.load(f)
        assert set(test_features)==set(store.test)
        assert set(features).isdisjoint(test_features), 'Test must supplement immutable pool features'
        features.update(test_features)
        supplemental=test_manifest
    keys=store.pool+store.test if require_test else store.pool
    assert set(keys).issubset(features), 'Missing required text feature dialogues'
    assert set(features).issubset(store.samples), 'Unknown feature dialogue IDs'
    mode=config.get('text_feature_mode','concat')
    assert mode in ('concat','replace')
    width=None
    for key,value in features.items():
        value=np.asarray(value,dtype=np.float32)
        original=store.samples[key]
        assert value.ndim==2 and len(value)==len(original[0]) and np.isfinite(value).all()
        if width is None:
            width=value.shape[1]
        assert value.shape[1]==width
        new=torch.from_numpy(value.copy())
        old_text=original[0]
        normalization=config.get('text_feature_normalization','none')
        assert normalization in ('none','per_source_layernorm')
        if normalization=='per_source_layernorm':
            old_text=torch.nn.functional.layer_norm(old_text,(old_text.shape[-1],))
            new=torch.nn.functional.layer_norm(new,(new.shape[-1],))
        scale=float(config.get('context_feature_scale',1.0))
        assert np.isfinite(scale) and scale>0
        new=new*scale
        text=torch.cat((old_text,new),dim=-1) if mode=='concat' else new
        store.samples[key]=(text,*original[1:])
    store.input_dims=[store.samples[store.pool[0]][i].shape[-1] for i in range(3)]
    store.feature_provenance=dict(text_features=str(path.resolve()),mode=mode,added_width=width,
                                  normalization=config.get('text_feature_normalization','none'),
                                  context_feature_scale=float(config.get('context_feature_scale',1.0)),
                                  text_features_sha256=primary_hash,
                                  feature_dialogues=len(features),required_test=require_test)
    if provenance_manifest is not None:
        store.feature_provenance['encoder_extraction_manifest']=provenance_manifest
    if supplemental is not None:
        store.feature_provenance['test_encoder_extraction_manifest']=supplemental
    return store
