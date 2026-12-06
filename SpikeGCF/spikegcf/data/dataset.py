"""One in-memory feature store, dialogue-level splits, no worker duplication."""
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler

from spikegcf.paths import DATA_ROOT
CLASSES = {'MELD': ['neutral','surprise','fear','sadness','joy','disgust','anger'],
           'IEMOCAP': ['happiness','sadness','neutral','anger','excitement','frustration']}

class FeatureStore:
    def __init__(self, dataset):
        self.dataset = dataset
        folder = DATA_ROOT / dataset
        with (folder / 'Speakers.pkl').open('rb') as f:
            metadata = pickle.load(f, encoding='latin1')
        speakers, labels = metadata[1:3]
        self.pool, self.test = sorted(metadata[7]), sorted(metadata[8])
        assert set(self.pool).isdisjoint(self.test)
        features = []
        for modality in ('Text', 'Audio', 'Visual'):
            with (folder / (modality + 'Features.pkl')).open('rb') as f:
                features.append(pickle.load(f, encoding='latin1'))
        self.samples = {}
        for key in self.pool + self.test:
            xs = [torch.from_numpy(np.asarray(v[key], dtype=np.float32).copy()) for v in features]
            if dataset == 'IEMOCAP':
                s = torch.tensor([0 if v == 'M' else 1 for v in speakers[key]], dtype=torch.long)
            else:
                s = torch.as_tensor(np.asarray(speakers[key]).argmax(-1), dtype=torch.long)
            y = torch.tensor(labels[key], dtype=torch.long)
            assert all(x.ndim == 2 and len(x) == len(y) and torch.isfinite(x).all() for x in xs)
            assert len(s) == len(y) and y.min() >= 0 and y.max() < len(CLASSES[dataset])
            self.samples[key] = (*xs, s, y)
        self.input_dims = [x.shape[-1] for x in self.samples[self.pool[0]][:3]]

    def split(self, path, seed=2023, fraction=.1):
        path = Path(path)
        if path.exists():
            spec = json.loads(path.read_text(encoding='utf-8'))
        else:
            if self.dataset == 'MELD':
                train = [k for k in self.pool if k < 1039]
                valid = [k for k in self.pool if 1039 <= k <= 1152]
                assert len(train) == 1038 and len(valid) == 114
                assert sum(len(self.samples[k][-1]) for k in train) == 9989
                assert sum(len(self.samples[k][-1]) for k in valid) == 1109
                spec = dict(dataset=self.dataset, protocol='official MELD train/dev/test reconstructed from verified dialogue ID offsets 0/1039/1153',
                            train=train, valid=valid, test=self.test)
            else:
                keys = list(self.pool)
                rng = np.random.RandomState(seed)
                rng.shuffle(keys)
                n = max(1, int(len(keys) * fraction))
                spec = dict(dataset=self.dataset, seed=seed, valid_fraction=fraction,
                            protocol='fixed seeded dialogue holdout from Ses01-04; Ses05 test untouched',
                            train=sorted(keys[n:]), valid=sorted(keys[:n]), test=self.test)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(spec, indent=2), encoding='utf-8')
        assert spec['dataset'] == self.dataset
        assert len(set(spec['train'])) == len(spec['train'])
        assert len(set(spec['valid'])) == len(spec['valid'])
        assert set(spec['train']).isdisjoint(spec['valid'])
        assert set(spec['train']) | set(spec['valid']) == set(self.pool)
        assert spec['test'] == self.test
        return spec

class DialogueSubset(Dataset):
    def __init__(self, store, keys):
        self.store, self.keys = store, keys
        self.lengths = [len(store.samples[k][-1]) for k in keys]
    def __len__(self):
        return len(self.keys)
    def __getitem__(self, i):
        return self.store.samples[self.keys[i]]

def collate(samples):
    columns = list(zip(*samples))
    xs = [pad_sequence(list(col), batch_first=True, padding_value=0) for col in columns[:4]]
    y = pad_sequence(list(columns[4]), batch_first=True, padding_value=-1)
    return (*xs, y != -1, y)

class BucketSampler(Sampler):
    """Bound padding through randomized length buckets; one visit per dialogue."""
    def __init__(self, dataset, batch_size, seed=2023):
        self.lengths, self.batch_size, self.seed = dataset.lengths, batch_size, seed
        self.epoch = 0
    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size
    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        order = rng.permutation(len(self.lengths)).tolist()
        batches = []
        bucket = self.batch_size * 20
        for start in range(0, len(order), bucket):
            group = sorted(order[start:start + bucket], key=lambda i: self.lengths[i])
            batches.extend(group[j:j + self.batch_size] for j in range(0, len(group), self.batch_size))
        rng.shuffle(batches)
        yield from batches
