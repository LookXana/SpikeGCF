"""Source-only domain annotations for explicitly supplied training dialogue keys.

No split discovery, random state, or label-dependent grouping occurs here. The
caller must supply training keys only; this wrapper deliberately never inspects
store.pool or store.test. It does not instantiate a FeatureStore.
"""
import re
from types import MappingProxyType

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from spikegcf.data.dataset import DialogueSubset, collate


class DomainDialogueSubset(Dataset):
    """Append an utterance-aligned int64 domain vector to a DialogueSubset.

    ``session`` uses each string key's leading ``Ses\\d+`` token; ``dialogue``
    uses each key itself. IDs follow sorted unique groups *within keys only*.
    The key snapshot and public mappings are immutable. Duplicate keys retain
    their supplied positions and share a domain. Empty key lists are supported.
    """

    def __init__(self, store, keys, strategy='session'):
        if strategy not in ('session', 'dialogue'):
            raise ValueError("strategy must be 'session' or 'dialogue'")
        self._keys = tuple(keys)
        groups = []
        for key in self._keys:
            if strategy == 'session':
                match = re.match(r'^(Ses\\d+)', key) if isinstance(key, str) else None
                if match is None:
                    raise ValueError('session keys must start with Ses followed by digits')
                groups.append(match.group(1))
            else:
                groups.append(key)
        try:
            group_to_domain = {group: i for i, group in enumerate(sorted(set(groups)))}
        except TypeError as exc:
            raise ValueError('dialogue keys must be hashable and mutually sortable') from exc
        self._strategy = strategy
        self._group_to_domain = MappingProxyType(group_to_domain)
        self._key_to_domain = MappingProxyType({
            key: group_to_domain[group] for key, group in zip(self._keys, groups)
        })
        self._base = DialogueSubset(store, self._keys)
        self._lengths = tuple(self._base.lengths)

    @property
    def keys(self):
        return self._keys

    @property
    def strategy(self):
        return self._strategy

    @property
    def group_to_domain(self):
        return self._group_to_domain

    @property
    def key_to_domain(self):
        return self._key_to_domain

    @property
    def lengths(self):
        return self._lengths

    def __len__(self):
        return len(self._keys)

    def __getitem__(self, index):
        sample = self._base[index]
        domains = torch.full_like(sample[4], self._key_to_domain[self._keys[index]],
                                  dtype=torch.int64)
        return (*sample, domains)


def collate_domain(samples):
    """Return text, audio, visual, speakers, mask, y, domains; padding is -1.

    Apply the returned mask to BOTH labels and domains when flattening valid
    utterances. Horizontal feature-axis concatenation keeps N rows and does NOT
    repeat labels/domains. Only sample-axis concatenation requires repetition.
    """
    samples = tuple(samples)
    if not samples:
        raise ValueError('collate_domain requires at least one sample')
    for sample in samples:
        if len(sample) != 6:
            raise ValueError('each domain sample must contain six tensors')
        labels, domains = sample[4:]
        if (not isinstance(domains, torch.Tensor) or domains.dtype != torch.int64
                or domains.ndim != 1 or domains.shape != labels.shape
                or domains.device != labels.device):
            raise ValueError('domains must be an int64 vector aligned with labels')
        if (domains < 0).any():
            raise ValueError('sample domains must be nonnegative before padding')
    base_batch = collate([sample[:5] for sample in samples])
    domains = pad_sequence([sample[5] for sample in samples], batch_first=True,
                           padding_value=-1)
    return (*base_batch, domains)
