"""Seeded dialogue batches without length bucketing; each dialogue exactly once."""
import numpy as np

class RandomDialogueBatches:
    def __init__(self, dataset, batch_size, seed=2023):
        self.size, self.batch_size, self.seed = len(dataset), batch_size, seed
        self.epoch = 0
    def __len__(self):
        return (self.size + self.batch_size - 1) // self.batch_size
    def __iter__(self):
        order = np.random.RandomState(self.seed + self.epoch).permutation(self.size).tolist()
        for start in range(0, self.size, self.batch_size):
            yield order[start:start + self.batch_size]
