"""Typed replay ring. Only the live environment collector inserts transitions."""
import numpy as np

EVENTS = ('reach', 'ee30', 'ee15', 'ee10', 'entry', 'ir', 'grasp', 'holding_failure',
          'success', 'collision', 'penetration', 'out_of_bounds')


def transition_end(obs, done, info):
    if not done:
        return obs, False, False, 1.
    truncated = bool(info.get('TimeLimit.truncated', False)) and info['reason'] != 'timeout'
    return info['terminal_observation'], not truncated, truncated, float(truncated)


class Replay:
    def __init__(self, capacity, obs_dim, seed, exponent=.6):
        self.capacity = capacity
        self.exponent = exponent
        self.rng = np.random.default_rng(seed)
        self.size = self.cursor = self.total = 0
        self.maximum = 1.
        self.leaves = 1 << (capacity - 1).bit_length()
        self.tree = np.zeros(2 * self.leaves)
        self.data = {
            'obs': np.zeros((capacity, obs_dim), np.float32),
            'next_obs': np.zeros((capacity, obs_dim), np.float32),
            'action': np.zeros((capacity, 5), np.float32),
        }
        for name in ('reward', 'cost', 'mask', 'multiplier'):
            self.data[name] = np.zeros(capacity, np.float32)
        for name in ('episode', 'lane', 'step', 'transition', 'update', 'events', 'uses', 'first_use'):
            self.data[name] = np.zeros(capacity, np.int64)
        for name in ('terminated', 'truncated'):
            self.data[name] = np.zeros(capacity, bool)

    def priorities(self, indices, td):
        indices = np.asarray(indices, dtype=int)
        values = np.abs(np.asarray(td, dtype=float))
        if not len(indices) or indices.min() < 0 or indices.max() >= self.size:
            raise IndexError('priority index outside active replay')
        values = np.clip(np.where(np.isfinite(values), values, self.maximum) + 1e-6, 1e-6, 1e6)
        self.maximum = max(self.maximum, values.max())
        unique, inverse = np.unique(indices, return_inverse=True)
        aggregate = np.zeros(len(unique))
        np.maximum.at(aggregate, inverse, values)
        self._set(unique, aggregate)

    def _set(self, indices, values):
        nodes = indices + self.leaves
        self.tree[nodes] = np.power(values, self.exponent)
        while nodes[0] > 1:
            nodes = np.unique(nodes // 2)
            self.tree[nodes] = self.tree[2 * nodes] + self.tree[2 * nodes + 1]

    def add(self, **columns):
        length = len(columns['obs'])
        if not 0 < length <= self.capacity:
            raise ValueError('invalid replay batch length')
        indices = (self.cursor + np.arange(length)) % self.capacity
        for name, data in self.data.items():
            data[indices] = columns.get(name, 0)
        self._set(indices, self.maximum)
        self.total += length
        self.size = min(self.total, self.capacity)
        self.cursor = (self.cursor + length) % self.capacity

    def sample(self, count, beta=1., prioritized=False, track=False):
        if not self.size:
            raise ValueError('empty replay')
        if prioritized and self.exponent != 0:
            values = self.rng.random(count) * self.tree[1]
            indices = np.ones(count, dtype=int)
            while indices[0] < self.leaves:
                left = 2 * indices
                go_right = values >= self.tree[left]
                values -= self.tree[left] * go_right
                indices = left + go_right
            indices -= self.leaves
            probabilities = self.tree[self.leaves + indices] / self.tree[1]
            weights = (self.size * probabilities) ** (-beta)
            weights /= weights.max()
        else:
            indices = self.rng.integers(self.size, size=count)
            probabilities = np.full(count, 1 / self.size)
            weights = np.ones(count)
        if track:
            first = indices[self.data['uses'][indices] == 0]
            self.data['first_use'][first] = self.total
            np.add.at(self.data['uses'], indices, 1)
        batch = {name: data[indices] for name, data in self.data.items()}
        return indices, batch, weights.astype(np.float32), probabilities
