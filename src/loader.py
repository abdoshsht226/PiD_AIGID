"""Bounded-prefetch multiprocessing batch loader (replacement for torch DataLoader on Windows).

Workers only import numpy / PIL / pyarrow (see data.py), so each costs ~150 MB of
committed memory instead of ~2 GB for a torch DataLoader worker on Windows.
"""
import collections
import multiprocessing as mp
import os

import numpy as np
import torch

from data import _pool_batch, _pool_init


class PoolLoader:
    def __init__(self, dataset, batch_size, workers=4, prefetch=None):
        self.ds, self.bs, self.workers = dataset, batch_size, max(0, workers)
        self.prefetch = prefetch or max(2, 2 * self.workers)
        # one BLAS/OpenMP thread per worker: OpenBLAS otherwise reserves per-thread buffers for all
        # 20 logical cores in every worker and exhausted the Windows commit limit
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[k] = "1"
        self.pool = mp.get_context("spawn").Pool(self.workers, initializer=_pool_init, initargs=(dataset,)) if self.workers else None
        if not self.workers:
            _pool_init(dataset)

    def batches(self, order=None, drop_last=False, seed=0):
        order = list(range(len(self.ds))) if order is None else list(order)
        tasks = [(order[i:i + self.bs], seed * 1_000_003 + k) for k, i in enumerate(range(0, len(order), self.bs))]
        if drop_last and tasks and len(tasks[-1][0]) < self.bs:
            tasks = tasks[:-1]
        return tasks

    def __call__(self, order=None, drop_last=False, seed=0):
        tasks = self.batches(order, drop_last, seed)
        if not self.pool:
            for t in tasks:
                yield self._to_torch(_pool_batch(t))
            return
        q = collections.deque()
        it = iter(tasks)
        for t in it:
            q.append(self.pool.apply_async(_pool_batch, (t,)))
            if len(q) >= self.prefetch:
                break
        while q:
            res = q.popleft().get()
            nxt = next(it, None)
            if nxt is not None:
                q.append(self.pool.apply_async(_pool_batch, (nxt,)))
            yield self._to_torch(res)

    @staticmethod
    def _to_torch(b):
        x = torch.from_numpy(b[0]).float().pin_memory()
        return (x, torch.from_numpy(b[1]), torch.from_numpy(b[2])) + tuple(torch.from_numpy(v) for v in b[3:])

    def __len__(self):
        return (len(self.ds) + self.bs - 1) // self.bs

    def close(self):
        if self.pool:
            self.pool.terminate(); self.pool = None
