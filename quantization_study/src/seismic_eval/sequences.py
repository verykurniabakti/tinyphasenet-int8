"""Keras training sequence (copied from eksperimen_phasenet_z_v2/data.py; behaviour unchanged)."""
import numpy as np
import tensorflow as tf

from . import config as C
from .windows import random_start, rel, targets, zscore


class TrainSequence(tf.keras.utils.Sequence):
    """Random training windows (position redrawn at every fetch), earthquakes + noise."""

    def __init__(self, meta, z, batch_size=C.BATCH_SIZE, seed=C.SEED):
        super().__init__()
        self.meta = meta.reset_index()   # column 'index' = row in z
        self.z = z
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(self.meta))

    def __len__(self):
        return len(self.meta) // self.batch_size

    def __getitem__(self, b):
        rows = self.meta.iloc[self.order[b * self.batch_size:(b + 1) * self.batch_size]]
        X = np.empty((len(rows), C.WINDOW, 1), dtype=np.float32)
        Y = np.empty((len(rows), C.WINDOW, 3), dtype=np.float32)
        for k, row in enumerate(rows.itertuples()):
            st = random_start(self.rng, row.label, row.p_arrival_sample, C.STEAD_NPTS)
            X[k, :, 0] = zscore(self.z[row.index, st:st + C.WINDOW])
            Y[k] = targets(rel(row.p_arrival_sample, st), rel(row.s_arrival_sample, st))
        return X, Y

    def on_epoch_end(self):
        self.order = self.rng.permutation(len(self.meta))
