"""Step 269: train XiaoNet (xiaonet_keras.py) with the final recipe of this study (25-epoch cosine schedule, sigma_S = 10) on three-channel STEAD,
so that it is comparable with our model on the same data split.

Deliberate difference from our model: sigmoid output head with binary_crossentropy (as in the XiaoNet paper), not softmax.
Training runs on the CPU only. Memory is watched through the macOS 'footprint' command; the run stops above 4096 MB.

Usage (from the repository root, PYTHONPATH=scripts/core:scripts/pipeline): python3 scripts/xiaonet/269_train_xiaonet.py <seed> <epochs_to_run> <output_dir> [quick_test_steps]
  epochs_to_run = number of epochs actually run (the cosine schedule stays at 25 epochs; 1 = time a single epoch).
Output: <output_dir>/xiaonet_seed<N>.keras and train_history_xiaonet_seed<N>.csv
"""
import os, sys, re, math, time, subprocess
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], 'GPU')

import config as C
import data as D
import data3ch as D3
from data import rel, gaussian
from xiaonet_keras import create_xiaonet

seed = int(sys.argv[1]); run_epochs = int(sys.argv[2]); OUT = sys.argv[3]
smoke = int(sys.argv[4]) if len(sys.argv) > 4 else 0
SIG_S = 10.0
EP = 25
FOOTPRINT_LIMIT_MB = 4096   # limit on the real memory of the process (footprint); RSS is logged but not used as the limit,
                            # because RSS counts clean memory-mapped pages that the system can release
tag = f'xiaonet_seed{seed}'
os.makedirs(OUT, exist_ok=True)


def targets_s(p_rel, s_rel):
    p, s = gaussian(p_rel), gaussian(s_rel, sigma=SIG_S)
    return np.stack([p, s, np.clip(1.0 - p - s, 0.0, 1.0)], axis=-1)


class Seq(D3.TrainSequence3):
    def __getitem__(self, b):
        rows = self.meta.iloc[self.order[b * self.batch_size:(b + 1) * self.batch_size]]
        X = np.empty((len(rows), C.WINDOW, 3), dtype=np.float32); Y = np.empty((len(rows), C.WINDOW, 3), dtype=np.float32)
        arr = getattr(self, 'w')
        for k, row in enumerate(rows.itertuples()):
            st = D.random_start(self.rng, row.label, row.p_arrival_sample, C.STEAD_NPTS)
            seg = arr[row.index, st:st + C.WINDOW]
            X[k] = D3.zscore3(seg)
            Y[k] = targets_s(rel(row.p_arrival_sample, st), rel(row.s_arrival_sample, st))
        return X, Y


class ValSeq(tf.keras.utils.Sequence):
    """Locked validation windows (column eval_start), built batch by batch. Same content as D3.eval_windows3(..., prefilter_input=False),
    but the 1.47 GB validation array does not have to stay in memory during training."""

    def __init__(self, meta, w, batch_size=C.BATCH_SIZE):
        super().__init__()
        self.meta, self.w, self.batch_size = meta, w, batch_size

    def __len__(self):
        return -(-len(self.meta) // self.batch_size)

    def __getitem__(self, b):
        rows = self.meta.iloc[b * self.batch_size:(b + 1) * self.batch_size]
        X = np.empty((len(rows), C.WINDOW, 3), dtype=np.float32); Y = np.empty((len(rows), C.WINDOW, 3), dtype=np.float32)
        for k, (i, row) in enumerate(rows.iterrows()):
            st = int(row.eval_start)
            X[k] = D3.zscore3(self.w[i][st:st + C.WINDOW])
            Y[k] = D3.targets(rel(row.p_arrival_sample, st), rel(row.get('s_arrival_sample', np.nan), st))
        return X, Y


def rss_mb():
    out = subprocess.run(['ps', '-o', 'rss=', '-p', str(os.getpid())], capture_output=True, text=True).stdout.strip()
    return int(out) / 1024.0 if out else 0.0


def footprint_mb():
    """Real memory of the process (dirty + swap) in MB from 'footprint'. If it cannot be read, RSS is used so that the guard does not stop working silently."""
    try:
        out = subprocess.run(['footprint', '-p', str(os.getpid())], capture_output=True, text=True, timeout=30).stdout
        m = re.search(r'Footprint:\s*([0-9.]+)\s*(KB|MB|GB)', out)
        v = float(m.group(1)); return v / 1024.0 if m.group(2) == 'KB' else v * 1024.0 if m.group(2) == 'GB' else v
    except Exception:
        return rss_mb()


class MemoriDanWaktu(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.puncak_fp = 0.0; self.puncak_rss = 0.0; self.t0 = time.time()

    def on_epoch_begin(self, epoch, logs=None):
        self.te = time.time()

    def _cek(self, batch):
        fp, r = footprint_mb(), rss_mb()
        self.puncak_fp = max(self.puncak_fp, fp); self.puncak_rss = max(self.puncak_rss, r)
        if batch % 500 == 0:
            print(f'  step {batch}: footprint {fp:.0f} MB (peak {self.puncak_fp:.0f}), RSS {r:.0f} MB, {time.time() - self.te:.0f} s since the start of the epoch', flush=True)
        if fp > FOOTPRINT_LIMIT_MB:
            print(f'STOPPED: footprint {fp:.0f} MB above the limit {FOOTPRINT_LIMIT_MB} MB', flush=True)
            self.model.stop_training = True

    def on_train_batch_end(self, batch, logs=None):
        if batch % 250 == 0:
            self._cek(batch)

    def on_epoch_end(self, epoch, logs=None):
        self._cek(1)
        print(f'epoch {epoch + 1}: {time.time() - self.te:.0f} s, peak footprint {self.puncak_fp:.0f} MB, peak RSS {self.puncak_rss:.0f} MB, {logs}', flush=True)


tf.keras.utils.set_random_seed(seed)
meta, z = D3.load_stead3()
val_meta = meta[meta.split == 'val']
val_seq = ValSeq(val_meta, z)
model = create_xiaonet()
seq = Seq(meta[meta.split == 'train'], z, seed=seed)
print('xiaonet parameters', model.count_params(), 'train', len(seq) * C.BATCH_SIZE, 'val', len(val_meta), flush=True)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='binary_crossentropy')


def lr_fn(ep):
    if ep == 0: return 1e-4
    t = (ep - 1) / (EP - 2)
    return 1e-5 + 0.5 * (1e-3 - 1e-5) * (1 + math.cos(math.pi * t))


cbs = [tf.keras.callbacks.LearningRateScheduler(lr_fn, verbose=0), MemoriDanWaktu(),
       tf.keras.callbacks.ModelCheckpoint(os.path.join(OUT, tag + '.keras'), monitor='val_loss', save_best_only=True, verbose=0),
       tf.keras.callbacks.CSVLogger(os.path.join(OUT, f'train_history_{tag}.csv'))]
if smoke:
    model.fit(seq, validation_data=val_seq, validation_steps=4, epochs=1, steps_per_epoch=smoke, callbacks=cbs, verbose=2)
else:
    model.fit(seq, validation_data=val_seq, epochs=run_epochs, callbacks=cbs, verbose=2)
print('DONE', flush=True)
