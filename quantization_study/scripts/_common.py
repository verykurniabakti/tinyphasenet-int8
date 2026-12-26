"""Shared helpers for the seismic_eval scripts: paths into the existing experiment folder, memory watchdog, row reader."""
import os
import re
import sys
import threading
import time

import numpy as np
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from seismic_eval import paths  # noqa: E402  (single source of all locations: configs/paths.json)

RESULTS = paths.RESULTS_DIR
RESULTS_CONTINUOUS = os.path.join(RESULTS, 'continuous')
RESULTS_QAT = os.path.join(RESULTS, 'qat')
# Trained models and the large data arrays still live in the legacy experiment folder (paths come from configs/paths.json);
# the code that was imported from there is now in src/seismic_eval/.
EXP = paths.LEGACY_EXPERIMENT_DIR
FINAL = paths.FINAL_DIR
MODELS_DIR = paths.MODELS_DIR
DATA_ROOT = paths.DATA_ROOT  # core continuous set (external SSD)
RSS_LIMIT_MB = 4096


def indonesian_numbers(tex):
    """Indonesian separators (decimal comma, thousands dot) in the caption and data rows of a generated LaTeX table.

    Other lines are left alone, so LaTeX lengths such as 3.2pt keep their decimal point.
    """
    out = []
    for line in tex.split('\n'):
        if line.startswith('\\caption') or ('&' in line and not line.startswith('\\begin')):
            line = re.sub(r'(?<=\d)(\{,\}|,)(?=\d{3}(?!\d))', '\0', line)
            line = re.sub(r'(?<=\d)\.(?=\d)', ',', line).replace('\0', '.')
        out.append(line)
    return '\n'.join(out)


class MemoryWatchdog(threading.Thread):
    """Track peak resident memory and abort the process above the limit."""

    def __init__(self, limit_mb=RSS_LIMIT_MB):
        super().__init__(daemon=True)
        self.limit_mb = limit_mb
        self.peak_mb = 0.0
        self._halt = threading.Event()
        self._proc = psutil.Process(os.getpid())

    def run(self):
        while not self._halt.is_set():
            rss = self._proc.memory_info().rss / 1e6
            self.peak_mb = max(self.peak_mb, rss)
            if rss > self.limit_mb:
                print(f'[WATCHDOG] RSS {rss:.0f} MB exceeds {self.limit_mb} MB, aborting.', flush=True)
                os._exit(2)
            time.sleep(0.2)

    def stop(self):
        self._halt.set()


class PreadArray:
    """Rows of a 2-D .npy file read with pread, so the file is never memory-mapped (mapped pages would count toward RSS)."""

    def __init__(self, path):
        mm = np.load(path, mmap_mode='r')
        self.shape, self.dtype, self.offset = mm.shape, mm.dtype, mm.offset
        del mm
        self.fd = os.open(path, os.O_RDONLY)
        self.rowbytes = int(np.prod(self.shape[1:])) * self.dtype.itemsize

    def __getitem__(self, key):
        """z[i] returns row i; z[i, a:b] returns a slice of row i."""
        i, sl = key if isinstance(key, tuple) else (key, slice(None))
        buf = os.pread(self.fd, self.rowbytes, self.offset + int(i) * self.rowbytes)
        row = np.frombuffer(buf, dtype=self.dtype).reshape(self.shape[1:]).copy()
        return row[sl]


# Region names shown in tables and figures; the network.station codes are stated once in the text.
STATION_NAMES = {
    'CH.PANIX': ('Switzerland', 'Swiss'), 'CI.CLC': ('California', 'California'), 'NZ.BKZ': ('New Zealand', 'Selandia Baru'),
    'ZB.B30S': ('Sumatra 1', 'Sumatra 1'), 'ZB.C45B': ('Sumatra 2', 'Sumatra 2'), 'ZB.N20S': ('Sumatra 3', 'Sumatra 3'),
}


def station_name(station, lang='en', stacked=False):
    """Display name of a station; stacked=True breaks two-word names into two lines for narrow LaTeX column heads."""
    name = STATION_NAMES.get(station, (station, station))[lang == 'id']
    if stacked and ' ' in name:
        return '\\shortstack{' + name.replace(' ', '\\\\') + '}'
    return name
