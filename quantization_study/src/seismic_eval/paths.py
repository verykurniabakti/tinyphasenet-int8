"""All filesystem locations used by the scripts, read from configs/paths.json (no paths are hard-coded elsewhere)."""
import glob
import json
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
CONFIG_FILE = os.path.join(PROJECT_ROOT, 'configs', 'paths.json')

with open(CONFIG_FILE) as _f:
    _CFG = json.load(_f)

DATA_ROOT = os.environ.get('SEISMIC_DATA_ROOT', _CFG['data_root'])
RECORDINGS_DIR = os.path.join(DATA_ROOT, _CFG['recordings_subdir'])
CATALOGS_DIR = os.path.join(DATA_ROOT, _CFG['catalogs_subdir'])
LEGACY_EXPERIMENT_DIR = os.path.abspath(os.environ.get('SEISMIC_LEGACY_DIR',
                                                       os.path.join(PROJECT_ROOT, _CFG['legacy_experiment_dir'])))
MODELS_DIR = os.path.join(LEGACY_EXPERIMENT_DIR, 'models')
FINAL_DIR = os.path.join(LEGACY_EXPERIMENT_DIR, 'results', 'final')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
DOMAINS = tuple(k for k, v in _CFG['domains'].items() if not v.get('extra'))   # extra sets are run only by name


def recording_dirs(domain):
    """Absolute recording folders of a domain (a domain may span several folders)."""
    return [os.path.join(RECORDINGS_DIR, d) for d in _CFG['domains'][domain]['recordings']]


def catalog_dir(domain):
    return os.path.join(CATALOGS_DIR, _CFG['domains'][domain]['catalogs'])


def recording_files(domain, pattern='*.mseed'):
    """Sorted daily files of a domain, skipping macOS metadata files."""
    out = []
    for d in recording_dirs(domain):
        out += [f for f in glob.glob(os.path.join(d, pattern)) if not os.path.basename(f).startswith('._')]
    return sorted(out)


def catalog_file(domain, net, sta):
    return os.path.join(catalog_dir(domain), f'catalog_{net}_{sta}.csv')
