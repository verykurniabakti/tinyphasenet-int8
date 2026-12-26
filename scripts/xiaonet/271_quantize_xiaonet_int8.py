"""Step 271: FULL INT8 quantization of XiaoNet with the SAME RECIPE as our models (159_quantization_spectrum_3seed.py):
int8 weights and activations, int8 input and output, representative dataset = 300 STEAD training windows (random_state = C.SEED, random window
D.random_start, 3-channel z-score, no prefilter), standard TFLite converter (Optimize.DEFAULT, TFLITE_BUILTINS_INT8).
INT8 evaluation: filtered windows, window score = maximum of channel P, maximum-F1 threshold on STEAD validation, sets and quality control as in step 270.

Usage (one process per mode, to keep memory under control; from the repository root, PYTHONPATH=scripts/core:scripts/pipeline).
The mode names are Indonesian words: konversi = convert, ringkas = shorten tensor names, skor = score, hitung = compute the metrics.
  271_quantize_xiaonet_int8.py konversi <model.keras> <tag>   -> models/xiaonet/xiaonet_int8_<tag>.tflite + float + sanity check
  271_quantize_xiaonet_int8.py ringkas <tag>                  -> replace very long tensor names by short ones (*_ringkas.tflite) and check that outputs are identical
  271_quantize_xiaonet_int8.py skor <set> <tag>               -> results/xiaonet/skor_int8_<tag>_<set>.npz
  271_quantize_xiaonet_int8.py hitung <tag>                   -> results/xiaonet/quant_int8_<tag>.json
Memory guard: stops if the process footprint exceeds 4096 MB.
"""
import os, sys, gc, re, json, subprocess, importlib
import numpy as np
import pandas as pd
import tensorflow as tf

tf.config.set_visible_devices([], 'GPU')

import config as C
import data as D
import data3ch as D3
from xiaonet_keras import hard_swish

ev = importlib.import_module('04_evaluate')
mode = sys.argv[1]
OUT = os.path.join(C.RESULTS_DIR, 'xiaonet'); MD = os.path.join(C.MODEL_DIR, 'xiaonet'); os.makedirs(OUT, exist_ok=True); os.makedirs(MD, exist_ok=True)
SET_NAMES = ['stead_val', 'stead_test', 'instance_test', 'ethz_test', 'txed_test']
N_CALIB = 300
FOOTPRINT_LIMIT_MB = 4096
NODEL = tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES


def footprint_mb():
    try:
        out = subprocess.run(['footprint', '-p', str(os.getpid())], capture_output=True, text=True, timeout=30).stdout
        m = re.search(r'Footprint:\s*([0-9.]+)\s*(KB|MB|GB)', out)
        v = float(m.group(1)); return v / 1024.0 if m.group(2) == 'KB' else v * 1024.0 if m.group(2) == 'GB' else v
    except Exception:
        out = subprocess.run(['ps', '-o', 'rss=', '-p', str(os.getpid())], capture_output=True, text=True).stdout.strip()
        return int(out) / 1024.0 if out else 0.0


def guard(where):
    fp = footprint_mb(); print(f'  [{where}] footprint {fp:.0f} MB', flush=True)
    if fp > FOOTPRINT_LIMIT_MB:
        print(f'[GUARD] stopped at {where}: footprint {fp:.0f} MB', flush=True); sys.exit(2)


def tflite_float(model):
    conc = tf.function(lambda x: model(x)).get_concrete_function(tf.TensorSpec([1, C.WINDOW, 3], tf.float32))
    return tf.lite.TFLiteConverter.from_concrete_functions([conc], model).convert()


def tflite_int8(model, gen):
    conc = tf.function(lambda x: model(x)).get_concrete_function(tf.TensorSpec([1, C.WINDOW, 3], tf.float32))
    cv = tf.lite.TFLiteConverter.from_concrete_functions([conc], model)
    cv.optimizations = [tf.lite.Optimize.DEFAULT]; cv.representative_dataset = gen
    cv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]; cv.inference_input_type = tf.int8; cv.inference_output_type = tf.int8
    return cv.convert()


def arena_lower_bound(blob):
    it = tf.lite.Interpreter(model_content=blob, experimental_op_resolver_type=NODEL); it.allocate_tensors()
    ops = it._get_ops_details(); td = {t['index']: t for t in it.get_tensor_details()}
    first, last = {}, {}
    for n, op in enumerate(ops):
        for o in op['outputs']:
            if o >= 0: first.setdefault(int(o), n); last[int(o)] = max(last.get(int(o), n), n)
        for i in op['inputs']:
            if i >= 0: last[int(i)] = max(last.get(int(i), n), n)
    for d in it.get_input_details(): first[int(d['index'])] = 0; last.setdefault(int(d['index']), 0)
    for d in it.get_output_details(): last[int(d['index'])] = len(ops) - 1
    sz = {t: int(np.prod(td[t]['shape'])) * np.dtype(td[t]['dtype']).itemsize for t in first}
    return max(sum(sz[t] for t in first if first[t] <= n <= last[t]) for n in range(len(ops))), [o['op_name'] for o in ops]


def scores_ref(path, X):
    """Window scores with the REFERENCE interpreter (no XNNPACK delegate). The default delegate gives wrong results for XiaoNet, even in Float32
    (Keras 0.81 for an earthquake, default TFLite 0.001), so ev.scores_tflite must not be used for this model."""
    it = tf.lite.Interpreter(model_path=path, experimental_op_resolver_type=NODEL); it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    (si, zi), (so, zo) = inp['quantization'], out['quantization']; info = np.iinfo(inp['dtype']); s = np.empty(len(X), dtype=np.float32)
    for k in range(len(X)):
        q = np.clip(np.round(X[k:k + 1] / si) + zi, info.min, info.max).astype(inp['dtype'])
        it.set_tensor(inp['index'], q); it.invoke(); o = (it.get_tensor(out['index']).astype(np.float32) - zo) * so; s[k] = o[0, :, 0].max()
    return s


def load_sets():
    dropped = json.load(open(os.path.join(C.RESULTS_DIR, 'metrics.json')))['dropped_flat_windows']
    stead, sz = D3.load_stead3(); inst, iz = D3.load_instance3(); ethz, ez = D3.load_ethz3()
    txz = np.load(os.path.join(C.DATA_DIR, 'txed_enz.npy'), mmap_mode='r'); txm = pd.read_csv(os.path.join(C.DATA_DIR, 'txed_meta.csv'), low_memory=False)
    S = {'stead_val': (stead[stead.split == 'val'], sz), 'stead_test': (stead[stead.split == 'test'], sz), 'instance_test': (inst, iz), 'ethz_test': (ethz, ez), 'txed_test': (txm, txz)}
    for n in SET_NAMES[:4]:
        m, z = S[n]; S[n] = (m[~m.trace_name.isin(dropped[n])], z)
    return stead, sz, S


if mode == 'konversi':
    path, tag = sys.argv[2], sys.argv[3]
    model = tf.keras.models.load_model(path, compile=False, custom_objects={'hard_swish': hard_swish})
    stead, sz = D3.load_stead3()
    train = stead[stead.split == 'train'].sample(n=N_CALIB, random_state=C.SEED)

    def gen():
        rng = np.random.default_rng(C.SEED)
        for i, row in train.iterrows():
            s0 = D.random_start(rng, row.label, row.p_arrival_sample, C.STEAD_NPTS)
            yield [D3.zscore3(sz[i, s0:s0 + C.WINDOW]).reshape(1, C.WINDOW, 3)]

    bf = tflite_float(model); open(os.path.join(MD, f'xiaonet_float_{tag}.tflite'), 'wb').write(bf)
    b8 = tflite_int8(model, gen); p8 = os.path.join(MD, f'xiaonet_int8_{tag}.tflite'); open(p8, 'wb').write(b8)
    arena, ops = arena_lower_bound(b8)
    it = tf.lite.Interpreter(model_content=b8, experimental_op_resolver_type=NODEL); it.allocate_tensors()
    i0, o0 = it.get_input_details()[0], it.get_output_details()[0]
    info = dict(float_bytes=len(bf), int8_bytes=len(b8), arena_lower_bound=int(arena), ops=sorted(set(ops)), n_ops=len(ops),
                op_counts={o: ops.count(o) for o in sorted(set(ops))}, input_quant=[float(i0['quantization'][0]), int(i0['quantization'][1])],
                output_quant=[float(o0['quantization'][0]), int(o0['quantization'][1])])
    # sanity check: INT8 scores against float TFLite and Keras scores on 200 filtered STEAD test windows
    te = stead[stead.split == 'test'].sample(n=200, random_state=C.SEED)
    X = D3.eval_windows3(te, sz, prefilter_input=True)[0]
    sk = model.predict(X, batch_size=64, verbose=0)[:, :, 0].max(axis=1); s8 = scores_ref(p8, X)
    fl = tf.lite.Interpreter(model_content=bf, experimental_op_resolver_type=NODEL); fl.allocate_tensors(); fi, fo = fl.get_input_details()[0], fl.get_output_details()[0]
    sf = np.empty(len(X), dtype=np.float32)
    for k in range(len(X)):
        fl.set_tensor(fi['index'], X[k:k + 1]); fl.invoke(); sf[k] = fl.get_tensor(fo['index'])[0, :, 0].max()
    info['sanity_200_windows'] = dict(max_diff_keras_vs_float=float(np.abs(sk - sf).max()), max_diff_float_vs_int8=float(np.abs(sf - s8).max()),
                                       mean_diff_float_vs_int8=float(np.abs(sf - s8).mean()), correlation_float_vs_int8=float(np.corrcoef(sf, s8)[0, 1]),
                                       score_int8_min=float(s8.min()), score_int8_max=float(s8.max()), score_float_min=float(sf.min()), score_float_max=float(sf.max()))
    json.dump(info, open(os.path.join(OUT, f'konversi_int8_{tag}.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1), flush=True)

elif mode == 'ringkas':
    import flatbuffers
    from tensorflow.lite.python import schema_py_generated as SCH
    tag = sys.argv[2]
    info = {}
    for kind in ('int8', 'float'):
        src = os.path.join(MD, f'xiaonet_{kind}_{tag}.tflite'); dst = os.path.join(MD, f'xiaonet_{kind}_{tag}_ringkas.tflite')
        raw = open(src, 'rb').read()
        mo = SCH.ModelT.InitFromObj(SCH.Model.GetRootAsModel(raw, 0))
        for sg in mo.subgraphs:
            for i, tt in enumerate(sg.tensors):
                tt.name = f't{i}'.encode()
        bld = flatbuffers.Builder(1024); bld.Finish(mo.Pack(bld), b'TFL3'); out = bytes(bld.Output())
        open(dst, 'wb').write(out)
        rng = np.random.default_rng(0); x = rng.normal(size=(20, 1, C.WINDOW, 3)).astype(np.float32)
        ia = tf.lite.Interpreter(model_content=raw, experimental_op_resolver_type=NODEL); ib = tf.lite.Interpreter(model_content=out, experimental_op_resolver_type=NODEL)
        ia.allocate_tensors(); ib.allocate_tensors(); same = True
        for ip in (ia, ib): pass
        da, db = ia.get_input_details()[0], ib.get_input_details()[0]; oa, ob = ia.get_output_details()[0], ib.get_output_details()[0]
        for k in range(20):
            xi = x[k]
            if np.issubdtype(da['dtype'], np.integer):
                s, zp = da['quantization']; xi = np.clip(np.round(xi / s) + zp, np.iinfo(da['dtype']).min, np.iinfo(da['dtype']).max).astype(da['dtype'])
            ia.set_tensor(da['index'], xi); ib.set_tensor(db['index'], xi); ia.invoke(); ib.invoke()
            same &= bool(np.array_equal(ia.get_tensor(oa['index']), ib.get_tensor(ob['index'])))
        info[kind] = dict(bytes_before=len(raw), bytes_after=len(out), outputs_identical_20_inputs=same)
        print(kind, info[kind], flush=True)
    json.dump(info, open(os.path.join(OUT, f'ringkas_{tag}.json'), 'w'), indent=1)

elif mode == 'skor':
    n, tag = sys.argv[2], sys.argv[3]
    p8 = os.path.join(MD, f'xiaonet_int8_{tag}.tflite')
    stead, sz, S = load_sets()
    guard('before windows ' + n)
    X, y = D3.eval_windows3(S[n][0], S[n][1], prefilter_input=True)
    guard('windows ' + n)
    s = scores_ref(p8, X)
    np.savez(os.path.join(OUT, f'skor_int8_{tag}_{n}.npz'), skor=s, label=y)
    print(n, 'done', len(s), flush=True)

elif mode == 'hitung':
    tag = sys.argv[2]
    Z = {n: np.load(os.path.join(OUT, f'skor_int8_{tag}_{n}.npz')) for n in SET_NAMES}
    thr = ev.pick_threshold(Z['stead_val']['label'], Z['stead_val']['skor']); res = dict(thr=float(thr), quality={})
    for n in SET_NAMES[1:]:
        mt = ev.metrics(Z[n]['label'], (Z[n]['skor'] >= thr).astype(int)); res['quality'][n] = {k: float(mt[k]) for k in ('recall', 'f1', 'fpr', 'precision')}
    json.dump(res, open(os.path.join(OUT, f'quant_int8_{tag}.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1), flush=True)
