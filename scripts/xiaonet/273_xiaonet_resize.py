"""Step 273: XiaoNet with 'resize' upsampling (nearest-neighbour UpSampling2D) so that it can run in TensorFlow Lite Micro.
The weights of the trained seed-42 model (models/xiaonet/xiaonet_seed42.keras, 'repeat' upsampling) are moved to the 'resize' graph. Upsampling has no parameters,
so the weight order is the same and the outputs must be identical. Usage: python3 273_xiaonet_resize.py <old_model.keras> <new_model.keras>
"""
import sys, numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
import config as C, data3ch as D3
from xiaonet_keras import create_xiaonet, hard_swish

old = tf.keras.models.load_model(sys.argv[1], compile=False, custom_objects={'hard_swish': hard_swish})
new = create_xiaonet(upsample='resize')
assert len(old.get_weights()) == len(new.get_weights()), (len(old.get_weights()), len(new.get_weights()))
assert all(a.shape == b.shape for a, b in zip(old.get_weights(), new.get_weights())), 'weight shapes differ'
new.set_weights(old.get_weights())
stead, sz = D3.load_stead3(); te = stead[stead.split == 'test'].sample(n=300, random_state=C.SEED)
X = D3.eval_windows3(te, sz, prefilter_input=True)[0]
a = old.predict(X, batch_size=50, verbose=0); b = new.predict(X, batch_size=50, verbose=0)
print('parameters old', old.count_params(), '| new', new.count_params(), '| max output difference (300 windows)', float(np.abs(a - b).max()), '| identical bit for bit', bool(np.array_equal(a, b)))
new.save(sys.argv[2]); print('tersimpan', sys.argv[2])
