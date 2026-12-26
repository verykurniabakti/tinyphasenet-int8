"""XiaoNet (Xiao, Walter and Ogwari, PNAS Nexus 2026, 5(10), pgag322) rebuilt in Keras.

Source of the architecture: the public script Submit_xn_xiaonet.py of the Zenodo record
10.5281/zenodo.22097958 (CC BY 4.0), class XiaoNetV5B with base_channels=8. Nothing of that
code is executed or copied; only the layer layout is followed. Weights are NOT taken over:
the model is trained from scratch in this repository.

Layout (b = base_channels = 8, input length 3072, so every stride-4 stage divides exactly):
  enc1  separable conv k=7, stride 1,  3 -> b,    BN, HardSwish     (3072, b)
  enc2  separable conv k=5, stride 4,  b -> 2b,   BN, HardSwish     (768, 2b)
  enc3  separable conv k=5, stride 4,  2b -> 4b,  BN, HardSwish     (192, 4b)
  bott  separable conv k=3, stride 4,  4b -> 8b,  BN, HardSwish     (48, 8b)
  multi three parallel separable convs (k=3, 5, 7) 8b -> 8b, each with BN, outputs added
  dec3  nearest x4, separable conv k=5, 8b -> 4b, BN, HardSwish, add e3
  dec2  nearest x4, separable conv k=5, 4b -> 2b, BN, HardSwish, add e2
  dec1  nearest x4, separable conv k=5, 2b -> b,  BN, HardSwish, add e1
  out   1x1 conv with bias to 3 channels, sigmoid (P, S, noise, independent)
A separable convolution is a depthwise convolution (multiplier 1) followed by a 1x1 convolution,
both without bias, which is what SeparableConv1D(use_bias=False) computes.

Known difference from the PyTorch original: Keras 'same' padding with stride 4 pads
asymmetrically (less on the left), whereas PyTorch pads k//2 on both sides. This shifts the
sampling grid of the three strided stages by one or two samples and changes neither the parameter
count nor the operators; it does not matter for training from scratch.
"""
import tensorflow as tf
from tensorflow.keras import layers, models


def hard_swish(x):
    """x * relu6(x + 3) / 6, written so that the TFLite converter can fuse it to HARD_SWISH."""
    return x * tf.nn.relu6(x + 3.0) * (1.0 / 6.0)


def _sep(x, filters, kernel, stride=1):
    x = layers.SeparableConv1D(filters, kernel, strides=stride, padding='same', use_bias=False)(x)
    return layers.BatchNormalization()(x)


def _up4(x, how):
    """Nearest-neighbour upsampling by 4 along time. 'repeat' = UpSampling1D (the TFLite converter exports it as one SPLIT plus one CONCATENATION
    with up to 3072 inputs, which TensorFlow Lite Micro cannot load: kMaxInputNum = 10). 'resize' = the same function written as a 2D nearest resize,
    exported as RESIZE_NEAREST_NEIGHBOR. Both compute exactly the same values and have no parameters."""
    if how == 'repeat':
        return layers.UpSampling1D(4)(x)
    t, c = x.shape[1], x.shape[2]
    x = layers.Reshape((1, t, c))(x)
    x = layers.UpSampling2D(size=(1, 4), interpolation='nearest')(x)
    return layers.Reshape((4 * t, c))(x)


def create_xiaonet(input_length=3072, input_channels=3, num_classes=3, base_channels=8,
                   model_name='XiaoNet', upsample='repeat'):
    assert upsample in ('repeat', 'resize')
    b = base_channels
    inputs = layers.Input(shape=(input_length, input_channels), name='seismic_input')

    act = lambda t: layers.Activation(hard_swish)(t)
    e1 = act(_sep(inputs, b, 7, 1))
    e2 = act(_sep(e1, 2 * b, 5, 4))
    e3 = act(_sep(e2, 4 * b, 5, 4))
    x = act(_sep(e3, 8 * b, 3, 4))

    x = layers.Add()([_sep(x, 8 * b, 3), _sep(x, 8 * b, 5), _sep(x, 8 * b, 7)])

    x = _up4(x, upsample)
    x = layers.Add()([act(_sep(x, 4 * b, 5)), e3])
    x = _up4(x, upsample)
    x = layers.Add()([act(_sep(x, 2 * b, 5)), e2])
    x = _up4(x, upsample)
    x = layers.Add()([act(_sep(x, b, 5)), e1])

    outputs = layers.Conv1D(num_classes, 1, activation='sigmoid', name='prob_output')(x)
    return models.Model(inputs=inputs, outputs=outputs, name=model_name)
