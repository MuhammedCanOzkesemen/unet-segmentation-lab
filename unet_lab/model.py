"""The compact U-Net from section 5 of the handout (32-64-128-256-512 filters)."""
import tensorflow as tf
from tensorflow.keras import Model, layers

from .config import LEARNING_RATE


def conv_block(x, filters):
    """Two 3x3 convolutions with ReLU activation."""
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu",
                          kernel_initializer="he_normal")(x)
    return x


def build_unet(input_shape=(128, 128, 3)):
    inputs = layers.Input(shape=input_shape)

    # Encoder: feature extraction and downsampling
    skips, x = [], inputs
    for filters in (32, 64, 128, 256):
        c = conv_block(x, filters)
        skips.append(c)
        x = layers.MaxPooling2D(pool_size=(2, 2))(c)

    # Bottleneck
    x = conv_block(x, 512)

    # Decoder: upsample and fuse encoder features
    for filters, skip in zip((256, 128, 64, 32), reversed(skips)):
        x = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, skip])
        x = conv_block(x, filters)

    # One sigmoid probability per pixel (binary segmentation)
    outputs = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return Model(inputs=inputs, outputs=outputs, name="U-Net")


def compile_unet(model, learning_rate=LEARNING_RATE):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model
