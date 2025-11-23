"""
RCAN-CycleGAN model definitions.

This module defines:
- InstanceNormalization layer
- RCAB_block and RCAN_generator_lightweight
- PatchGAN_discriminator
- CycleGANModel wrapper for wide-field <-> HiLo-like mapping.

Author: Chia-Yu (Amanda) Lin
"""

import tensorflow as tf
from tensorflow.keras.layers import Layer, Input, Conv2D, LeakyReLU, Add, Multiply
from tensorflow.keras.models import Model


class InstanceNormalization(Layer):
    """Instance Normalization layer for channels_last (B, H, W, C) tensors."""

    def __init__(self, epsilon=1e-5, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def build(self, input_shape):
        channels = int(input_shape[-1])
        # Trainable scale (gamma) and shift (beta)
        self.gamma = self.add_weight(
            name="gamma",
            shape=(channels,),
            initializer="ones",
            trainable=True,
        )
        self.beta = self.add_weight(
            name="beta",
            shape=(channels,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        # Compute mean/var per-instance per-channel over H,W
        mean, var = tf.nn.moments(x, axes=[1, 2], keepdims=True)
        x_norm = (x - mean) / tf.sqrt(var + self.epsilon)
        # Broadcast gamma/beta to (B, H, W, C)
        return self.gamma * x_norm + self.beta

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"epsilon": self.epsilon})
        return cfg


def RCAB_block(x, filters, block_idx):
    """Residual Channel Attention Block (RCAB)."""
    shortcut = x

    conv1 = Conv2D(
        filters,
        (3, 3),
        padding="same",
        activation="linear",
        name=f"RCAB{block_idx}_conv1",
    )(x)
    act1 = LeakyReLU(alpha=-0.18, name=f"RCAB{block_idx}_lrelu")(conv1)

    conv2 = Conv2D(
        filters,
        (3, 3),
        padding="same",
        activation="linear",
        name=f"RCAB{block_idx}_conv2",
    )(act1)

    # Simple spatial attention (3x3 conv + sigmoid on features)
    attn = Conv2D(
        filters,
        (3, 3),
        padding="same",
        activation="sigmoid",
        name=f"RCAB{block_idx}_attn",
    )(act1)

    weighted = Multiply(name=f"RCAB{block_idx}_mul")([conv2, attn])
    out = Add(name=f"RCAB{block_idx}_add")([shortcut, weighted])
    return out


def RCAN_generator_lightweight(
    input_shape=(256, 256, 1),
    num_filters=32,
    num_rcab_blocks=5,
):
    """Lightweight RCAN-style generator for 256x256 grayscale images."""
    inputs = Input(shape=input_shape, name="generator_input")

    # Shallow feature extraction
    sfe = Conv2D(
        num_filters,
        (3, 3),
        padding="same",
        activation="linear",
        name="SFE_conv",
    )(inputs)
    long_skip = sfe

    # RCAB trunk
    x = sfe
    for i in range(num_rcab_blocks):
        x = RCAB_block(x, num_filters, block_idx=i + 1)

    trunk = Conv2D(
        num_filters,
        (3, 3),
        padding="same",
        activation="linear",
        name="trunk_conv",
    )(x)

    # Long skip connection
    x = Add(name="trunk_add")([long_skip, trunk])

    # Final reconstruction layer
    outputs = Conv2D(
        1,
        (3, 3),
        padding="same",
        activation="linear",
        name="output_conv",
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="RCAN_Generator_Lightweight")
    return model


def PatchGAN_discriminator(
    input_shape=(256, 256, 1),
    num_filters=64,
    n_layers=3,
):
    """PatchGAN discriminator with InstanceNormalization."""
    inputs = Input(shape=input_shape, name="discriminator_input")

    # First conv layer (no normalization)
    x = Conv2D(
        num_filters,
        (4, 4),
        strides=(2, 2),
        padding="same",
        name="disc_conv1",
    )(inputs)
    x = LeakyReLU(alpha=-0.18, name="disc_lrelu1")(x)

    # Deeper layers
    nf = num_filters
    for i in range(1, n_layers):
        nf = min(nf * 2, 512)
        x = Conv2D(
            nf,
            (4, 4),
            strides=(2, 2),
            padding="same",
            name=f"disc_conv{i+1}",
        )(x)
        x = InstanceNormalization(name=f"disc_in{i+1}")(x)
        x = LeakyReLU(alpha=-0.18, name=f"disc_lrelu{i+1}")(x)

    # Last conv with stride 1
    nf = min(nf * 2, 512)
    x = Conv2D(
        nf,
        (4, 4),
        strides=(1, 1),
        padding="same",
        name="disc_conv_last",
    )(x)
    x = InstanceNormalization(name="disc_in_last")(x)
    x = LeakyReLU(alpha=-0.18, name="disc_lrelu_last")(x)

    # Output: patch-wise real/fake logits
    outputs = Conv2D(
        1,
        (4, 4),
        strides=(1, 1),
        padding="same",
        name="disc_output",
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="PatchGAN_Discriminator")
    return model


class CycleGANModel:
    """
    Wrapper that builds two RCAN generators (G, F) and two PatchGAN discriminators
    (D_HiLo, D_wide) for wide-field <-> HiLo-like mappings.
    """

    def __init__(self, input_shape_wide=(256, 256, 1), input_shape_HiLo=(256, 256, 1)):
        self.G = RCAN_generator_lightweight(
            input_shape=input_shape_wide,
            num_filters=32,
            num_rcab_blocks=5,
        )  # wide -> HiLo
        self.F = RCAN_generator_lightweight(
            input_shape=input_shape_HiLo,
            num_filters=32,
            num_rcab_blocks=5,
        )  # HiLo -> wide

        self.D_HiLo = PatchGAN_discriminator(
            input_shape=input_shape_HiLo,
            num_filters=64,
            n_layers=3,
        )
        self.D_wide = PatchGAN_discriminator(
            input_shape=input_shape_wide,
            num_filters=64,
            n_layers=3,
        )

    def summary(self):
        print("Generator G (wide-field -> HiLo-like):")
        self.G.summary()
        print("\nGenerator F (HiLo-like -> wide-field):")
        self.F.summary()
        print("\nDiscriminator D_HiLo (HiLo domain):")
        self.D_HiLo.summary()
        print("\nDiscriminator D_wide (wide-field domain):")
        self.D_wide.summary()


if __name__ == "__main__":
    # Simple demo: print model summaries
    cycle_gan = CycleGANModel(input_shape_wide=(256, 256, 1), input_shape_HiLo=(256, 256, 1))
    cycle_gan.summary()
