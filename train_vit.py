

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

IMG_SIZE    = 224
PATCH_SIZE  = 16
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2   # 196
D_MODEL     = 192
NUM_HEADS   = 3
MLP_DIM     = 384
NUM_LAYERS  = 6
DROPOUT     = 0.1
BATCH_SIZE  = 16
EPOCHS      = 40
DATASET_DIR = "dataset"
MODEL_PATH  = "models/vit_model.keras"
MODEL_H5    = "models/vit_model.h5"

os.makedirs("models", exist_ok=True)


@keras.utils.register_keras_serializable(package="DiabetAI")
class PatchEmbedding(layers.Layer):

    def __init__(self, patch_size, d_model, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.d_model    = d_model
        self.projection = layers.Dense(d_model)

    def call(self, images):
        batch     = tf.shape(images)[0]
        patches   = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        patch_dim = patches.shape[-1]
        patches   = tf.reshape(patches, [batch, -1, patch_dim])
        return self.projection(patches)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"patch_size": self.patch_size, "d_model": self.d_model})
        return cfg


@keras.utils.register_keras_serializable(package="DiabetAI")
class PositionalEncoding(layers.Layer):

    def __init__(self, num_patches, d_model, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.d_model     = d_model

    def build(self, input_shape):
        self.cls_token = self.add_weight(
            shape=(1, 1, self.d_model), initializer="zeros",
            trainable=True, name="cls_token",
        )
        self.pos_embed = self.add_weight(
            shape=(1, self.num_patches + 1, self.d_model),
            initializer="random_normal", trainable=True, name="pos_embed",
        )
        super().build(input_shape)

    def call(self, x):
        batch = tf.shape(x)[0]
        cls   = tf.broadcast_to(self.cls_token, [batch, 1, self.d_model])
        x     = tf.concat([cls, x], axis=1)   
        return x + self.pos_embed

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_patches": self.num_patches, "d_model": self.d_model})
        return cfg


@keras.utils.register_keras_serializable(package="DiabetAI")
class CLSTokenExtractor(layers.Layer):
    
    def call(self, x):
        return x[:, 0, :]

    def get_config(self):
        return super().get_config()

def transformer_encoder_block(x, num_heads, d_model, mlp_dim, dropout):
    attn_out = layers.LayerNormalization(epsilon=1e-6)(x)
    attn_out = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout
    )(attn_out, attn_out)
    attn_out = layers.Dropout(dropout)(attn_out)
    x = layers.Add()([x, attn_out])

    mlp_out = layers.LayerNormalization(epsilon=1e-6)(x)
    mlp_out = layers.Dense(mlp_dim, activation="gelu")(mlp_out)
    mlp_out = layers.Dropout(dropout)(mlp_out)
    mlp_out = layers.Dense(d_model)(mlp_out)
    mlp_out = layers.Dropout(dropout)(mlp_out)
    x = layers.Add()([x, mlp_out])
    return x

def build_vit(
    img_size=IMG_SIZE,
    patch_size=PATCH_SIZE,
    num_patches=NUM_PATCHES,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    mlp_dim=MLP_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
):
    inputs = keras.Input(shape=(img_size, img_size, 3), name="image_input")

    x = PatchEmbedding(patch_size, d_model, name="patch_embed")(inputs)

    x = PositionalEncoding(num_patches, d_model, name="pos_enc")(x)
    x = layers.Dropout(dropout)(x)

    for i in range(num_layers):
        x = transformer_encoder_block(x, num_heads, d_model, mlp_dim, dropout)

    x = layers.LayerNormalization(epsilon=1e-6)(x)

    cls_output = CLSTokenExtractor(name="cls_extract")(x)

    x = layers.Dense(256, activation="gelu")(cls_output)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="gelu", name="feat_128")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="prediction")(x)

    model = keras.Model(inputs, outputs, name="DiabetesViT")
    model.summary()
    return model


def build_generators():
    train_dir = os.path.join(DATASET_DIR, "train")
    val_dir   = os.path.join(DATASET_DIR, "val")

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.2,
        brightness_range=[0.8, 1.2],
        validation_split=0.2 if not os.path.isdir(val_dir) else 0.0,
    )

    train_flow = train_gen.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="training" if not os.path.isdir(val_dir) else None,
        shuffle=True,
        seed=42,
    )

    if os.path.isdir(val_dir):
        val_gen  = ImageDataGenerator(rescale=1.0 / 255)
        val_flow = val_gen.flow_from_directory(
            val_dir,
            target_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE,
            class_mode="binary",
            shuffle=False,
        )
    else:
        val_flow = train_gen.flow_from_directory(
            train_dir,
            target_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE,
            class_mode="binary",
            subset="validation",
            shuffle=False,
            seed=42,
        )

    print(f"[ViT] Class indices : {train_flow.class_indices}")
    print(f"[ViT] Train samples : {train_flow.samples}")
    print(f"[ViT] Val   samples : {val_flow.samples}")
    return train_flow, val_flow


def train():
    model = build_vit()

    # Cosine decay schedule (used for reference; AdamW uses fixed lr here)
    total_steps  = EPOCHS * 100
    warmup_steps = int(0.1 * total_steps)
    lr_schedule  = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-4,
        decay_steps=total_steps - warmup_steps,
        alpha=1e-6,
    )

    def _get_optimizer():
        try:
            return keras.optimizers.AdamW(learning_rate=1e-4, weight_decay=1e-4)
        except AttributeError:
            pass
        try:
            return tf.keras.optimizers.experimental.AdamW(learning_rate=1e-4, weight_decay=1e-4)
        except AttributeError:
            pass
        print("[ViT] AdamW not available in this TF version — using Adam instead.")
        return keras.optimizers.Adam(learning_rate=1e-4)

    model.compile(
        optimizer=_get_optimizer(),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )

    train_flow, val_flow = build_generators()

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            MODEL_PATH,         
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_auc",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1,
        ),
        keras.callbacks.CSVLogger("models/vit_training_log.csv"),
    ]

    history = model.fit(
        train_flow,
        epochs=EPOCHS,
        validation_data=val_flow,
        callbacks=callbacks,
        verbose=1,
    )

    model.save("models/vit_model_final.h5")
    print("[ViT] Final model saved -> models/vit_model_final.h5")

    try:
        best = keras.models.load_model(MODEL_PATH)
        best.save(MODEL_H5)
        print(f"[ViT] Also saved .h5 -> {MODEL_H5}")
    except Exception as e:
        print(f"[ViT] .h5 save skipped ({e})")

    _plot_history(history, "ViT")
    print(f"\n[ViT] Best model saved -> {MODEL_PATH}")
    return history


def _plot_history(history, name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"],      label="Train Acc")
    axes[0].plot(history.history["val_accuracy"],   label="Val Acc")
    axes[0].set_title(f"{name} Accuracy")
    axes[0].legend()
    axes[1].plot(history.history["loss"],      label="Train Loss")
    axes[1].plot(history.history["val_loss"],   label="Val Loss")
    axes[1].set_title(f"{name} Loss")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"models/{name.lower()}_training_curve.png", dpi=100)
    plt.close()
    print(f"[{name}] Training curve saved.")


if __name__ == "__main__":
    train()