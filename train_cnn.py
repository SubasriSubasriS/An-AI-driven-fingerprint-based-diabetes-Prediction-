import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


IMG_SIZE    = (224, 224)
BATCH_SIZE  = 16
EPOCHS      = 30
DATASET_DIR = "dataset"          
MODEL_PATH  = "models/cnn_model.h5"
NUM_CLASSES = 1                  

os.makedirs("models", exist_ok=True)


def build_generators(dataset_dir):
    train_dir = os.path.join(dataset_dir, "train")
    val_dir   = os.path.join(dataset_dir, "val")

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.15,
        brightness_range=[0.8, 1.2],
        validation_split=0.2 if not os.path.isdir(val_dir) else 0.0,
    )

    train_flow = train_gen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="training" if not os.path.isdir(val_dir) else None,
        shuffle=True,
        seed=42,
    )

    if os.path.isdir(val_dir):
        val_gen = ImageDataGenerator(rescale=1.0 / 255)
        val_flow = val_gen.flow_from_directory(
            val_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="binary",
            shuffle=False,
        )
    else:
        val_flow = train_gen.flow_from_directory(
            train_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="binary",
            subset="validation",
            shuffle=False,
            seed=42,
        )

    print(f"[CNN] Class indices: {train_flow.class_indices}")
    print(f"[CNN] Train samples : {train_flow.samples}")
    print(f"[CNN] Val   samples : {val_flow.samples}")
    return train_flow, val_flow



def build_cnn(input_shape=(224, 224, 3)):
    inputs = keras.Input(shape=input_shape, name="image_input")

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.30)(x)

    x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.30)(x)

    x = layers.Conv2D(512, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="prediction")(x)

    model = keras.Model(inputs, outputs, name="DiabetesCNN")
    model.summary()
    return model



def train():
    strategy = tf.distribute.MirroredStrategy() if len(
        tf.config.list_physical_devices("GPU")) > 1 else tf.distribute.get_strategy()

    with strategy.scope():
        model = build_cnn()
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-4),
            loss="binary_crossentropy",
            metrics=["accuracy",
                     keras.metrics.AUC(name="auc"),
                     keras.metrics.Precision(name="precision"),
                     keras.metrics.Recall(name="recall")],
        )

    train_flow, val_flow = build_generators(DATASET_DIR)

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
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            verbose=1,
        ),
        keras.callbacks.CSVLogger("models/cnn_training_log.csv"),
    ]

    history = model.fit(
        train_flow,
        epochs=EPOCHS,
        validation_data=val_flow,
        callbacks=callbacks,
        verbose=1,
    )

    model.save("models/cnn_model_final.h5")

    _plot_history(history, "CNN")
    print(f"\n[CNN] Best model saved → {MODEL_PATH}")
    return history


def _plot_history(history, name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"],    label="Train Acc")
    axes[0].plot(history.history["val_accuracy"], label="Val Acc")
    axes[0].set_title(f"{name} Accuracy"); axes[0].legend()
    axes[1].plot(history.history["loss"],    label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Val Loss")
    axes[1].set_title(f"{name} Loss"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"models/{name.lower()}_training_curve.png", dpi=100)
    plt.close()
    print(f"[{name}] Training curve saved → models/{name.lower()}_training_curve.png")


if __name__ == "__main__":
    train()
