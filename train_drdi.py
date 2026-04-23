
import os, sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

IMG_SIZE       = 224
BATCH_SIZE     = 16
EPOCHS         = 30
DATASET_DIR    = "dataset"
CNN_PATH       = "models/cnn_model.h5"
VIT_PATH_KERAS = "models/vit_model.keras"   
VIT_PATH_H5    = "models/vit_model.h5"      
DRDI_PATH      = "models/drdi_model.h5"     
DRDI_H5        = "models/drdi_model.h5"     

os.makedirs("models", exist_ok=True)

@keras.utils.register_keras_serializable(package="DiabetAI")
class PatchEmbedding(layers.Layer):

    def __init__(self, patch_size=16, d_model=192, **kwargs):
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
        patch_dim = tf.shape(patches)[-1]
        patches   = tf.reshape(patches, [batch, -1, patch_dim])
        return self.projection(patches)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"patch_size": self.patch_size, "d_model": self.d_model})
        return cfg


@keras.utils.register_keras_serializable(package="DiabetAI")
class PositionalEncoding(layers.Layer):

    def __init__(self, num_patches=196, d_model=192, **kwargs):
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
        x     = tf.concat([cls, x], axis=1)        # (B, N+1, D)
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


def build_feature_extractors():
    print("[DRDI] Loading CNN ...")

    cnn_full = keras.models.load_model(CNN_PATH, compile=False)
    cnn_full.trainable = False
    cnn_feat_layer = None
    for layer in reversed(cnn_full.layers):
        if isinstance(layer, layers.Dense) and layer.name != "prediction":
            cnn_feat_layer = layer.name
            break
    if cnn_feat_layer is None:
        cnn_feat_layer = cnn_full.layers[-2].name

    cnn_extractor = keras.Model(
        inputs=cnn_full.input,
        outputs=cnn_full.get_layer(cnn_feat_layer).output,
        name="cnn_feature_extractor",
    )
    cnn_extractor.trainable = False
    print(f"[DRDI] CNN feature layer : {cnn_feat_layer}  "
          f"-> dim {cnn_extractor.output_shape[-1]}")

    print("[DRDI] Loading ViT ...")

    custom_objects = {
        "PatchEmbedding":     PatchEmbedding,
        "PositionalEncoding": PositionalEncoding,
        "CLSTokenExtractor":  CLSTokenExtractor,
    }

    if os.path.exists(VIT_PATH_KERAS):
        print(f"[DRDI] Loading ViT from {VIT_PATH_KERAS}")
        vit_full = keras.models.load_model(
            VIT_PATH_KERAS,
            custom_objects=custom_objects,
            compile=False,          
        )
    elif os.path.exists(VIT_PATH_H5):
        print(f"[DRDI] Loading ViT from {VIT_PATH_H5}")
        vit_full = keras.models.load_model(
            VIT_PATH_H5,
            custom_objects=custom_objects,
            compile=False,          
        )
    else:
        sys.exit(f"[DRDI] ERROR: No ViT model found at "
                 f"{VIT_PATH_KERAS} or {VIT_PATH_H5}. "
                 f"Run train_vit.py first.")

    vit_full.trainable = False

    vit_feat_layer = None
    for layer in reversed(vit_full.layers):
        if isinstance(layer, layers.Dense) and layer.name != "prediction":
            vit_feat_layer = layer.name
            break
    if vit_feat_layer is None:
        vit_feat_layer = vit_full.layers[-2].name

    vit_extractor = keras.Model(
        inputs=vit_full.input,
        outputs=vit_full.get_layer(vit_feat_layer).output,
        name="vit_feature_extractor",
    )
    vit_extractor.trainable = False
    print(f"[DRDI] ViT feature layer : {vit_feat_layer}  "
          f"-> dim {vit_extractor.output_shape[-1]}")

    return cnn_extractor, vit_extractor


def build_drdi_model(cnn_extractor, vit_extractor, meta_dim=3):
    
    img_input  = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image_input")
    meta_input = keras.Input(shape=(meta_dim,), name="meta_input")

    cnn_feat = cnn_extractor(img_input, training=False)
    vit_feat = vit_extractor(img_input, training=False)
    img_feat = layers.Concatenate(name="feature_concat")([cnn_feat, vit_feat])
    img_feat = layers.Dense(256, activation="relu")(img_feat)
    img_feat = layers.BatchNormalization()(img_feat)
    img_feat = layers.Dropout(0.4)(img_feat)

    meta_feat = layers.Dense(32, activation="relu")(meta_input)
    meta_feat = layers.BatchNormalization()(meta_feat)

    fused  = layers.Concatenate(name="fusion")([img_feat, meta_feat])
    fused  = layers.Dense(128, activation="relu")(fused)
    fused  = layers.Dropout(0.3)(fused)
    fused  = layers.Dense(64, activation="relu")(fused)
    fused  = layers.Dropout(0.2)(fused)
    output = layers.Dense(1, activation="sigmoid", name="drdi_output")(fused)

    model = keras.Model(
        inputs=[img_input, meta_input],
        outputs=output,
        name="DRDI_Model",
    )
    model.summary()
    return model


class DRDIDataset(keras.utils.Sequence):
    
    def __init__(self, flow, batch_size=BATCH_SIZE, seed=42):
        self.flow       = flow
        self.batch_size = batch_size
        self.rng        = np.random.RandomState(seed)

    def __len__(self):
        return len(self.flow)

    def __getitem__(self, idx):
        images, labels = self.flow[idx]
        batch  = images.shape[0]
        metas  = np.zeros((batch, 3), dtype=np.float32)

        for i, lbl in enumerate(labels):
            if lbl == 1:  
                age_raw = self.rng.normal(55, 10)
                bmi_raw = self.rng.normal(28, 4)
                fh      = float(self.rng.rand() < 0.60)
            else:          
                age_raw = self.rng.normal(38, 12)
                bmi_raw = self.rng.normal(23, 3)
                fh      = float(self.rng.rand() < 0.25)

            metas[i, 0] = np.clip((age_raw - 18) / 62, 0, 1)   
            metas[i, 1] = np.clip((bmi_raw - 15) / 25, 0, 1)  
            metas[i, 2] = fh                                    

        return (images, metas), labels
def build_generators():
    train_dir = os.path.join(DATASET_DIR, "train")
    val_dir   = os.path.join(DATASET_DIR, "val")
    use_split = not os.path.isdir(val_dir)

    gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.15,
        validation_split=0.2 if use_split else 0.0,
    )

    train_flow = gen.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="training" if use_split else None,
        shuffle=True,
        seed=42,
    )

    if not use_split:
        val_gen  = ImageDataGenerator(rescale=1.0 / 255)
        val_flow = val_gen.flow_from_directory(
            val_dir,
            target_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE,
            class_mode="binary",
            shuffle=False,
        )
    else:
        val_flow = gen.flow_from_directory(
            train_dir,
            target_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE,
            class_mode="binary",
            subset="validation",
            shuffle=False,
            seed=42,
        )

    print(f"[DRDI] Class indices : {train_flow.class_indices}")
    print(f"[DRDI] Train samples : {train_flow.samples}")
    print(f"[DRDI] Val   samples : {val_flow.samples}")

    return (
        DRDIDataset(train_flow, BATCH_SIZE, seed=42),
        DRDIDataset(val_flow,   BATCH_SIZE, seed=99),
    )
def train():
    if not os.path.exists(CNN_PATH):
        sys.exit(f"[DRDI] ERROR: {CNN_PATH} not found. "
                 f"Run train_cnn.py first.")
    if not os.path.exists(VIT_PATH_KERAS) and not os.path.exists(VIT_PATH_H5):
        sys.exit(f"[DRDI] ERROR: No ViT model found. "
                 f"Run train_vit.py first.")

    cnn_ext, vit_ext = build_feature_extractors()
    model = build_drdi_model(cnn_ext, vit_ext)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-5),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )

    train_ds, val_ds = build_generators()

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            DRDI_PATH,
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_auc",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-8,
            verbose=1,
        ),
        keras.callbacks.CSVLogger("models/drdi_training_log.csv"),
    ]

    history = model.fit(
        train_ds,
        epochs=EPOCHS,
        validation_data=val_ds,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(DRDI_H5, save_format="h5")
    print(f"[DRDI] Final model saved -> {DRDI_H5}")
    _plot(history)
    print(f"\n[DRDI] Best model saved -> {DRDI_PATH}")
    return history


def _plot(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"],     label="Train Acc")
    axes[0].plot(history.history["val_accuracy"],  label="Val Acc")
    axes[0].set_title("DRDI Accuracy")
    axes[0].legend()
    axes[1].plot(history.history["loss"],     label="Train Loss")
    axes[1].plot(history.history["val_loss"],  label="Val Loss")
    axes[1].set_title("DRDI Loss")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig("models/drdi_training_curve.png", dpi=100)
    plt.close()
    print("[DRDI] Training curve saved.")


if __name__ == "__main__":
    train()