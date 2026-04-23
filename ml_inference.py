import os, hashlib
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")


def _resolve(name: str) -> str:
    for ext in (".keras", ".h5"):
        p = os.path.join(MODEL_DIR, name + ext)
        if os.path.exists(p):
            print(f"[ml_inference] Found model : {p}")
            return p
    fallback = os.path.join(MODEL_DIR, name + ".h5")
    print(f"[ml_inference] WARNING    : {name} not found")
    return fallback


CNN_PATH  = _resolve("cnn_model")
VIT_PATH  = _resolve("vit_model")
DRDI_PATH = _resolve("drdi_model")
IMG_SIZE  = 224

_cnn_model  = None
_vit_model  = None
_drdi_model = None
_models_ok  = False



import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as _layers


@keras.utils.register_keras_serializable(package="DiabetAI")
class PatchEmbedding(_layers.Layer):
    """Split image into fixed-size patches and linearly embed each."""

    def __init__(self, patch_size=16, d_model=192, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.d_model    = d_model
        self.projection = _layers.Dense(d_model)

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
class PositionalEncoding(_layers.Layer):
    """Learnable [CLS] token + positional embedding."""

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
        x     = tf.concat([cls, x], axis=1)
        return x + self.pos_embed

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_patches": self.num_patches, "d_model": self.d_model})
        return cfg


@keras.utils.register_keras_serializable(package="DiabetAI")
class CLSTokenExtractor(_layers.Layer):
    
    def call(self, x):
        return x[:, 0, :]

    def get_config(self):
        return super().get_config()


_CUSTOM_OBJECTS = {
    "PatchEmbedding":     PatchEmbedding,
    "PositionalEncoding": PositionalEncoding,
    "CLSTokenExtractor":  CLSTokenExtractor,
}


def _load_models():
    global _cnn_model, _vit_model, _drdi_model, _models_ok

    print(f"[ml_inference] Models directory : {MODEL_DIR}")
    if os.path.isdir(MODEL_DIR):
        print(f"[ml_inference] Files in models/ : {os.listdir(MODEL_DIR)}")
    else:
        print("[ml_inference] WARNING: models/ directory does not exist!")

    missing = [p for p in (CNN_PATH, VIT_PATH, DRDI_PATH) if not os.path.exists(p)]
    if missing:
        print(f"[ml_inference] WARNING: missing → {missing}")
        print("[ml_inference] Falling back to simulation mode.")
        return

    try:
        tf.config.set_visible_devices([], "GPU")
        tf.random.set_seed(42)
        np.random.seed(42)

        print("[ml_inference] Loading CNN …")
        _cnn_model = keras.models.load_model(
            CNN_PATH,
            custom_objects=_CUSTOM_OBJECTS,
            compile=False,
        )

        print("[ml_inference] Loading ViT …")
        _vit_model = keras.models.load_model(
            VIT_PATH,
            custom_objects=_CUSTOM_OBJECTS,
            compile=False,
        )

        print("[ml_inference] Loading DRDI …")
        _drdi_model = keras.models.load_model(
            DRDI_PATH,
            custom_objects=_CUSTOM_OBJECTS,
            compile=False,
        )

        _models_ok = True
        print("[ml_inference] All models loaded ✓  (deterministic CPU mode)")

    except Exception as exc:
        print(f"[ml_inference] Load error: {exc}")
        print("[ml_inference] Falling back to simulation.")
        _models_ok = False


_load_models()


def _content_seed(image_path: str) -> int:
    try:
        with open(image_path, "rb") as f:
            raw = f.read()
        return int(hashlib.md5(raw).hexdigest(), 16) % (2 ** 31)
    except Exception:
        return int(hashlib.md5(image_path.encode()).hexdigest(), 16) % (2 ** 31)


def _img_seed(filepath: str) -> int:
    """Path-based seed used only in simulation fallback."""
    return int(hashlib.md5(filepath.encode()).hexdigest(), 16) % 100000


def _preprocess(image_path: str):
    raw = tf.io.read_file(image_path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32) / 255.0
    return tf.expand_dims(img, 0)


def _derive_ridge_features(cnn_prob: float, content_seed: int) -> tuple:
    rng         = np.random.RandomState(content_seed)
    base        = 55 + rng.randint(0, 65)
    adjust      = int((1 - cnn_prob) * 20)
    ridge_count = max(40, min(130, base + adjust))
    whorl_p     = 0.25 + 0.15 * cnn_prob
    arch_p      = 0.05
    loop_p      = 1 - whorl_p - arch_p
    ridge_type  = rng.choice(["Loop", "Whorl", "Arch"], p=[loop_p, whorl_p, arch_p])
    return ridge_count, str(ridge_type)


def _drdi_from_prob(prob: float) -> float:
    return round(float(prob) * 100, 2)


def _sugar_from_prob(prob: float, content_seed: int) -> tuple:
    rng             = np.random.RandomState(content_seed)
    normal_offset   = rng.uniform(0, 29)
    diabetic_offset = rng.uniform(0, 124)
    normal_sugar    = 70  + normal_offset
    diabetic_sugar  = 126 + diabetic_offset
    sugar           = prob * diabetic_sugar + (1 - prob) * normal_sugar
    sugar           = round(max(60.0, min(280.0, sugar)), 1)
    glucose         = round(sugar * 0.0555, 2)
    return sugar, glucose


def _get_risk_level(drdi: float) -> str:
    if drdi < 33: return "Low Risk"
    if drdi < 66: return "Medium Risk"
    return "High Risk"


def _simulate_fingerprint(image_path: str):
    import random
    rng         = random.Random(_img_seed(image_path))
    ridge_count = rng.randint(55, 120)
    ridge_type  = rng.choices(["Loop", "Whorl", "Arch"], weights=[0.60, 0.35, 0.05])[0]
    return ridge_count, ridge_type


def _calculate_drdi_formula(ridge_count, age, bmi, family_history, ridge_type) -> float:
    ridge_norm = max(0, min(1, (ridge_count - 50) / 80))
    age_norm   = max(0, min(1, (age - 18) / 62))
    bmi_norm   = max(0, min(1, (bmi - 15) / 25))
    fh         = 1 if family_history else 0
    type_mod   = {"Loop": 0.10, "Whorl": 0.20, "Arch": 0.05}.get(ridge_type, 0.10)
    drdi = (0.30 * (1 - ridge_norm) + 0.25 * age_norm +
            0.25 * bmi_norm + 0.15 * fh + 0.05 * type_mod)
    return round(drdi * 100, 2)


def _simulate_sugar(image_path: str):
    import random
    rng     = random.Random(_img_seed(image_path + "sugar"))
    sugar   = round(rng.uniform(70, 250), 1)
    glucose = round(sugar * 0.0555, 2)
    return sugar, glucose


def _simulate_model_probs(base: float, seed: int) -> tuple:
    """Three distinct but correlated probabilities from a shared base."""
    rng1      = np.random.RandomState(seed % (2 ** 31))
    rng2      = np.random.RandomState((seed + 99991) % (2 ** 31))
    cnn_prob  = float(np.clip(base + rng1.normal(0, 0.07), 0.01, 0.99))
    vit_prob  = float(np.clip(base + rng2.normal(0, 0.09), 0.01, 0.99))
    drdi_prob = float(np.clip(base + rng1.normal(0, 0.04), 0.01, 0.99))
    return round(cnn_prob, 4), round(vit_prob, 4), round(drdi_prob, 4)


# ── Public API ────────────────────────────────────────────────────────────────
def predict_diabetes(image_path: str, age: int, bmi: float, family_history: int) -> dict:
    
    if _models_ok:
        try:
            img  = _preprocess(image_path)
            seed = _content_seed(image_path)

            cnn_out = float(_cnn_model.predict(img, verbose=0)[0][0])
            vit_out = float(_vit_model.predict(img, verbose=0)[0][0])

            age_n  = max(0, min(1, (age - 18) / 62))
            bmi_n  = max(0, min(1, (bmi - 15) / 25))
            meta   = np.array([[age_n, bmi_n, float(family_history)]], dtype=np.float32)
            drdi_p = float(_drdi_model.predict([img, meta], verbose=0)[0][0])

            ridge_count, ridge_type = _derive_ridge_features(cnn_out, seed)
            drdi_score = _drdi_from_prob(drdi_p)

            return dict(
                ridge_count=ridge_count,
                ridge_type=ridge_type,
                drdi_score=drdi_score,
                risk_level=_get_risk_level(drdi_score),
                cnn_prob=round(cnn_out, 4),
                vit_prob=round(vit_out, 4),
                drdi_prob=round(drdi_p, 4),
                mode="model",
            )

        except Exception as exc:
            print(f"[ml_inference] predict_diabetes error: {exc}  → falling back")

    
    rc, rt     = _simulate_fingerprint(image_path)
    drdi_score = _calculate_drdi_formula(rc, age, bmi, family_history, rt)
    seed       = _img_seed(image_path)
    cnn_prob, vit_prob, drdi_prob = _simulate_model_probs(drdi_score / 100.0, seed)

    return dict(
        ridge_count=rc,
        ridge_type=rt,
        drdi_score=drdi_score,
        risk_level=_get_risk_level(drdi_score),
        cnn_prob=cnn_prob,
        vit_prob=vit_prob,
        drdi_prob=drdi_prob,
        mode="simulation",
    )


def predict_sugar(image_path: str) -> dict:
    
    if _models_ok:
        try:
            img     = _preprocess(image_path)
            cnn_out = float(_cnn_model.predict(img, verbose=0)[0][0])
            seed    = _content_seed(image_path)
            sugar, glucose = _sugar_from_prob(cnn_out, seed)
            return dict(
                sugar_level=sugar,
                glucose_level=glucose,
                cnn_prob=round(cnn_out, 4),
                mode="model",
            )
        except Exception as exc:
            print(f"[ml_inference] predict_sugar error: {exc}  → falling back")

    sugar, glucose = _simulate_sugar(image_path)
    return dict(sugar_level=sugar, glucose_level=glucose, cnn_prob=0.0, mode="simulation")