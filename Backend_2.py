# backend.py
# Flask backend with ensemble ingestion + Grad-CAM (capsule-only) / input-gradient fallback
# Requirements: tensorflow, pillow, joblib, flask, flask_cors, numpy

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import base64
from io import BytesIO
from PIL import Image
import os, traceback, logging, json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.utils import register_keras_serializable

# model preprocessors
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.inception_resnet_v2 import preprocess_input as inceptionresnet_preprocess

app = Flask(__name__)
CORS(app)
logging.basicConfig(level=logging.INFO)
EPS = 1e-12

print(f"TensorFlow version: {tf.__version__}")
print(f"NumPy version: {np.__version__}")

# ---------------- CONFIG ----------------
META_CANDIDATES = ["stacking_meta_learner_xgb_final.joblib"]
BASE_MODEL_FILES = {
    "efficientnetb3": "efficientnetb3_complete.h5",
    "densenet201": "densenet201_complete.h5",
    "inceptionresnetv2": "inceptionresnetv2_complete.h5",
    "capsule": "best_hybrid_capsule_model_finetuned.h5"
}
# order used when stacking features
BASE_MODEL_ORDER = ["efficientnetb3", "densenet201", "inceptionresnetv2", "capsule"]

# ---------------- custom objects (registerable) ----------------
@register_keras_serializable(package="Custom")
def squash(vectors, axis=-1):
    s_squared_norm = tf.reduce_sum(tf.square(vectors), axis=axis, keepdims=True)
    scale = s_squared_norm / (1.0 + s_squared_norm) / (tf.sqrt(s_squared_norm + 1e-7))
    return scale * vectors

@register_keras_serializable(package="Custom")
class CapsuleLayer(tf.keras.layers.Layer):
    def __init__(self, num_capsules=8, dim_capsules=16, routings=3, **kwargs):
        super().__init__(**kwargs)
        self.num_capsules = num_capsules
        self.dim_capsules = dim_capsules
        self.routings = routings
    def build(self, input_shape):
        self.input_num_capsules = input_shape[1]
        self.input_dim_capsules = input_shape[2]
        self.W = self.add_weight(shape=[self.num_capsules, self.input_num_capsules,
                                       self.dim_capsules, self.input_dim_capsules],
                                 initializer='glorot_uniform', trainable=True, name='capsule_weights')
        super().build(input_shape)
    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        inputs_expanded = tf.expand_dims(inputs, axis=-1)
        inputs_expanded = tf.expand_dims(inputs_expanded, axis=1)
        inputs_tiled = tf.tile(inputs_expanded, [1, self.num_capsules, 1, 1, 1])
        W_expanded = tf.expand_dims(self.W, axis=0)
        W_tiled = tf.tile(W_expanded, [batch_size, 1, 1, 1, 1])
        predictions = tf.matmul(W_tiled, inputs_tiled)
        predictions = tf.squeeze(predictions, axis=-1)
        logits = tf.zeros([batch_size, self.num_capsules, self.input_num_capsules], dtype=tf.float32)
        for i in range(self.routings):
            coupling_coefficients = tf.nn.softmax(logits, axis=1)
            coupling_coefficients_expanded = tf.expand_dims(coupling_coefficients, axis=-1)
            weighted_predictions = coupling_coefficients_expanded * predictions
            s_j = tf.reduce_sum(weighted_predictions, axis=2)
            v_j = squash(s_j)
            if i < self.routings - 1:
                v_j_expanded = tf.expand_dims(v_j, axis=2)
                agreement = tf.reduce_sum(predictions * v_j_expanded, axis=-1)
                logits += agreement
        return v_j

@register_keras_serializable(package="Custom")
class Length(tf.keras.layers.Layer):
    def call(self, inputs, **kwargs):
        return tf.sqrt(tf.reduce_sum(tf.square(inputs), axis=-1) + 1e-7)

@register_keras_serializable(package="Custom")
class CustomScaleLayer(tf.keras.layers.Layer):
    def __init__(self, scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.scale = float(scale)
    def call(self, inputs, scale=None):
        s = self.scale if scale is None else float(scale)
        if isinstance(inputs, (list, tuple)) and len(inputs) == 2:
            return inputs[0] + inputs[1] * s
        return inputs
    def get_config(self):
        cfg = super().get_config()
        cfg.update({'scale': self.scale})
        return cfg

# ---------------- JSON encoder ----------------
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32, int)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float32, float)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        return super().default(obj)
app.json_encoder = NumpyEncoder

# ---------------- load meta-learner ----------------
META_MODEL_PATH = None
for p in META_CANDIDATES:
    if os.path.exists(p):
        META_MODEL_PATH = p
        break
if META_MODEL_PATH is None:
    raise FileNotFoundError(f"Meta-learner not found. Checked: {META_CANDIDATES}")
meta_learner = joblib.load(META_MODEL_PATH)
app.logger.info(f"Meta-learner loaded from {META_MODEL_PATH}; n_features_in_={getattr(meta_learner,'n_features_in_',None)}")

# ---------------- labels ----------------
CLASS_LABELS = [
    "Melanocytic nevus (nv)",
    "Melanoma (mel)",
    "Benign keratosis-like lesion (bkl)",
    "Basal cell carcinoma (bcc)",
    "Actinic keratosis / intraepithelial carcinoma (akiec)",
    "Vascular lesion (vasc)",
    "Dermatofibroma (df)"
]

# ---------------- model loader ----------------
CUSTOM_OBJECTS = {
    'squash': squash,
    'CapsuleLayer': CapsuleLayer,
    'Length': Length,
    'CustomScaleLayer': CustomScaleLayer
}
loaded_base_models = {}

def reconstruct_model_architecture(model_name, model_path):
    input_shape = (224,224,3)
    if model_name == 'efficientnetb3':
        base = tf.keras.applications.EfficientNetB3(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name == 'densenet201':
        base = tf.keras.applications.DenseNet201(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name == 'inceptionresnetv2':
        base = tf.keras.applications.InceptionResNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name == 'capsule':
        inp = tf.keras.Input(shape=input_shape)
        x = tf.keras.layers.Conv2D(32,3,activation='relu')(inp)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dense(128, activation='relu')(x)
        out = tf.keras.layers.Dense(len(CLASS_LABELS), activation='softmax')(x)
        model = tf.keras.Model(inputs=inp, outputs=out)
        try:
            model.load_weights(model_path)
        except Exception:
            app.logger.warning(f"Could not load weights for capsule: {model_path}")
        return model
    else:
        return None
    x = base.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(512, activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(len(CLASS_LABELS), activation='softmax')(x)
    model = tf.keras.Model(inputs=base.input, outputs=out)
    try:
        model.load_weights(model_path)
    except Exception:
        app.logger.warning(f"Couldn't load weights into reconstructed model {model_name}")
    return model

def comprehensive_load_model(model_path, model_name):
    strategies = [
        lambda: tf.keras.models.load_model(model_path, compile=False, custom_objects=CUSTOM_OBJECTS),
        lambda: tf.keras.models.load_model(model_path, compile=False),
        lambda: reconstruct_model_architecture(model_name, model_path)
    ]
    for i, s in enumerate(strategies, 1):
        try:
            app.logger.info(f"Trying strategy {i} for {model_name}")
            model = s()
            if model is not None:
                return model
        except Exception as e:
            app.logger.warning(f"Strategy {i} failed for {model_name}: {e}")
    return None

for key, fname in BASE_MODEL_FILES.items():
    if not os.path.exists(fname):
        app.logger.warning(f"Model file missing: {fname}")
        continue
    model = comprehensive_load_model(fname, key)
    if model is None:
        app.logger.error(f"Failed to load model: {key}")
        continue
    input_shape = (224,224,3)
    try:
        if hasattr(model, 'input_shape') and model.input_shape:
            shape = model.input_shape
            if isinstance(shape, list): shape = shape[0]
            if len(shape) == 4: input_shape = shape[1:4]
    except Exception:
        pass
    loaded_base_models[key] = {"model": model, "input_shape": input_shape}
    try:
        dummy = np.random.random((1,*input_shape)).astype('float32')
        model.predict(dummy, verbose=0)
    except Exception:
        app.logger.warning(f"Quick predict failed for {key} (may be fine)")

app.logger.info(f"Loaded base models: {list(loaded_base_models.keys())}")

# ---------------- preprocessing & helpers ----------------
def prepare_image(pil_img, target_shape, model_name=None):
    H, W = int(target_shape[0]), int(target_shape[1])
    img_resized = pil_img.resize((W, H))
    arr = np.array(img_resized).astype('float32')
    if arr.ndim == 2:
        arr = np.stack([arr]*3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if model_name == 'densenet201':
        arr = densenet_preprocess(arr)
    elif model_name == 'efficientnetb3':
        arr = efficientnet_preprocess(arr)
    elif model_name == 'inceptionresnetv2':
        arr = inceptionresnet_preprocess(arr)
    else:
        arr = arr / 255.0
    return np.expand_dims(arr.astype('float32'), axis=0)

def safe_softmax(arr):
    a = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(a)
    return exp / (np.sum(exp, axis=-1, keepdims=True) + EPS)

# find last conv-like layer for gradcam
def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        try:
            out_shape = layer.output_shape
            if out_shape is None:
                continue
            if isinstance(out_shape, list):
                out_shape = out_shape[0]
            if len(out_shape) == 4:
                return layer.name
        except Exception:
            continue
    return None

# grad-cam implementation (Keras/TensorFlow eager)
def make_gradcam_image(model, img_tensor, class_index):
    """
    model: tf.keras model
    img_tensor: preprocessed tensor shape (1,H,W,3) matching model input
    class_index: int class index
    returns: heatmap resized to (H,W) floats 0..1
    """
    layer_name = find_last_conv_layer(model)
    if layer_name is None:
        raise ValueError("No conv layer found for Grad-CAM")
    target_layer = model.get_layer(layer_name)
    activation_model = tf.keras.Model(model.inputs, [target_layer.output, model.output])
    with tf.GradientTape() as tape:
        inputs = tf.cast(img_tensor, tf.float32)
        tape.watch(inputs)
        activations, predictions = activation_model(inputs)
        if predictions.shape[-1] <= class_index:
            raise ValueError("Model output smaller than target class index")
        score = predictions[:, class_index]
    grads = tape.gradient(score, activations)
    if grads is None:
        raise ValueError("Gradients are None")
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
    activations = activations[0]
    pooled_grads = pooled_grads[..., tf.newaxis]
    weighted = activations * pooled_grads
    cam = tf.reduce_sum(weighted, axis=-1)
    cam = tf.nn.relu(cam)
    cam = cam - tf.reduce_min(cam)
    denom = (tf.reduce_max(cam) + 1e-9)
    cam = cam / denom
    cam_np = cam.numpy()
    return cam_np  # HxW float 0..1

# fallback saliency (gradient wrt input) if no conv layer exists
def make_input_gradient_saliency(model, img_tensor, class_index):
    """
    Produces a saliency map by computing gradient of class score wrt input pixels.
    img_tensor expected shape (1,H,W,3)
    returns heatmap HxW floats 0..1
    """
    inputs = tf.cast(img_tensor, tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(inputs)
        preds = model(inputs)
        if preds.shape[-1] <= class_index:
            raise ValueError("Model output smaller than target class index")
        score = preds[:, class_index]
    grads = tape.gradient(score, inputs)  # shape (1,H,W,3)
    if grads is None:
        raise ValueError("Input gradients are None")
    grads_abs = tf.reduce_mean(tf.abs(grads), axis=-1)[0]  # HxW
    grads_np = grads_abs.numpy()
    # normalize
    grads_np = grads_np - grads_np.min()
    denom = grads_np.max() + 1e-9
    grads_np = grads_np / denom
    return grads_np

def overlay_heatmap_on_image(original_pil, heatmap, alpha=0.45):
    """
    original_pil: PIL.Image RGB
    heatmap: 2D numpy float 0..1 sized to original image
    returns: PIL.Image RGBA (base64able)
    """
    heat_pil = Image.fromarray(np.uint8(heatmap*255)).resize(original_pil.size, resample=Image.BILINEAR)
    heat_arr = np.array(heat_pil).astype('float32')/255.0
    orig_np = np.array(original_pil).astype('float32')/255.0
    # red overlay
    overlay = np.zeros_like(orig_np)
    overlay[..., 0] = 1.0
    # blend: where heat is high, overlay stronger
    blended = (1-alpha)*orig_np + alpha*(overlay * heat_arr[...,None] + orig_np*(1-heat_arr[...,None]))
    blended = np.clip(blended*255.0, 0, 255).astype('uint8')
    return Image.fromarray(blended)

def pil_image_to_base64(pil_img, fmt='PNG'):
    buf = BytesIO()
    pil_img.save(buf, format=fmt)
    b = base64.b64encode(buf.getvalue()).decode('ascii')
    return f"data:image/{fmt.lower()};base64,{b}"

# ---------------- predictions (ensemble) ----------------
def get_predictions_from_image(pil_img, return_per_model=False):
    parts = []
    per_model = {}
    for k in BASE_MODEL_ORDER:
        if k not in loaded_base_models:
            uniform = np.full((len(CLASS_LABELS),), 1.0/len(CLASS_LABELS), dtype='float32')
            parts.append(uniform)
            per_model[k] = uniform.tolist()
            continue
        info = loaded_base_models[k]
        model = info["model"]
        input_shape = info["input_shape"]
        try:
            X = prepare_image(pil_img, input_shape, model_name=k)
            preds = model.predict(X, verbose=0)
            preds = np.asarray(preds, dtype='float32')
            if preds.ndim == 1:
                preds = np.expand_dims(preds, axis=0)
            if preds.shape[-1] != len(CLASS_LABELS):
                if preds.shape[-1] > len(CLASS_LABELS):
                    arr = preds[..., :len(CLASS_LABELS)]
                else:
                    pad_len = len(CLASS_LABELS) - preds.shape[-1]
                    pad = np.full((preds.shape[0], pad_len), EPS, dtype='float32')
                    arr = np.concatenate([preds, pad], axis=-1)
                arr = arr / (np.sum(arr, axis=-1, keepdims=True) + EPS)
            else:
                arr = preds
                row_sum = np.sum(arr, axis=-1)
                if not np.allclose(row_sum, 1.0, atol=1e-3):
                    arr = safe_softmax(arr)
            vec = arr.reshape(-1).astype('float32')
            vec = np.clip(vec, EPS, 1.0)
            vec = vec / (np.sum(vec) + EPS)
            parts.append(vec)
            per_model[k] = vec.tolist()
        except Exception as e:
            app.logger.error(f"Prediction failed for {k}: {e}\n{traceback.format_exc()}")
            uniform = np.full((len(CLASS_LABELS),), 1.0/len(CLASS_LABELS), dtype='float32')
            parts.append(uniform)
            per_model[k] = uniform.tolist()
    if len(parts) == 0:
        return (np.zeros((1,len(CLASS_LABELS)),dtype='float32'), per_model) if return_per_model else np.zeros((1,len(CLASS_LABELS)),dtype='float32')
    stacked = np.concatenate(parts).reshape(1,-1).astype('float32')
    if not np.isfinite(stacked).all():
        app.logger.error("Non-finite stacked features -> fallback")
        stacked = np.zeros((1,len(CLASS_LABELS)),dtype='float32') + 1.0/len(CLASS_LABELS)
    return (stacked, per_model) if return_per_model else stacked

# ---------------- API endpoints ----------------
@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({
        "meta_learner": {"path": META_MODEL_PATH, "n_features_in": getattr(meta_learner,"n_features_in_",None)},
        "base_models_loaded": list(loaded_base_models.keys()),
        "base_models_expected": list(BASE_MODEL_FILES.keys()),
        "total_classes": len(CLASS_LABELS),
        "class_labels": CLASS_LABELS,
        "system_status": "ready" if loaded_base_models else "degraded"
    })

@app.route("/api/analyze", methods=["POST"])
def analyze():
    try:
        debug_flag = request.args.get('debug','false').lower() in ('1','true','yes')
        data = request.get_json(force=True)
        img_b64 = data.get("image")
        if not img_b64:
            return jsonify({"error":"No image provided."}), 400
        if "," in img_b64:
            img_b64 = img_b64.split(",",1)[1]
        img_bytes = base64.b64decode(img_b64)
        pil_img = Image.open(BytesIO(img_bytes)).convert("RGB")
        app.logger.info(f"Received image size={pil_img.size}")

        # predictions
        if loaded_base_models:
            if debug_flag:
                X_stack, per_model = get_predictions_from_image(pil_img, return_per_model=True)
            else:
                X_stack = get_predictions_from_image(pil_img)
                per_model = {}
            prediction_source = "ensemble_models"
        else:
            X_stack = np.zeros((1,len(CLASS_LABELS)), dtype='float32') + 1.0/len(CLASS_LABELS)
            per_model = {}
            prediction_source = "fallback_mode"

        expected_features = getattr(meta_learner, 'n_features_in_', None)
        if expected_features is not None:
            curr = X_stack.shape[1]
            if curr < expected_features:
                pad = np.zeros((1, expected_features-curr), dtype='float32')
                X = np.concatenate([X_stack, pad], axis=1)
            elif curr > expected_features:
                X = X_stack[:,:expected_features]
            else:
                X = X_stack
        else:
            X = X_stack

        # final safety
        if not np.isfinite(X).all():
            app.logger.error("Non-finite features -> fallback uniform")
            X = np.zeros((1, len(CLASS_LABELS)), dtype='float32') + 1.0/len(CLASS_LABELS)

        # meta-learner predict
        proba = meta_learner.predict_proba(X)[0]
        proba = np.asarray(proba, dtype='float32')
        if np.any(np.isnan(proba)) or np.any(np.isinf(proba)):
            app.logger.error("Meta-learner produced invalid probabilities -> uniform fallback")
            proba = np.full((len(CLASS_LABELS),), 1.0/len(CLASS_LABELS), dtype='float32')
        proba = np.clip(proba, EPS, 1.0)
        proba = proba / (np.sum(proba) + EPS)

        pred_idx = int(np.argmax(proba))
        confidence = float(proba[pred_idx])
        label = CLASS_LABELS[pred_idx] if pred_idx < len(CLASS_LABELS) else f"Class {pred_idx}"

        # ---------- Grad-CAM generation for CAPSULE only ----------
        per_model_gradcams = {m: None for m in BASE_MODEL_ORDER}
        primary_gradcam = None

        capsule_info = loaded_base_models.get('capsule')
        if capsule_info:
            try:
                capsule_model = capsule_info["model"]
                input_shape = capsule_info["input_shape"]
                X_for_capsule = prepare_image(pil_img, input_shape, model_name='capsule')
                grad_b64 = None
                try:
                    # try classic Grad-CAM
                    cam = make_gradcam_image(capsule_model, tf.convert_to_tensor(X_for_capsule), class_index=pred_idx)
                    heat_arr = cam  # floats 0..1
                    overlaid = overlay_heatmap_on_image(pil_img, heat_arr, alpha=0.45)
                    grad_b64 = pil_image_to_base64(overlaid, fmt='PNG')
                except Exception as gc_err:
                    app.logger.warning(f"Grad-CAM not available for capsule (will use input-gradient saliency): {gc_err}")
                    # fallback: input-gradient saliency
                    try:
                        sal = make_input_gradient_saliency(capsule_model, tf.convert_to_tensor(X_for_capsule), class_index=pred_idx)
                        overlaid = overlay_heatmap_on_image(pil_img, sal, alpha=0.45)
                        grad_b64 = pil_image_to_base64(overlaid, fmt='PNG')
                    except Exception as sal_err:
                        app.logger.error(f"Input-gradient saliency failed for capsule: {sal_err}\n{traceback.format_exc()}")
                        grad_b64 = None
                per_model_gradcams['capsule'] = grad_b64
                primary_gradcam = grad_b64
            except Exception as e:
                app.logger.error(f"Failed to compute gradcam for capsule: {e}\n{traceback.format_exc()}")
                per_model_gradcams['capsule'] = None
                primary_gradcam = None
        else:
            app.logger.info("Capsule model not loaded - skipping gradcam generation")

        # For other models keep None (per your request "capsule is enuf")
        for m in BASE_MODEL_ORDER:
            if m != 'capsule':
                per_model_gradcams[m] = None

        # prepare response
        top_indices = np.argsort(proba)[-3:][::-1]
        top_predictions = [{"label": CLASS_LABELS[int(i)], "confidence": float(proba[i]), "class_index": int(i)} for i in top_indices]

        response = {
            "label": str(label),
            "confidence": float(confidence),
            "class_index": int(pred_idx),
            "primary_prediction": {"label": str(label), "confidence": float(confidence), "class_index": int(pred_idx)},
            "top_predictions": top_predictions,
            "all_probabilities": { str(CLASS_LABELS[i]): float(proba[i]) for i in range(len(CLASS_LABELS)) },
            "notes": "AI analysis from stacked ensemble. Not a medical diagnosis.",
            "models_used": list(loaded_base_models.keys()),
            "prediction_source": prediction_source,
            "gradcam": primary_gradcam,
            "per_model_gradcams": per_model_gradcams
        }
        if debug_flag:
            response['per_model_probs'] = per_model
        return jsonify(response)
    except Exception as e:
        app.logger.error(f"Analysis failed: {e}\n{traceback.format_exc()}")
        return jsonify({"error":"Analysis failed","details": str(e)}), 500

@app.route("/", methods=["GET"])
def health_check():
    return jsonify({"status":"ready" if loaded_base_models else "degraded",
                    "meta_learner_loaded": META_MODEL_PATH is not None,
                    "base_models_loaded": len(loaded_base_models),
                    "loaded_models": list(loaded_base_models.keys()),
                    "message": "Skin Lesion Analysis API is running"})

if __name__ == "__main__":
    app.logger.info("Starting Flask server")
    app.run(host="127.0.0.1", port=5000, debug=False)
