import json
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, send_from_directory, url_for
from PIL import Image
from werkzeug.utils import secure_filename
import tensorflow as tf


ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "bmp"}

app = Flask(__name__)
app.secret_key = "replace-with-a-secure-key"
app.config["UPLOAD_FOLDER"] = str(Path.cwd() / "uploads")
Path(app.config["UPLOAD_FOLDER"]).mkdir(exist_ok=True)

MODEL_PATH = Path("fire_detection_model.h5")
CLASS_INDICES_PATH = Path("class_indices.json")
IMG_SIZE = 224


def load_class_labels(class_indices_path):
    with open(class_indices_path, "r", encoding="utf-8") as f:
        class_mapping = json.load(f)
    return {int(k): v for k, v in class_mapping.items()}


def preprocess_image(image_path, img_size):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((img_size, img_size))
    image = tf.keras.preprocessing.image.img_to_array(image).astype("float32") / 255.0
    image = tf.expand_dims(image, axis=0)
    return image


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_fire(image_path):
    model = tf.keras.models.load_model(str(MODEL_PATH))
    labels = load_class_labels(str(CLASS_INDICES_PATH))
    image = preprocess_image(image_path, IMG_SIZE)

    raw_prob = float(model.predict(image)[0][0])
    predicted_class = 1 if raw_prob >= 0.5 else 0
    label = labels.get(predicted_class, "unknown")
    confidence = raw_prob if predicted_class == 1 else 1.0 - raw_prob

    fire_class = next((key for key, value in labels.items() if value == "fire"), None)
    if fire_class is None:
        fire_probability = None
    else:
        fire_probability = raw_prob if fire_class == 1 else 1.0 - raw_prob

    return label, confidence, fire_probability


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    probability = None
    filename = None

    if request.method == 'POST':
        if 'image' not in request.files:
            flash('No file uploaded. Please choose an image file.')
            return redirect(request.url)

        file = request.files['image']
        if file.filename == '':
            flash('No file selected. Please choose an image file.')
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash('Unsupported file type. Please upload a PNG, JPG, JPEG, GIF, or BMP file.')
            return redirect(request.url)

        filename = secure_filename(file.filename)
        save_path = Path(app.config["UPLOAD_FOLDER"]) / filename
        file.save(save_path)

        try:
            prediction, probability, fire_probability = predict_fire(str(save_path))
        except Exception as exc:
            flash(f'Error processing image: {exc}')
            return redirect(request.url)

        fire_percentage = None
        if fire_probability is not None:
            fire_percentage = f'{fire_probability * 100:.2f}%'

        return render_template(
            'index.html',
            prediction=prediction,
            probability=f'{probability:.4f}',
            fire_percentage=fire_percentage,
            filename=filename
        )

    return render_template('index.html')


if __name__ == '__main__':
    if not MODEL_PATH.exists() or not CLASS_INDICES_PATH.exists():
        raise FileNotFoundError(
            'Trained model or class index mapping not found. Run train_model.py first.'
        )
    app.run(host='0.0.0.0', port=5000, debug=True)
