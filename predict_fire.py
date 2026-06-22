import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array


def load_class_labels(class_indices_path):
    with open(class_indices_path, "r", encoding="utf-8") as f:
        class_mapping = json.load(f)
    return {int(k): v for k, v in class_mapping.items()}


def preprocess_image(image_path, img_size):
    image = load_img(image_path, target_size=(img_size, img_size))
    image = img_to_array(image).astype("float32") / 255.0
    image = tf.expand_dims(image, axis=0)
    return image


def predict_image(model_path, image_path, class_indices_path, img_size=224):
    model = tf.keras.models.load_model(model_path)
    labels = load_class_labels(class_indices_path)
    image = preprocess_image(image_path, img_size)

    raw_prob = float(model.predict(image)[0][0])
    predicted_class = 1 if raw_prob >= 0.5 else 0
    predicted_label = labels.get(predicted_class, "unknown")
    confidence = raw_prob if predicted_class == 1 else 1.0 - raw_prob

    return predicted_label, confidence


def parse_args():
    parser = argparse.ArgumentParser(description="Predict fire or no fire for a single image.")
    parser.add_argument("--image", required=True, help="Path to the image file to predict.")
    parser.add_argument(
        "--model",
        default="fire_detection_model.h5",
        help="Path to the trained model file."
    )
    parser.add_argument(
        "--class-indices",
        default="class_indices.json",
        help="Path to the class index mapping file."
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Image size used during training."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    image_path = Path(args.image)
    model_path = Path(args.model)
    class_indices_path = Path(args.class_indices)

    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not class_indices_path.exists():
        raise FileNotFoundError(f"Class index file not found: {class_indices_path}")

    label, prob = predict_image(
        model_path=str(model_path),
        image_path=str(image_path),
        class_indices_path=str(class_indices_path),
        img_size=args.img_size
    )

    print(f"Prediction: {label}")
    print(f"Confidence: {prob:.4f}")
    if label.lower() == "fire":
        print("⚠️  Fire detected")
    else:
        print("✅ No fire detected")


if __name__ == "__main__":
    main()
