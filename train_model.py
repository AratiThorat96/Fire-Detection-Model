import argparse
import json
import sys
from pathlib import Path

try:
    import scipy
except ImportError as exc:
    raise ImportError(
        "This script requires scipy for image augmentation. "
        "Install it with `pip install scipy` and rerun."
    ) from exc

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


def build_data_generators(data_dir, img_size, batch_size, validation_split):
    datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=validation_split,
        rotation_range=20,
        zoom_range=0.2,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        fill_mode="nearest"
    )

    train_generator = datagen.flow_from_directory(
        data_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="binary",
        subset="training",
        shuffle=True
    )

    validation_generator = datagen.flow_from_directory(
        data_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="binary",
        subset="validation",
        shuffle=False
    )

    return train_generator, validation_generator


def build_model(img_size, learning_rate=1e-4):
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3)
    )
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.2)(x)
    output = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=base_model.input, outputs=output)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def save_class_indices(generator, output_path):
    mapping = {value: key for key, value in generator.class_indices.items()}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a fire detection image model.")
    parser.add_argument(
        "--data-dir",
        default="dataset",
        help="Path to the dataset folder containing class subfolders."
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Image width and height for training."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for training."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs."
    )
    parser.add_argument(
        "--model-output",
        default="fire_detection_model.h5",
        help="Filename for the saved model."
    )
    parser.add_argument(
        "--class-indices-output",
        default="class_indices.json",
        help="Filename for the saved class index mapping."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    train_data, val_data = build_data_generators(
        data_dir=str(data_dir),
        img_size=args.img_size,
        batch_size=args.batch_size,
        validation_split=0.2
    )

    model = build_model(img_size=args.img_size)

    model.fit(
        train_data,
        validation_data=val_data,
        epochs=args.epochs,
        verbose=1
    )

    model.save(args.model_output)
    save_class_indices(train_data, args.class_indices_output)

    print(f"✅ Training complete! Model saved as {args.model_output}")
    print(f"✅ Class index mapping saved as {args.class_indices_output}")


if __name__ == "__main__":
    main()
