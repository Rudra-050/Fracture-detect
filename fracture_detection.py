"""
Fracture detection script

Contains two pipelines:
 - hog_svm: Histogram of Oriented Gradients (HOG) features + SVM (scikit-learn)
 - transfer_learning: MobileNetV2 transfer learning (TensorFlow / Keras)

Usage examples:
 python fracture_detection.py --algo hog_svm --data_dir "data/fracture/FracAtlas/images"
 python fracture_detection.py --algo transfer_learning --data_dir "data/fracture/FracAtlas/images" --epochs 5

The script expects a directory with subfolders for classes, e.g.:
 data/fracture/FracAtlas/images/Fractured/
 data/fracture/FracAtlas/images/Non_fractured/

If your dataset is organized differently, point --data_dir to the parent of those class folders.

Note: install dependencies from requirements.txt before running.
"""

from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
import joblib
import numpy as np
from typing import List, Tuple

# HOG / classical and image utilities (required for hog_svm)
try:
    from skimage.color import rgb2gray
    from skimage.transform import resize
    from skimage.feature import hog
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
    import cv2
    import tempfile
    import shutil
    try:
        from PIL import Image
    except Exception:
        Image = None
except Exception as e:  # pragma: no cover - helpful runtime message
    print("\nMissing required packages for HOG+SVM or image processing:")
    print(str(e))
    print("\nInstall dependencies (PowerShell example):")
    print("  python -m venv .venv; .\\.venv\\Scripts\\Activate.ps1")
    print("  pip install -r requirements.txt")
    print("If you only need classic pipeline, ensure scikit-image, scikit-learn and opencv-python are installed:")
    print("  pip install scikit-image scikit-learn opencv-python")
    sys.exit(1)


def find_class_dirs(data_dir: Path) -> List[Path]:
    """Find directories containing class images inside data_dir.
    Looks for immediate subdirectories and returns those with image files.
    """
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    class_dirs = []
    for p in sorted(data_dir.iterdir()):
        if p.is_dir():
            # look for common image extensions
            has_images = any(p.glob(f"*.{ext}") for ext in ("jpg", "jpeg", "png", "bmp"))
            # more robust check: check if folder contains at least one file
            if any(p.iterdir()):
                class_dirs.append(p)
    return class_dirs


def load_image_paths(data_dir: Path) -> Tuple[List[str], List[int], List[str]]:
    """Return lists: image paths, labels (0/1...), label_names
    Assumes each subdirectory in data_dir is a class folder.
    """
    class_dirs = [p for p in sorted(data_dir.iterdir()) if p.is_dir()]
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in {data_dir}")
    paths = []
    labels = []
    label_names = [p.name for p in class_dirs]
    for idx, folder in enumerate(class_dirs):
        for img_file in folder.glob("**/*"):
            if img_file.is_file() and img_file.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'):
                paths.append(str(img_file))
                labels.append(idx)
    if not paths:
        raise ValueError(f"No images found under {data_dir}")
    return paths, labels, label_names


def compute_hog_feature(image_path: str, image_size=(128, 128)) -> np.ndarray:
    # faster path: use OpenCV for reading, grayscaling and resizing
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Unable to read image: {image_path}")
    # convert to grayscale using OpenCV (BGR -> GRAY)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # resize using OpenCV (width, height) expects (w,h) as (cols, rows)
    gray_resized = cv2.resize(gray, (image_size[1], image_size[0]), interpolation=cv2.INTER_AREA)
    # normalize to [0, 1] as float32 for skimage.hog
    gray_norm = gray_resized.astype(np.float32) / 255.0
    feature = hog(gray_norm, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys')
    return feature


def hog_svm_pipeline(data_dir: Path, test_size=0.2, random_state=42, model_out="hog_svm.joblib"):
    print("Running HOG + SVM pipeline")
    paths, labels, label_names = load_image_paths(data_dir)
    print(f"Found {len(paths)} images across {len(label_names)} classes: {label_names}")

    # compute features
    X = []
    y = labels
    try:
        for i, p in enumerate(paths, 1):
            try:
                feat = compute_hog_feature(p)
                X.append(feat)
            except Exception as e:
                print(f"Warning: failed to process {p}: {e}")
            if i % 200 == 0:
                print(f"Processed {i}/{len(paths)} images...")
    except KeyboardInterrupt:
        print("\nInterrupted by user during feature extraction. Proceeding with available features.")
    X = np.stack(X)
    y = np.array(y[: X.shape[0]])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = SVC(kernel='rbf', probability=True, class_weight='balanced')
    print("Training SVM (this may take a while depending on dataset size)...")
    clf.fit(X_train_s, y_train)

    y_pred = clf.predict(X_test_s)
    print("Classification report (test):")
    print(classification_report(y_test, y_pred, target_names=label_names))
    print("Accuracy:", accuracy_score(y_test, y_pred))

    # save model + scaler
    joblib.dump({'scaler': scaler, 'model': clf, 'labels': label_names}, model_out)
    print(f"Saved HOG+SVM model to {model_out}")


def transfer_learning_pipeline(data_dir: Path, image_size=(224, 224), batch_size=32, epochs=5, model_out='mobilenetv2_fracture.h5'):
    print("Running Transfer Learning pipeline (MobileNetV2)")

    # Import TensorFlow/keras here so the script can run HOG+SVM without TF installed
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models, callbacks
    except Exception as e:  # pragma: no cover - helpful runtime message
        print("\nTensorFlow is required to run the transfer_learning pipeline:")
        print(str(e))
        print("\nInstall TensorFlow in your environment. Example (PowerShell):")
        print("  pip install tensorflow")
        print("Or install a compatible version for your GPU following TensorFlow's installation guide.")
        sys.exit(1)

    # Pre-scan images and copy only valid ones to a temporary directory to avoid
    # crashing on corrupted JPEGs when decoding with TF.
    if Image is None:
        print("Pillow is required to validate images. Install via: pip install pillow")
        sys.exit(1)

    def _copy_valid_images(src_dir: Path, dst_dir: Path):
        for class_dir in sorted(src_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            out_class = dst_dir / class_dir.name
            out_class.mkdir(parents=True, exist_ok=True)
            idx = 0
            for img_path in class_dir.glob("**/*"):
                if not img_path.is_file():
                    continue
                if img_path.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.bmp'):
                    continue
                try:
                    # Open then convert and re-save as PNG to avoid corrupted JPEGs
                    with Image.open(img_path) as im:
                        im_converted = im.convert('RGB')
                        # create a unique filename to avoid collisions
                        out_name = f"img_{idx:07d}.png"
                        out_file = out_class / out_name
                        im_converted.save(out_file, format='PNG')
                        idx += 1
                except Exception:
                    print(f"Skipping corrupted or unreadable image: {img_path}")

    # Create a persistent temporary directory (we will remove it after training)
    tmp = tempfile.mkdtemp(prefix="clean_dataset_")
    tmp_path = Path(tmp)
    try:
        print(f"Preparing a clean temporary dataset at {tmp_path} (skipping corrupted images)")
        _copy_valid_images(data_dir, tmp_path)

        # Use Keras image_dataset_from_directory to build train/val splits from the clean dir
        dataset = tf.keras.preprocessing.image_dataset_from_directory(
            str(tmp_path),
            labels='inferred',
            label_mode='binary',
            batch_size=batch_size,
            image_size=image_size,
            validation_split=0.2,
            subset='training',
            seed=123
        )
        val_dataset = tf.keras.preprocessing.image_dataset_from_directory(
            str(tmp_path),
            labels='inferred',
            label_mode='binary',
            batch_size=batch_size,
            image_size=image_size,
            validation_split=0.2,
            subset='validation',
            seed=123
        )
    except Exception:
        # Clean up if something goes wrong during dataset creation
        shutil.rmtree(tmp_path, ignore_errors=True)
        raise

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = dataset.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_dataset.prefetch(buffer_size=AUTOTUNE)

    # Data augmentation
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip('horizontal'),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.05),
    ])

    base_model = tf.keras.applications.MobileNetV2(input_shape=(image_size[0], image_size[1], 3), include_top=False, weights='imagenet')
    base_model.trainable = False

    inputs = layers.Input(shape=(image_size[0], image_size[1], 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    model = models.Model(inputs, outputs)

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), loss='binary_crossentropy', metrics=['accuracy'])

    # ensure default output uses modern Keras format if user didn't provide one
    if model_out is None:
        model_out = 'mobilenetv2_fracture.keras'
    # ModelCheckpoint will choose format based on file extension; use .keras for native format
    checkpoint = callbacks.ModelCheckpoint(model_out, monitor='val_accuracy', save_best_only=True)
    early = callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)

    print(model.summary())
    try:
        history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=[checkpoint, early])

        # Save training history for visualization
        try:
            hist_out = Path(model_out).with_suffix(Path(model_out).suffix + '_history.npz')
            # history.history is a dict of lists; save as compressed npz
            np.savez_compressed(str(hist_out), **history.history)
            print(f"Saved training history to {hist_out}")
        except Exception:
            print("Warning: failed to save training history")

        # Evaluate on validation set and print classification report + confusion matrix
        try:
            # gather ground truth and predictions
            y_true = []
            y_prob = []
            class_names = dataset.class_names if hasattr(dataset, 'class_names') else None
            for batch_images, batch_labels in val_ds:
                probs = model.predict(batch_images, verbose=0)
                # probs shape (batch, 1) or (batch,)
                probs = np.array(probs).reshape(-1)
                y_prob.extend(probs.tolist())
                y_true.extend(batch_labels.numpy().astype(int).tolist())

            y_pred = (np.array(y_prob) >= 0.5).astype(int)
            print("\nValidation classification report:")
            if class_names is None:
                print(classification_report(y_true, y_pred))
            else:
                print(classification_report(y_true, y_pred, target_names=class_names))
            print("Confusion matrix:")
            cm = confusion_matrix(y_true, y_pred)
            print(cm)
        except Exception as e:
            print(f"Warning: failed to compute validation report: {e}")

        print(f"Training finished. Best model saved to {model_out}")
        return model, history
    finally:
        # remove temporary clean dataset
        try:
            shutil.rmtree(tmp_path, ignore_errors=True)
        except Exception:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description='Fracture detection via two algorithms')
    parser.add_argument('--algo', choices=['hog_svm', 'transfer_learning'], required=True, help='Which algorithm to run')
    parser.add_argument('--data_dir', default='data/fracture/FracAtlas/images', help='Path to dataset directory with class subfolders')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs for transfer learning')
    parser.add_argument('--model_out', type=str, default=None, help='Output path for saved model')
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Data directory does not exist: {data_dir}")
        sys.exit(1)

    if args.algo == 'hog_svm':
        model_out = args.model_out or 'hog_svm.joblib'
        hog_svm_pipeline(data_dir, model_out=model_out)
    elif args.algo == 'transfer_learning':
        model_out = args.model_out or 'mobilenetv2_fracture.h5'
        transfer_learning_pipeline(data_dir, epochs=args.epochs, model_out=model_out)


if __name__ == '__main__':
    main()
