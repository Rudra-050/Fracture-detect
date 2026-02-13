#!/usr/bin/env python3
"""
fracture_predict.py

Simple CLI to predict whether an X-ray image is fractured or not using a saved Keras model.

Usage examples:
  python fracture_predict.py --model mobilenetv2_fracture.keras --image data/fracture/FracAtlas/images/Fractured/IMG0000001.jpg

The script prefers a native `.keras` model; will try `.h5` and fallback to reconstructing a MobileNetV2 head and loading weights by name.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def load_tf_model(model_path: Path):
    import tensorflow as tf
    from tensorflow.keras.models import load_model

    # Try normal load
    try:
        model = load_model(str(model_path))
        print(f"Loaded model from {model_path}")
        return model
    except Exception as e:
        print(f"load_model failed: {e}")

    # If loading .h5 might contain only weights, attempt reconstruct
    try:
        print("Attempting to reconstruct MobileNetV2 head and load weights by name...")
        from tensorflow.keras import layers, models
        base_model = tf.keras.applications.MobileNetV2(input_shape=(224,224,3), include_top=False, weights='imagenet')
        base_model.trainable = False
        inputs = layers.Input(shape=(224,224,3))
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)
        model = models.Model(inputs, outputs)
        # Try loading weights by name
        model.load_weights(str(model_path), by_name=True)
        print(f"Loaded weights into reconstructed model from {model_path}")
        return model
    except Exception as e2:
        print(f"Failed to reconstruct/load weights: {e2}")
        raise


def preprocess_image(img_path: Path, target_size=(224,224)) -> np.ndarray:
    # Load with PIL, convert to RGB, resize, and apply MobileNetV2 preprocessing
    import tensorflow as tf

    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    with Image.open(img_path) as im:
        im = im.convert('RGB')
        im = im.resize(target_size, Image.BILINEAR)
        arr = np.asarray(im).astype('float32')

    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr


def predict(model, preprocessed_image: np.ndarray, threshold: float = 0.5):
    probs = model.predict(preprocessed_image, verbose=0)
    # Expect shape (1,1) or (1,) depending on model
    prob = float(np.array(probs).reshape(-1)[0])
    label = 'Fractured' if prob >= threshold else 'Non_fractured'
    return prob, label


def main():
    parser = argparse.ArgumentParser(description='Predict fracture from a single image')
    parser.add_argument('--model', '-m', required=True, help='Path to Keras model (.keras or .h5)')
    parser.add_argument('--image', '-i', required=True, help='Path to image file to classify')
    parser.add_argument('--threshold', '-t', type=float, default=0.5, help='Probability threshold for positive class')
    # Display control: default is to show the image; use --no-show to disable
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--show', dest='show', action='store_true', help='Display the image with prediction (default)')
    group.add_argument('--no-show', dest='show', action='store_false', help='Do not display the image')
    parser.set_defaults(show=True)
    args = parser.parse_args()

    model_path = Path(args.model)
    img_path = Path(args.image)

    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        sys.exit(2)

    try:
        model = load_tf_model(model_path)
    except Exception as e:
        print('ERROR: Could not load model:', e)
        sys.exit(3)

    try:
        x = preprocess_image(img_path, target_size=(224,224))
    except Exception as e:
        print('ERROR: Could not preprocess image:', e)
        sys.exit(4)

    prob, label = predict(model, x, threshold=args.threshold)
    print('--- Prediction ---')
    print(f'Image: {img_path}')
    print(f'Probability (fractured): {prob:.4f}')
    print(f'Label (@ threshold {args.threshold}): {label}')

    # Display image with prediction if requested
    if args.show:
        try:
            with Image.open(img_path) as disp_im:
                disp_im = disp_im.convert('RGB')
                # Resize for display if very large
                max_dim = 800
                w, h = disp_im.size
                scale = min(1.0, max_dim / max(w, h))
                if scale < 1.0:
                    disp_im = disp_im.resize((int(w*scale), int(h*scale)), Image.BILINEAR)
                arr = np.asarray(disp_im)
            plt.figure(figsize=(6,6))
            plt.imshow(arr.astype('uint8'))
            plt.title(f'{label} ({prob:.3f})')
            plt.axis('off')
            plt.show()
        except Exception as e:
            print('Warning: failed to display image:', e)


if __name__ == '__main__':
    main()
