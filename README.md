# Fracture Detection - Example Pipelines

This small project contains a single script, `fracture_detection.py`, which demonstrates two approaches to binary fracture classification (fractured vs non-fractured):

1. HOG + SVM (classic, lightweight)
2. Transfer learning (MobileNetV2 using TensorFlow / Keras)

Files added
- `fracture_detection.py` — main script implementing both pipelines and a command-line interface.
- `requirements.txt` — Python packages used by the script.

Dataset layout expected

The script expects a dataset directory with class subfolders, for example:

```
data/fracture/FracAtlas/images/Fractured/
data/fracture/FracAtlas/images/Non_fractured/
```

Each class folder should contain image files (.jpg, .png, etc.). If your data currently lives elsewhere, point `--data_dir` to the parent folder that contains the class directories.

Quick start (Windows PowerShell)

1. Create and activate a virtual environment (recommended):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run HOG + SVM pipeline:

```powershell
python fracture_detection.py --algo hog_svm --data_dir "data/fracture/FracAtlas/images"
```

This computes HOG features for images, trains an SVM, prints a classification report, and saves a model file `hog_svm.joblib` by default.

4. Run transfer learning pipeline (MobileNetV2):

```powershell
python fracture_detection.py --algo transfer_learning --data_dir "data/fracture/FracAtlas/images" --epochs 5
```

This will train a small classifier on top of MobileNetV2, save the best model to `mobilenetv2_fracture.h5`.

Notes and next steps
- For large datasets, HOG+SVM may be slow during feature extraction and SVM training; consider subsampling or using a linear SVM.
- The transfer learning pipeline uses `image_dataset_from_directory` and automatically creates a 80/20 train/validation split.
- Consider enabling a small amount of base model fine-tuning after initial training (unfreeze some layers) for better accuracy.
- Add unit tests or a small runner script if you want to automate experiments.

If you want, I can:
- Add a small notebook to visualize predictions and example images.
- Add automatic train/val/test splitting and a small experiment logging (CSV).
- Add model fine-tuning step and a simple hyperparameter config.
