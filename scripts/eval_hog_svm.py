from pathlib import Path
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from skimage.feature import hog
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.transform import resize

PROJ = Path.cwd()
MODEL_F = PROJ / 'hog_svm.joblib'
DATA_DIR = PROJ / 'data' / 'fracture' / 'FracAtlas' / 'images'

if not MODEL_F.exists():
    print('hog_svm.joblib not found at', MODEL_F)
    raise SystemExit(1)

print('Loading model from', MODEL_F)
obj = joblib.load(str(MODEL_F))
scaler = obj.get('scaler')
clf = obj.get('model')
labels_names = obj.get('labels')

# gather image paths and labels
class_dirs = [p for p in sorted(DATA_DIR.iterdir()) if p.is_dir()]
paths = []
labels = []
for idx, folder in enumerate(class_dirs):
    for img in folder.glob('**/*'):
        if img.is_file() and img.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'):
            paths.append(str(img))
            labels.append(idx)

print(f'Found {len(paths)} image paths across {len(class_dirs)} classes')

# function to compute HOG feature (same as in fracture_detection.py)
def compute_hog_feature_skimage(image_path: str, image_size=(128, 128)):
    img = imread(image_path)
    if img is None:
        raise ValueError(f'Unable to read image: {image_path}')
    # convert to grayscale and resize similar to original pipeline
    if img.ndim == 3:
        gray = rgb2gray(img)
    else:
        gray = img.astype('float32')
    gray_resized = resize(gray, image_size, anti_aliasing=True)
    gray_norm = gray_resized.astype('float32')
    feature = hog(gray_norm, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys')
    return feature

# compute features, skipping failures
X = []
Y = []
failed = 0
for i, (p, y) in enumerate(zip(paths, labels), 1):
    try:
        f = compute_hog_feature_skimage(p)
        X.append(f)
        Y.append(y)
    except Exception:
        failed += 1
    if i % 200 == 0:
        print(f'Processed {i}/{len(paths)} images...')

print(f'Computed features for {len(X)} images; skipped {failed} unreadable images')
if len(X) == 0:
    print('No features computed, aborting')
    raise SystemExit(2)

X = np.stack(X)
Y = np.array(Y)

# reproduce train/test split
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)

# apply scaler
if scaler is None:
    print('No scaler found in joblib; cannot proceed')
    raise SystemExit(3)

X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

# evaluate
train_pred = clf.predict(X_train_s)
test_pred = clf.predict(X_test_s)

train_acc = accuracy_score(y_train, train_pred)
test_acc = accuracy_score(y_test, test_pred)

print('\nHOG+SVM Results')
print('Training accuracy:', train_acc)
print('Validation accuracy:', test_acc)
print('\nValidation classification report:')
print(classification_report(y_test, test_pred, target_names=labels_names))

# Print succinct table-like output
print('\nTABLE: model,train_acc,val_acc')
print(f'HOG+SVM,{train_acc:.4f},{test_acc:.4f}')
