import numpy as np
from pathlib import Path

proj = Path.cwd()
hist_candidates = [proj / 'mobilenetv2_fracture.h5_history.npz', proj / 'mobilenetv2_fracture.keras_history.npz', proj / 'mobilenetv2_fracture.h5_history.npz']
found = None
for c in hist_candidates:
    if c.exists():
        found = c
        break
if not found:
    print('No history .npz file found among candidates.')
    exit(2)

print('Found history file:', found)
data = dict(np.load(str(found)))
# print available keys
print('Keys in history:', list(data.keys()))
# Try common keys
acc = None
val_acc = None
for k in data:
    lk = k.lower()
    if 'acc' == lk or 'accuracy' == lk or lk.endswith('accuracy'):
        # exact matches handled below
        pass
# common key names
for key in ['accuracy','acc','train_accuracy','train_acc']:
    if key in data:
        acc = np.array(data[key]).tolist()
        break
for key in ['val_accuracy','val_acc','validation_accuracy','validation_acc']:
    if key in data:
        val_acc = np.array(data[key]).tolist()
        break

if acc is None and len(data)>0:
    # try to pick first key as training metric
    for k in data:
        if isinstance(data[k], np.ndarray) and data[k].ndim==1:
            acc = np.array(data[k]).tolist()
            break

print('\nTraining accuracy history (last values):')
if acc is None:
    print('  (not found)')
else:
    print('  len=', len(acc), 'last=', acc[-1])

print('\nValidation accuracy history (last values):')
if val_acc is None:
    print('  (not found)')
else:
    print('  len=', len(val_acc), 'last=', val_acc[-1])

# Print final epoch if both present
if acc is not None and val_acc is not None:
    print(f"\nFinal epoch -> train_acc={acc[-1]:.4f}, val_acc={val_acc[-1]:.4f}")
