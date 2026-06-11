"""Peek inside a trained .h5 model to show it's just a container of numbers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import h5py
import numpy as np
import tensorflow as tf

PATH = "models/emergency_detector.h5"

print("=" * 64)
print("1) WHAT THE .h5 FILE IS  (raw HDF5 datasets inside the container)")
print("=" * 64)
with h5py.File(PATH, "r") as f:
    def show(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(f"  {name:50s} shape={obj.shape}")
    f.visititems(show)

print()
print("=" * 64)
print("2) THE ACTUAL LEARNED NUMBERS  (first Dense layer weight matrix)")
print("=" * 64)
m = tf.keras.models.load_model(PATH)
W, b = m.layers[0].get_weights()
print(f"  weight matrix shape : {W.shape}   (1024 inputs x 256 outputs)")
print(f"  numbers in this one matrix : {W.size:,}")
print("  a 5x5 corner of those raw numbers:")
np.set_printoptions(precision=4, suppress=True)
print(W[:5, :5])

print()
print("=" * 64)
print("3) THE WHOLE MODEL IS JUST THIS MANY NUMBERS")
print("=" * 64)
print(f"  total trainable parameters : {m.count_params():,}")
print("  (every one is a float like the ones above)")
