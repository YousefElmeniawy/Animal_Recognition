import numpy as np
from src.preprocessing import augment_training

def test_augmentation_preserves_shape_and_labels():
    x = np.random.rand(2, 16, 16, 3).astype("float32"); y = np.array([0, 1])
    xx, yy = augment_training(x, y)
    assert xx.shape == (4, 16, 16, 3); assert yy.tolist() == [0, 1, 0, 1]
