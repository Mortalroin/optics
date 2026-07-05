import numpy as np
import pandas as pd

from optics.calibration import white_dark_correct
from optics.features import extract_features
from optics.labels import aging_score, grade_from_hours, grade_from_score
from optics.roi import fixed_roi_mask


def test_white_dark_correct_basic():
    sample = np.array([[[5.0, 7.0]]])
    dark = np.array([[[1.0, 1.0]]])
    white = np.array([[[9.0, 13.0]]])
    corrected = white_dark_correct(sample, dark, white, clip=False)
    assert np.allclose(corrected, [[[0.5, 0.5]]])


def test_labels_and_score():
    assert grade_from_hours(0) == "G0"
    assert grade_from_hours(336) == "G5"
    assert grade_from_score(0.19) == "G0"
    assert grade_from_score(0.81) == "G4"
    frame = pd.DataFrame({"YI": [1, 3], "deltaE": [2, 4], "haze": [5, 9]})
    assert np.allclose(aging_score(frame), [0.0, 1.0])


def test_extract_features_from_cube():
    cube = np.ones((8, 8, 6), dtype=np.float32)
    cube[..., 0] = 0.5
    cube[..., 4] = 0.9
    mask = fixed_roi_mask(cube.shape, 1, 1, 6, 6)
    feats = extract_features(cube, mask=mask)
    assert "T450_mean" in feats
    assert "T650_over_T450" in feats
    assert feats["T650_over_T450"] > 1.0
    assert "YI_like" in feats
