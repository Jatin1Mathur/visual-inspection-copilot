import numpy as np
import torch
from PIL import Image

from vic.classify import INPUT_SIZE, build_model, predict_image, train_transform
from vic.config import CLASSES
from vic.gradcam import heatmap_for


def test_model_outputs_one_logit_per_class():
    model = build_model().eval()
    assert model(torch.zeros(2, 3, INPUT_SIZE, INPUT_SIZE)).shape == (2, len(CLASSES))


def test_predict_image_returns_a_distribution():
    probs = predict_image(build_model().eval(), Image.new("L", (200, 200), 128))
    assert set(probs) == set(CLASSES)
    assert abs(sum(probs.values()) - 1) < 1e-3


def test_train_transform_shape():
    x = train_transform()(Image.new("RGB", (200, 200)))
    assert x.shape == (3, INPUT_SIZE, INPUT_SIZE)


def test_gradcam_heatmap_is_normalised():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (200, 200), dtype=np.uint8))
    cam, idx = heatmap_for(build_model(), img)
    assert cam.shape == (INPUT_SIZE, INPUT_SIZE)
    assert cam.min() >= 0 and cam.max() <= 1
    assert 0 <= idx < len(CLASSES)
