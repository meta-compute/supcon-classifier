from pathlib import Path

import pandas as pd
import torch
from torchvision.transforms import ToTensor

from src.data.dataset import FractureDataset
from tests.conftest import write_image


def test_two_augmented_views_share_a_label(tmp_path: Path):
    path = tmp_path / "fracture.png"
    write_image(path, (12, 24, 36))
    frame = pd.DataFrame({"image_path": [str(path)], "class_name": ["mixed"], "label": [1]})

    class Mark:
        def __init__(self):
            self.calls = 0

        def __call__(self, image):
            self.calls += 1
            return ToTensor()(image) + self.calls

    transform = Mark()
    view_a, view_b, label, stored = FractureDataset(frame, transform, two_views=True)[0]
    assert transform.calls == 2
    assert label == 1
    assert stored == str(path)
    assert view_a.shape[0] == 3
    assert not torch.equal(view_a, view_b)
