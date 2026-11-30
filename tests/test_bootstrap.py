"""The interval over images of scripts/analysis/review_checks.py resamples original images: the rows of one image in several
cells (ImageNet-C and ImageNet-C-bar corrupt the same images in every cell) move together, so 30 cells of the same 2,000 images
do not count as 60,000 independent rows. Model-free (CPU)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analysis.review_checks import cluster_bootstrap  # noqa: E402


def test_one_row_per_image_is_the_plain_bootstrap():
    d = np.random.default_rng(0).integers(-1, 2, 500).astype(float)
    a = cluster_bootstrap(d, np.arange(500), np.random.default_rng(1), draws=50)
    rng = np.random.default_rng(1)
    assert np.allclose(a, [d[rng.integers(0, 500, 500)].mean() for _ in range(50)])


def test_an_image_in_every_cell_counts_once():
    d1 = np.random.default_rng(2).integers(-1, 2, 400).astype(float)
    d, img = np.tile(d1, 30), np.tile(np.arange(400), 30)              # 30 cells with the same rows for every image
    one = cluster_bootstrap(d1, np.arange(400), np.random.default_rng(3), draws=400)
    assert np.allclose(cluster_bootstrap(d, img, np.random.default_rng(3), draws=400), one)
    rows = cluster_bootstrap(d, np.arange(len(d)), np.random.default_rng(3), draws=400)   # every row on its own: far too narrow
    assert rows.std() < one.std() / 3
