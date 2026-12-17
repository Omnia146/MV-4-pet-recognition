import numpy as np
import pytest

from cse480 import preprocessing as pp


@pytest.fixture
def rgb():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(40, 48, 3), dtype=np.uint8)


def test_histogram_counts_every_pixel(rgb):
    h = pp.histogram(rgb[..., 0], 256)
    assert h.sum() == rgb[..., 0].size
    assert np.array_equal(h, np.bincount(rgb[..., 0].ravel(), minlength=256))
    h16 = pp.histogram(rgb[..., 0], 16)
    assert h16.sum() == rgb[..., 0].size and len(h16) == 16


def test_kernels_sum_to_one():
    assert np.isclose(pp.mean_kernel(3).sum(), 1.0)
    g = pp.gaussian_kernel(5, 1.0)
    assert np.isclose(g.sum(), 1.0) and g[2, 2] == g.max()
    with pytest.raises(ValueError):
        pp.mean_kernel(4)


def test_mean_filter_of_constant_is_constant():
    img = np.full((20, 20, 3), 77, dtype=np.uint8)
    assert np.array_equal(pp.mean_filter(img), img)
    assert np.array_equal(pp.gaussian_filter(img), img)


def test_median_filter_removes_salt_and_pepper():
    img = np.full((21, 21), 100, dtype=np.uint8)
    img[10, 10] = 255
    img[5, 5] = 0
    out = pp.median_filter(img, 3)
    assert out.shape == img.shape
    assert out[10, 10] == 100 and out[5, 5] == 100


def test_equalisation_flattens_cdf():
    rng = np.random.default_rng(1)
    ch = np.clip(rng.normal(100, 10, size=(64, 64)), 0, 255).astype(np.uint8)
    out = pp.equalise_channel(ch)
    assert out.min() == 0 and out.max() == 255
    # spread must increase
    assert out.std() > ch.std()


def test_contrast_stretch_hits_full_range():
    ch = np.linspace(50, 150, 10000).astype(np.uint8).reshape(100, 100)
    out = pp.stretch_channel(ch, 0.0, 100.0)
    assert out.min() == 0 and out.max() == 255


def test_intensity_normalise_centres_at_128(rgb):
    out = pp.intensity_normalise(rgb)
    assert out.dtype == np.uint8
    assert abs(float(out.mean()) - 128) < 3


def test_pipeline_shapes(rgb):
    for size in (128, 96, 64):
        for f in pp.FILTERS:
            for c in pp.CONTRASTS:
                out = pp.preprocess(rgb, pp.PreprocessConfig(f, c, True, size))
                assert out.shape == (size, size, 3) and out.dtype == np.uint8


def test_variants_change_one_thing():
    base = pp.PreprocessConfig()
    for label, cfg in pp.preprocessing_variants(base)[1:]:
        diffs = sum(getattr(cfg, k) != getattr(base, k) for k in ("filter", "contrast", "normalise", "size"))
        assert diffs == 1, label
