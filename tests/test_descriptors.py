import numpy as np
import pytest

from cse480.descriptors import colour, gradients, texture
from cse480.descriptors.handcrafted import HandcraftedParams, concat, extract_all, feature_names


@pytest.fixture
def rgb():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)


@pytest.fixture
def gray(rgb):
    from cse480.preprocessing import to_gray

    return to_gray(rgb)


# ---------------------------------------------------------------- colour


def test_channel_moments_match_reference():
    rng = np.random.default_rng(3)
    x = rng.normal(5, 2, size=10000)
    m = colour.channel_moments(x)
    assert np.isclose(m[0], x.mean(), atol=1e-3)
    assert np.isclose(m[1], x.std(), atol=1e-3)
    assert abs(m[2]) < 0.1 and abs(m[3]) < 0.2  # gaussian: skew ~ 0, excess kurtosis ~ 0
    assert np.array_equal(colour.channel_moments(np.full(10, 3.0)), [3.0, 0.0, 0.0, 0.0])


def test_colour_vector_length_and_names(rgb):
    v = colour.extract(rgb, rgb_bins=16, hue_bins=18)
    assert v.shape == (24 + 48 + 18,)
    assert len(colour.names(16, 18)) == len(v)
    # histograms are normalised
    assert np.isclose(v[24:40].sum(), 1.0) and np.isclose(v[-18:].sum(), 1.0)


# ---------------------------------------------------------------- LBP


def test_uniform_lookup_has_58_uniform_patterns():
    table = texture.uniform_lookup(8)
    assert table.max() == 58 and (table < 58).sum() == 58
    assert table[0] == 0 and table[255] != 58  # all-zero and all-one are uniform


def test_lbp_constant_image_is_all_ones_pattern():
    g = np.full((16, 16), 50, dtype=np.uint8)
    codes = texture.lbp_codes(g, 8, 1.0)
    assert np.all(codes == 255)  # neighbours >= centre everywhere
    h = texture.lbp_histogram(codes, 8)
    assert np.isclose(h.sum(), 1.0) and h[texture.uniform_lookup(8)[255]] == 1.0


def test_lbp_vertical_edge_is_rotation_sensitive():
    g = np.zeros((16, 16), dtype=np.uint8)
    g[:, 8:] = 200
    codes = texture.lbp_codes(g, 8, 1.0)
    # a bright pixel just right of the edge: its three left-side neighbours (p = 3, 4, 5) are darker
    # so bits 3, 4, 5 are clear and the other five are set -> 0b11000111 = 199
    assert codes[8, 8] == 0b11000111
    # a dark pixel just left of the edge sees equal-or-brighter neighbours everywhere -> all ones
    assert codes[8, 7] == 255


def test_lbp_features_length(gray):
    v = texture.lbp_features(gray, 8, 1.0, (3, 3))
    assert v.shape == (59 * 10,)
    assert len(texture.lbp_names(8, 1.0, (3, 3))) == len(v)
    assert np.isclose(v[:59].sum(), 1.0)


# ---------------------------------------------------------------- GLCM


def test_glcm_is_symmetric_and_normalised(gray):
    q = texture.quantise(gray, 8)
    P = texture.glcm(q, 1, 0, 8)
    assert np.allclose(P, P.T) and np.isclose(P.sum(), 1.0)


def test_glcm_constant_image_statistics():
    q = np.zeros((20, 20), dtype=np.int64)
    P = texture.glcm(q, 1, 45, 8)
    s = texture.glcm_statistics(P)
    assert s[0] == 0.0  # contrast
    assert np.isclose(s[1], 1.0)  # homogeneity
    assert np.isclose(s[2], 1.0)  # energy
    assert np.isclose(s[4], 0.0)  # entropy


def test_glcm_checkerboard_has_max_contrast_at_distance_1():
    q = np.indices((20, 20)).sum(axis=0) % 2 * 7  # levels 0 and 7
    P = texture.glcm(q, 1, 0, 8)
    assert np.isclose(texture.glcm_statistics(P)[0], 49.0)
    assert texture.glcm_features(q.astype(np.uint8) * 36).shape == (2 * 4 * 5,)


# ---------------------------------------------------------------- HOG


def test_gradients_of_ramp():
    g = np.tile(np.arange(32, dtype=np.float32), (32, 1))
    mag, ang = gradients.gradients(g)
    assert np.allclose(mag[1:-1, 1:-1], 2.0) and np.allclose(ang[1:-1, 1:-1], 0.0)
    gt = g.T
    mag, ang = gradients.gradients(gt)
    assert np.allclose(ang[1:-1, 1:-1], 90.0)


def test_cell_histograms_soft_binning_conserves_magnitude():
    rng = np.random.default_rng(0)
    mag = rng.random((32, 32)).astype(np.float32)
    ang = rng.random((32, 32)).astype(np.float32) * 180
    h = gradients.cell_histograms(mag, ang, 8, 9)
    assert h.shape == (4, 4, 9)
    assert np.isclose(h.sum(), mag.sum(), rtol=1e-4)


def test_hog_lengths_are_resolution_independent():
    for size in (128, 96, 64):
        g = np.random.default_rng(1).integers(0, 256, (size, size)).astype(np.uint8)
        v = gradients.hog_features(g, 8, 2, 9)
        assert v.shape == (7 * 7 * 2 * 2 * 9,)
        norms = np.linalg.norm(v.reshape(49, 36), axis=1)
        assert np.allclose(norms[norms > 0], 1.0, atol=1e-3)  # every non-empty block is L2-normalised
        p = gradients.pooled_hog_features(g, 8, 9, 4)
        assert p.shape == (144,) and np.isclose(np.linalg.norm(p), 1.0)
    assert len(gradients.hog_names(8, 2, 9)) == 1764


# ---------------------------------------------------------------- glue


def test_extract_all_matches_names(rgb):
    params = HandcraftedParams()
    feats = extract_all(rgb, params)
    v = concat(feats)
    names = feature_names(params)
    assert v.shape == (len(names),)
    assert len(set(names)) == len(names)
    assert np.all(np.isfinite(v))
