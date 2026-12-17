import numpy as np
import pytest


def test_bovw_nearest_word_and_histogram():
    from cse480 import bovw

    vocab = np.array([[0.0] * 128, [10.0] * 128, [20.0] * 128], dtype=np.float32)
    des = np.array([[0.1] * 128, [9.8] * 128, [10.2] * 128, [19.0] * 128], dtype=np.float32)
    assert bovw.nearest_words(des, vocab).tolist() == [0, 1, 1, 2]
    h = bovw.encode(des, vocab)
    assert np.allclose(h, [0.25, 0.5, 0.25]) and np.isclose(h.sum(), 1.0)
    assert np.all(bovw.encode(np.zeros((0, 128), np.float32), vocab) == 0)


def test_sift_on_synthetic_image():
    cv2 = pytest.importorskip("cv2")
    from cse480 import bovw

    rng = np.random.default_rng(0)
    img = (rng.random((224, 224)) * 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 2)
    kps, des = bovw.sift_descriptors(img, max_per_image=50)
    assert des.shape[1] == 128 and len(kps) == len(des) <= 50


def test_trimap_classes_and_seg_metrics():
    from cse480 import segmentation as seg

    tri = np.array([[1, 2], [3, 1]], dtype=np.uint8)
    assert seg.trimap_to_classes(tri).tolist() == [[0, 1], [2, 0]]
    cm = np.array([[8, 1, 1], [0, 10, 0], [2, 0, 3]])
    m = seg.seg_metrics(cm)
    assert np.isclose(m["iou_pet"], 8 / (10 + 10 - 8))
    assert np.isclose(m["pixel_accuracy"], 21 / 25)
    assert np.isclose(m["mean_iou"], np.mean([8 / 12, 10 / 11, 3 / 6]))


def test_instance_mask_and_box():
    from cse480 import instance

    tri = np.full((10, 12), 2, dtype=np.uint8)
    tri[2:5, 3:8] = 1
    tri[5, 3:8] = 3
    m = instance.pet_mask(tri)
    assert m.sum() == 15  # border not merged
    assert instance.mask_to_box(m).tolist() == [3, 2, 8, 5]
    assert instance.mask_to_box(np.zeros((4, 4), bool)) is None
