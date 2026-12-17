"""Handcrafted descriptors written from scratch (Milestone 1, Method 1).

Each family lives in its own module and exposes
``extract(image, **params) -> np.ndarray`` and ``names(**params) -> list[str]``
so that every column of the feature matrix has a documented name.
"""

from . import colour, gradients, texture
from .handcrafted import HandcraftedParams, extract_all, family_names, feature_names

__all__ = ["colour", "texture", "gradients", "HandcraftedParams", "extract_all", "family_names", "feature_names"]
