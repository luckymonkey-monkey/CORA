"""Shared image-order contract for Qwen dataset and model code."""

import torch


def qwen_view_order(seq_len, road_first_image_order=False):
    """Return the multimodal content order for legacy and strict runs."""
    if road_first_image_order:
        return (
            [('road', t) for t in range(seq_len)]
            + [('driver', t) for t in range(seq_len)]
        )
    return [
        item
        for t in range(seq_len)
        for item in (('road', t), ('driver', t))
    ]


def split_qwen_view_features(
        img_features, seq_len, road_first_image_order=False):
    """Split pooled image states according to the dataset image order."""
    if img_features.ndim != 3 or img_features.shape[1] != 2 * seq_len:
        raise ValueError(
            'expected pooled image features with shape [B, 2*T, D], got '
            f'{tuple(img_features.shape)} for T={seq_len}'
        )
    if road_first_image_order:
        return img_features[:, :seq_len, :], img_features[:, seq_len:, :]
    return img_features[:, 0::2, :], img_features[:, 1::2, :]


def assert_strict_road_prefix(order, seq_len):
    """Validate that no driver image appears before the complete road prefix."""
    expected = qwen_view_order(seq_len, road_first_image_order=True)
    if list(order) != expected:
        raise ValueError('strict Qwen runs require all road images before drivers')
