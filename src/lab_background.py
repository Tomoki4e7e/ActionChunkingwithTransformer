"""Color a background with a single a*, b* pair at its original CIELAB lightness."""
import numpy as np


# sRGB, D65 reference white. Relative Y determines CIELAB L*.
RGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]])
WHITE = RGB_TO_XYZ.sum(axis=1)
XYZ_TO_RGB = np.linalg.inv(RGB_TO_XYZ)
DELTA = 6 / 29
LEVELS = np.linspace(0, 100, 1001)
SRGB = np.arange(256) / 255
LINEAR = np.where(SRGB <= 0.04045, SRGB / 12.92, ((SRGB + 0.055) / 1.055) ** 2.4)


def lab_f(x):
    return np.where(x > DELTA ** 3, np.cbrt(x), x / (3 * DELTA ** 2) + 4 / 29)


def lab_f_inverse(x):
    return np.where(x > DELTA, x ** 3, 3 * DELTA ** 2 * (x - 4 / 29))


def lightness_table():
    weights = RGB_TO_XYZ[1] / WHITE[1]
    y_gb = weights[1] * LINEAR[:, None] + weights[2] * LINEAR
    table = np.empty((256, 256, 256), dtype=np.float32)
    for red in range(256):
        table[red] = 116 * lab_f(weights[0] * LINEAR[red] + y_gb) - 16
    return table


def palette(color):
    fx, fy, fz = lab_f((RGB_TO_XYZ @ LINEAR[color]) / WHITE)
    # For each L*, shrink only the chroma when the target is outside the sRGB gamut.
    y = (LEVELS + 16) / 116

    def linear_rgb(scale):
        xyz = np.stack((lab_f_inverse(y + scale * (fx - fy)), lab_f_inverse(y),
                        lab_f_inverse(y + scale * (fz - fy))), axis=-1)
        return (xyz * WHITE) @ XYZ_TO_RGB.T

    low = np.zeros_like(y)
    high = np.ones_like(y)
    full = linear_rgb(high)
    low[((full >= 0) & (full <= 1)).all(axis=-1)] = 1
    for _ in range(10):
        mid = (low + high) / 2
        rgb = linear_rgb(mid)
        inside = ((rgb >= 0) & (rgb <= 1)).all(axis=-1)
        low = np.where(inside, mid, low)
        high = np.where(inside, high, mid)
    rgb = np.clip(linear_rgb(low), 0, 1)
    srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return np.rint(255 * srgb).astype(np.uint8)


def recolor(rgb, color, table):
    original = table[rgb[..., 0], rgb[..., 1], rgb[..., 2]]
    indices = np.rint(original * 10).astype(np.uint16)
    result = palette(color)[indices]
    actual = table[result[..., 0], result[..., 1], result[..., 2]]
    return result, np.abs(actual - original)
