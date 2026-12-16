"""
Tiny-ImageNet-C corruptions: the published 64x64 version of ImageNet-C (Hendrycks & Dietterich).

The standard ImageNet-C severities are tuned for 224x224 images and are much harsher on a 64x64 image.
Tiny-ImageNet-C re-tunes every corruption for 64x64, so results at 64x64 follow a public definition.

Parameters below are copied from the official script
  https://github.com/hendrycks/robustness/blob/master/ImageNet-C/create_c/make_tinyimagenet_c.py
The only difference: the original needs ImageMagick (`wand`) for motion blur and snow; here the pure-Python
motion blur from the `imagecorruptions` package is used instead (same radius/sigma/angle parameters).

Input and output: uint8 RGB arrays of shape (64, 64, 3). Randomness comes from the global numpy RNG
(the dataset seeds it per image, so the same image always gets the same corruption).
"""

import os
import warnings
from io import BytesIO

import cv2
import numpy as np
from PIL import Image as PILImage

SIZE = 64
NAMES = [
    "Gaussian Noise", "Shot Noise", "Impulse Noise", "Defocus Blur", "Glass Blur", "Motion Blur", "Zoom Blur",
    "Snow", "Frost", "Fog", "Brightness", "Contrast", "Elastic Transform", "Pixelate", "JPEG Compression",
]


def _ic():
    from src.corruptions import _load_imagecorruptions
    _load_imagecorruptions()                      # applies the NumPy/scikit-image compatibility shims
    import imagecorruptions.corruptions as ic
    return ic


def _disk(radius, alias_blur=0.1):
    if radius <= 8:
        L = np.arange(-8, 8 + 1)
        ksize = (3, 3)
    else:
        L = np.arange(-radius, radius + 1)
        ksize = (5, 5)
    X, Y = np.meshgrid(L, L)
    d = np.array((X ** 2 + Y ** 2) <= radius ** 2, dtype=np.float32)
    d /= np.sum(d)
    return cv2.GaussianBlur(d, ksize=ksize, sigmaX=alias_blur)


def _clipped_zoom(img, zoom_factor):
    from scipy.ndimage import zoom as scizoom
    h = img.shape[0]
    ch = int(np.ceil(h / zoom_factor))
    top = (h - ch) // 2
    img = scizoom(img[top:top + ch, top:top + ch], (zoom_factor, zoom_factor, 1), order=1)
    trim_top = (img.shape[0] - h) // 2
    return img[trim_top:trim_top + h, trim_top:trim_top + h]


def _gauss(x, sigma, **kw):
    from skimage.filters import gaussian
    return gaussian(x, sigma=sigma, **kw)


# ---- the 15 corruptions; x is a float image in [0, 255] scale unless noted -----------------------------------

def gaussian_noise(x, s):
    c = [0.04, 0.08, .12, .15, .18][s - 1]
    x = np.array(x) / 255.
    return np.clip(x + np.random.normal(size=x.shape, scale=c), 0, 1) * 255


def shot_noise(x, s):
    c = [250, 100, 50, 30, 15][s - 1]
    x = np.array(x) / 255.
    return np.clip(np.random.poisson(x * c) / c, 0, 1) * 255


def impulse_noise(x, s):
    import skimage as sk
    c = [.01, .02, .05, .08, .14][s - 1]
    x = sk.util.random_noise(np.array(x) / 255., mode='s&p', amount=c)
    return np.clip(x, 0, 1) * 255


def defocus_blur(x, s):
    c = [(0.5, 0.6), (1, 0.1), (1.5, 0.1), (2.5, 0.01), (3, 0.1)][s - 1]
    x = np.array(x) / 255.
    kernel = _disk(radius=c[0], alias_blur=c[1])
    ch = [cv2.filter2D(x[:, :, d], -1, kernel) for d in range(3)]
    return np.clip(np.array(ch).transpose((1, 2, 0)), 0, 1) * 255


def glass_blur(x, s):
    c = [(0.1, 1, 1), (0.5, 1, 1), (0.6, 1, 2), (0.7, 2, 1), (0.9, 2, 2)][s - 1]   # sigma, max_delta, iterations
    x = np.uint8(_gauss(np.array(x) / 255., c[0], channel_axis=-1) * 255)
    for _ in range(c[2]):
        for h in range(SIZE - c[1], c[1], -1):
            for w in range(SIZE - c[1], c[1], -1):
                dx, dy = np.random.randint(-c[1], c[1], size=(2,))
                hp, wp = h + dy, w + dx
                x[h, w], x[hp, wp] = x[hp, wp], x[h, w]      # same as the official script (numpy views)
    return np.clip(_gauss(x / 255., c[0], channel_axis=-1), 0, 1) * 255


def motion_blur(x, s):
    c = [(10, 1), (10, 1.5), (10, 2), (10, 2.5), (12, 3)][s - 1]                     # radius, sigma
    out = _ic()._motion_blur(np.array(x), radius=c[0], sigma=c[1], angle=np.random.uniform(-45, 45))
    return np.clip(out, 0, 255)


def zoom_blur(x, s):
    c = [np.arange(1, 1.06, 0.01), np.arange(1, 1.11, 0.01), np.arange(1, 1.16, 0.01),
         np.arange(1, 1.21, 0.01), np.arange(1, 1.26, 0.01)][s - 1]
    x = (np.array(x) / 255.).astype(np.float32)
    out = np.zeros_like(x)
    for z in c:
        out += _clipped_zoom(x, z)
    return np.clip((x + out) / (len(c) + 1), 0, 1) * 255


def snow(x, s):
    c = [(0.1, 0.2, 1, 0.6, 8, 3, 0.8), (0.1, 0.2, 1, 0.5, 10, 4, 0.8), (0.15, 0.3, 1.75, 0.55, 10, 4, 0.7),
         (0.25, 0.3, 2.25, 0.6, 12, 6, 0.65), (0.3, 0.3, 1.25, 0.65, 14, 12, 0.6)][s - 1]
    x = np.array(x, dtype=np.float32) / 255.
    layer = np.random.normal(size=x.shape[:2], loc=c[0], scale=c[1])
    layer = _clipped_zoom(layer[..., np.newaxis], c[2])
    layer[layer < c[3]] = 0
    layer = np.clip(layer.squeeze(), 0, 1)
    layer = _ic()._motion_blur(layer, radius=c[4], sigma=c[5], angle=np.random.uniform(-135, -45))
    layer = (np.round(layer * 255).astype(np.uint8) / 255.)[..., np.newaxis][:SIZE, :SIZE, :]
    x = c[6] * x + (1 - c[6]) * np.maximum(x, cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).reshape(SIZE, SIZE, 1) * 1.5 + 0.5)
    return np.clip(x + layer + np.rot90(layer, k=2), 0, 1) * 255


def frost(x, s):
    ic_dir = os.path.dirname(_ic().__file__)
    c = [(1, 0.3), (0.9, 0.4), (0.8, 0.45), (0.75, 0.5), (0.7, 0.55)][s - 1]
    idx = np.random.randint(5)
    name = ['frost1.png', 'frost2.png', 'frost3.png', 'frost4.jpg', 'frost5.jpg', 'frost6.jpg'][idx]
    fr = cv2.imread(os.path.join(ic_dir, "frost", name))
    fr = cv2.resize(fr, (0, 0), fx=0.3, fy=0.3)
    xs, ys = np.random.randint(0, fr.shape[0] - SIZE), np.random.randint(0, fr.shape[1] - SIZE)
    fr = fr[xs:xs + SIZE, ys:ys + SIZE][..., [2, 1, 0]]
    return np.clip(c[0] * np.array(x) + c[1] * fr, 0, 255)


def fog(x, s):
    c = [(.4, 3), (.7, 3), (1, 2.5), (1.5, 2), (2, 1.75)][s - 1]
    x = np.array(x) / 255.
    max_val = x.max()
    x = x + c[0] * _ic().plasma_fractal(mapsize=SIZE, wibbledecay=c[1])[:SIZE, :SIZE][..., np.newaxis]
    return np.clip(x * max_val / (max_val + c[0]), 0, 1) * 255


def brightness(x, s):
    import skimage as sk
    c = [.1, .2, .3, .4, .5][s - 1]
    x = sk.color.rgb2hsv(np.array(x) / 255.)
    x[:, :, 2] = np.clip(x[:, :, 2] + c, 0, 1)
    return np.clip(sk.color.hsv2rgb(x), 0, 1) * 255


def contrast(x, s):
    c = [.4, .3, .2, .1, 0.05][s - 1]
    x = np.array(x) / 255.
    means = np.mean(x, axis=(0, 1), keepdims=True)
    return np.clip((x - means) * c + means, 0, 1) * 255


def elastic_transform(image, s):
    from scipy.ndimage import map_coordinates
    n = SIZE
    c = [(n * 0, n * 0, n * 0.08), (n * 0.05, n * 0.3, n * 0.06), (n * 0.1, n * 0.08, n * 0.06),
         (n * 0.1, n * 0.03, n * 0.03), (n * 0.16, n * 0.03, n * 0.02)][s - 1]
    image = np.array(image, dtype=np.float32) / 255.
    shape = image.shape
    shape_size = shape[:2]
    center_square = np.float32(shape_size) // 2
    square_size = min(shape_size) // 3
    pts1 = np.float32([center_square + square_size,
                       [center_square[0] + square_size, center_square[1] - square_size],
                       center_square - square_size])
    pts2 = pts1 + np.random.uniform(-c[2], c[2], size=pts1.shape).astype(np.float32)
    M = cv2.getAffineTransform(pts1, pts2)
    image = cv2.warpAffine(image, M, shape_size[::-1], borderMode=cv2.BORDER_REFLECT_101)
    dx = (_gauss(np.random.uniform(-1, 1, size=shape[:2]), c[1], mode='reflect', truncate=3) * c[0]).astype(np.float32)
    dy = (_gauss(np.random.uniform(-1, 1, size=shape[:2]), c[1], mode='reflect', truncate=3) * c[0]).astype(np.float32)
    dx, dy = dx[..., np.newaxis], dy[..., np.newaxis]
    x, y, z = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]), np.arange(shape[2]))
    idx = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1)), np.reshape(z, (-1, 1))
    return np.clip(map_coordinates(image, idx, order=1, mode='reflect').reshape(shape), 0, 1) * 255


def pixelate(x, s):
    c = [0.9, 0.8, 0.7, 0.6, 0.5][s - 1]
    im = PILImage.fromarray(np.uint8(x))
    im = im.resize((int(SIZE * c), int(SIZE * c)), PILImage.BOX).resize((SIZE, SIZE), PILImage.BOX)
    return np.array(im)


def jpeg_compression(x, s):
    c = [65, 58, 50, 40, 25][s - 1]
    buf = BytesIO()
    PILImage.fromarray(np.uint8(x)).save(buf, 'JPEG', quality=c)
    return np.array(PILImage.open(buf))


_FUNCS = {
    "gaussian noise": gaussian_noise, "shot noise": shot_noise, "impulse noise": impulse_noise,
    "defocus blur": defocus_blur, "glass blur": glass_blur, "motion blur": motion_blur, "zoom blur": zoom_blur,
    "snow": snow, "frost": frost, "fog": fog, "brightness": brightness, "contrast": contrast,
    "elastic transform": elastic_transform, "pixelate": pixelate, "jpeg compression": jpeg_compression,
}


def has(name: str) -> bool:
    return str(name).strip().lower() in _FUNCS


def tiny_corrupt(u8: np.ndarray, name: str, severity: int) -> np.ndarray:
    """u8: uint8 RGB (64, 64, 3) -> corrupted uint8 RGB of the same shape."""
    if u8.shape[:2] != (SIZE, SIZE):
        raise ValueError(f"Tiny-ImageNet-C corruptions are defined for {SIZE}x{SIZE} images, got {u8.shape[:2]}.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = _FUNCS[str(name).strip().lower()](u8, int(severity))
    return np.uint8(np.clip(out, 0, 255))
