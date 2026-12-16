"""
Forensic feature extraction shared by TRAINING (Colab) and the APP (Windows).
Keep this file identical in both places so the model sees the same input.

- ELA  (Error Level Analysis): re-save as JPEG and amplify the difference.
       Edited regions usually have a different compression history.
- SRM  (Spatial Rich Model) high-pass filters: remove image content and keep
       the noise residual, where splicing / copy-move traces live.
"""
import io

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

# NOTE: no OpenCV on purpose - Windows "Smart App Control" blocks its DLL.
# Everything is done with NumPy + PyTorch + Pillow.


def resize_np(a: np.ndarray, size, mode: str = "area") -> np.ndarray:
    """Resize HxW or HxWxC float array to size=(w, h) with PyTorch."""
    w, h = size
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    t = t[None, None] if t.ndim == 2 else t.permute(2, 0, 1)[None]
    kw = {} if mode == "area" else {"align_corners": False}
    t = F.interpolate(t, size=(h, w), mode=mode, **kw)[0]
    return (t[0] if a.ndim == 2 else t.permute(1, 2, 0)).numpy()


_CMAPS = {
    "jet": [(0, 0, 128), (0, 0, 255), (0, 255, 255), (255, 255, 0), (255, 0, 0), (128, 0, 0)],
    "inferno": [(0, 0, 4), (40, 11, 84), (101, 21, 110), (159, 42, 99), (212, 72, 66),
                (245, 125, 21), (250, 193, 39), (252, 255, 164)],
}


def colormap(x: np.ndarray, name: str = "jet") -> np.ndarray:
    """Map values in [0,1] to an RGB uint8 image."""
    anchors = np.array(_CMAPS[name], dtype=np.float32)
    pos = np.linspace(0, 1, len(anchors))
    x = np.clip(x, 0, 1)
    rgb = np.stack([np.interp(x, pos, anchors[:, c]) for c in range(3)], -1)
    return rgb.astype(np.uint8)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_rgb(path_or_img):
    """Open any image (PNG, JPG, WEBP, ...) as RGB PIL image."""
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


ELA_QUALITIES = (75, 85, 95)


def ela(img: Image.Image, qualities=ELA_QUALITIES) -> np.ndarray:
    """
    Multi-quality Error Level Analysis -> uint8 RGB array, same size as img.

    Improvements over the classic single-quality ELA (quality 90, fixed x15 gain):
      1. Re-save at SEVERAL JPEG qualities and average -> edited regions stand out
         whatever quality the image was originally saved at (less noise, fewer false spots).
      2. Adaptive contrast: normalise by the 99.5th percentile instead of a fixed gain,
         so dark ELA maps (high-quality JPEG) and blown-out ones (low-quality) both look right.
      3. Light 3x3 smoothing removes single-pixel speckle but keeps region boundaries.
    """
    a = np.asarray(img, dtype=np.float32)
    acc = np.zeros_like(a)
    for q in qualities:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=int(q))
        buf.seek(0)
        acc += np.abs(a - np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32))
    acc /= len(qualities)
    t = torch.from_numpy(acc).permute(2, 0, 1)[None]
    acc = F.avg_pool2d(F.pad(t, (1, 1, 1, 1), mode="replicate"), 3, stride=1)[0].permute(1, 2, 0).numpy()
    hi = float(np.percentile(acc, 99.5)) + 1e-6
    return np.clip(acc / hi * 255.0, 0, 255).astype(np.uint8)


# Three classic SRM kernels (Fridrich & Kodovsky 2012; used by RGB-N, Zhou et al. CVPR 2018)
_SRM_KERNELS = [
    np.array([[0, 0, 0, 0, 0],
              [0, -1, 2, -1, 0],
              [0, 2, -4, 2, 0],
              [0, -1, 2, -1, 0],
              [0, 0, 0, 0, 0]], dtype=np.float32) / 4.0,
    np.array([[-1, 2, -2, 2, -1],
              [2, -6, 8, -6, 2],
              [-2, 8, -12, 8, -2],
              [2, -6, 8, -6, 2],
              [-1, 2, -2, 2, -1]], dtype=np.float32) / 12.0,
    np.array([[0, 0, 0, 0, 0],
              [0, 0, 0, 0, 0],
              [0, 1, -2, 1, 0],
              [0, 0, 0, 0, 0],
              [0, 0, 0, 0, 0]], dtype=np.float32) / 2.0,
]


def srm(img: Image.Image) -> np.ndarray:
    """SRM noise residual -> float32 array HxWx3 in roughly [-1, 1]."""
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    k = torch.from_numpy(np.stack(_SRM_KERNELS))[:, None]          # 3x1x5x5
    g = F.pad(torch.from_numpy(gray)[None, None], (2, 2, 2, 2), mode="reflect")
    res = F.conv2d(g, k)[0].permute(1, 2, 0).numpy()
    return np.clip(res, -3.0, 3.0) / 3.0  # truncation, as in the SRM literature


def srm_visual(img: Image.Image) -> np.ndarray:
    """SRM residual as a viewable uint8 image (for the app)."""
    r = np.abs(srm(img)).mean(-1)
    r = r / (r.max() + 1e-6)
    return colormap(r, "inferno")


def to_rgb_tensor_np(img: Image.Image, size: int) -> np.ndarray:
    """Resize + ImageNet normalisation -> CHW float32."""
    a = np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    a = (a - IMAGENET_MEAN) / IMAGENET_STD
    return a.transpose(2, 0, 1)


def build_forgery_inputs(img: Image.Image, size: int):
    """
    Inputs for the Dual-Stream network.
      rgb   : 3 x size x size   (content stream)
      noise : 6 x size x size   (ELA 3ch + SRM 3ch, forensic stream)
    ELA/SRM are computed at ORIGINAL resolution, then resized, so traces survive.
    """
    rgb = to_rgb_tensor_np(img, size)
    e = ela(img).astype(np.float32) / 255.0
    e = resize_np(e, (size, size))
    s = resize_np(srm(img), (size, size))
    noise = np.concatenate([e, s], axis=-1).transpose(2, 0, 1).astype(np.float32)
    return rgb.astype(np.float32), noise


def build_ela_input(img: Image.Image, size: int) -> np.ndarray:
    """Input for the BASELINE (ELA + ResNet), like most YouTube/Kaggle projects."""
    e = Image.fromarray(ela(img)).resize((size, size), Image.BILINEAR)
    a = np.asarray(e, dtype=np.float32) / 255.0
    a = (a - IMAGENET_MEAN) / IMAGENET_STD
    return a.transpose(2, 0, 1).astype(np.float32)
