"""
Training library for the ELE 361 project (runs on Google Colab GPU).

  Part A  AI-image detector     : real photo  vs  AI-generated
  Part B  Forgery detector      : authentic   vs  edited  (+ pixel mask)  [CASIA v2]
  Baselines / ablations          : for the "Baseline vs Proposed" table in the paper

Every function saves a .pth file in the exact format the Windows app loads:
  {"state_dict": ..., "config": {"img_size", "threshold", "metrics", ...}}
"""
import io
import os
import json
import math
import time
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)

from core.forensics import load_rgb, to_rgb_tensor_np, build_forgery_inputs, build_ela_input
from core.nets import AIGeneratedDetector, DualStreamForgeryNet, BaselineELAResNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- augmentation
def jpeg(img: Image.Image, q: int) -> Image.Image:
    b = io.BytesIO(); img.save(b, "JPEG", quality=int(q)); b.seek(0)
    return Image.open(b).convert("RGB")


def random_crop(img: Image.Image, min_scale=0.6, aspect=0.25) -> Image.Image:
    """Random crop; width and height scaled slightly differently -> portrait / landscape / square variety."""
    w, h = img.size
    s = random.uniform(min_scale, 1.0)
    sw, sh = min(1.0, s * random.uniform(1 - aspect, 1 + aspect)), min(1.0, s * random.uniform(1 - aspect, 1 + aspect))
    cw, ch = max(32, int(w * sw)), max(32, int(h * sh))
    x, y = random.randint(0, w - cw), random.randint(0, h - ch)
    return img.crop((x, y, x + cw, y + ch))


# ---- real-world camera / internet degradations (size-preserving, so masks stay aligned) ----
from PIL import ImageFilter, ImageEnhance, ImageOps


def _pixelate(img, f):
    w, h = img.size
    small = img.resize((max(8, int(w * f)), max(8, int(h * f))), random.choice([Image.NEAREST, Image.BILINEAR]))
    return small.resize((w, h), random.choice([Image.NEAREST, Image.BILINEAR, Image.BICUBIC]))


def _noise(img, sigma):
    a = np.asarray(img, dtype=np.float32)
    a = a + np.random.normal(0, sigma, a.shape).astype(np.float32)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _gamma(img, g):
    a = np.asarray(img, dtype=np.float32) / 255.0
    return Image.fromarray((np.clip(a ** g, 0, 1) * 255).astype(np.uint8))


def webcam(img, rng=random):
    """Laptop-webcam look: low resolution, sensor noise, soft focus, strong JPEG, odd exposure."""
    img = _pixelate(img, rng.uniform(0.3, 0.6))
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.2)))
    img = _noise(img, rng.uniform(3, 10))
    img = _gamma(img, rng.uniform(0.7, 1.6))
    return jpeg(img, rng.randint(55, 85))


def degrade(img: Image.Image, strength=1.0) -> Image.Image:
    """Random mix of what real photos go through. Applied to BOTH classes so the model
    learns the real difference, not 'bad quality = AI'."""
    r = random.random
    if r() < 0.15 * strength:
        return webcam(img)
    if r() < 0.25 * strength:
        img = _pixelate(img, random.uniform(0.2, 0.7))                      # pixelated / re-scaled
    if r() < 0.25 * strength:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 2.0)))  # out of focus / motion
    if r() < 0.25 * strength:
        img = _noise(img, random.uniform(2, 12))                           # sensor noise (low light)
    if r() < 0.3 * strength:
        img = _gamma(img, random.uniform(0.5, 1.8))                         # dark / bright exposure
    if r() < 0.2 * strength:
        img = ImageEnhance.Color(img).enhance(random.uniform(0.5, 1.6))    # phone colour processing
    if r() < 0.15 * strength:
        img = img.filter(ImageFilter.UnsharpMask(2, random.randint(50, 150), 2))  # phone sharpening
    if r() < 0.6 * strength:
        img = jpeg(img, random.randint(35, 95))                             # WhatsApp / web JPEG
    return img


# ---- multi-resolution training: every size from tiny thumbnails to big photos ----
SCALE_P = 0.5               # share of training images re-sized to a RANDOM resolution (set from the notebook)
AI_SCALE = (48, 2048)       # AI detector: longest side anywhere from 48 px to 2048 px
F_SCALE = (96, 1280)        # forgery detector: 96..1280 px (forensic traces need >= ~96 px; ELA runs at full size)
NATIVE_P = 0.25             # AI detector: share of training images cropped at NATIVE resolution (no resizing)
FORMAT_P = 0.15             # share re-saved as WEBP / PNG-like (different file formats)
_RESAMPLE = [Image.NEAREST, Image.BILINEAR, Image.BICUBIC, Image.BOX, Image.LANCZOS]


def random_scale(img, lo=48, hi=2048, max_up=2.0, rng=random):
    """Re-size to a random longest side drawn LOG-uniformly between `lo` and `hi`
    (so small, medium and large sizes are all equally common). Up-scaling (max x2) imitates
    zoomed / AI-upscaled pictures, down-scaling imitates thumbnails, old phones and screenshots."""
    w, h = img.size; L = max(w, h)
    top = max(lo, min(hi, int(L * max_up)))
    side = int(round(math.exp(rng.uniform(math.log(lo), math.log(top)))))
    if side == L:
        return img
    s = side / L
    img = img.resize((max(8, int(w * s)), max(8, int(h * s))), rng.choice(_RESAMPLE))
    return jpeg(img, rng.randint(50, 95)) if (s < 1 and rng.random() < 0.5) else img


def low_res(img, side=None, rng=random):
    """Shrink so the longest side is `side` pixels (used by the tests)."""
    im = img.copy(); im.thumbnail((side, side), Image.BILINEAR)
    return im


def native_crop(img, size, rng=random):
    """Crop a size x size patch WITHOUT resizing: keeps the original pixels of big images
    (AI generators leave fine high-frequency traces that resizing would wipe out)."""
    w, h = img.size
    if min(w, h) < size * 1.2:
        return img
    x, y = rng.randint(0, w - size), rng.randint(0, h - size)
    return img.crop((x, y, x + size, y + size))


def other_format(img, rng=random):
    """Same picture, different file format: WEBP (lossy) or lossless PNG-style (no recompression)."""
    if rng.random() < 0.7:
        b = io.BytesIO(); img.save(b, "WEBP", quality=rng.randint(40, 95)); b.seek(0)
        return Image.open(b).convert("RGB")
    return img


def color_jitter(img, s=1.0):
    """Brightness / contrast / saturation changes (camera + editing apps)."""
    img = ImageEnhance.Brightness(img).enhance(random.uniform(1 - 0.3 * s, 1 + 0.3 * s))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(1 - 0.3 * s, 1 + 0.3 * s))
    return ImageEnhance.Color(img).enhance(random.uniform(1 - 0.4 * s, 1 + 0.4 * s))


def augment_classifier(img, size=256):
    """Training augmentation for the AI detector: many 'forms' of the same picture."""
    r = random.random
    if r() < NATIVE_P:
        img = native_crop(img, size)                # original pixels of big images
    elif r() < 0.7:
        img = random_crop(img)
    if r() < 0.5: img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if r() < 0.25: img = img.rotate(random.uniform(-10, 10), resample=Image.BILINEAR, expand=False)
    if r() < 0.4: img = color_jitter(img)
    if r() < 0.05: img = ImageOps.grayscale(img).convert("RGB")
    if r() < SCALE_P: img = random_scale(img, *AI_SCALE, max_up=2.0)
    if r() < FORMAT_P: img = other_format(img)
    return img


def augment_pair(img, m, y):
    """Training augmentation for the forgery detector. Geometric changes are applied to the image
    AND its mask together so the mask stays correct."""
    r = random.random
    if r() < 0.5:
        img, m = img.transpose(Image.FLIP_LEFT_RIGHT), m.transpose(Image.FLIP_LEFT_RIGHT)
    if r() < 0.2:
        op = random.choice([Image.ROTATE_90, Image.ROTATE_180, Image.ROTATE_270])
        img, m = img.transpose(op), m.transpose(op)
    if r() < 0.4:                                   # random crop, but never crop away the whole forgery
        w, h = img.size; sc = random.uniform(0.6, 1.0)
        cw, ch = max(64, int(w * sc)), max(64, int(h * sc))
        x0, y0 = random.randint(0, w - cw), random.randint(0, h - ch)
        mc = m.crop((x0, y0, x0 + cw, y0 + ch))
        if y == 0 or np.asarray(mc).max() > 127:
            img, m = img.crop((x0, y0, x0 + cw, y0 + ch)), mc
    if r() < 0.3: img = color_jitter(img, 0.6)
    if r() < SCALE_P:                               # any resolution: image and mask re-sized together
        img = random_scale(img, *F_SCALE, max_up=1.5)
        m = m.resize(img.size, Image.NEAREST)
    if r() < FORMAT_P: img = other_format(img)
    return img, m


def perturb(img: Image.Image, kind: str) -> Image.Image:
    """Real-world degradations for the robustness table (deterministic per image)."""
    if kind == "clean":
        return img
    rs = random.Random(hash(img.size) % 10000)
    if kind == "pixelated":
        return _pixelate(img, 0.3)
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(1.5))
    if kind == "noise":
        return _noise(img, 8)
    if kind == "lowlight":
        return jpeg(_noise(_gamma(img, 1.8), 6), 80)
    if kind == "webcam":
        return webcam(img, rs)
    if kind == "jpeg75":
        return jpeg(img, 75)
    if kind == "jpeg50":
        return jpeg(img, 50)
    if kind == "resize50":
        w, h = img.size
        return img.resize((max(32, w // 2), max(32, h // 2)), Image.BILINEAR)
    if kind.startswith("lowres"):        # e.g. lowres128 / lowres64 = longest side in pixels
        return low_res(img, int(kind[6:]))
    if kind == "upscale2x":
        w, h = img.size
        return img.resize((w * 2, h * 2), Image.BICUBIC)
    if kind == "webp":
        b = io.BytesIO(); img.save(b, "WEBP", quality=70); b.seek(0)
        return Image.open(b).convert("RGB")
    if kind == "whatsapp":  # downscale to 1600px max + JPEG 70 (similar to messaging apps)
        im = img.copy(); im.thumbnail((1600, 1600))
        return jpeg(im, 70)
    raise ValueError(kind)


# ----------------------------------------------------------------------------- metrics
def cls_metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int); p = np.nan_to_num(np.asarray(p, dtype=np.float64), nan=0.5)
    yhat = (p >= thr).astype(int)
    out = {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
    }
    out["auc"] = roc_auc_score(y, p) if len(set(y.tolist())) > 1 else float("nan")
    out = {k: round(float(v), 4) for k, v in out.items()}
    # confusion matrix (counts) so the report can show exactly what was missed / wrongly flagged
    out.update({"tp": int(((yhat == 1) & (y == 1)).sum()), "fp": int(((yhat == 1) & (y == 0)).sum()),
                "fn": int(((yhat == 0) & (y == 1)).sum()), "tn": int(((yhat == 0) & (y == 0)).sum())})
    return out


def best_threshold(y, p, metric="f1", lo=0.05, hi=0.95):
    """Decision threshold chosen on the VALIDATION set (never on test).
       metric="f1"     -> maximises F1 = best balance of precision and recall (default)
       metric="youden" -> maximises TPR - FPR (balanced accuracy), the v1 behaviour"""
    y = np.asarray(y).astype(int); p = np.nan_to_num(np.asarray(p, dtype=np.float64), nan=0.5)
    if metric == "youden":
        fpr, tpr, thr = roc_curve(y, p)
        return float(np.clip(thr[int(np.argmax(tpr - fpr))], lo, hi))
    grid = np.round(np.arange(lo, hi + 1e-9, 0.01), 2)    # same range the app allows -> test numbers = app behaviour
    f1s = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])



# ============================================================================= optimizer + learning-rate schedule
BACKBONE_PREFIXES = ("rgb_enc.", "noise_enc.", "rgb.", "freq.", "net.")   # pretrained EfficientNet / ResNet parts
HEAD_KEYS = ("classifier", "net.fc.")            # final output layers inside timm models count as NEW layers


def make_optimizer(model, lr, backbone_lr_mult=0.1, weight_decay=1e-2):
    """AdamW with 4 parameter groups:
       - pretrained backbone gets a 10x SMALLER learning rate (it already knows good features, don't destroy them)
       - new layers (fusion, decoder, heads, high-pass) get the full learning rate
       - biases and BatchNorm weights get NO weight decay (decaying them only hurts)"""
    groups = {}
    for name, prm in model.named_parameters():
        if not prm.requires_grad:
            continue
        is_bb = name.startswith(BACKBONE_PREFIXES) and not any(k in name for k in HEAD_KEYS)
        no_decay = prm.ndim <= 1
        key = ("backbone" if is_bb else "new") + ("_nodecay" if no_decay else "")
        if key not in groups:
            groups[key] = {"params": [], "name": key, "lr": lr * (backbone_lr_mult if is_bb else 1.0),
                           "weight_decay": 0.0 if no_decay else weight_decay}
        groups[key]["params"].append(prm)
    opt = torch.optim.AdamW(list(groups.values()), lr=lr, betas=(0.9, 0.999))
    for g in opt.param_groups:
        g["initial_lr"] = g["lr"]
    return opt


class LRSchedule:
    """One object that handles the learning rate for the whole run.
       schedule="plateau" (default): short linear WARM-UP, then ReduceLROnPlateau on the validation score
                                     (LR x0.5 when the score stops improving) + EARLY STOPPING.
       schedule="onecycle":          the old behaviour (OneCycleLR), kept for comparison."""

    def __init__(self, opt, schedule, epochs, steps_per_epoch, warmup_epochs=0.5,
                 plateau_factor=0.5, plateau_patience=1, min_lr=1e-6, early_stop=3):
        self.opt, self.kind, self.early_stop = opt, schedule, early_stop
        self.warmup_steps = int(warmup_epochs * steps_per_epoch) if schedule == "plateau" else 0
        self.step_no = 0
        if schedule == "onecycle":
            self.inner = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=[g["initial_lr"] for g in opt.param_groups],
                total_steps=epochs * steps_per_epoch, pct_start=0.1)
        elif schedule == "plateau":
            self.inner = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="max", factor=plateau_factor, patience=plateau_patience,
                threshold=1e-3, min_lr=[min_lr * (g["initial_lr"] / max(x["initial_lr"] for x in opt.param_groups))
                                         for g in opt.param_groups])
        else:
            raise ValueError("schedule must be 'plateau' or 'onecycle'")

    def batch_end(self):
        self.step_no += 1
        if self.kind == "onecycle":
            self.inner.step()
        elif self.step_no <= self.warmup_steps:            # linear warm-up from 10% to 100%
            f = 0.1 + 0.9 * self.step_no / self.warmup_steps
            for g in self.opt.param_groups:
                g["lr"] = g["initial_lr"] * f

    def epoch_end(self, val_score):
        if self.kind == "plateau" and self.step_no >= self.warmup_steps:
            self.inner.step(val_score)

    def should_stop(self, hist):
        """Early stopping: no improvement of the validation score for `early_stop` epochs."""
        if self.kind != "plateau" or not self.early_stop or not hist:
            return False
        best_ep = max(range(len(hist)), key=lambda i: hist[i]["score"])
        return len(hist) - 1 - best_ep >= self.early_stop

    def lrs(self):
        return {g["name"]: g["lr"] for g in self.opt.param_groups}

    def state_dict(self):
        return {"kind": self.kind, "step_no": self.step_no, "inner": self.inner.state_dict()}

    def load_state_dict(self, d):
        if d.get("kind") != self.kind:
            raise ValueError("schedule type changed")
        self.step_no = d["step_no"]; self.inner.load_state_dict(d["inner"])



# ============================================================================= freezing (transfer learning)
INPUT_BLOCKS = ("conv_stem", "bn1", "blocks.0.", "blocks.1.")   # EfficientNet "input layers": stem + first 2 blocks
# Only the CNNs that look at a NORMAL photo are frozen (that is what ImageNet pre-training knows).
# The forensic streams (ELA/SRM noise for the forgery model, high-pass for the AI model) get inputs
# ImageNet never saw: freezing their BatchNorm makes activations explode (loss = nan), so they always train.
FREEZABLE_PREFIXES = ("rgb_enc.", "rgb.", "net.")


def set_trainable(model, freeze=None):
    """freeze=None       -> everything trains
       freeze="backbone" -> STAGE 1: the whole pretrained CNN is frozen, only the new layers learn
                            (fusion, decoder, output heads, high-pass filter)
       freeze="input"    -> STAGE 2 (fine-tuning): only the INPUT layers of the CNN stay frozen
                            (stem + first 2 blocks = generic edges/colours), deeper layers + outputs adapt
       Returns (trainable, total) parameter counts."""
    for name, prm in model.named_parameters():
        is_bb = name.startswith(FREEZABLE_PREFIXES) and not any(k in name for k in HEAD_KEYS)
        if freeze == "backbone":
            prm.requires_grad = not is_bb
        elif freeze == "input":
            sub = name.split(".", 1)[1] if is_bb else ""
            prm.requires_grad = not (is_bb and sub.startswith(INPUT_BLOCKS))
        else:
            prm.requires_grad = True
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tr, sum(p.numel() for p in model.parameters())


def freeze_bn_stats(model):
    """Frozen BatchNorm layers keep their ImageNet statistics (call after model.train())."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def clip_and_step(scaler, opt, model, max_norm=1.0):
    """Gradient clipping (stops rare exploding updates, important with mixed precision)."""
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm)
    scaler.step(opt); scaler.update()

# ============================================================================= checkpoints (resume after disconnect)
def _save_ckpt(path, model, opt, sched, scaler, ep, best, best_state, hist, epochs):
    if not path:
        return
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": scaler.state_dict(), "epoch": ep, "best": best, "best_state": best_state,
                "hist": hist, "epochs": epochs}, tmp)
    os.replace(tmp, path)          # atomic: a disconnect during saving never corrupts the old checkpoint


def _load_ckpt(path, model, opt, sched, scaler, epochs, log):
    """Returns (start_epoch, best, best_state, hist). Starts from 0 if no usable checkpoint."""
    if not path or not os.path.exists(path):
        return 0, -1, None, []
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("epochs") != epochs:
        log(f"checkpoint was for {ck.get('epochs')} epochs, now {epochs} -> starting fresh")
        return 0, -1, None, []
    try:
        sched.load_state_dict(ck["sched"]); opt.load_state_dict(ck["opt"])
    except (ValueError, KeyError, TypeError):
        log("checkpoint used a different optimizer / LR schedule -> starting fresh")
        return 0, -1, None, []
    model.load_state_dict(ck["model"]); scaler.load_state_dict(ck["scaler"])
    log(f"🔁 resuming from checkpoint: {ck['epoch']} of {epochs} epochs already done")
    return ck["epoch"], ck["best"], ck["best_state"], ck["hist"]


# ============================================================================= PART A: AI detector
class AIDataset(Dataset):
    """items: list of (PIL-loader-or-path, label)  label 1 = AI-generated, 0 = real."""

    def __init__(self, items, img_size=256, train=False, perturbation="clean", degrade_p=0.7):
        self.items, self.size, self.train, self.pert = items, img_size, train, perturbation
        self.degrade_p = degrade_p

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        src, y = self.items[i]
        img = load_rgb(src() if callable(src) else src)
        if self.train:
            img = augment_classifier(img, self.size)
            # degradations on BOTH classes: stops shortcuts like "PNG = AI" or "blurry = AI"
            if random.random() < self.degrade_p:
                img = degrade(img)
        else:
            img = perturb(img, self.pert)
        x = torch.from_numpy(to_rgb_tensor_np(img, self.size))
        return x, torch.tensor(float(y))


class RGBOnlyDetector(nn.Module):
    """Ablation / baseline for Part A: same backbone, NO high-pass stream."""

    def __init__(self, pretrained=True):
        super().__init__()
        import timm
        self.net = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=1)

    def forward(self, x):
        return self.net(x).squeeze(1)


@torch.no_grad()
def predict_cls(model, loader, two_inputs=False):
    model.eval(); ys, ps = [], []
    for batch in loader:
        if two_inputs:
            rgb, noise, y = batch[0].to(DEVICE), batch[1].to(DEVICE), batch[3]
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                logit, _ = model(rgb, noise)
        else:
            x, y = batch[0].to(DEVICE), batch[1]
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                logit = model(x)
        ps.append(torch.sigmoid(logit.float()).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def train_classifier(model, train_items, val_items, epochs=8, lr=3e-4, bs=32, img_size=256,
                     workers=2, log=print, ckpt_path=None, pos_weight=None,
                     schedule="plateau", backbone_lr_mult=0.1, warmup_epochs=0.5,
                     plateau_patience=1, plateau_factor=0.5, early_stop=3, max_grad_norm=1.0,
                     freeze=None, label_smooth=0.05, weight_decay=1e-2, train_eval_n=1000, thr_metric="f1",
                     thr_range=(0.05, 0.95)):
    model = model.to(DEVICE)
    tr, tot_p = set_trainable(model, freeze)
    log(f"trainable parameters: {tr:,} / {tot_p:,}  (freeze={freeze})")
    te = DataLoader(AIDataset(random.Random(0).sample(train_items, min(train_eval_n, len(train_items))), img_size),
                    bs, num_workers=workers)                       # fixed train subset, NO augmentation -> overfitting check
    tl = DataLoader(AIDataset(train_items, img_size, train=True), bs, shuffle=True,
                    num_workers=workers, drop_last=True, pin_memory=True)
    vl = DataLoader(AIDataset(val_items, img_size), bs, num_workers=workers)
    opt = make_optimizer(model, lr, backbone_lr_mult, weight_decay)
    sched = LRSchedule(opt, schedule, epochs, len(tl), warmup_epochs, plateau_factor, plateau_patience,
                       early_stop=early_stop)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    start, best, best_state, hist = _load_ckpt(ckpt_path, model, opt, sched, scaler, epochs, log)
    for ep in range(start, epochs):
        model.train(); freeze_bn_stats(model); t0 = time.time(); tot = 0; done = 0; skipped = 0
        for x, y in tl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE)
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                pw = None if pos_weight is None else torch.tensor(float(pos_weight), device=DEVICE)
                ys = y * (1 - label_smooth) + 0.5 * label_smooth          # label smoothing -> less over-confident
                loss = F.binary_cross_entropy_with_logits(model(x).float(), ys, pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):                  # safety net: never learn from a broken batch
                skipped += 1; opt.zero_grad(set_to_none=True); sched.batch_end(); continue
            scaler.scale(loss).backward(); clip_and_step(scaler, opt, model, max_grad_norm); sched.batch_end()
            tot += loss.item(); done += 1
        y, p = predict_cls(model, vl)
        m = cls_metrics(y, p)
        ty, tp_ = predict_cls(model, te); mt = cls_metrics(ty, tp_)
        score = m["auc"]
        lr_now = sched.lrs()
        hist.append({"epoch": ep + 1, "loss": tot / max(done, 1), "skipped_batches": skipped, "score": score, "lr": lr_now,
                     "train_accuracy": mt["accuracy"], "train_f1": mt["f1"], **m})
        log(f"epoch {ep + 1}/{epochs}  loss {tot / max(done, 1):.4f}{f' ({skipped} bad batches skipped)' if skipped else ''}  train acc {mt['accuracy']:.4f}  val acc {m['accuracy']:.4f}  "
            f"gap {mt['accuracy'] - m['accuracy']:+.3f}  val F1 {m['f1']:.4f}  auc {m['auc']:.4f}  lr(new) {lr_now.get('new', 0):.1e}  lr(backbone) {lr_now.get('backbone', 0):.1e}  "
            f"({time.time() - t0:.0f}s)")
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        sched.epoch_end(score)
        _save_ckpt(ckpt_path, model, opt, sched, scaler, ep + 1, best, best_state, hist, epochs)
        if sched.should_stop(hist):
            log(f"⏹ early stopping: validation AUC did not improve for {sched.early_stop} epochs"); break
    model.load_state_dict(best_state)
    y, p = predict_cls(model, vl)
    return model, best_threshold(y, p, thr_metric, *thr_range), hist


# ============================================================================= PART B: forgery (CASIA v2)
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def index_casia(root):
    """
    Find authentic (Au*) and tampered (Tp*) images and their ground-truth masks (*_gt.*)
    anywhere under `root`. Works with the common Kaggle/GitHub layouts of CASIA v2.
    Returns list of (image_path, mask_path_or_None, label)  label 1 = tampered.
    """
    imgs, masks = [], {}
    for d, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith(IMG_EXT):
                continue
            p = os.path.join(d, f)
            stem = os.path.splitext(f)[0]
            if stem.lower().endswith("_gt"):
                masks[stem[:-3]] = p
            elif f.startswith("Au") or f.startswith("Tp"):
                imgs.append(p)
    items = []
    for p in sorted(set(imgs)):
        stem = os.path.splitext(os.path.basename(p))[0]
        if os.path.basename(p).startswith("Au"):
            items.append((p, None, 0))
        elif stem in masks:
            items.append((p, masks[stem], 1))
    return items


def _shape_mask(w, h, rng):
    """Random rectangle / ellipse / polygon mask of size w x h, softly feathered."""
    m = Image.new("L", (w, h), 0)
    from PIL import ImageDraw
    d = ImageDraw.Draw(m)
    k = rng.random()
    if k < 0.35:
        d.rectangle([0, 0, w - 1, h - 1], fill=255)
    elif k < 0.7:
        d.ellipse([0, 0, w - 1, h - 1], fill=255)
    else:
        n = rng.randint(5, 9)
        pts = []
        for i in range(n):
            a = 2 * math.pi * i / n + rng.uniform(-0.3, 0.3)
            rr = rng.uniform(0.55, 1.0)
            pts.append((w / 2 + rr * w / 2 * math.cos(a), h / 2 + rr * h / 2 * math.sin(a)))
        d.polygon(pts, fill=255)
    return m


def synth_forgery(img: Image.Image, donor: Image.Image, rng=random):
    """
    Create a manipulated image on the fly + its ground-truth mask.
      splice    : paste a region from another photo (different camera / compression)
      copy-move : copy a region of the same photo to another place
    Returns (image, mask L-image).
    """
    W, H = img.size
    src = donor if (donor is not None and rng.random() < 0.65) else img
    sw, sh = src.size
    frac = rng.uniform(0.06, 0.3)                                   # area fraction of the pasted region
    w = max(16, int(W * math.sqrt(frac) * rng.uniform(0.7, 1.3)))
    h = max(16, int(H * math.sqrt(frac) * rng.uniform(0.7, 1.3)))
    w, h = min(w, sw - 1, W - 1), min(h, sh - 1, H - 1)
    sx, sy = rng.randint(0, sw - w), rng.randint(0, sh - h)
    patch = src.crop((sx, sy, sx + w, sy + h))
    if src is donor and rng.random() < 0.7:
        patch = jpeg(patch, rng.randint(50, 90))                    # different compression history
    if rng.random() < 0.3:
        patch = ImageEnhance.Brightness(patch).enhance(rng.uniform(0.85, 1.15))
    shape = _shape_mask(w, h, rng)
    soft = shape.filter(ImageFilter.GaussianBlur(rng.uniform(0, 3)))
    x, y = rng.randint(0, W - w), rng.randint(0, H - h)
    out = img.copy()
    out.paste(patch, (x, y), soft)
    mask = Image.new("L", (W, H), 0)
    mask.paste(shape, (x, y))
    return jpeg(out, rng.randint(80, 97)), mask


class ForgeryDataset(Dataset):
    def __init__(self, items, img_size=384, train=False, perturbation="clean",
                 donors=None, synth_p=0.0, degrade_p=0.0, synth_seed=None):
        """
        donors   : list of authentic image paths used as splice sources
        synth_p  : probability that an authentic training image is turned into a synthetic forgery
        synth_seed: if set, EVERY authentic image becomes a deterministic synthetic forgery (test set)
        """
        self.items, self.size, self.train, self.pert = items, img_size, train, perturbation
        self.donors, self.synth_p, self.degrade_p, self.synth_seed = donors or [], synth_p, degrade_p, synth_seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, mp, y = self.items[i]
        img = load_rgb(p)
        if mp is not None:
            m = Image.open(mp).convert("L").resize(img.size, Image.NEAREST)
        else:
            m = Image.new("L", img.size, 0)
        if y == 0 and self.donors and (self.synth_seed is not None or (self.train and random.random() < self.synth_p)):
            rng = random.Random(self.synth_seed * 100003 + i) if self.synth_seed is not None else random
            donor = load_rgb(self.donors[rng.randrange(len(self.donors))])
            img, m = synth_forgery(img, donor, rng)
            y = 1
        if self.train and self.degrade_p and random.random() < self.degrade_p:
            img = degrade(img, strength=0.6)                          # size-preserving -> mask stays aligned
        if self.train:
            img, m = augment_pair(img, m, y)
            if random.random() < 0.3:  # mild JPEG so traces survive real-world compression
                img = jpeg(img, random.randint(75, 95))
        else:
            img = perturb(img, self.pert)
            m = m.resize(img.size, Image.NEAREST)
        rgb, noise = build_forgery_inputs(img, self.size)
        m = np.asarray(m.resize((self.size, self.size), Image.NEAREST), dtype=np.float32) / 255.0
        m = (m > 0.5).astype(np.float32)
        ela_in = build_ela_input(img, 224)
        return (torch.from_numpy(rgb), torch.from_numpy(noise), torch.from_numpy(m)[None],
                torch.tensor(float(y)), torch.from_numpy(ela_in))


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum((1, 2, 3)) + eps
    den = p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps
    return (1 - num / den).mean()


def _open(pm, k=5):
    """Same morphological opening as the app (core/detector.clean_mask)."""
    er = -F.max_pool2d(-pm, k, stride=1, padding=k // 2)
    return F.max_pool2d(er, k, stride=1, padding=k // 2)


@torch.no_grad()
def forgery_forward(model, rgb, noise, tta=False):
    """Returns (image prob, pixel prob map). tta=True -> average with the mirrored image, like the app."""
    with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
        logit, mlog = model(rgb, noise)
    p, pm = torch.sigmoid(logit.float()), torch.sigmoid(mlog.float())
    if tta:
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            l2, m2 = model(torch.flip(rgb, [-1]), torch.flip(noise, [-1]))
        p = (p + torch.sigmoid(l2.float())) / 2
        pm = (pm + torch.flip(torch.sigmoid(m2.float()), [-1])) / 2
        pm = _open(pm)
    return p, pm


@torch.no_grad()
def eval_forgery(model, loader, mask_thr=0.5, rgb_only=False, tta=False):
    """Image-level metrics on all images + pixel-level IoU/Dice/F1 on tampered images."""
    model.eval(); ys, ps = [], []
    inter = union = tp = fp = fn = 0.0
    ious, dices = [], []
    for rgb, noise, m, y, _ in loader:
        rgb, noise, m = rgb.to(DEVICE), noise.to(DEVICE), m.to(DEVICE)
        if rgb_only:
            noise = torch.randn_like(noise) * 0.1   # ablation: forensic stream gets uninformative noise (all-zeros gives NaN gradients in BatchNorm)
        prob, pmap = forgery_forward(model, rgb, noise, tta)
        ps.append(prob.cpu().numpy()); ys.append(y.numpy())
        pred = (pmap >= mask_thr).float()
        for j in range(len(y)):
            if y[j] < 0.5:
                continue
            a, b = pred[j], m[j]
            it = (a * b).sum().item(); un = ((a + b) > 0).float().sum().item()
            ious.append(it / un if un > 0 else 1.0)
            dices.append(2 * it / (a.sum().item() + b.sum().item() + 1e-6))
            tp += it; fp += (a * (1 - b)).sum().item(); fn += ((1 - a) * b).sum().item()
    y, p = np.concatenate(ys), np.concatenate(ps)
    out = cls_metrics(y, p)
    out.update({"pixel_iou": round(float(np.mean(ious)), 4) if ious else float("nan"),
                "pixel_dice": round(float(np.mean(dices)), 4) if dices else float("nan"),
                "pixel_f1": round(float(2 * tp / (2 * tp + fp + fn + 1e-6)), 4)})
    return out, y, p


@torch.no_grad()
def best_mask_threshold(model, loader, tta=True, grid=(0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)):
    """Pick the pixel threshold that gives the best pixel-F1 on the VALIDATION set."""
    model.eval(); stats = {t: [0.0, 0.0, 0.0] for t in grid}
    for rgb, noise, m, y, _ in loader:
        rgb, noise, m = rgb.to(DEVICE), noise.to(DEVICE), m.to(DEVICE)
        _, pmap = forgery_forward(model, rgb, noise, tta)
        keep = y > 0.5
        if keep.sum() == 0:
            continue
        pmap, m = pmap[keep.to(DEVICE)], m[keep.to(DEVICE)]
        for t in grid:
            a = (pmap >= t).float()
            stats[t][0] += (a * m).sum().item(); stats[t][1] += (a * (1 - m)).sum().item(); stats[t][2] += ((1 - a) * m).sum().item()
    f1 = {t: 2 * v[0] / (2 * v[0] + v[1] + v[2] + 1e-6) for t, v in stats.items()}
    t = max(f1, key=f1.get)
    return float(t), round(float(f1[t]), 4)


def train_forgery(model, train_items, val_items, epochs=15, lr=3e-4, bs=16, img_size=384,
                  workers=2, rgb_only=False, log=print, ckpt_path=None,
                  donors=None, synth_p=0.0, degrade_p=0.0,
                  schedule="plateau", backbone_lr_mult=0.1, warmup_epochs=0.5,
                  plateau_patience=1, plateau_factor=0.5, early_stop=3, max_grad_norm=1.0,
                  freeze=None, label_smooth=0.05, weight_decay=1e-2, train_eval_n=600, thr_metric="f1", thr_range=(0.05, 0.95),
                  cls_pos_weight=None):
    """rgb_only=True -> ablation: same network but the forensic stream gets uninformative input.
    donors/synth_p/degrade_p -> on-the-fly synthetic manipulations + real-world degradations."""
    model = model.to(DEVICE)
    tr, tot_p = set_trainable(model, freeze)
    log(f"trainable parameters: {tr:,} / {tot_p:,}  (freeze={freeze})")
    te = DataLoader(ForgeryDataset(random.Random(0).sample(train_items, min(train_eval_n, len(train_items))), img_size),
                    bs, num_workers=workers)                       # fixed train subset, NO augmentation -> overfitting check
    tl = DataLoader(ForgeryDataset(train_items, img_size, train=True, donors=donors, synth_p=synth_p,
                                   degrade_p=degrade_p), bs, shuffle=True,
                    num_workers=workers, drop_last=True, pin_memory=True)
    vl = DataLoader(ForgeryDataset(val_items, img_size), bs, num_workers=workers)
    opt = make_optimizer(model, lr, backbone_lr_mult, weight_decay)
    sched = LRSchedule(opt, schedule, epochs, len(tl), warmup_epochs, plateau_factor, plateau_patience,
                       early_stop=early_stop)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    cpw = None if cls_pos_weight is None else torch.tensor(float(cls_pos_weight), device=DEVICE)
    start, best, best_state, hist = _load_ckpt(ckpt_path, model, opt, sched, scaler, epochs, log)
    for ep in range(start, epochs):
        model.train(); freeze_bn_stats(model); t0 = time.time(); tot = 0; done = 0; skipped = 0
        for rgb, noise, m, y, _ in tl:
            rgb, noise, m, y = rgb.to(DEVICE), noise.to(DEVICE), m.to(DEVICE), y.to(DEVICE)
            if rgb_only:
                noise = torch.randn_like(noise) * 0.1   # ablation: forensic stream gets uninformative noise (all-zeros gives NaN gradients in BatchNorm)
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                logit, mlog = model(rgb, noise)
            logit, mlog = logit.float(), mlog.float()
            loss = (F.binary_cross_entropy_with_logits(mlog, m, pos_weight=torch.tensor(3.0, device=DEVICE))
                    + dice_loss(mlog, m)
                    + F.binary_cross_entropy_with_logits(logit, y * (1 - label_smooth) + 0.5 * label_smooth, pos_weight=cpw))
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):                  # safety net: never learn from a broken batch
                skipped += 1; opt.zero_grad(set_to_none=True); sched.batch_end(); continue
            scaler.scale(loss).backward(); clip_and_step(scaler, opt, model, max_grad_norm); sched.batch_end()
            tot += loss.item(); done += 1
        met, _, _ = eval_forgery(model, vl, rgb_only=rgb_only)
        mt, _, _ = eval_forgery(model, te, rgb_only=rgb_only)
        score = met["auc"] + met["pixel_f1"]          # one number for "is the model better?": detection + localisation
        lr_now = sched.lrs()
        hist.append({"epoch": ep + 1, "loss": tot / max(done, 1), "skipped_batches": skipped, "score": score, "lr": lr_now,
                     "train_accuracy": mt["accuracy"], "train_f1": mt["f1"], **met})
        log(f"epoch {ep + 1}/{epochs}  loss {tot / max(done, 1):.4f}{f' ({skipped} bad batches skipped)' if skipped else ''}  train acc {mt['accuracy']:.4f}  val acc {met['accuracy']:.4f}  "
            f"gap {mt['accuracy'] - met['accuracy']:+.3f}  val F1 {met['f1']:.4f}  "
            f"auc {met['auc']:.4f}  pixF1 {met['pixel_f1']:.4f}  IoU {met['pixel_iou']:.4f}  "
            f"lr(new) {lr_now.get('new', 0):.1e}  lr(backbone) {lr_now.get('backbone', 0):.1e}  ({time.time() - t0:.0f}s)")
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        sched.epoch_end(score)
        _save_ckpt(ckpt_path, model, opt, sched, scaler, ep + 1, best, best_state, hist, epochs)
        if sched.should_stop(hist):
            log(f"⏹ early stopping: validation score did not improve for {sched.early_stop} epochs"); break
    model.load_state_dict(best_state)
    _, y, p = eval_forgery(model, vl, rgb_only=rgb_only)
    return model, best_threshold(y, p, thr_metric, *thr_range), hist


def train_ela_baseline(train_items, val_items, epochs=6, lr=2e-4, bs=32, workers=2, pretrained=True, log=print):
    """BASELINE: ELA image -> ResNet50 -> authentic/tampered (the classic YouTube/Kaggle method)."""
    model = BaselineELAResNet(pretrained=pretrained).to(DEVICE)
    tl = DataLoader(ForgeryDataset(train_items, 64, train=True), bs, shuffle=True,
                    num_workers=workers, drop_last=True)
    vl = DataLoader(ForgeryDataset(val_items, 64), bs, num_workers=workers)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    best, best_state = -1, None
    for ep in range(epochs):
        model.train(); tot = 0
        for _, _, _, y, ela_in in tl:
            x, y = ela_in.to(DEVICE), y.to(DEVICE)
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(x).float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item()
        y, p = predict_ela(model, vl)
        m = cls_metrics(y, p)
        log(f"[baseline] epoch {ep + 1}/{epochs}  loss {tot / len(tl):.4f}  val acc {m['accuracy']:.4f}  auc {m['auc']:.4f}")
        if m["auc"] > best:
            best, best_state = m["auc"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_ela(model, loader):
    model.eval(); ys, ps = [], []
    for _, _, _, y, ela_in in loader:
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            logit = model(ela_in.to(DEVICE))
        ps.append(torch.sigmoid(logit.float()).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


# ============================================================================= saving
def save_for_app(model, path, img_size, threshold, metrics, extra=None):
    cfg = {"img_size": img_size, "threshold": round(float(threshold), 4), "mask_threshold": 0.5,
           "metrics": metrics, "trained_on": time.strftime("%Y-%m-%d %H:%M")}
    cfg.update(extra or {})
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "config": cfg}, path)
    return path


def recall_by_forgery_type(items, p, thr):
    """Test-set recall split by CASIA forgery type (file name Tp_S_* = copy-move, Tp_D_* = splicing)."""
    out = {}
    for kind, tag in [("copy_move", "Tp_S"), ("splicing", "Tp_D")]:
        idx = [i for i, it in enumerate(items) if it[2] == 1 and os.path.basename(it[0]).startswith(tag)]
        if idx:
            out[kind] = {"n": len(idx), "recall": round(float((np.asarray(p)[idx] >= thr).mean()), 4)}
    return out
