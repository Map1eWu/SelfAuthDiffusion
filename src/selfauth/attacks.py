"""Semantic editing helpers and registered global degradations."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


def attack_seed(base: int, group: str, attack: str, strength: float, index: int) -> int:
    parts = json.dumps([base, group, attack, strength, index], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(parts.encode()).digest()[:8], "big") & 0x7fffffff


def _channel_transform(image: Image.Image, rounds: int) -> Image.Image:
    for step in range(rounds):
        image = ImageOps.exif_transpose(image)
        if step % 2:
            image.thumbnail((1440, 1440))
            quality, limit = 85, 800
            image = image.filter(ImageFilter.UnsharpMask(radius=1, percent=80, threshold=3))
        else:
            image.thumbnail((1280, 1280))
            quality, limit = 80, 500
        for q in range(quality, 29, -5):
            data = io.BytesIO()
            image.save(data, format="JPEG", quality=q, optimize=True)
            if data.tell() <= limit * 1024:
                break
        data.seek(0)
        with Image.open(data) as decoded:
            image = decoded.convert("RGB")
    return image


def apply_global_degradation(
    image: Image.Image,
    name: str,
    value: float,
    *,
    seed: int = 0,
) -> Image.Image:
    source = image.convert("RGB")
    if name == "brightness_jitter":
        try:
            import torch
            from torchvision import transforms
        except ImportError as error:
            raise ImportError("brightness_jitter requires torchvision") from error
        amount = float(value)
        lower, upper = max(0.0, 1.0 - amount), 1.0 + amount
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            _order, factor, _contrast, _saturation, _hue = transforms.ColorJitter.get_params(
                [lower, upper], None, None, None
            )
        return ImageEnhance.Brightness(source).enhance(float(factor))
    if name == "channel_transform":
        return _channel_transform(source, int(value))
    if name == "pixel_dropout":
        keep = np.random.default_rng(seed).random((source.height, source.width)) > value
        return Image.fromarray(np.asarray(source) * keep[..., None])
    if name == "resize":
        size = tuple(max(1, round(side * value)) for side in source.size)
        return source.resize(size, Image.Resampling.BILINEAR).resize(source.size, Image.Resampling.BILINEAR)
    if name == "random_resized_crop":
        import torch
        from torchvision.transforms import RandomResizedCrop

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            top, left, h, w = RandomResizedCrop.get_params(source, (value, value), (value, value))
        return source.crop((left, top, left + w, top + h)).resize(source.size, Image.Resampling.BILINEAR)
    if name == "gaussian_blur":
        return source.filter(ImageFilter.GaussianBlur(radius=float(value)))
    if name == "gaussian_noise":
        rng = np.random.default_rng(int(seed))
        array = np.asarray(source, dtype=np.float32)
        noise = rng.normal(0.0, float(value) * 255.0, array.shape).astype(np.float32)
        noisy = np.rint(np.clip(array + noise, 0.0, 255.0)).astype(np.uint8)
        return Image.fromarray(noisy, mode="RGB")
    if name == "jpeg":
        buffer = io.BytesIO()
        source.save(buffer, format="JPEG", quality=int(value), optimize=False)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")
    raise ValueError(f"unsupported global degradation: {name}")


def splice(source: Image.Image, donor: Image.Image, mask: Image.Image | np.ndarray) -> Image.Image:
    source_rgb, donor_rgb = source.convert("RGB"), donor.convert("RGB").resize(source.size)
    binary = np.asarray(mask.convert("L") if isinstance(mask, Image.Image) else mask) > 127
    if binary.shape != (source.height, source.width):
        raise ValueError("mask and source dimensions differ")
    result = np.where(
        binary[..., None],
        np.asarray(donor_rgb, dtype=np.uint8),
        np.asarray(source_rgb, dtype=np.uint8),
    )
    return Image.fromarray(result.astype(np.uint8), mode="RGB")


def apply_editor(
    image: Image.Image,
    mask: Image.Image,
    editor: Callable[..., Image.Image],
    **editor_kwargs,
) -> Image.Image:
    """Apply an SD-Inpaint, LaMA, or BrushNet-compatible editor callable."""
    if image.size != mask.size:
        raise ValueError("image and edit mask must be aligned")
    edited = editor(image=image.convert("RGB"), mask_image=mask.convert("L"), **editor_kwargs)
    if not isinstance(edited, Image.Image):
        if hasattr(edited, "images") and edited.images:
            edited = edited.images[0]
        else:
            raise TypeError("editor must return a PIL image or an object with .images[0]")
    return edited.convert("RGB").resize(image.size)
