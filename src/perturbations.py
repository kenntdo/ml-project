import io
import numpy as np
from PIL import Image, ImageFilter

# Simulates JPEG compression by saving and reloading the image in memory
def jpeg_compression(quality):
    def _apply(image):
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    return _apply

# Applies Gaussian blur to the image using the specified radius
def gaussian_blur(radius):
    def _apply(image):
        return image.filter(ImageFilter.GaussianBlur(radius=radius))
    return _apply

# Adds random Gaussian noise to pixel values and clips them back to [0, 1]
def gaussian_noise(std, seed=42):
    rng = np.random.default_rng(seed)
    def _apply(image):
        arr = np.asarray(image, dtype=np.float32) / 255.0
        noise = rng.normal(0.0, std, size=arr.shape)
        noisy = np.clip(arr + noise, 0.0, 1.0)
        return Image.fromarray((noisy * 255).astype(np.uint8))
    return _apply