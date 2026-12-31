import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr_fn, structural_similarity as ssim_fn
def make_dataset(root="data", count=20, seed=42):
    os.makedirs(os.path.join(root, "clean"), exist_ok=True)
    os.makedirs(os.path.join(root, "noisy"), exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:128, 0:128]
    for i in range(count):
        freq = 0.05 + 0.01 * (i % 5)
        phase = i * 0.4
        img = 127.5 + 90.0 * np.sin(freq * xx + phase) * np.cos(freq * yy - phase * 0.5)
        img[24:104, 24:104] += 25.0 * ((i % 2) * 2 - 1)
        clean = np.clip(img, 0, 255).astype(np.uint8)
        noisy = clean.copy()
        prob = 0.08
        mask = rng.random(clean.shape)
        noisy[mask < prob / 2] = 0
        noisy[(mask >= prob / 2) & (mask < prob)] = 255
        cv2.imwrite(os.path.join(root, "clean", f"img_{i:02d}.png"), clean)
        cv2.imwrite(os.path.join(root, "noisy", f"img_{i:02d}.png"), noisy)
def conv2d_scratch(img, kernel):
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img.astype(np.float64), ((ph, ph), (pw, pw)), mode="reflect")
    out = np.zeros_like(img, dtype=np.float64)
    for r in range(img.shape[0]):
        for c in range(img.shape[1]):
            patch = padded[r:r + kh, c:c + kw]
            out[r, c] = np.sum(patch * kernel)
    return np.clip(out, 0.0, 1.0)
def load_pairs(root="data", limit=20):
    clean_dir = os.path.join(root, "clean")
    noisy_dir = os.path.join(root, "noisy")
    names = sorted(os.listdir(clean_dir))[:limit]
    pairs = []
    for name in names:
        c = cv2.imread(os.path.join(clean_dir, name), cv2.IMREAD_GRAYSCALE)
        n = cv2.imread(os.path.join(noisy_dir, name), cv2.IMREAD_GRAYSCALE)
        if c is not None and n is not None:
            pairs.append((name, c.astype(np.float32) / 255.0, n.astype(np.float32) / 255.0))
    return pairs
def main():
    make_dataset()
    pairs = load_pairs(limit=20)
    kernel_3x3 = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16.0
    filters = {
        "scratch_3x3": lambda n: conv2d_scratch(n, kernel_3x3),
        "gaussian_cv": lambda n: cv2.GaussianBlur(n, (3, 3), 0),
        "median_cv": lambda n: cv2.medianBlur((n * 255).astype(np.uint8), 3).astype(np.float32) / 255.0,
    }
    scores = {k: {"psnr": [], "ssim": []} for k in filters}
    for name, clean, noisy in pairs:
        for fname, fn in filters.items():
            out = np.clip(fn(noisy).astype(np.float32), 0.0, 1.0)
            scores[fname]["psnr"].append(psnr_fn(clean, out, data_range=1.0))
            scores[fname]["ssim"].append(ssim_fn(clean, out, data_range=1.0))
    print("Filter | Mean PSNR | Mean SSIM")
    for fname, vals in scores.items():
        print(f"{fname} | {np.mean(vals['psnr']):.2f} | {np.mean(vals['ssim']):.4f}")
    _, clean0, noisy0 = pairs[0]
    outs = {fname: np.clip(fn(noisy0).astype(np.float32), 0.0, 1.0) for fname, fn in filters.items()}
    fig, axes = plt.subplots(2, len(outs) + 2, figsize=(16, 6))
    imgs = [("Noisy", noisy0), *[(k, v) for k, v in outs.items()], ("Clean", clean0)]
    for i, (title, im) in enumerate(imgs):
        axes[0, i].imshow(im, cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(title)
        axes[0, i].axis("off")
        axes[1, i].hist(im.ravel(), bins=32, range=(0, 1))
        axes[1, i].set_title(f"{title} Hist")
    plt.tight_layout()
    plt.savefig("task2_comparison.png", dpi=150)
if __name__ == "__main__":
    main()