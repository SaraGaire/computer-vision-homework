"""hw4_utils.py — helper functions for HW4: Optical Flow and Tracking.

Provides data loading, display, check functions, and fallbacks.
Do not modify this file.
"""

import json
import os
import sys
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Data directory
# ---------------------------------------------------------------------------

def _find_data_dir():
    candidates = [
        os.path.join(os.path.dirname(__file__), "data"),
        "/content/drive/MyDrive/hw4/data",
        "data",
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return "data"

DATA_DIR = _find_data_dir()


def data_path(*parts):
    return os.path.join(DATA_DIR, *parts)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_sweden_frames():
    """Load the 14-frame Sweden night sequence as float64 RGB in [0, 1].

    Returns:
        frames: list of (H, W, 3) float64 arrays
        names:  list of base filenames (e.g. 'CAPT0240')
    """
    night_dir = data_path("sweden", "night")
    paths = sorted(p for p in os.listdir(night_dir) if p.endswith(".jpg"))
    frames, names = [], []
    for p in paths:
        img = cv2.imread(os.path.join(night_dir, p))
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0)
        names.append(os.path.splitext(p)[0])
    return frames, names


def load_sweden_mask():
    """Load the Sweden overlay mask (True = usable pixel)."""
    path = data_path("sweden", "overlay_mask.png")
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return mask.astype(bool)


def load_pipeline_clips():
    """Load the three pipeline clips with frames, timestamps and axis labels.

    Returns:
        dict mapping clip name -> dict(frames, t, labels)
        frames: (N, H, W, 3) uint8 RGB
        t:      (N,) float seconds
        labels: dict with keys frame_idx (5 labelled frames only)
    """
    clips = {}
    clip_names = ["NORM0158_18s", "NORM0166_0s", "NORM0173_6s"]
    for name in clip_names:
        clip_dir = data_path("pipeline", name)
        if not os.path.isdir(clip_dir):
            continue
        jpgs = sorted(p for p in os.listdir(clip_dir) if p.endswith(".jpg"))
        frames = []
        for p in jpgs:
            img = cv2.imread(os.path.join(clip_dir, p))
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ts_path = os.path.join(clip_dir, "timestamps.csv")
        t = np.loadtxt(ts_path, delimiter=",", skiprows=1, usecols=4)
        lbl_path = os.path.join(clip_dir, "axis_labels.json")
        with open(lbl_path) as fh:
            labels = json.load(fh)
        clips[name] = dict(frames=np.array(frames), t=t, labels=labels)
    return clips


def load_pipeline_mask():
    """Load the pipeline overlay mask (True = usable)."""
    path = data_path("pipeline", "overlay_mask.png")
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return mask.astype(bool)


def load_video_frames(path, max_frames=90, subsample=1):
    """Load frames from a video file (MP4, MOV, AVI …).

    Args:
        path:       path to the video file
        max_frames: maximum number of frames to keep (after subsampling)
        subsample:  keep every subsample-th decoded frame (1 = keep all)

    Returns:
        frames: list of (H, W, 3) float64 RGB images in [0, 1]
        fps:    frames-per-second of the original video
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % subsample == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
            frames.append(rgb)
            if len(frames) >= max_frames:
                break
        idx += 1
    cap.release()
    if not frames:
        raise ValueError("No frames extracted. Check the video path and format.")
    return frames, fps


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def show_images(imgs, titles=None, ncols=4, figsize=None, cmap=None, vmin=None, vmax=None):
    n = len(imgs)
    ncols = min(ncols, n)
    nrows = (n + ncols - 1) // ncols
    if figsize is None:
        figsize = (4 * ncols, 3.2 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i < n:
            img = imgs[i]
            if img.ndim == 2:
                ax.imshow(img, cmap=cmap or "gray", vmin=vmin, vmax=vmax)
            else:
                ax.imshow(np.clip(img, 0, 1) if img.dtype == np.float64 else img,
                          vmin=vmin, vmax=vmax)
            if titles:
                ax.set_title(titles[i], fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def draw_tracks(frame_rgb, tracks, colors=None, thickness=1, dot_radius=3):
    """Draw point trajectories on a copy of frame_rgb.

    Args:
        frame_rgb: (H, W, 3) float64 or uint8 image
        tracks:    list of (N_i, 2) arrays, each track's (x, y) positions per frame
        colors:    list of (B, G, R) uint8 tuples; cycled if shorter than tracks

    Returns:
        (H, W, 3) uint8 annotated image
    """
    if frame_rgb.dtype != np.uint8:
        canvas = (np.clip(frame_rgb, 0, 1) * 255).astype(np.uint8).copy()
    else:
        canvas = frame_rgb.copy()

    default_colors = [
        (0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 0, 128),
        (0, 255, 255), (255, 255, 0), (255, 0, 255), (128, 255, 128),
    ]
    if colors is None:
        colors = default_colors

    for i, track in enumerate(tracks):
        color = colors[i % len(colors)]
        pts = np.round(track).astype(np.int32)
        for j in range(1, len(pts)):
            cv2.line(canvas, tuple(pts[j - 1]), tuple(pts[j]), color, thickness,
                     lineType=cv2.LINE_AA)
        if len(pts) > 0:
            cv2.circle(canvas, tuple(pts[-1]), dot_radius, color, -1, lineType=cv2.LINE_AA)
    return canvas


def flow_to_hsv(flow):
    """Convert a 2-channel optical flow field to an HSV-encoded RGB image.

    Hue encodes direction, saturation = 1, value encodes magnitude (normalised).

    Args:
        flow: (H, W, 2) float32 array (dx, dy per pixel)

    Returns:
        (H, W, 3) uint8 RGB image
    """
    h, w = flow.shape[:2]
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2          # hue: 0-180
    hsv[..., 1] = 255                              # full saturation
    max_mag = np.percentile(mag, 99) + 1e-6
    hsv[..., 2] = np.clip(mag / max_mag * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def show_flow(flow, title="Optical flow", ax=None):
    """Display a flow field as an HSV-encoded image with a colour-wheel legend."""
    rgb = flow_to_hsv(flow)
    # Colour wheel
    size = 60
    cx, cy = size // 2, size // 2
    ys, xs = np.mgrid[-cy:size - cy, -cx:size - cx]
    wheel_flow = np.stack([xs, ys], axis=-1).astype(np.float32)
    wheel = flow_to_hsv(wheel_flow)
    rgb_with_wheel = rgb.copy()
    h_rgb, w_rgb = rgb.shape[:2]
    rgb_with_wheel[h_rgb - size - 4: h_rgb - 4, w_rgb - size - 4: w_rgb - 4] = wheel

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.imshow(rgb_with_wheel)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    if ax is None:
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Check helpers
# ---------------------------------------------------------------------------

def run_check(name, fn):
    """Run fn() -> (ok, msg) or fn() -> bool. Print result, return bool."""
    try:
        result = fn()
        if isinstance(result, tuple):
            ok, msg = result
        else:
            ok, msg = bool(result), ""
        symbol = "✓" if ok else "✗"
        print(f"{symbol} {name}" + (f": {msg}" if msg else ""))
        return ok
    except Exception as exc:
        print(f"✗ {name}: raised {type(exc).__name__}: {exc}")
        return False


def check_compute_gradients(fn):
    """Test compute_gradients(img_gray) -> (Ix, Iy)."""
    # Vertical edge: Ix large, Iy small
    img = np.zeros((40, 40), dtype=np.float64)
    img[:, 20:] = 1.0
    Ix, Iy = fn(img)
    if Ix.shape != img.shape or Iy.shape != img.shape:
        return False, f"Wrong output shape: got {Ix.shape}, expected {img.shape}"
    # Peak of |Ix| should be on the edge column
    col_max = np.abs(Ix).mean(axis=0).argmax()
    if abs(col_max - 20) > 2:
        return False, f"Ix peak at column {col_max}, expected near 20 (vertical edge)"
    # Iy should be small everywhere
    if np.abs(Iy).max() > 0.5:
        return False, f"Iy too large ({np.abs(Iy).max():.3f}) on a vertical edge"
    # Horizontal edge: Iy large, Ix small
    img2 = np.zeros((40, 40), dtype=np.float64)
    img2[20:, :] = 1.0
    Ix2, Iy2 = fn(img2)
    row_max = np.abs(Iy2).mean(axis=1).argmax()
    if abs(row_max - 20) > 2:
        return False, f"Iy peak at row {row_max}, expected near 20 (horizontal edge)"
    if np.abs(Ix2).max() > 0.5:
        return False, f"Ix too large ({np.abs(Ix2).max():.3f}) on a horizontal edge"
    # Constant image: all zeros
    flat = np.full((30, 30), 0.5, dtype=np.float64)
    Ix3, Iy3 = fn(flat)
    if np.abs(Ix3).max() > 1e-10 or np.abs(Iy3).max() > 1e-10:
        return False, "Non-zero gradients on a constant image"
    return True, "vertical edge ✓, horizontal edge ✓, constant image ✓"


def check_compute_It(fn):
    """Test compute_It(frame1, frame2) -> It."""
    rng = np.random.default_rng(0)
    f1 = rng.uniform(0.0, 1.0, (30, 40))
    f2 = rng.uniform(0.0, 1.0, (30, 40))
    It = fn(f1, f2)
    if It.shape != f1.shape:
        return False, f"Wrong shape: {It.shape} vs {f1.shape}"
    expected = f2 - f1
    if not np.allclose(It, expected, atol=1e-12):
        return False, f"It != frame2 - frame1 (max diff {np.abs(It - expected).max():.2e})"
    # Same frame -> It = 0
    It0 = fn(f1, f1)
    if np.abs(It0).max() > 1e-12:
        return False, "It non-zero when frame1 == frame2"
    return True, "frame difference correct; identical frames give It = 0 ✓"


def _make_textured_frame(H=120, W=160, seed=42):
    """Return a smooth textured frame suitable for the LK small-motion assumption.

    Uses Gaussian-blurred random patches so that the brightness-constancy
    linearisation holds for small displacements (≤ 2 px).
    """
    rng = np.random.default_rng(seed)
    frame = rng.uniform(0.1, 0.9, (H, W))
    for _ in range(30):
        y = rng.integers(5, H - 15)
        x = rng.integers(5, W - 15)
        h = rng.integers(8, 20)
        w = rng.integers(8, 20)
        frame[y:y+h, x:x+w] = rng.uniform(0.0, 1.0)
    # Smooth so gradients are band-limited — required for the LK linearisation
    frame = cv2.GaussianBlur(frame.astype(np.float32), (0, 0), sigmaX=2.5).astype(np.float64)
    return frame


def check_lk_flow(lk_flow_fn, grad_fn=None, It_fn=None):
    """Test lk_flow(Ix, Iy, It, points, window_size) -> (new_points, valid).

    Tests:
      1. Pure translation: shift by (3, 2) px; recovered flow must be within 0.5 px.
      2. Degenerate patch (uniform frame): point must be flagged invalid.
    """
    if grad_fn is None:
        grad_fn = fallback_compute_gradients
    if It_fn is None:
        It_fn = fallback_compute_It

    H, W = 120, 160
    frame1 = _make_textured_frame(H, W)
    tx, ty = 1.5, 1.0   # small enough for single-step LK to satisfy brightness constancy
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    frame2 = cv2.warpAffine(frame1.astype(np.float32), M, (W, H),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT).astype(np.float64)

    rng = np.random.default_rng(7)
    pts = rng.uniform(25, min(H, W) - 25, (20, 2))  # (x, y)

    Ix, Iy = grad_fn(frame1)
    It = It_fn(frame1, frame2)

    new_pts, valid = lk_flow_fn(Ix, Iy, It, pts, window_size=15)

    if new_pts.shape != pts.shape:
        return False, f"new_points shape {new_pts.shape} != points shape {pts.shape}"
    if valid.shape != (len(pts),) or valid.dtype != bool:
        return False, f"valid must be a bool array of shape ({len(pts)},)"
    if valid.sum() == 0:
        return False, "No valid points in pure-translation test (all marked invalid)"

    flow = new_pts[valid] - pts[valid]
    err = np.sqrt(((flow - np.array([tx, ty])) ** 2).sum(axis=1))
    mean_err = err.mean()
    if mean_err > 0.5:
        return False, (f"Pure-translation mean error {mean_err:.3f} px > 0.5 px. "
                       f"Expected flow ≈ ({tx}, {ty}), got mean ({flow[:, 0].mean():.2f}, {flow[:, 1].mean():.2f})")

    # Degenerate: uniform frame
    uni = np.full((H, W), 0.5, dtype=np.float64)
    Ix_u, Iy_u = grad_fn(uni)
    It_u = It_fn(uni, uni)
    pt_center = np.array([[W // 2, H // 2]], dtype=np.float64)
    _, valid_u = lk_flow_fn(Ix_u, Iy_u, It_u, pt_center, window_size=15)
    if valid_u[0]:
        return False, "Uniform patch should be invalid (singular structure tensor), but was marked valid"

    return True, (f"pure-translation mean error {mean_err:.3f} px ✓; "
                  f"degenerate patch correctly invalid ✓; "
                  f"{valid.sum()}/{len(pts)} points valid")


def check_evaluate_tracker(result, n_frames):
    """Check the return value of evaluate_tracker has the right shape."""
    for key in ("lifetimes", "inliers", "reproj_error", "ms", "n_detected"):
        if key not in result:
            return False, f"Missing key '{key}' (required: lifetimes, inliers, reproj_error, ms, n_detected)"
    if len(result["ms"]) != n_frames:
        return False, f"'ms' length {len(result['ms'])} != n_frames {n_frames}"
    if not isinstance(result["inliers"], (int, np.integer)):
        return False, f"'inliers' should be an int, got {type(result['inliers'])}"
    n_surv = sum(1 for l in result["lifetimes"] if l >= 2)
    return True, (f"detected {result['n_detected']}; survived {n_surv}; "
                  f"inliers {result['inliers']}; "
                  f"reproj {result['reproj_error']:.2f} px")


# ---------------------------------------------------------------------------
# Fallback implementations (used when Part 1 functions fail)
# ---------------------------------------------------------------------------

def fallback_compute_gradients(img_gray):
    """cv2-based Sobel gradients (fallback for compute_gradients).

    Divided by 8 to match the 1/8-normalised Sobel kernels defined in Part 1,
    keeping the same scale as the student implementation.
    """
    img = img_gray.astype(np.float64)
    Ix = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    Iy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3) / 8.0
    return Ix, Iy


def fallback_compute_It(frame1, frame2):
    """Simple frame difference (fallback for compute_It)."""
    return frame2.astype(np.float64) - frame1.astype(np.float64)


# ---------------------------------------------------------------------------
# Reference operator implementations for Part 4
# ---------------------------------------------------------------------------
# These are provided so all students run the same experiment regardless of
# whether their HW3 implementations are available.  Students may optionally
# compare with their own HW3 functions by substituting them in OPS.
# NOTE: a reference DCP-lb implementation is not supplied here because it
# would give away the HW3 solution.  Instructors should substitute their
# own HW3 reference solution via the OPS dict in Part 4.

def reference_gray_world(img, valid=None):
    """Gray-world colour balance in linear light (reference implementation).

    Scales each channel so that its mean equals the global mean across channels,
    after converting to linear light and back.

    Args:
        img:   (H, W, 3) float64 RGB image in [0, 1].
        valid: (H, W) bool mask (True = include pixel in mean), or None.

    Returns:
        (H, W, 3) float64 RGB image in [0, 1].
    """
    lin = _srgb_to_linear(img)
    if valid is not None and valid.any():
        means = lin[valid].mean(axis=0)          # (3,)
    else:
        means = lin.mean(axis=(0, 1))
    target = means.mean()
    gains = target / (means + 1e-9)              # (3,)
    out = np.clip(lin * gains[None, None, :], 0.0, 1.0)
    return _linear_to_srgb(out)


def reference_clahe(img, clip_limit=2.0, tile_size=(8, 8)):
    """CLAHE on the L* channel of CIELAB (reference implementation).

    Args:
        img:       (H, W, 3) float64 RGB image in [0, 1].
        clip_limit: CLAHE clip limit.
        tile_size:  CLAHE tile grid size.

    Returns:
        (H, W, 3) float64 RGB image in [0, 1].
    """
    img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out.astype(np.float64) / 255.0


# Keep the old names as aliases so existing code that calls them still works
def fallback_gray_world(img, valid=None):
    """Gray-world white balance (fallback if HW3 gray_world not available)."""
    img_lin = _srgb_to_linear(img)
    if valid is not None:
        means = img_lin[valid].mean(axis=0)
    else:
        means = img_lin.mean(axis=(0, 1))
    mean_all = means.mean()
    gains = mean_all / (means + 1e-9)
    out = img_lin * gains[None, None, :]
    return _linear_to_srgb(out)


def fallback_clahe(img):
    """CLAHE on L* channel (always available, not a fallback)."""
    img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out.astype(np.float64) / 255.0


def _srgb_to_linear(img):
    img = np.clip(img, 0, 1)
    return np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(img):
    img = np.clip(img, 0, 1)
    return np.where(img <= 0.0031308, img * 12.92,
                    1.055 * img ** (1.0 / 2.4) - 0.055)


# ---------------------------------------------------------------------------
# Tracking utilities
# ---------------------------------------------------------------------------

def track_sequence(frames_gray, mask, nfeatures=200):
    """Track corners across a grayscale sequence with cv2 pyramidal LK.

    Args:
        frames_gray: list of (H, W) float64 images
        mask:        (H, W) bool mask (True = usable)
        nfeatures:   number of features to detect on frame 0

    Returns:
        tracks: list of arrays, each (K_i, 2) giving (x, y) positions for one track.
                Tracks are terminated when the point becomes invalid.
        track_starts: list of int, the frame index where each track begins.
    """
    mask8 = (mask * 255).astype(np.uint8)
    f0 = (frames_gray[0] * 255).astype(np.uint8)
    pts = cv2.goodFeaturesToTrack(
        f0, maxCorners=nfeatures, qualityLevel=0.01,
        minDistance=10, mask=mask8)
    if pts is None:
        return [], []

    pts = pts.reshape(-1, 1, 2)                 # (N, 1, 2) float32
    active = {i: [pts[i, 0]] for i in range(len(pts))}
    starts = {i: 0 for i in range(len(pts))}
    lk_params = dict(winSize=(21, 21), maxLevel=3,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    prev_gray = f0
    prev_pts = pts.copy()

    for fi in range(1, len(frames_gray)):
        cur_gray = (frames_gray[fi] * 255).astype(np.uint8)
        if not active:
            break
        ids = list(active.keys())
        in_pts = np.array([active[i][-1] for i in ids], dtype=np.float32).reshape(-1, 1, 2)
        new_pts, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, in_pts, None, **lk_params)
        st = st.ravel().astype(bool)
        new_active = {}
        for j, idx in enumerate(ids):
            if st[j]:
                active[idx].append(new_pts[j, 0])
                new_active[idx] = active[idx]
        active = new_active
        prev_gray = cur_gray

    finished = {**active}
    tracks = [np.array(finished[i]) for i in sorted(finished)]
    track_starts_out = [starts[i] for i in sorted(finished)]
    return tracks, track_starts_out


def fit_homography_to_tracks(tracks, min_inliers=4):
    """Fit a homography between first and last point of each long track.

    Args:
        tracks: list of (K_i, 2) arrays

    Returns:
        H:      (3, 3) homography (or None)
        inliers: number of RANSAC inliers
        reproj:  mean reprojection error of inliers [px]
    """
    long = [t for t in tracks if len(t) >= 2]
    if len(long) < min_inliers:
        return None, 0, float("nan")
    src = np.array([t[0] for t in long], dtype=np.float32)
    dst = np.array([t[-1] for t in long], dtype=np.float32)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None or mask is None:
        return None, 0, float("nan")
    inliers = int(mask.sum())
    if inliers == 0:
        return H, 0, float("nan")
    src_in = src[mask.ravel().astype(bool)]
    dst_in = dst[mask.ravel().astype(bool)]
    proj = cv2.perspectiveTransform(src_in.reshape(-1, 1, 2), H).reshape(-1, 2)
    reproj = float(np.sqrt(((proj - dst_in) ** 2).sum(axis=1)).mean())
    return H, inliers, reproj


def print_tracker_table(results):
    """Print a comparison table of operator tracking results."""
    header = (f"{'Operator':12s}  {'Detected':>9s}  {'Survived':>9s}  "
              f"{'Mean life':>10s}  {'Inliers':>8s}  {'Inlier %':>9s}  "
              f"{'Reproj (px)':>12s}  {'Op ms/fr':>9s}")
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        lt      = np.mean(r["lifetimes"]) if r["lifetimes"] else float("nan")
        n_det   = r.get("n_detected", len(r["lifetimes"]))
        n_surv  = r.get("n_survived", sum(1 for l in r["lifetimes"] if l >= 2))
        ratio   = 100.0 * r["inliers"] / n_surv if n_surv > 0 else 0.0
        print(f"{name:12s}  {n_det:>9d}  {n_surv:>9d}  "
              f"{lt:>10.1f}  {r['inliers']:>8d}  {ratio:>8.1f}%  "
              f"{r['reproj_error']:>12.2f}  {np.mean(r['ms']):>9.1f}")


# ---------------------------------------------------------------------------
# Dense flow helpers (Extension)
# ---------------------------------------------------------------------------

def dominant_flow_direction(flow, mask=None):
    """Return the angle (degrees) of the dominant flow vector.

    Computed as the angle of the mean flow over usable pixels.

    Args:
        flow: (H, W, 2) float32
        mask: (H, W) bool or None

    Returns:
        angle in degrees, 0 = right, 90 = down (image coordinates)
    """
    if mask is not None:
        dx = flow[mask, 0].mean()
        dy = flow[mask, 1].mean()
    else:
        dx = flow[:, :, 0].mean()
        dy = flow[:, :, 1].mean()
    return float(np.degrees(np.arctan2(dy, dx)))
