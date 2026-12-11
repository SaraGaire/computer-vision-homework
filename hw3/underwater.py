"""HW3: Underwater Vision — your implementations (imported by hw3.ipynb as `uw`).

Implement the functions marked ### YOUR CODE HERE: replace the `raise NotImplementedError(...)`
line between ### YOUR CODE HERE and ### END YOUR CODE. Do not rename functions or change their
signatures; the notebook checks every function and later parts reuse them. The two functions
at the end (pipe_edges, pipe_axis) belong to the optional extension.

Conventions (the same as in hw3_utils):
    * images are RGB (never BGR), float64 in [0, 1], shape (H, W, 3). Each docstring says whether
      a function works on sRGB-encoded values or in linear light;
    * depth maps are float64 metres, shape (H, W); 0 marks an invalid pixel (no depth);
    * masks are bool arrays, shape (H, W); True marks a usable pixel;
    * angles are in radians, except headings named *_deg (degrees).

Allowed: NumPy and OpenCV (cv2), except where a docstring asks for NumPy only or for your own
implementation of a step that OpenCV offers; your code needs no SciPy. From hw3_utils use only the
helpers imported below: its fallbacks (library twins) are for later cells, not building blocks.
"""


from typing import Optional, Sequence

import cv2
import numpy as np

from hw3_utils import linear_to_srgb, refine_transmission, srgb_to_linear


# ── Part 1 — Light in Water ───────────────────────────────────────────────────────────────────────

# ── Part 1.1 ──────────────────────────────────────────────────────────────────

def transmission(depth, beta):
    """Per-channel transmission of the direct signal, t_c = exp(-beta_c * d).

    Args:
        depth: np.ndarray, shape (H, W), float64. Distance to the scene in metres.
            0 marks an invalid pixel (no depth measured); treat it as infinitely far away.
        beta: array-like, shape (3,). Attenuation coefficients (R, G, B) in 1/m, all >= 0.

    Returns:
        t: np.ndarray, shape (H, W, 3), float64 in [0, 1]. t[..., c] = exp(-beta[c] * depth),
            and 0 at invalid pixels. The input `depth` is not modified.

    Hint:
        `depth[..., None]` has shape (H, W, 1) and broadcasts against a (3,) array. Build new arrays
        (e.g. with `np.where`) instead of writing into `depth`: the caller still needs its zeros.
    """
    ### YOUR CODE HERE
    depth = np.asarray(depth, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    t = np.exp(-depth[..., None] * beta)
    return np.where(depth[..., None] > 0, t, 0.0)
    ### END YOUR CODE


def simulate_underwater(J_lin, depth, beta, B_inf):
    """Render a clean scene as seen through water: I = J * t + B_inf * (1 - t), in LINEAR light.

    Args:
        J_lin: np.ndarray, shape (H, W, 3), float64 in [0, 1]. Clean scene radiance, linear RGB.
        depth: np.ndarray, shape (H, W), float64. Distance in metres; 0 = invalid (infinitely far).
        beta: array-like, shape (3,). Attenuation coefficients (R, G, B) in 1/m.
        B_inf: array-like, shape (3,). Veiling light (backscatter at infinite distance), linear RGB in [0, 1].

    Returns:
        I_lin: np.ndarray, shape (H, W, 3), float64 in [0, 1]. Underwater image, linear RGB.
            Invalid pixels equal B_inf exactly. No sRGB conversion happens here.

    Hint:
        Reuse your `transmission`. The notebook converts sRGB <-> linear before and after this call.
    """
    ### YOUR CODE HERE
    t = transmission(depth, beta)
    B_inf = np.asarray(B_inf, dtype=np.float64)
    return J_lin * t + B_inf * (1.0 - t)
    ### END YOUR CODE


# ── Part 2 — An Underwater-Ready Dark Channel Prior ───────────────────────────────────────────────

# ── 2.1 Dark channel ──────────────────────────────────────────────────────────

def min_filter(img2d: np.ndarray, size: int) -> np.ndarray:
    """Minimum filter over a size x size square window (edge padding).

    out[i, j] = min of img2d over the window centred at (i, j); pixels outside the
    image take the value of the nearest edge pixel (np.pad mode="edge").

    The filter is separable: a min over a square equals a min along the rows of a
    min along the columns. Loop only over the `size` window offsets, never over pixels.

    Args:
        img2d (np.ndarray): 2-D array, shape (H, W), float64.
        size (int): odd window side length (1, 3, 5, ...).

    Returns:
        out (np.ndarray): filtered array, shape (H, W), float64.

    Hint: pad once with np.pad(..., mode="edge"); out = np.minimum(out, shifted slice)
    for every offset k in range(size), first along axis 0, then along axis 1.
    """
    ### YOUR CODE HERE
    assert size % 2 == 1, "size must be odd"
    radius = size // 2
    height, width = img2d.shape
    padded = np.pad(np.asarray(img2d, dtype=np.float64), radius, mode="edge")
    rows = padded[0:height, :]
    for k in range(1, size):
        rows = np.minimum(rows, padded[k:k + height, :])
    out = rows[:, 0:width]
    for k in range(1, size):
        out = np.minimum(out, rows[:, k:k + width])
    return out
    ### END YOUR CODE


def dark_channel(img: np.ndarray, size: int = 15, channels: Sequence[int] = (0, 1, 2)) -> np.ndarray:
    """Dark channel DC(x) = min over y in Omega(x) of min over c in `channels` of img_c(y).

    Args:
        img (np.ndarray): RGB image, shape (H, W, 3), float64 in [0, 1] (any non-negative values work).
        size (int): odd patch side length of Omega (He et al.: 15).
        channels (sequence of int): channel indices to use; (0, 1, 2) = classic DCP,
            (1, 2) = UDCP (green and blue only).

    Returns:
        dark (np.ndarray): dark channel, shape (H, W), float64.

    Hint: two steps — a per-pixel minimum over the selected channels, then your min_filter.
    """
    ### YOUR CODE HERE
    per_pixel = img[..., list(channels)].min(axis=2)
    return min_filter(per_pixel, size)
    ### END YOUR CODE


# ── 2.2 Veiling light ─────────────────────────────────────────────────────────

def background_light(img: np.ndarray, dark: np.ndarray, top_frac: float = 0.001,
                     valid: Optional[np.ndarray] = None) -> np.ndarray:
    """Veiling (background / atmospheric) light A by He et al.'s rule.

    1. Among the valid pixels, take the k = max(1, floor(top_frac * N_valid)) pixels with the
       largest dark value. Sort with a STABLE sort in descending order of `dark`
       (ties keep raster order), e.g. np.argsort(-d, kind="stable"), and keep the first k.
    2. Among these k pixels, pick the single pixel x* with the largest img_R + img_G + img_B
       (first one on ties, as np.argmax does).
    3. Return A = img(x*).

    Args:
        img (np.ndarray): RGB image, shape (H, W, 3), float64 in [0, 1].
        dark (np.ndarray): dark channel used for the ranking, shape (H, W).
        top_frac (float): fraction of the valid pixels kept in step 1 (He et al.: 0.001).
        valid (np.ndarray or None): bool mask (H, W), True = pixel may be used; None = all pixels.

    Returns:
        A (np.ndarray): shape (3,), float64, a copy of one pixel of img.

    Hint: work on flattened arrays — img.reshape(-1, 3), dark.ravel() — and keep the pixel indices.
    """
    ### YOUR CODE HERE
    pixels = img.reshape(-1, 3)
    dark_flat = dark.ravel()
    candidates = np.arange(dark_flat.size) if valid is None else np.flatnonzero(valid.ravel())
    k = max(1, int(np.floor(top_frac * candidates.size)))
    order = np.argsort(-dark_flat[candidates], kind="stable")
    haziest = candidates[order[:k]]
    brightest = haziest[np.argmax(pixels[haziest].sum(axis=1))]
    return pixels[brightest].astype(np.float64).copy()
    ### END YOUR CODE


# ── 2.3 Transmission and recovery ─────────────────────────────────────────────

def transmission_dcp(img: np.ndarray, A: np.ndarray, size: int = 15, omega: float = 0.95,
                     channels: Sequence[int] = (0, 1, 2)) -> np.ndarray:
    """Raw DCP transmission t(x) = 1 - omega * DC_channels(img / A).

    Args:
        img (np.ndarray): RGB image, shape (H, W, 3), float64 in [0, 1].
        A (np.ndarray): veiling light, shape (3,), float64. Components below 1e-3 are
            clamped to 1e-3 before dividing (an 8-bit pixel can have a 0 channel).
        size (int): odd patch side length.
        omega (float): fraction of haze removed (He et al.: 0.95; 1.0 = remove all).
        channels (sequence of int): channels used in the dark channel of img / A.

    Returns:
        t (np.ndarray): raw transmission, shape (H, W), float64 (not clipped).

    Hint: dividing (H, W, 3) by a (3,) vector broadcasts over the channels; then reuse dark_channel.
    """
    ### YOUR CODE HERE
    A_safe = np.maximum(np.asarray(A, dtype=np.float64), 1e-3)
    return 1.0 - omega * dark_channel(img / A_safe, size, channels)
    ### END YOUR CODE


def recover_scene(I: np.ndarray, t: np.ndarray, A: np.ndarray, t_min: float = 0.1) -> np.ndarray:
    """Invert the haze model: J = (I - A) / max(t, t_min) + A, clipped to [0, 1].

    Args:
        I (np.ndarray): hazy RGB image, shape (H, W, 3), float64 in [0, 1].
        t (np.ndarray): transmission, shape (H, W) (one t for all channels) or (H, W, 3)
            (one t per channel).
        A (np.ndarray): veiling light, shape (3,).
        t_min (float): lower bound t0 on the transmission (He et al.: 0.1).

    Returns:
        J (np.ndarray): recovered scene, shape (H, W, 3), float64 in [0, 1].

    Hint: give a 2-D t a channel axis (t[..., None]) so that it broadcasts against (H, W, 3).
    """
    ### YOUR CODE HERE
    t_per_channel = t[..., None] if t.ndim == 2 else t
    J = (I - A) / np.maximum(t_per_channel, t_min) + A
    return np.clip(J, 0.0, 1.0)
    ### END YOUR CODE


# ── 2.4 Three variants ────────────────────────────────────────────────────────

def _colour_shift(colours):
    shifted = np.array(colours, dtype=np.float64, copy=True)
    shifted[..., :2] = 1.0 - shifted[..., :2]
    return shifted


def dehaze(img: np.ndarray, variant: str, size: int = 15, omega: float = 0.95,
           refine: bool = True, valid: Optional[np.ndarray] = None) -> dict:
    """Single-image dehazing with the dark channel prior and its underwater variants.

    variant:
        'dcp'      He et al. 2011: A and t from the RGB dark channel of img.
        'udcp'     Drews et al. 2013: A and t from the dark channel of the G and B channels only.
        'lb'       Łuczyński & Birk: shift the colours, S = (1 - R, 1 - G, B), and apply He's rule
                   to S itself: x* = the pixel that background_light(S, RGB dark channel of S)
                   selects (top 0.1 % of DC(S), then the largest S_R + S_G + S_B). A = img(x*),
                   the ORIGINAL colour. Then t = classic RGB DCP of img / A.

    Steps: dark channel -> A (background_light, passing `valid`) -> raw t (transmission_dcp, with
    `size` and `omega`) -> t = refine_transmission(img, raw t) if refine (guided filter, provided;
    its output is already in [0, 1]), else t = np.clip(raw t, 0, 1) -> J = recover_scene(img, t, A,
    t_min=0.1). Raise ValueError for an unknown variant.

    Args:
        img (np.ndarray): RGB image, shape (H, W, 3), float64 in [0, 1], sRGB-encoded.
        variant (str): 'dcp', 'udcp' or 'lb'.
        size (int): odd patch side length.
        omega (float): haze-removal fraction used in transmission_dcp.
        refine (bool): refine t with refine_transmission.
        valid (np.ndarray or None): bool mask (H, W) passed to background_light.

    Returns:
        dict with keys
            'J'    (H, W, 3) recovered image in [0, 1],
            't'    (H, W) transmission in [0, 1] (refined if refine=True),
            'A'    (3,) veiling light (a pixel of img),
            'dark' (H, W) the dark channel that was used to choose A
                   (RGB DC of img for 'dcp', G-B DC for 'udcp', RGB DC of S for 'lb').

    Hint: the colour shift is its own inverse, so img(x*) = shift(S(x*)).
    """
    ### YOUR CODE HERE
    t_channels = (0, 1, 2)
    if variant == "dcp":
        dark = dark_channel(img, size)
        A = background_light(img, dark, valid=valid)
    elif variant == "udcp":
        t_channels = (1, 2)
        dark = dark_channel(img, size, t_channels)
        A = background_light(img, dark, valid=valid)
    elif variant == "lb":
        shifted = _colour_shift(img)
        dark = dark_channel(shifted, size)
        A = _colour_shift(background_light(shifted, dark, valid=valid))
    else:
        raise ValueError(f"unknown variant: {variant!r}")
    t_raw = transmission_dcp(img, A, size, omega, t_channels)
    t = refine_transmission(img, t_raw) if refine else np.clip(t_raw, 0.0, 1.0)
    J = recover_scene(img, t, A, t_min=0.1)
    return dict(J=J, t=t, A=A, dark=dark)
    ### END YOUR CODE


# ── Part 3 — Colour Truth: a ColorChecker in the Ocean Lab Pool ───────────────────────────────────

# ── Part 3.1 ──────────────────────────────────────────────────────────────────

def gray_world(img, valid=None):
    """Gray-world white balance with per-channel gains in linear light.

    Assume the scene is grey on average: scale each LINEAR channel so that the three channel
    means become equal to their common mean (this keeps the overall brightness).

    Args:
        img (np.ndarray): (H, W, 3) float64 sRGB-encoded image in [0, 1], RGB order.
        valid (np.ndarray | None): optional (H, W) bool mask; only pixels where it is True enter
            the channel means (e.g. to exclude a burned-in overlay). All pixels are corrected.

    Returns:
        np.ndarray: (H, W, 3) float64 sRGB-encoded image in [0, 1]. The input is not modified.

    Hint:
        `srgb_to_linear` and `linear_to_srgb` (imported above from hw3_utils) convert between
        the two encodings; `linear_to_srgb` also clips to [0, 1]. Boolean indexing `lin[valid]`
        gives an (N, 3) array of the valid pixels. Three gains, no loops.
    """
    ### YOUR CODE HERE
    lin = srgb_to_linear(img)
    pixels = lin.reshape(-1, 3) if valid is None else lin[valid]
    means = pixels.mean(axis=0)
    gains = means.mean() / means
    return linear_to_srgb(lin * gains)
    ### END YOUR CODE


def white_patch(img, white_measured, white_ref):
    """White balance from a known white patch: linear gains map the measured white to the reference.

    Args:
        img (np.ndarray): (H, W, 3) float64 sRGB-encoded image in [0, 1].
        white_measured (np.ndarray): (3,) float64 sRGB-encoded colour of the white patch in this image.
        white_ref (np.ndarray): (3,) float64 sRGB-encoded reference colour of that patch
            (ColorChecker white 9.5: (241, 242, 235) / 255, linear ≈ (0.880, 0.888, 0.831)).

    Returns:
        np.ndarray: (H, W, 3) float64 sRGB-encoded image in [0, 1]. The input is not modified.

    Hint:
        The target is the reference white, not (1, 1, 1): a real white patch reflects about
        88 % of the light. Gains are ratios of LINEAR values.
    """
    ### YOUR CODE HERE
    gains = srgb_to_linear(np.asarray(white_ref, dtype=np.float64)) / srgb_to_linear(
        np.asarray(white_measured, dtype=np.float64))
    return linear_to_srgb(srgb_to_linear(img) * gains)
    ### END YOUR CODE


# ── Part 3.2 ──────────────────────────────────────────────────────────────────

def fit_ccm(measured, target):
    """Least-squares affine colour-correction matrix in LINEAR RGB.

    Find M (3, 4) minimising sum_i || M [lin(measured_i); 1] - lin(target_i) ||^2.

    Args:
        measured (np.ndarray): (N, 3) float64 sRGB-encoded patch colours in [0, 1], N >= 4.
        target (np.ndarray): (N, 3) float64 sRGB-encoded reference colours in [0, 1].

    Returns:
        np.ndarray: (3, 4) float64 M = [A | b] with out_lin = A @ rgb_lin + b.

    Hint:
        Write the problem as X @ M.T ≈ T with one row per patch; the notebook gives X and T.
        `np.linalg.lstsq` solves all three output channels at once. Mind the shape you return.
    """
    ### YOUR CODE HERE
    measured_lin = srgb_to_linear(np.asarray(measured, dtype=np.float64))
    target_lin = srgb_to_linear(np.asarray(target, dtype=np.float64))
    X = np.column_stack([measured_lin, np.ones(len(measured_lin))])
    M_transposed, *_ = np.linalg.lstsq(X, target_lin, rcond=None)
    return M_transposed.T
    ### END YOUR CODE


def apply_ccm(img, M):
    """Apply an affine CCM in linear light: linearise -> A c + b -> re-encode (clipped to [0, 1]).

    Args:
        img (np.ndarray): (..., 3) float64 sRGB-encoded colours in [0, 1], e.g. (H, W, 3) or (N, 3).
        M (np.ndarray): (3, 4) float64 CCM [A | b] from fit_ccm.

    Returns:
        np.ndarray: same shape as img, float64 sRGB-encoded in [0, 1].

    Hint:
        The matrix product `@` acts on the last axis, so it handles (H, W, 3) and (N, 3) arrays
        alike without loops. Each colour is a row here, so think about whether you need A or A.T.
    """
    ### YOUR CODE HERE
    lin = srgb_to_linear(np.asarray(img, dtype=np.float64))
    corrected = lin @ M[:, :3].T + M[:, 3]
    return linear_to_srgb(corrected)
    ### END YOUR CODE


# ── Part 4 — Through the Port: Flat-Port Refraction ───────────────────────────────────────────────

def snell_refract(theta, n1, n2):
    """Refraction angle of a ray crossing a flat interface (Snell's law).

    Args:
        theta: angle of incidence in radians, measured from the interface normal; float or ndarray of
            any shape (float64), values in (-pi/2, pi/2).
        n1: refractive index of the medium the ray comes from (e.g. 1.0 for air).
        n2: refractive index of the medium the ray enters (e.g. 1.333 for water).

    Returns:
        Angle of the refracted ray in radians, same shape as `theta` (a float for a scalar input).
        NaN where no refracted ray exists (total internal reflection, |n1/n2 sin(theta)| > 1).

    Hint:
        Work on `np.asarray(theta, dtype=np.float64)` so scalars and arrays share one code path, and fill
        the result with NaN wherever the sine would exceed 1 instead of letting np.arcsin warn.
        For a 0-d array `a`, `a[()]` returns the plain float.
    """
    ### YOUR CODE HERE
    theta = np.asarray(theta, dtype=np.float64)
    sine = (n1 / n2) * np.sin(theta)
    refracted = np.full(theta.shape, np.nan)
    exists = np.abs(sine) <= 1.0
    refracted[exists] = np.arcsin(sine[exists])
    return refracted[()]
    ### END YOUR CODE


def flat_port_project(X, f, cx, cy, n_water=1.333):
    """Project 3-D points through a thin flat port placed AT the pinhole (port distance d0 = 0).

    The camera is an ideal pinhole (focal length f in pixels, no lens distortion) looking along +Z
    from inside an air-filled housing. The port is a thin plane perpendicular to the optical axis
    through the pinhole; the points are in the water.

    Args:
        X: (N, 3) float64 array, points in the camera frame in metres, Z > 0.
        f: focal length of the in-air pinhole camera in pixels.
        cx, cy: principal point in pixels.
        n_water: refractive index of water (air inside the housing has n = 1).

    Returns:
        (N, 2) float64 array of pixel coordinates (u, v). Rows are NaN for points beyond the critical
        angle (no ray reaches the camera). A point on the optical axis maps to (cx, cy).

    Hint:
        Four steps, all vectorised over the N points (no Python loop): the angle of the water ray from
        the axis, the in-air angle behind the port (you may reuse your snell_refract), the image radius
        r = f tan(theta_a), and the pixel = principal point + r times the unit direction of (X, Y).
        Use NumPy only (do not call hw3_utils). The unit direction is undefined on the axis (0/0):
        make it (0, 0) there with np.where.
    """
    ### YOUR CODE HERE
    X = np.asarray(X, dtype=np.float64)
    radial = np.hypot(X[:, 0], X[:, 1])
    theta_water = np.arctan2(radial, X[:, 2])
    theta_air = snell_refract(theta_water, n_water, 1.0)
    r = f * np.tan(theta_air)
    on_axis = radial == 0
    direction = np.where(on_axis[:, None], 0.0, X[:, :2] / np.where(on_axis, 1.0, radial)[:, None])
    return np.column_stack([cx + r * direction[:, 0], cy + r * direction[:, 1]])
    ### END YOUR CODE


# ── Part 5 — Inspection: Homographies and Feature Matching ────────────────────────────────────────

# ── 5.1 Normalised DLT ────────────────────────────────────────────────────────

def _normalise_points(points):
    centroid = points.mean(axis=0)
    scale = np.sqrt(2) / np.linalg.norm(points - centroid, axis=1).mean()
    T = np.array([[scale, 0.0, -scale * centroid[0]],
                  [0.0, scale, -scale * centroid[1]],
                  [0.0, 0.0, 1.0]])
    return T, (points - centroid) * scale


def homography_dlt(src, dst):
    """Homography H with dst ~ H @ src from N >= 4 correspondences (normalised DLT, Hartley 1997).

    Steps:
        1. For each point set build a similarity T that moves the centroid to (0, 0) and makes
           the mean distance to the centroid sqrt(2); normalise the points with it.
        2. Two rows per correspondence (x, y) -> (u, v), in normalised coordinates:
               [-x, -y, -1,  0,  0,  0, u*x, u*y, u]
               [ 0,  0,  0, -x, -y, -1, v*x, v*y, v]
        3. h = right-singular vector of the smallest singular value (last row of Vt);
           H_n = h.reshape(3, 3).
        4. Undo the normalisation: H = inv(T_dst) @ H_n @ T_src, then divide by H[2, 2].

    Args:
        src (np.ndarray): (N, 2) points (x, y) in the first image / plane.
        dst (np.ndarray): (N, 2) corresponding points (u, v).

    Returns:
        np.ndarray: (3, 3) float64 homography with H[2, 2] = 1.
    """
    ### YOUR CODE HERE
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    T_src, src_n = _normalise_points(src)
    T_dst, dst_n = _normalise_points(dst)
    x, y = src_n[:, 0], src_n[:, 1]
    u, v = dst_n[:, 0], dst_n[:, 1]
    zeros, ones = np.zeros_like(x), np.ones_like(x)
    rows_u = np.column_stack([-x, -y, -ones, zeros, zeros, zeros, u * x, u * y, u])
    rows_v = np.column_stack([zeros, zeros, zeros, -x, -y, -ones, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.vstack([rows_u, rows_v]))
    H = np.linalg.inv(T_dst) @ Vt[-1].reshape(3, 3) @ T_src
    return H / H[2, 2]
    ### END YOUR CODE


# ── Optional extension — Pipeline Following ───────────────────────────────────────────────────────

def pipe_edges(gray, mask=None, scale=0.25, sigma=6.0, pct=93.0, votes=0.12,
               max_heading=40.0, n_lines=10):
    """Detect candidate pipe-edge lines in one frame with Canny + Hough.

    The frame is shrunk and blurred strongly (algae texture would otherwise
    dominate), Canny runs with thresholds taken from a percentile of the
    gradient magnitude (fixed thresholds fail in low-contrast water), and the
    standard Hough transform finds straight lines in the edge map. Each line is
    returned in the "robot" parametrisation used by the labels: its heading
    from the image vertical and the column where it crosses the centre row.

    Args:
        gray (np.ndarray): grayscale frame, float64 in [0, 1], shape (H, W).
        mask (np.ndarray or None): bool (H, W), True = usable pixel, False =
            burned-in overlay. None means every pixel is usable.
        scale (float): resize factor applied before edge detection
            (0.25 turns 640x360 into 160x90).
        sigma (float): Gaussian blur sigma in FULL-resolution pixels; at the
            working resolution use sigma * scale.
        pct (float): percentile (0-100) of the gradient magnitude over usable
            working-resolution pixels used as the Canny high threshold; the low
            threshold is half of it.
        votes (float): Hough accumulator threshold as a fraction of the working
            image height (0.12 * 90 -> 11 votes).
        max_heading (float): discard lines with |heading| > max_heading degrees.
        n_lines (int): return at most this many lines.

    Returns:
        tuple:
            lines (np.ndarray): float64, shape (K, 3) with K <= n_lines; rows
                [heading_deg, x_c, votes], strongest line first.
                heading_deg: angle of the line from the image vertical in degrees,
                positive when the line leans to the right going UP the image
                (same convention as the labels).
                x_c: column (full-resolution px) where the line crosses the
                centre row y = H / 2.
                votes: Hough accumulator value of the line.
                No two rows are near-duplicates (|d heading| < 3 deg and
                |d x_c| < 8 px). K may be 0 (shape (0, 3)).
            edges (np.ndarray): uint8 Canny edge map at the working resolution
                (0 or 255), with non-usable pixels set to 0; for display.

    Hint:
        1. Work in 8 bit: np.round(gray * 255).astype(np.uint8), then cv2.resize with
           fx = fy = scale and interpolation=cv2.INTER_AREA, then
           cv2.GaussianBlur(g, (0, 0), sigma * scale).
        2. Usable pixels at the working resolution: resize mask.astype(np.uint8)
           with cv2.INTER_NEAREST (cv2.resize does not accept bool arrays), then
           shrink it by 3 px (cv2.erode with a 7x7 kernel of ones), because the
           blur smears the overlay's sharp text over about 2 * sigma * scale = 3
           working pixels.
        3. Gradient magnitude from cv2.Sobel(g, cv2.CV_32F, 1, 0) and (..., 0, 1);
           high threshold = np.percentile of it over the usable pixels;
           cv2.Canny(g, 0.5 * hi, hi, L2gradient=True); then zero the edges outside
           the usable pixels.
        4. cv2.HoughLinesWithAccumulator(edges, 1, np.pi / 180, threshold) returns
           None or the lines [rho, theta, votes], strongest first, with shape
           (N, 1, 3) in OpenCV 4 and (N, 3) in OpenCV 5: use .reshape(-1, 3). The
           lines are x*cos(theta) + y*sin(theta) = rho in working-resolution pixels.
           theta in [0, pi) is the direction of the line's NORMAL.
        5. rho / scale gives the same line in full-resolution pixels. theta near 0 and
           theta near pi both describe near-vertical lines: map theta to a heading in
           (-90, 90] degrees with the label's sign convention, filter by max_heading,
           then solve the normal form for x at y = H / 2.
        6. Walk through the lines strongest first; skip a line if it is a
           near-duplicate of a line you already kept; stop at n_lines.
    """
    ### YOUR CODE HERE
    small = cv2.resize(np.round(gray * 255).astype(np.uint8), None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma * scale)
    full_mask = np.ones(gray.shape, dtype=bool) if mask is None else mask
    usable = cv2.resize(full_mask.astype(np.uint8), (small.shape[1], small.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
    usable = cv2.erode(usable, np.ones((7, 7), np.uint8)) > 0

    magnitude = np.hypot(cv2.Sobel(small, cv2.CV_32F, 1, 0), cv2.Sobel(small, cv2.CV_32F, 0, 1))
    high = float(np.percentile(magnitude[usable], pct))
    edges = cv2.Canny(small, 0.5 * high, high, L2gradient=True)
    edges[~usable] = 0

    threshold = int(round(votes * small.shape[0]))
    found = cv2.HoughLinesWithAccumulator(edges, 1, np.pi / 180, threshold)
    if found is None:
        return np.zeros((0, 3)), edges

    y_centre = gray.shape[0] / 2
    kept = []
    for rho, theta, count in found.reshape(-1, 3):
        heading = np.degrees(theta if theta <= np.pi / 2 else theta - np.pi)
        if abs(heading) > max_heading:
            continue
        x_centre = (rho / scale - y_centre * np.sin(theta)) / np.cos(theta)
        if any(abs(heading - h) < 3.0 and abs(x_centre - x) < 8.0 for h, x, _ in kept):
            continue
        kept.append((heading, x_centre, count))
        if len(kept) == n_lines:
            break
    return np.array(kept, dtype=np.float64).reshape(-1, 3), edges
    ### END YOUR CODE


def pipe_axis(lines, width=640, max_dtheta=15.0, min_sep=8.0):
    """Pair edge lines into pipe hypotheses: heading, lateral offset, width.

    Two lines can be the two contours of one pipe if their headings differ by
    less than max_dtheta (perspective makes the contours converge, so they are
    not exactly parallel) and they are at least min_sep px apart.

    Args:
        lines (np.ndarray): float64 (K, 3), rows [heading_deg, x_c, votes] as
            returned by pipe_edges.
        width (int): image width in px; the image centre column is width / 2.
        max_dtheta (float): keep a pair only if |heading_i - heading_j| < max_dtheta.
        min_sep (float): keep a pair only if sep_px >= min_sep.

    Returns:
        np.ndarray: float64, shape (M, 6), one row per accepted pair (i < j),
            sorted by score, highest first (shape (0, 6) if none):
            [heading_deg, offset_px, sep_px, score, i, j] with
            heading_deg = (h_i + h_j) / 2,
            offset_px = (x_c_i + x_c_j) / 2 - width / 2   (> 0: pipe right of centre),
            sep_px = |x_c_i - x_c_j| * cos(heading)       (pipe width at the centre row),
            score = votes_i + votes_j,
            i, j = row indices of the two lines in `lines`.

    Hint:
        np.triu_indices(K, k=1) lists every pair i < j at once, so the whole
        function can be written without a Python loop. For the sort use
        np.argsort(-score, kind="stable").
    """
    ### YOUR CODE HERE
    lines = np.asarray(lines, dtype=np.float64).reshape(-1, 3)
    heading, x_centre, line_votes = lines[:, 0], lines[:, 1], lines[:, 2]
    i, j = np.triu_indices(len(lines), k=1)
    pair_heading = (heading[i] + heading[j]) / 2
    separation = np.abs(x_centre[i] - x_centre[j]) * np.cos(np.radians(pair_heading))
    offset = (x_centre[i] + x_centre[j]) / 2 - width / 2
    score = line_votes[i] + line_votes[j]
    accepted = (np.abs(heading[i] - heading[j]) < max_dtheta) & (separation >= min_sep)
    pairs = np.column_stack([pair_heading, offset, separation, score, i, j])[accepted]
    return pairs[np.argsort(-pairs[:, 3], kind="stable")]
    ### END YOUR CODE
