import cv2, numpy as np, geometry as G

H, W = 623, 883

def homo(src_wh, quad):
    w, h = src_wh
    s = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.getPerspectiveTransform(s, np.float32(quad))

def warp(img, quad, alpha=None, size=(W, H)):
    M = homo((img.shape[1], img.shape[0]), quad)
    out = cv2.warpPerspective(img, M, size, flags=cv2.INTER_LANCZOS4,
                              borderMode=cv2.BORDER_CONSTANT)
    a = np.ones(img.shape[:2], np.float32) if alpha is None else alpha.astype(np.float32)
    aw = cv2.warpPerspective(a, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return out.astype(np.float32), np.clip(aw, 0, 1)

def light_field(bg, quad, sigma=18, lo=0.72, hi=1.32):
    """Modulacion de luz tomada de la escena para integrar un elemento plano."""
    L = cv2.cvtColor(bg.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    Lb = cv2.GaussianBlur(L, (0, 0), sigma)
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(quad).astype(np.int32)], 255)
    ref = np.median(Lb[m > 0]) if (m > 0).any() else 128.0
    return np.clip(Lb / max(ref, 1e-3), lo, hi)[..., None]

def blend(bg, fg, a, feather=0.7):
    a = cv2.GaussianBlur(a, (0, 0), feather)[..., None] if feather else a[..., None]
    return bg * (1 - a) + fg * a

def inset_quad(q, kx=1.0, ky=1.0):
    q = np.float32(q); c = q.mean(0)
    d = q - c; d[:, 0] *= kx; d[:, 1] *= ky
    return c + d

def quad_h(q):
    q = np.float32(q)
    return float(((q[3, 1] - q[0, 1]) + (q[2, 1] - q[1, 1])) / 2)

def quad_w(q):
    q = np.float32(q)
    return float(((q[1, 0] - q[0, 0]) + (q[2, 0] - q[3, 0])) / 2)

def drop_shadow(bg, quad, dy=3.0, blur=4.0, strength=0.42):
    m = np.zeros((H, W), np.float32)
    q = np.float32(quad).copy(); q[:, 1] += dy
    cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1.0)
    m = cv2.GaussianBlur(m, (0, 0), blur)
    hard = np.zeros((H, W), np.float32)
    cv2.fillPoly(hard, [np.round(quad).astype(np.int32)], 1.0)
    m = np.clip(m - hard, 0, 1) * strength
    return bg * (1 - m[..., None])
