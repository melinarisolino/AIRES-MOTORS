import cv2, numpy as np, compose as C

def trim(rgba):
    a = rgba[..., 3]
    ys, xs = np.where(a > 8)
    return rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

def scaled(rgba, target_w=None, target_h=None):
    h, w = rgba.shape[:2]
    s = (target_w / w) if target_w else (target_h / h)
    return cv2.resize(rgba, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)

def stamp(canvas_h, canvas_w, rgba, cx, ybot):
    """Devuelve (bgr, alpha) del elemento colocado con su base en ybot y centro cx."""
    h, w = rgba.shape[:2]
    x0 = int(round(cx - w / 2)); y0 = int(round(ybot - h))
    fg = np.zeros((canvas_h, canvas_w, 3), np.float32)
    al = np.zeros((canvas_h, canvas_w), np.float32)
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dw = min(w - sx0, canvas_w - dx0); dh = min(h - sy0, canvas_h - dy0)
    if dw <= 0 or dh <= 0: return fg, al
    fg[dy0:dy0 + dh, dx0:dx0 + dw] = rgba[sy0:sy0 + dh, sx0:sx0 + dw, :3]
    al[dy0:dy0 + dh, dx0:dx0 + dw] = rgba[sy0:sy0 + dh, sx0:sx0 + dw, 3] / 255.0
    return fg, al

def relight(bgr, gain=0.55, warm=(0.93, 0.99, 1.06), lift=6.0, contrast=0.92):
    """Adapta un recorte a la iluminacion calida y baja del salon interior."""
    o = bgr.astype(np.float32) * gain
    o = (o - 128 * gain) * contrast + 128 * gain + lift
    o *= np.float32(warm)[None, None, :]
    return np.clip(o, 0, 255)

def contact_shadow(shape, cx, ybot, w, strength=0.5, h=None):
    m = np.zeros(shape[:2], np.float32)
    h = h or max(3, int(w * 0.16))
    cv2.ellipse(m, (int(cx), int(ybot)), (int(w * 0.52), h), 0, 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), max(1.5, w * 0.05))
    return m * strength

def through_glass(dst, fg, al, glass_mask, transmit=0.60, veil=0.26, veil_sigma=9.0):
    """Compone un objeto detras del cristal: transmision + reflejo velado."""
    orig = dst.astype(np.float32)
    v = cv2.GaussianBlur(orig, (0, 0), veil_sigma)
    a = (al * glass_mask)[..., None]
    body = fg * transmit + v * veil
    return orig * (1 - a) + np.clip(body, 0, 255) * a
