import cv2, numpy as np, geometry as G, masks as M

def clean_ui(b):
    m = np.zeros(b.shape[:2], np.uint8)
    for x, y, r in G.UI_ARROWS:
        cv2.circle(m, (x, y), r + 3, 255, -1)
    return cv2.inpaint(b, m, 7, cv2.INPAINT_TELEA)

def _fields(b, mask):
    L = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    Ld = cv2.fastNlMeansDenoising(L, None, 6, 7, 21).astype(np.float32)
    illum = cv2.GaussianBlur(Ld, (0, 0), 11)          # campo de iluminacion
    detail = Ld.astype(np.float32) - illum            # textura del revoque
    ref = np.median(illum[mask > 0])
    return illum, detail, ref

def repaint(b, mask, target_bgr, tex_gain=2.0, grain=0.0, feather=1.2):
    """Repinta 'mask' con target_bgr conservando el modelado de luz y la textura."""
    illum, detail, ref = _fields(b, mask)
    tL = float(np.dot(target_bgr, [0.114, 0.587, 0.299]))
    t = np.clip(illum / max(ref, 1e-3), 0, 8)
    newL = 255.0 * (1.0 - np.power(1.0 - tL / 255.0, t))       # curva saturante
    newL = newL + detail * tex_gain
    if grain:
        rng = np.random.default_rng(7)
        n = rng.normal(0, grain, b.shape[:2]).astype(np.float32)
        newL += cv2.GaussianBlur(n, (0, 0), 0.6)
    newL = np.clip(newL, 0, 255)
    ratio = (newL / max(tL, 1e-3))[..., None]
    out = target_bgr[None, None, :] * ratio
    w = np.clip((newL - 200.0) / 55.0, 0, 1)[..., None]        # desatura en altas luces
    out = out * (1 - w) + newL[..., None] * w
    out = np.clip(out, 0, 255)
    a = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), feather)[..., None]
    return (b.astype(np.float32) * (1 - a) + out * a).astype(np.float32)

def base_pass(src):
    b = clean_ui(src)
    m = M.build(src)
    out = repaint(b, m['wall'], G.RAL7036, tex_gain=2.1, grain=2.6, feather=1.0)
    out = repaint(out.astype(np.uint8), m['carp'], G.RAL9005, tex_gain=1.0, grain=0.0, feather=0.8)
    return np.clip(out, 0, 255).astype(np.uint8), m

if __name__ == '__main__':
    src = cv2.imread('../IMAGEN A INTERVENIR .png')
    out, m = base_pass(src)
    cv2.imwrite('step1_paint.png', out)
    cv2.imwrite('step1_paint_big.png', cv2.resize(out, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC))
