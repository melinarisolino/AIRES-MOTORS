import cv2, numpy as np

def grabcut(img, rect, fg_scribbles=(), bg_scribbles=(), iters=8):
    m = np.full(img.shape[:2], cv2.GC_BGD, np.uint8)
    x0, y0, x1, y1 = rect
    m[y0:y1, x0:x1] = cv2.GC_PR_FGD
    for (a, b, c, d) in bg_scribbles: m[b:d, a:c] = cv2.GC_BGD
    for (a, b, c, d) in fg_scribbles: m[b:d, a:c] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, m, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    return np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

def clean(a, close=5, keep=1, min_area=200):
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats((a > 0).astype(np.uint8), 8)
    order = np.argsort(st[1:, 4])[::-1] + 1
    out = np.zeros_like(a)
    for i in order[:keep]:
        if st[i, 4] >= min_area: out[lab == i] = 255
    # rellenar huecos internos
    ff = out.copy(); h, w = out.shape
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    return out | cv2.bitwise_not(ff)

def feather(a, r=1.0):
    return cv2.GaussianBlur(a.astype(np.float32) / 255.0, (0, 0), r)

if __name__ == '__main__':
    S = 3
    # ---------- BAJAJ (moto + tarima) ----------
    v = cv2.imread('../IMAGEN MOTOS VIDRIERA .png')[..., :3]
    vb = cv2.resize(v, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    a = grabcut(vb, (26 * S, 58 * S, 398 * S, 414 * S),
                fg_scribbles=[(150 * S, 110 * S, 260 * S, 300 * S), (120 * S, 330 * S, 330 * S, 380 * S)],
                bg_scribbles=[(0, 0, 400 * S, 55 * S), (0, 0, 78 * S, 300 * S),
                              (330 * S, 55 * S, 400 * S, 240 * S), (0, 414 * S, 400 * S, 427 * S)])
    a = clean(a, 7)
    cv2.imwrite('cut_bajaj_a.png', a)
    rgba = np.dstack([vb, a]); cv2.imwrite('cut_bajaj.png', rgba)
    # ---------- CORVEN (scooter + totem) ----------
    c = cv2.imread('../CORVEN.png')[..., :3]
    cb = cv2.resize(c, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    a2 = grabcut(cb, (10 * S, 8 * S, 245 * S, 312 * S),
                 fg_scribbles=[(60 * S, 60 * S, 140 * S, 220 * S), (185 * S, 120 * S, 225 * S, 290 * S)],
                 bg_scribbles=[(0, 0, 318 * S, 6 * S), (0, 0, 20 * S, 200 * S),
                               (250 * S, 0, 318 * S, 320 * S), (0, 315 * S, 318 * S, 320 * S)])
    a2 = clean(a2, 7, keep=2, min_area=3000)
    cv2.imwrite('cut_corven_a.png', a2)
    cv2.imwrite('cut_corven.png', np.dstack([cb, a2]))
    # previews sobre fondo neutro
    for nm, im, al in (('pv_bajaj.png', vb, a), ('pv_corven.png', cb, a2)):
        f = al.astype(np.float32)[..., None] / 255
        bg = np.full_like(im, 90, np.uint8)
        cv2.imwrite(nm, (im * f + bg * (1 - f)).astype(np.uint8))

def grabcut_poly(img, hull, fg_boxes, iters=10, S=1):
    m = np.full(img.shape[:2], cv2.GC_BGD, np.uint8)
    cv2.fillPoly(m, [np.round(np.array(hull) * S).astype(np.int32)], cv2.GC_PR_FGD)
    for (a, b, c, d) in fg_boxes:
        m[b * S:d * S, a * S:c * S] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, m, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    return np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
