import cv2, numpy as np, geometry as G, masks as M, paint as P, compose as C, marquee

def erase_old_signage(b):
    m = np.zeros(b.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(C.inset_quad(G.FASCIA, 1.02, 1.15)).astype(np.int32)], 255)
    V = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)[..., 2]
    sig = ((V > 62).astype(np.uint8) * 255) & m
    sig = cv2.dilate(sig, np.ones((3, 3), np.uint8), iterations=2)
    return cv2.inpaint(b, sig, 9, cv2.INPAINT_TELEA)

def place_marquee(img):
    panel = marquee.build()
    ar = panel.shape[1] / panel.shape[0]
    fq = np.float32(G.FASCIA)
    wq = C.quad_w(fq); hq = C.quad_h(fq)
    k = (wq / ar) / hq
    q = C.inset_quad(fq, 0.995, k)
    out = C.drop_shadow(img.astype(np.float32), q, dy=3.5, blur=4.5, strength=0.40)
    fg, a = C.warp(panel, q)
    fg = fg * C.light_field(img, q, sigma=22, lo=0.80, hi=1.22)
    # borde biselado del cajon de chapa
    edge = np.zeros((C.H, C.W), np.float32)
    cv2.polylines(edge, [np.round(q).astype(np.int32)], True, 1.0, 1)
    out = C.blend(out, np.clip(fg, 0, 255), a, feather=0.55)
    out = out * (1 - 0.30 * edge[..., None]) + 0
    return np.clip(out, 0, 255)

if __name__ == '__main__':
    src = cv2.imread('../IMAGEN A INTERVENIR .png')
    b = P.clean_ui(src)
    b = erase_old_signage(b)
    m = M.build(src)
    o = P.repaint(b, m['wall'], G.RAL7036, tex_gain=2.1, grain=2.6, feather=1.0)
    o = P.repaint(o.astype(np.uint8), m['carp'], G.RAL9005, tex_gain=1.0, feather=0.8)
    o = place_marquee(o.astype(np.uint8))
    cv2.imwrite('step2.png', o.astype(np.uint8))
    cv2.imwrite('step2_big.png', cv2.resize(o.astype(np.uint8), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC))
