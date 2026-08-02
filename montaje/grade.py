"""Variantes de iluminacion: diurna, atardecer, crepusculo y nocturna."""
import cv2, numpy as np, geometry as G, compose as C

H, W = 623, 883

def sky_mask(src):
    hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    m = ((h > 98) & (h < 122) & (s > 60) & (v > 110)).astype(np.uint8) * 255
    m[300:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.0)

def _fill(quads, sigma=1.0):
    m = np.zeros((H, W), np.float32)
    for q in quads:
        cv2.fillPoly(m, [np.round(np.float32(q)).astype(np.int32)], 1.0)
    return cv2.GaussianBlur(m, (0, 0), sigma)

INTERIOR = lambda: _fill([G.CLER_GL, G.LW_GL, G.MW_GL, G.RB_LO_GL, G.ENTRY_GL])
VINILO   = lambda: _fill([G.RB_UP_GL])

def marquee_quad():
    fq = np.float32(G.FASCIA)
    k = (C.quad_w(fq) / (3252 / 352)) / C.quad_h(fq)
    return C.inset_quad(fq, 0.995, k)

def light_pools(img, wall_mask, knee=95.0):
    l = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    lb = cv2.GaussianBlur(l, (0, 0), 5)
    w = wall_mask.astype(np.float32) / 255
    ref = np.median(lb[w > 0.5])
    return np.clip((lb - ref - 6) / knee, 0, 1) * w

def bloom(f, thresh=205, sigma=9, amount=0.5):
    l = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = np.clip((l - thresh) / (255.0 - thresh), 0, 1)[..., None]
    return np.clip(f + cv2.GaussianBlur(f * k, (0, 0), sigma) * amount, 0, 255)

PRESETS = {
    'atardecer': dict(exp=0.78, tint=(0.87, 0.98, 1.13), sky=((176, 132, 88), (156, 196, 234)),
                      interior=1.42, interior_tint=(0.93, 1.03, 1.13), vinilo=1.02,
                      sign=1.22, pool=74, halo=0.22, bloom=(206, 9, 0.42)),
    'crepusculo': dict(exp=0.48, tint=(1.12, 1.00, 0.92), sky=((118, 70, 30), (178, 140, 96)),
                       interior=1.62, interior_tint=(0.92, 1.02, 1.14), vinilo=1.10,
                       sign=1.34, pool=105, halo=0.55, bloom=(196, 10, 0.5)),
    'nocturna': dict(exp=0.32, tint=(1.14, 1.00, 0.90), sky=((44, 26, 14), (86, 62, 40)),
                     interior=1.62, interior_tint=(0.90, 1.02, 1.15), vinilo=1.16,
                     sign=1.42, pool=118, halo=0.9, bloom=(190, 11, 0.6)),
}

def apply(img, src, masks, preset):
    p = PRESETS[preset]
    orig = img.astype(np.float32)
    f = np.clip(orig * p['exp'] * np.float32(p['tint'])[None, None, :], 0, 255)
    # cielo
    sk_m = sky_mask(src)[..., None]
    yy = np.linspace(0, 1, H)[:, None, None]
    top, hor = np.float32(p['sky'][0]), np.float32(p['sky'][1])
    sk = top[None, None, :] * (1 - yy) + hor[None, None, :] * yy
    f = f * (1 - sk_m) + sk * sk_m
    # salon iluminado tras el cristal
    gi = INTERIOR()[..., None]
    f = f * (1 - gi) + np.clip(orig * np.float32(p['interior_tint']) * p['interior'], 0, 255) * gi
    gv = VINILO()[..., None]
    f = f * (1 - gv) + np.clip(orig * p['vinilo'], 0, 255) * gv
    # marquesina (cajon luminoso)
    mq = marquee_quad()
    mm = np.zeros((H, W), np.float32)
    cv2.fillPoly(mm, [np.round(mq).astype(np.int32)], 1.0)
    mm = cv2.GaussianBlur(mm, (0, 0), 0.8)[..., None]
    f = f * (1 - mm) + np.clip(orig * p['sign'] * np.float32([1.03, 1.0, 0.98]), 0, 255) * mm
    if p['halo']:
        halo = cv2.GaussianBlur(mm[..., 0], (0, 0), 14)[..., None]
        f = np.clip(f + halo * np.float32([50, 34, 20])[None, None, :] * p['halo'], 0, 255)
    # apliques de pared
    pool = light_pools(img, masks['wall'])[..., None]
    f = np.clip(f + pool * np.float32([0.38, 0.74, 1.0])[None, None, :] * p['pool'], 0, 255)
    return bloom(f, *p['bloom'])
