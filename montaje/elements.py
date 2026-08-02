import cv2, numpy as np, geometry as G, compose as C, place as PL

H, W = 623, 883

def gmask(q, feather=0.8):
    m = np.zeros((H, W), np.float32)
    cv2.fillPoly(m, [np.round(np.float32(q)).astype(np.int32)], 1.0)
    return cv2.GaussianBlur(m, (0, 0), feather)

# ---------------------------------------------------------------- VINILO ----
def cover_fit(img, ar):
    h, w = img.shape[:2]
    if w / h > ar:
        nw = int(round(h * ar)); x = (w - nw) // 2; return img[:, x:x + nw]
    nh = int(round(w / ar)); y = int((h - nh) * 0.35); return img[y:y + nh]

def perf_texture(shape, period=3, depth=0.16):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    d = (((xx % period) == 0) & ((yy % period) == 0)).astype(np.float32)
    return 1.0 - cv2.GaussianBlur(d, (0, 0), 0.5) * depth

def apply_vinilo(dst, quad, joints=(714.5, 764.0, 810.0)):
    """Vinilo microperforado impreso sobre el pano vidriado."""
    src = cv2.imread('../IMAGEN VINILO .png')[..., :3]
    q = np.float32(quad)
    ar = C.quad_w(q) / C.quad_h(q)
    g = cover_fit(src, ar)
    fg, a = C.warp(g, q)
    m = gmask(q, 0.7)
    a = a * m
    lf = C.light_field(dst, q, sigma=16, lo=0.86, hi=1.14)
    fg = fg * lf * 0.82                                   # el vinilo lee algo mas apagado
    fg *= perf_texture(fg.shape[:2])[..., None]           # microperforado
    veil = cv2.GaussianBlur(dst.astype(np.float32), (0, 0), 10) * 0.22
    out = dst.astype(np.float32) * (1 - a[..., None]) + np.clip(fg + veil, 0, 255) * a[..., None]
    # juntas estructurales del vidriado (el vinilo se corta pano por pano)
    jm = np.zeros((H, W), np.float32)
    for x in joints:
        cv2.line(jm, (int(round(x)), 0), (int(round(x)), H), 1.0, 2)
    jm = cv2.GaussianBlur(jm, (0, 0), 0.6) * m
    return out * (1 - 0.55 * jm[..., None])

# ---------------------------------------------------------------- TARIMA ----
def corven_logo(width):
    m = cv2.imread('../MARQUESINA.png')[..., :3][8:75, 20:245]
    g = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    a = np.clip((g.astype(np.float32) - 28) / 90, 0, 1)
    s = width / m.shape[1]
    sz = (max(1, int(m.shape[1] * s)), max(1, int(m.shape[0] * s)))
    return cv2.resize(m, sz, interpolation=cv2.INTER_AREA), cv2.resize(a, sz, interpolation=cv2.INTER_AREA)

def tarima(dst, cx, yfront, w, depth, thick=4, glass=None, logo=True, tone=26):
    """Tarima de exhibicion baja, dibujada en la perspectiva del local."""
    out = dst.astype(np.float32)
    kb = 0.86                                             # estrechamiento hacia el fondo
    fl, fr = cx - w / 2, cx + w / 2
    bl, br = cx - w * kb / 2, cx + w * kb / 2
    yb = yfront - depth
    top = np.float32([[bl, yb], [br, yb], [fr, yfront], [fl, yfront]])
    front = np.float32([[fl, yfront], [fr, yfront], [fr, yfront + thick], [fl, yfront + thick]])
    lay = out.copy()
    cv2.fillPoly(lay, [np.round(top).astype(np.int32)], (tone + 8, tone + 7, tone + 6))
    cv2.fillPoly(lay, [np.round(front).astype(np.int32)], (tone - 10, tone - 10, tone - 10))
    m = np.zeros((H, W), np.float32)
    cv2.fillPoly(m, [np.round(top).astype(np.int32)], 1.0)
    cv2.fillPoly(m, [np.round(front).astype(np.int32)], 1.0)
    m = cv2.GaussianBlur(m, (0, 0), 0.6)
    if glass is not None: m = m * glass
    out = out * (1 - m[..., None]) + lay * m[..., None]
    if logo:
        lw = int(w * 0.46)
        lg, la = corven_logo(lw)
        lh = lg.shape[0]
        x0 = int(cx - lw / 2); y0 = int(yfront - depth * 0.62)
        sub = out[y0:y0 + lh, x0:x0 + lw]
        if sub.shape[:2] == (lh, lw):
            al = (la * 0.9)[..., None]
            if glass is not None: al = al * glass[y0:y0 + lh, x0:x0 + lw][..., None]
            out[y0:y0 + lh, x0:x0 + lw] = sub * (1 - al) + lg.astype(np.float32) * 0.55 * al
    return out

def mullions(dst, xs, quad, halfw=2.4, tone=12):
    m = np.zeros((H, W), np.float32)
    for x in xs:
        cv2.rectangle(m, (int(round(x - halfw)), 0), (int(round(x + halfw)), H), 1.0, -1)
    m = cv2.GaussianBlur(m * gmask(quad, 0.4), (0, 0), 0.5)
    out = dst.astype(np.float32)
    return out * (1 - m[..., None]) + np.float32([tone, tone, tone])[None, None, :] * m[..., None]

# ------------------------------------------------------- FAJA ESMERILADA ----
def apply_faja(dst, quad, y_at, x_ref, band_h=19.0, tile_h=None):
    """Faja de vinilo esmerilado sobre el cristal, siguiendo la fuga del edificio."""
    q = np.float32(quad)
    x0, x1 = q[:, 0].min(), q[:, 0].max()
    yc0 = G.yline(x_ref, y_at, x0); yc1 = G.yline(x_ref, y_at, x1)
    k0 = band_h / 2; k1 = band_h / 2 * (1 - (x1 - x0) * 0.00006)
    band = np.float32([[x0, yc0 - k0], [x1, yc1 - k1], [x1, yc1 + k1], [x0, yc0 + k0]])
    faja = cv2.imread('../FAJA ESMERILADA .png')[..., :3]
    unit = faja[:, :faja.shape[1] // 2]                          # 1 repeticion: CORVEN + BAJAJ
    ar_u = unit.shape[1] / unit.shape[0]
    n = (x1 - x0) / (band_h * ar_u)                              # repeticiones que entran
    k = int(np.ceil(n)) + 1
    strip = np.concatenate([unit] * k, axis=1)
    need = int(round(n * unit.shape[1]))
    off = max(0, (strip.shape[1] - need) // 2)
    tile = strip[:, off:off + need]
    fg, a = C.warp(tile, band)
    m = gmask(q, 0.7) * a
    o = dst.astype(np.float32)
    blur = cv2.GaussianBlur(o, (0, 0), 2.6)
    g = cv2.cvtColor(np.clip(fg, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    logo = np.clip((g - 205) / 50.0, 0, 1)                       # zonas de logo (blanco pleno)
    frost = blur * 0.34 + np.float32([201, 196, 190])[None, None, :] * 0.66
    frost = frost * (1 - logo[..., None] * 0.55) + np.float32([248, 246, 243])[None, None, :] * (logo[..., None] * 0.55)
    rng = np.random.default_rng(3)
    frost += rng.normal(0, 2.0, frost.shape[:2])[..., None]
    A = (m * 0.70)[..., None]
    return o * (1 - A) + np.clip(frost, 0, 255) * A
