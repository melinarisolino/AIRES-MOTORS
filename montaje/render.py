import cv2, numpy as np, geometry as G, masks as M, paint as P, compose as C, place as PL
import elements as E, step2 as S2

H, W = 623, 883
FAJA_REF = (185.0, 470.0)          # punto de la linea AMARILLA de REFERENCIAS

def core(clean_showcase=False):
    src = cv2.imread('../IMAGEN A INTERVENIR .png')
    b = S2.erase_old_signage(P.clean_ui(src))
    m = M.build(src)
    # 1-2. Fachada RAL 7036 + carpinterias RAL 9005
    o = P.repaint(b, m['wall'], G.RAL7036, tex_gain=2.1, grain=2.6, feather=1.0)
    o = P.repaint(o.astype(np.uint8), m['carp'], G.RAL9005, tex_gain=1.0, feather=0.8)
    # 3. Marquesina CORVEN | AIRES MOTORS | BAJAJ
    o = S2.place_marquee(o.astype(np.uint8))
    if clean_showcase:
        o = strip_old_vinyl(o)
    # 4. Vinilo microperforado (ZONA VERDE)
    o = E.apply_vinilo(o, G.RB_UP_GL)
    gl_lw, gl_mw, gl_rb = E.gmask(G.LW_GL), E.gmask(G.MW_GL), E.gmask(G.RB_LO_GL)
    bajaj = PL.trim(cv2.imread('cut_bajaj.png', cv2.IMREAD_UNCHANGED))
    corven = PL.trim(cv2.imread('cut_corven.png', cv2.IMREAD_UNCHANGED))
    # 6. Ambientacion: unidades Bajaj al fondo del salon
    for cx, yb, w, g, gm in ((252, 492, 74, .34, gl_lw), (614, 490, 68, .32, gl_mw),
                             (806, 500, 62, .30, gl_rb)):
        o = put(o, bajaj, cx, yb, w, gm, gain=g, transmit=.55, veil=.30, shadow=.30)
    # 5. Vidrieras destacadas
    o = put(o, bajaj, 196, 506, 138, gl_lw, gain=.68, transmit=.72)           # ROSA 1
    o = put(o, bajaj, 570, 504, 128, gl_mw, gain=.68, transmit=.72)           # ROSA 2
    o = E.tarima(o, 752, 507, 98, 16, thick=4, glass=gl_rb, logo=False, tone=36)  # tarima Corven
    o = put(o, corven, 748, 502, 104, gl_rb, gain=.76, transmit=.80, veil=.20, shadow=.40)  # CELESTE
    o = E.mullions(o, [742, 789], G.RB_LO_GL, halfw=2.6)
    # 7. Faja esmerilada sobre la linea AMARILLA
    for q, bh in ((G.LW_GL, 19.5), (G.MW_GL, 18.5), (G.RB_LO_GL, 17.5)):
        o = E.apply_faja(o, q, FAJA_REF[1], FAJA_REF[0], band_h=bh)
    o = E.mullions(o, [742, 789], G.RB_LO_GL, halfw=2.6, tone=16)
    return np.clip(o, 0, 255)

def put(dst, rgba, cx, ybot, tw, gm, gain=.55, transmit=.62, veil=.24, shadow=.5):
    r = PL.scaled(rgba, target_w=tw)
    fg, al = PL.stamp(H, W, r, cx, ybot)
    fg = PL.relight(fg, gain=gain)
    sh = PL.contact_shadow((H, W), cx, ybot, tw, strength=shadow) * gm
    out = dst.astype(np.float32) * (1 - sh[..., None])
    return PL.through_glass(out, fg, al, gm, transmit=transmit, veil=veil)

def strip_old_vinyl(img):
    """Quita la grafica preexistente de las vidrieras (variante 'vidriera limpia')."""
    o = img.astype(np.float32)
    for q, boxes in ((G.LW_GL, [(120, 315, 285, 470)]), (G.MW_GL, [(500, 320, 645, 480)])):
        gm = E.gmask(q, 0.6)
        roi = np.zeros((H, W), np.float32)
        for x0, y0, x1, y1 in boxes: cv2.rectangle(roi, (x0, y0), (x1, y1), 1.0, -1)
        g = cv2.cvtColor(np.clip(o, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        base = cv2.medianBlur(np.clip(o, 0, 255).astype(np.uint8), 21).astype(np.float32)
        gr = cv2.cvtColor(base.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = np.clip(np.abs(g - gr) / 22.0, 0, 1)
        a = cv2.GaussianBlur(diff * roi * gm, (0, 0), 1.2)[..., None]
        o = o * (1 - a) + base * a
    return o

if __name__ == '__main__':
    o = core()
    cv2.imwrite('render_base.png', o.astype(np.uint8))
    cv2.imwrite('render_base_big.png', cv2.resize(o.astype(np.uint8), None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC))
