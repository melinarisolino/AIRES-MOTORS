import cv2, numpy as np, geometry as G

H, W = 623, 883

def poly(q, grow=0.0):
    m = np.zeros((H, W), np.uint8)
    p = np.array(q, np.float32)
    if grow:
        c = p.mean(0); p = c + (p - c) * (1 + grow / np.abs(p - c).max())
    cv2.fillPoly(m, [np.round(p).astype(np.int32)], 255)
    return m

def build(base):
    hsv = cv2.cvtColor(base, cv2.COLOR_BGR2HSV)
    V = hsv[..., 2].astype(int)
    # 1. envolvente construida: pixeles oscuros dentro del poligono de fachada
    env = poly(G.FACADE)
    dark = ((V < 100).astype(np.uint8) * 255) & env
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats((dark > 0).astype(np.uint8), 8)
    build_m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8) * 255
    build_m = cv2.morphologyEx(build_m, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    build_m &= env
    build_m &= cv2.bitwise_not(cv2.dilate(poly(G.CAR), np.ones((5,5),np.uint8)))

    # 2. aberturas (vidrio + marco) y acceso
    openings = np.zeros((H, W), np.uint8)
    for q in (G.CLER_OUT, G.LW_OUT, G.MW_OUT, G.RB_OUT, G.CANOPY, G.CAN_SOF, G.ENTRY):
        openings |= poly(q)
    openings = cv2.dilate(openings, np.ones((3, 3), np.uint8))

    # 3. luminarias de pared
    sconce = np.zeros((H, W), np.uint8)
    for x0, x1, y0, y1 in G.SCONCES:
        cv2.rectangle(sconce, (x0, y0), (x1, y1), 255, -1)

    wall = cv2.bitwise_and(build_m, cv2.bitwise_not(openings | sconce))
    wall = cv2.morphologyEx(wall, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # 4. carpinteria = marcos (contorno - vidrio) + montantes + jambas de acceso
    carp = np.zeros((H, W), np.uint8)
    for out_q, gl_q in ((G.CLER_OUT, G.CLER_GL), (G.LW_OUT, G.LW_GL),
                        (G.MW_OUT, G.MW_GL), (G.RB_OUT, None)):
        carp |= poly(out_q)
        if gl_q is not None:
            carp &= cv2.bitwise_not(poly(gl_q))
    rb = poly(G.RB_OUT) & cv2.bitwise_not(poly(G.RB_UP_GL) | poly(G.RB_LO_GL))
    carp |= rb
    for key, (xs, hw) in G.MULLIONS.items():
        q = {'rb_lo': G.RB_LO_GL}[key]
        for x in xs:
            carp |= poly(q) & poly(np.float32([[x-hw,0],[x+hw,0],[x+hw,H],[x-hw,H]]))
    carp |= poly(G.CANOPY)
    ent = poly(G.ENTRY) & cv2.bitwise_not(poly(G.ENTRY_GL))
    carp |= ent
    carp |= sconce
    carp &= cv2.bitwise_not(poly(G.WOOD_DOOR))
    carp &= cv2.bitwise_not(cv2.erode(poly(G.ENTRY_GL), np.ones((3, 3), np.uint8)))
    return dict(building=build_m, wall=wall, carp=carp, openings=openings, sconce=sconce)

if __name__ == '__main__':
    b = cv2.imread('../IMAGEN A INTERVENIR .png')
    m = build(b)
    vis = b.copy()
    vis[m['wall'] > 0] = (0.4 * vis[m['wall'] > 0] + 0.6 * np.array([60, 200, 60])).astype(np.uint8)
    vis[m['carp'] > 0] = (0.4 * vis[m['carp'] > 0] + 0.6 * np.array([255, 80, 80])).astype(np.uint8)
    cv2.imwrite('mask_vis.png', cv2.resize(vis, None, fx=1.6, fy=1.6))
