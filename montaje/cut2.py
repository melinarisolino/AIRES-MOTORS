import cv2, numpy as np, cutout as CU
S = 3
c = cv2.imread('../CORVEN.png')[..., :3]
cb = cv2.resize(c, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
hull = [(10,232),(9,196),(18,172),(30,158),(56,148),(60,112),(74,86),(80,58),(84,38),
        (94,24),(98,4),(128,4),(128,46),(146,50),(144,18),(148,4),(178,4),(182,34),
        (170,54),(190,58),(200,62),(200,84),(248,80),(252,306),(230,316),(168,316),
        (150,300),(120,270),(92,266),(84,258),(58,266),(28,258),(12,246)]
fg = [(66,104,112,182),(128,110,176,180),(88,42,142,62),(28,198,70,246),
      (180,120,230,290),(96,90,120,120),(150,60,180,80),(40,166,70,186)]
a2 = CU.grabcut_poly(cb, hull, fg, iters=12, S=S)
a2 = CU.clean(a2, 7, keep=2, min_area=4000)
cv2.imwrite('cut_corven.png', np.dstack([cb, a2]))
f = a2.astype(np.float32)[..., None] / 255
cv2.imwrite('pv_corven.png', (cb * f + np.full_like(cb, 90) * (1 - f)).astype(np.uint8))

# --- Bajaj: recortar el resto de fondo claro que quedo a la derecha ---
v = cv2.imread('../IMAGEN MOTOS VIDRIERA .png')[..., :3]
vb = cv2.resize(v, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
a = cv2.imread('cut_bajaj_a.png', 0)
hsv = cv2.cvtColor(vb, cv2.COLOR_BGR2HSV)
bright = (hsv[..., 2] > 150) & (hsv[..., 1] < 40)
a[bright] = 0
a = CU.clean(a, 5, keep=1, min_area=5000)
cv2.imwrite('cut_bajaj.png', np.dstack([vb, a]))
f = a.astype(np.float32)[..., None] / 255
cv2.imwrite('pv_bajaj.png', (vb * f + np.full_like(vb, 90) * (1 - f)).astype(np.uint8))

# --- refinado Corven: quitar el muro visible por el hueco del chasis ---
a2 = cv2.imread('cut_corven.png', cv2.IMREAD_UNCHANGED)[..., 3]
cut = np.zeros_like(a2)
cv2.rectangle(cut, (124*S, 64*S), (184*S, 170*S), 255, -1)
cv2.rectangle(cut, (164*S, 90*S), (186*S, 146*S), 0, -1)      # preservar asiento
a2[cut > 0] = 0
a2 = cv2.morphologyEx(a2, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
cv2.imwrite('cut_corven.png', np.dstack([cb, a2]))
f = a2.astype(np.float32)[..., None] / 255
cv2.imwrite('pv_corven.png', (cb * f + np.full_like(cb, 90) * (1 - f)).astype(np.uint8))
