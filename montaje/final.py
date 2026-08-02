import cv2, numpy as np, os, masks as M, render as R, grade as GR

OUT = '../renders'; os.makedirs(OUT, exist_ok=True)
src = cv2.imread('../IMAGEN A INTERVENIR .png')
masks = M.build(src)
base = R.core()
cv2.imwrite('render_base.png', base.astype(np.uint8))

V = [('AIRES-MOTORS_V1_diurna.png',     base.astype(np.uint8)),
     ('AIRES-MOTORS_V2_atardecer.png',  GR.apply(base, src, masks, 'atardecer').astype(np.uint8)),
     ('AIRES-MOTORS_V3_crepusculo.png', GR.apply(base, src, masks, 'crepusculo').astype(np.uint8)),
     ('AIRES-MOTORS_V4_nocturna.png',   GR.apply(base, src, masks, 'nocturna').astype(np.uint8))]
for n, im in V:
    cv2.imwrite(f'{OUT}/{n}', cv2.resize(im, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LANCZOS4))
    print(n)
