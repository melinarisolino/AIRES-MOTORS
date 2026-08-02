import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_R = '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
SLOT = dict(x0=375, x1=484, y0=33, y1=44)          # caja "DEALER NAME" en el original

def build(dealer='AIRES MOTORS', scale=4):
    m = cv2.imread('../MARQUESINA.png', cv2.IMREAD_UNCHANGED)[..., :3]
    g = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    keep_r = np.where((g < 240).sum(1) > m.shape[1] * 0.5)[0]
    keep_c = np.where((g < 240).sum(0) > m.shape[0] * 0.5)[0]
    y0, y1, x0, x1 = keep_r[0], keep_r[-1] + 1, keep_c[0], keep_c[-1] + 1
    blue = tuple(int(v) for v in np.median(m[10:20, 400:500].reshape(-1, 3), 0))
    big = cv2.resize(m, (m.shape[1] * scale, m.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
    S = SLOT
    cv2.rectangle(big, ((S['x0'] - 14) * scale, (S['y0'] - 9) * scale),
                       ((S['x1'] + 14) * scale, (S['y1'] + 9) * scale), blue, -1)
    capH = (S['y1'] - S['y0'] + 1) * scale
    pil = Image.fromarray(cv2.cvtColor(big, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil)
    size = int(round(capH / 0.716))
    f = ImageFont.truetype(FONT_R, size)
    tr = 0.045 * size
    ws = [d.textlength(c, font=f) for c in dealer]
    tw = sum(ws) + tr * (len(dealer) - 1)
    asc, desc = f.getmetrics()
    bb = d.textbbox((0, 0), 'H', font=f)
    x = (S['x0'] + S['x1'] + 1) / 2 * scale - tw / 2
    y = (S['y0'] + S['y1'] + 1) / 2 * scale - (bb[1] + bb[3]) / 2
    for c, cw in zip(dealer, ws):
        d.text((x, y), c, font=f, fill=(255, 255, 255)); x += cw + tr
    out = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return out[y0 * scale:y1 * scale, x0 * scale:x1 * scale]

if __name__ == '__main__':
    o = build(); cv2.imwrite('marquee.png', o); print(o.shape)
    cv2.imwrite('marquee_prev.png', cv2.resize(o, (1600, int(1600 * o.shape[0] / o.shape[1])), interpolation=cv2.INTER_AREA))
