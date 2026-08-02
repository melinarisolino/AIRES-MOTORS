# AIRES MOTORS — Intervención digital de fachada (CORVEN / BAJAJ)

Fotomontaje arquitectónico reproducible sobre `IMAGEN A INTERVENIR .png`.
Las 4 variantes finales están en `/renders` (1766 × 1246 px).

## Intervenciones aplicadas

| # | Consigna | Implementación |
|---|----------|----------------|
| 1 | Fachada RAL 7036 (Gris Platino) | `paint.repaint()` — remapeo tonal que conserva el modelado de luz (apliques, sombras, AO) y la textura del revoque |
| 2 | Carpinterías RAL 9005 (Negro Azabache) | `paint.repaint()` sobre la máscara de marcos, montantes, alero y jambas |
| 3 | Marquesina CORVEN \| AIRES MOTORS \| BAJAJ | `marquee.build()` + `step2.place_marquee()` — el slot "DEALER NAME" del arte oficial se tipografió como **AIRES MOTORS**; montaje con warp en perspectiva, modulación de luz y sombra proyectada |
| 4 | Vinilo microperforado (zona **VERDE**) | `elements.apply_vinilo()` — arte Rouser NS400Z, textura de microperforado, juntas estructurales paño por paño y velo de reflejo |
| 5 | Motos en vidriera | **CELESTE**: 1 Corven + totem oficial + tarima. **ROSA ×2**: 1 Bajaj + tarima en cada vidriera |
| 6 | Ambientación interior | Unidades Bajaj adicionales al fondo del salón, en escala y contraste de profundidad |
| 7 | Faja esmerilada (línea **AMARILLA**) | `elements.apply_faja()` — patrón CORVEN/BAJAJ repetido, difusión del fondo + velado translúcido al 70 % |

## Modelo geométrico

`geometry.py` fija la perspectiva de un punto de fuga (VP ≈ 13500, 434 px) medida
sobre la foto base, y define cada abertura como cuadrilátero en esa fuga. Las zonas
de color de `REFERENCIAS.png` se extrajeron automáticamente: `align.py` registra la
referencia contra la foto base por SIFT + afín, y `zonas_referencias.py` segmenta cada
trazo por su pico de matiz.

| Zona | Elemento | Bounding box (px, foto base) |
|------|----------|------------------------------|
| Naranja | Marquesina | 9, 0 → 862, 174 |
| Verde | Vinilo microperforado | 666, 210 → 848, 360 |
| Celeste | Corven + tarima | 687, 353 → 841, 515 |
| Rosa 1 | Bajaj + tarima | 106, 301 → 286, 507 |
| Rosa 2 | Bajaj + tarima | 492, 304 → 665, 503 |
| Amarillo | Faja esmerilada | y ≈ 470 (3 tramos) |

## Reproducir

```bash
pip install pillow numpy opencv-python-headless
cd montaje && python3 cutout.py && python3 cut2.py && python3 final.py
```

## Notas

* **Falta el archivo `IMAGEN MOTOS BAJAJ`** citado en el punto 6 del brief; no está en
  el repositorio. La ambientación interior se resolvió con la unidad Bajaj de
  `IMAGEN MOTOS VIDRIERA .png` reescalada y en clave baja. Si se aporta el archivo,
  basta reemplazar la fuente en `render.core()`.
* La foto base traía superpuestas dos flechas de carrusel (UI); se eliminaron
  (`paint.clean_ui`).
* La puerta de acceso de madera y el cielorraso del alero se conservaron: no son
  carpintería metálica.
