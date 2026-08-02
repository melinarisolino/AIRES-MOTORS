"""Modelo geometrico de la fachada de AIRES MOTORS (imagen base 883x623)."""
import numpy as np

VP = np.array([13500.0, 434.0])          # punto de fuga horizontal (1 punto)

def yline(px, py, x):
    """y de la recta horizontal en perspectiva que pasa por (px,py), evaluada en x."""
    return py + (VP[1] - py) * (x - px) / (VP[0] - px)

def quad(x0, x1, ptop, pbot):
    """Cuadrilatero TL,TR,BR,BL de una abertura rectangular en perspectiva."""
    return np.float32([
        [x0, yline(*ptop, x0)], [x1, yline(*ptop, x1)],
        [x1, yline(*pbot, x1)], [x0, yline(*pbot, x0)]])

# --- envolvente del edificio -------------------------------------------------
FACADE   = quad(  8, 868, (100,  22.5), (100, 521.5))
# --- banda de cartel superior (marquesina) -----------------------------------
FASCIA   = quad( 16, 856, (100,  25.0), (100, 135.0))
# --- ventanal corrido de planta alta ----------------------------------------
CLER_OUT = quad( 62, 668, (100, 137.0), (100, 207.0))
CLER_GL  = quad( 70, 665, (100, 144.5), (100, 201.5))
# --- vidriera izquierda (ZONA ROSA 1) ---------------------------------------
LW_OUT   = quad(102, 288, (150, 301.0), (150, 513.0))
LW_GL    = quad(112, 284, (150, 308.0), (150, 508.0))
# --- acceso -----------------------------------------------------------------
CANOPY   = quad(288, 494, (390, 250.0), (390, 272.0))   # frente del alero (chapa)
CAN_SOF  = quad(292, 492, (390, 272.0), (390, 300.0))   # cielorraso de madera (se conserva)
ENTRY    = quad(310, 496, (390, 300.0), (390, 516.0))
ENTRY_GL = quad(399, 447, (420, 313.0), (420, 508.0))
# --- vidriera centro-derecha (ZONA ROSA 2) ----------------------------------
MW_OUT   = quad(490, 651, (560, 304.0), (560, 512.0))
MW_GL    = quad(494, 646, (560, 311.0), (560, 506.0))
# --- bahia derecha: pano superior (VERDE) + puertas (CELESTE) ---------------
RB_OUT   = quad(686, 841, (760, 218.0), (760, 518.0))
RB_UP_GL = quad(692, 834, (760, 224.0), (760, 347.0))   # vinilo microperforado
RB_LO_GL = quad(692, 833, (760, 362.0), (760, 513.0))   # puertas / Corven
RB_TRANS = quad(686, 841, (760, 347.0), (760, 362.0))

GLASS = {'cler': CLER_GL, 'lw': LW_GL, 'mw': MW_GL,
         'rb_up': RB_UP_GL, 'rb_lo': RB_LO_GL, 'entry': ENTRY_GL}
OUTER = {'cler': CLER_OUT, 'lw': LW_OUT, 'mw': MW_OUT, 'rb': RB_OUT, 'entry': ENTRY}

# montantes verticales (x, mitad de ancho) por abertura
MULLIONS = {'rb_lo': ([742, 789], 5.0)}
WOOD_DOOR = quad(320, 385, (350, 310.0), (350, 511.0))     # hoja de madera (se conserva)
CAR = np.float32([[0,428],[28,436],[48,468],[60,506],[60,600],[0,600]])   # auto en primer plano
# apliques de pared (luminarias) - se mantienen en negro
SCONCES = [(30,46,284,313),(77,93,284,313),(659,675,284,313),(850,864,289,317)]
# flechas de carrusel superpuestas en la foto original (se eliminan)
UI_ARROWS = [(70,269,24),(810,270,14)]

RAL7036 = np.float32([121, 118, 127])[::-1]   # BGR  (RGB 127,118,121) Gris Platino
RAL9005 = np.float32([ 10,  10,  10])         # BGR                      Negro Azabache
