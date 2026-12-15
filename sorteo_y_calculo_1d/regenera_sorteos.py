"""
Regenera los seis sorteos de picaduras del caso de estudio y su sección más débil.

Usa las funciones de monte_carlo_100mm_1d.py. Cada sorteo sale de la semilla (20260928, 1, round(100 * grado), k):
posición axial uniforme entre 0 y 100 mm, ángulo uniforme entre 0 y 360 grados y el radio medio de boca del grupo
(Xue et al., 2021). La sección más débil es el mínimo de la resistencia 1D con semiesferas, ell = 0.4307 mm y
chi_p = 0, en una grilla de 0.005 mm.

Escribe sorteos_100mm.csv (una fila por picadura) y secciones_1d.csv (una fila por sorteo).
Uso: python regenera_sorteos.py [carpeta de salida]
"""
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import monte_carlo_100mm_1d as M

# (grado de corrosión en %, sorteo k). En 1.36 % se usa el sorteo mediano, k = 184.
SORTEOS = [(0.01, 4), (0.08, 81), (1.36, 184), (3.83, 9), (6.42, 43), (18.98, 15)]
ELL = 0.4307


def sorteo(grado, k):
    """Devuelve (z en mm, ángulo en rad, radio de boca en mm) del sorteo k del grado dado."""
    n, r = M.GRUPOS[grado]
    rng = np.random.default_rng([20260928, 1, int(round(100 * grado)), k])
    return M.sorteo(rng, n, r)


def main(salida):
    os.makedirs(salida, exist_ok=True)
    with open(os.path.join(salida, 'sorteos_100mm.csv'), 'w', newline='', encoding='utf-8') as f1, \
            open(os.path.join(salida, 'secciones_1d.csv'), 'w', newline='', encoding='utf-8') as f2:
        w1, w2 = csv.writer(f1, lineterminator='\n'), csv.writer(f2, lineterminator='\n')
        w1.writerow(['grado_corrosion_pct', 'indice_sorteo_k', 'indice_picadura', 'z_mm', 'angulo_theta_deg', 'radio_boca_mm'])
        w2.writerow(['grado_corrosion_pct', 'indice_sorteo_k', 'n_picaduras', 'radio_boca_mm', 'seccion_c_mm', 'R_1D', 'perdida_max_pct', 'R_1D_segunda_ventana',
                     'picaduras_en_zona_inicial'])
        for g, k in SORTEOS:
            zc, th, r = sorteo(g, k)
            fila = M.analizar(zc, th, r, dz=0.005, ells=(ELL,))
            d = fila[ELL]
            for i, (z, t) in enumerate(zip(zc, th)):
                w1.writerow([g, k, i, f'{z:.4f}', f'{math.degrees(t) % 360:.2f}', r])
            w2.writerow([g, k, len(zc), r, f'{d["c"]:.3f}', f'{d["R"]:.5f}', f'{100 * fila["amax"]:.3f}', f'{d["R2"]:.5f}',
                         d['nact']])
            print(f'{g:5.2f} %  k = {k:3d}  {len(zc):3d} picaduras  c = {d["c"]:.3f} mm  R_1D = {d["R"]:.5f}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
