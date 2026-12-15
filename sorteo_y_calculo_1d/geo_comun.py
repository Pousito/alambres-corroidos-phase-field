"""
Geometría de las picaduras sobre el alambre y pérdida de área de la sección, a(z).

  - casquete esférico de boca a y profundidad p sobre el cilindro de radio R = 2.5 mm: esfera de radio
    Rs = (a^2 + p^2) / (2p) con centro a Dc = R + Rs - p del eje. Con p = a es la semiesfera. El plano z corta
    la picadura en un círculo de radio rho = sqrt(Rs^2 - dz^2) a distancia Dc del eje, si |dz| < a;
  - área de la lente (intersección de la sección del alambre con el círculo del corte), en forma analítica;
  - unión de lentes que se solapan, integrando en el ángulo con intervalos radiales exactos;
  - perfil de pérdida de área a(z), que usa mallado/ajuste_malla.py.
"""
import math

import numpy as np

R = 2.5
A0 = math.pi * R * R


def casquete(a, pa):
    p = pa * a
    Rs = (a * a + p * p) / (2.0 * p)
    return p, Rs, R + Rs - p


def lente(rho, D):
    """Área de la intersección del disco del alambre (radio R) con un disco de radio rho a distancia D del eje."""
    rho = np.atleast_1d(np.asarray(rho, float))
    D = np.broadcast_to(np.asarray(D, float), rho.shape)
    out = np.zeros_like(rho)
    m = (rho > 0) & (D < R + rho)
    full = m & (D <= np.abs(R - rho))
    out[full] = np.pi * np.minimum(R, rho[full]) ** 2
    g = m & ~full
    r_, d_ = rho[g], D[g]
    a1 = r_ ** 2 * np.arccos(np.clip((d_ ** 2 + r_ ** 2 - R * R) / (2 * d_ * r_), -1, 1))
    a2 = R * R * np.arccos(np.clip((d_ ** 2 + R * R - r_ ** 2) / (2 * d_ * R), -1, 1))
    a3 = 0.5 * np.sqrt(np.clip((-d_ + r_ + R) * (d_ + r_ - R) * (d_ - r_ + R) * (d_ + r_ + R), 0, None))
    out[g] = a1 + a2 - a3
    return out


def semiancho(rho, D):
    """Semiancho angular, visto desde el eje, que contiene la lente. Si D^2 - rho^2 >= R^2, la lente queda dentro
    del arco del borde, con cos(beta) = (D^2 + R^2 - rho^2) / (2 D R). Si no (semiesfera o casquetes con p/a cerca
    de 1), la lente sobresale del arco y se usa la extensión angular del disco, asin(rho / D)."""
    rho = np.asarray(rho, float)
    D = np.broadcast_to(np.asarray(D, float), rho.shape)
    cb = np.clip((D ** 2 + R * R - rho ** 2) / (2 * D * R), -1, 1)
    beta = np.arccos(cb)
    gam = np.arcsin(np.clip(rho / D, 0, 1))
    return np.where(D ** 2 - rho ** 2 >= R * R, beta, np.maximum(beta, gam))


def _grupos_angulares(t, h):
    """Agrupa arcos [t - h, t + h] (radianes) que se solapan en la circunferencia. Devuelve listas de índices."""
    n = len(t)
    if n == 0:
        return []
    tt = np.mod(t, 2 * np.pi)
    orden = np.argsort(tt - h)                     # por el inicio del arco
    lo = tt[orden] - h[orden]
    hi = tt[orden] + h[orden]
    grupos = [[orden[0]]]
    cur_hi = hi[0]
    for k in range(1, n):
        if lo[k] < cur_hi:
            grupos[-1].append(orden[k]); cur_hi = max(cur_hi, hi[k])
        else:
            grupos.append([orden[k]]); cur_hi = hi[k]
    # cierre de la vuelta: el último grupo puede tocar al primero
    if len(grupos) > 1 and cur_hi - 2 * np.pi > lo[0]:
        grupos[0] = grupos[-1] + grupos[0]
        grupos.pop()
    return grupos


def _rango_grupo(t, h):
    """Arco [inicio, inicio + largo] que cubre un grupo conexo de arcos [t_i - h_i, t_i + h_i] en la circunferencia.
    El inicio es el comienzo de un arco que ningún otro cubre; si no hay ninguno, el grupo da la vuelta completa."""
    dos_pi = 2 * np.pi
    tt = np.mod(t, dos_pi)
    lo = tt - h
    inicio = None
    for i in range(len(t)):
        s = lo[i]
        cubierto = False
        for j in range(len(t)):
            if j != i:
                d = np.mod(s - lo[j], dos_pi)
                if 1e-12 < d < 2 * h[j]:
                    cubierto = True
                    break
        if not cubierto:
            inicio = s
            break
    if inicio is None:
        return 0.0, dos_pi
    rel = np.mod(lo - inicio, dos_pi)
    rel = np.where(rel > dos_pi - 1e-12, 0.0, rel)
    largo = float(np.max(rel + 2 * h))
    return float(inicio), min(largo, dos_pi)


def union_rayos(t, D, rho, nth=6000):
    """Área de la unión de las lentes de un grupo que se solapa. Integra en el ángulo (punto medio, nth puntos sobre
    el arco del grupo) con la parte radial exacta: en cada rayo, unión de los intervalos [r1, min(r2, R)]."""
    t = np.asarray(t, float); D = np.asarray(D, float); rho = np.asarray(rho, float)
    h = semiancho(rho, D)
    lo_t, span = _rango_grupo(t, h)
    # misma densidad angular que un arco de la picadura más ancha con nth puntos
    nth = int(nth * max(1.0, span / (2 * h.max())))
    th = lo_t + (np.arange(nth) + 0.5) * span / nth
    dth = span / nth
    m = len(t)
    LO = np.full((m, nth), np.inf)
    HI = np.full((m, nth), -np.inf)
    for i in range(m):
        d = np.angle(np.exp(1j * (th - t[i])))
        s = D[i] * np.sin(d)
        c = D[i] * np.cos(d)
        disc = rho[i] ** 2 - s * s
        ok = (disc > 0) & (np.abs(d) < np.pi / 2)
        sq = np.sqrt(np.where(ok, disc, 0.0))
        r1 = np.maximum(c - sq, 0.0)
        r2 = np.minimum(c + sq, R)
        ok &= r1 < R
        LO[i, ok] = r1[ok]
        HI[i, ok] = r2[ok]
    orden = np.argsort(LO, axis=0)
    LO = np.take_along_axis(LO, orden, axis=0)
    HI = np.take_along_axis(HI, orden, axis=0)
    acc = np.zeros(nth)
    cl, ch = LO[0].copy(), HI[0].copy()
    for i in range(1, m):
        nuevo = LO[i] > ch
        fin = nuevo & np.isfinite(cl)
        acc[fin] += 0.5 * (ch[fin] ** 2 - cl[fin] ** 2)
        cl = np.where(nuevo, LO[i], cl)
        ch = np.where(nuevo, HI[i], np.maximum(ch, HI[i]))
    fin = np.isfinite(cl)
    acc[fin] += 0.5 * (ch[fin] ** 2 - cl[fin] ** 2)
    return float(acc.sum() * dth)


def perdida_cortes(t, D, rho, nth=6000):
    """Área removida (mm2) por un conjunto de cortes en un plano: lentes analíticas donde no se solapan y unión exacta
    en cada grupo que se solapa. Devuelve (área, número de grupos con solape)."""
    t = np.asarray(t, float); D = np.asarray(D, float); rho = np.asarray(rho, float)
    if len(t) == 0:
        return 0.0, 0
    h = semiancho(rho, D)
    tot = 0.0
    nsol = 0
    for g in _grupos_angulares(t, h):
        if len(g) == 1:
            tot += float(lente(rho[g], D[g])[0])
        else:
            nsol += 1
            tot += union_rayos(t[g], D[g], rho[g], nth=nth)
    return tot, nsol


def cortes(zc, tc, a, pa, z):
    """Cortes del plano z con los casquetes (centros zc, ángulos tc en radianes, boca a, razón p/a)."""
    p, Rs, Dc = casquete(a, pa)
    dz = zc - z
    m = np.abs(dz) < a
    rho = np.sqrt(Rs * Rs - dz[m] ** 2)
    return tc[m], np.full(int(m.sum()), Dc), rho, dz[m]


def perfil(zc, tc, a, pa, zs, nth=4000):
    """a(z) = área removida / A0, con unión exacta donde se solapan las lentes."""
    zc = np.asarray(zc, float); tc = np.asarray(tc, float)
    out = np.zeros(len(zs))
    for j, z in enumerate(zs):
        t, D, rho, _ = cortes(zc, tc, a, pa, z)
        if len(t):
            out[j] = perdida_cortes(t, D, rho, nth=nth)[0]
    return out / A0
