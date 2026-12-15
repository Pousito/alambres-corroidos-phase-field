"""
Sorteo de picaduras en la zona corroída de 100 mm y cálculo 1D de la sección más débil, sin elementos finitos.

Para cada grupo de Xue et al. (2021) se sortean n semiesferas de radio r (valores medios del grupo), con
posición uniforme en z y en el ángulo. En cada sorteo se calcula:
  - la pérdida de área a(z), con la unión de las lentes donde las picaduras se solapan en la sección;
  - la sección de área mínima;
  - el modo de sección de la teoría lineal del AT1 en 1D,
        1 - R_1D = max_c min_lam S(c, lam),  S = (k/2) int a(c + t) cos(k t) dt / sin(k lam),  k = sqrt(3/2)/ell,
    que da R_1D y la ventana crítica c*. Por defecto lam llega hasta pi/(2k) (primer pliegue, TOPE = 'P');
  - las picaduras en el entorno |z - c*| < r + 1.28 ell y la resistencia de una segunda ventana, a más de 2.6 ell.
ell = 0.4307 mm es el valor de chi_p = 0. Como sensibilidad se calculan también 0.336 y 0.704 mm (tenacidad de
58 y 84 MPa m^0.5) y 0.207 mm (el de chi_p = 0.75).

Uso: python monte_carlo_100mm_1d.py [n_sorteos] [grupos] [modo]
  n_sorteos  sorteos por grupo (200 por defecto)
  grupos     grados de corrosión separados por coma (por defecto, los seis)
  modo       grupo (n y r medios del grupo, por defecto), probeta (n y r de cada probeta) o escala (n ajustado
             al volumen declarado)
Imprime las estadísticas y escribe mc100_1d_<modo>_<grupos>.json junto a este archivo.
"""
import json
import math
import os
import sys
import time
import numpy as np
from scipy.signal import fftconvolve

RW = 2.5
A0 = math.pi * RW * RW
ELLS = (0.207, 0.4307 * 58.0 ** 2 / 65.7 ** 2, 0.4307, 0.4307 * 84.0 ** 2 / 65.7 ** 2)   # 0.207: ell con chi_p = 0.75
GRUPOS = {0.01: (115, 0.078), 0.08: (211, 0.142), 1.36: (254, 0.312), 3.83: (318, 0.456), 6.42: (380, 0.55),
          18.98: (431, 0.74)}
NP = {0.01: [117, 115, 119, 111, 114], 0.08: [212, 214, 209, 205, 217], 1.36: [227, 238, 269, 289, 245],
      3.83: [316, 318, 319, 319, 318], 6.42: [398, 379, 356, 378, 389], 18.98: [435, 456, 423, 425, 418]}
RP = {0.01: [0.07, 0.09, 0.08, 0.08, 0.07], 0.08: [0.13, 0.15, 0.16, 0.14, 0.13], 1.36: [0.19, 0.33, 0.34, 0.36, 0.34],
      3.83: [0.47, 0.49, 0.48, 0.35, 0.49], 6.42: [0.56, 0.52, 0.54, 0.57, 0.56], 18.98: [0.76, 0.72, 0.74, 0.72, 0.76]}


def lente(s):
    """Área de la intersección del disco del alambre con un disco de radio s centrado en el borde."""
    s = np.asarray(s, float)
    out = np.zeros_like(s)
    m = s > 0
    x = np.minimum(s[m], 2 * RW - 1e-12)
    out[m] = (x * x * np.arccos(x / (2 * RW)) + RW * RW * np.arccos(1 - x * x / (2 * RW * RW))
              - 0.5 * x * np.sqrt(4 * RW * RW - x * x))
    return out


def union_rayos(ths, ss, dth=2.5e-4):
    """Área de la unión de discos de radio ss centrados en el borde en ángulos ths (rad), dentro del alambre."""
    ref = ths[0]
    D = np.angle(np.exp(1j * (np.asarray(ths) - ref)))
    w = np.arcsin(np.minimum(np.asarray(ss) / RW, 1.0))
    a0, a1 = (D - w).min(), (D + w).max()
    nr = int(math.ceil((a1 - a0) / dth))
    tt = a0 + (np.arange(nr) + 0.5) * (a1 - a0) / nr
    lo, hi = [], []
    for Dj, s in zip(D, ss):
        d = tt - Dj
        disc = s * s - RW * RW * np.sin(d) ** 2
        ok = (disc > 0) & (np.cos(d) > 0)
        q = np.sqrt(np.where(ok, disc, 0.0))
        lo.append(np.where(ok, RW * np.cos(d) - q, np.nan))
        hi.append(np.where(ok, np.minimum(RW * np.cos(d) + q, RW), np.nan))
    lo = np.array(lo); hi = np.array(hi)
    orden = np.argsort(np.where(np.isnan(lo), np.inf, lo), axis=0)
    lo = np.take_along_axis(lo, orden, axis=0); hi = np.take_along_axis(hi, orden, axis=0)
    tot = np.zeros(nr); cs = np.full(nr, np.nan); ce = np.full(nr, np.nan)
    for k in range(lo.shape[0]):
        a, b = lo[k], hi[k]
        val = ~np.isnan(a)
        nuevo = val & (np.isnan(cs) | (a > ce))
        cerrar = nuevo & ~np.isnan(cs)
        tot[cerrar] += 0.5 * (ce[cerrar] ** 2 - cs[cerrar] ** 2)
        cs[nuevo] = a[nuevo]; ce[nuevo] = b[nuevo]
        ext = val & ~nuevo
        ce[ext] = np.maximum(ce[ext], b[ext])
    fin = ~np.isnan(cs)
    tot[fin] += 0.5 * (ce[fin] ** 2 - cs[fin] ** 2)
    return float(tot.sum() * (a1 - a0) / nr)


def perdida_z(zc, th, r, zg):
    """a(z) = área quitada / A0 en la rejilla zg (uniforme), con la unión de lentes. zc ordenado; th en rad.
    r puede ser escalar o arreglo (radio por picadura)."""
    dz = zg[1] - zg[0]
    rr = np.broadcast_to(np.asarray(r, float), zc.shape)
    S = np.zeros(len(zg))
    for j in range(len(zc)):
        i0 = max(0, int(math.ceil((zc[j] - rr[j] - zg[0]) / dz)))
        i1 = min(len(zg), int(math.floor((zc[j] + rr[j] - zg[0]) / dz)) + 1)
        if i1 <= i0:
            continue
        s = np.sqrt(np.clip(rr[j] ** 2 - (zg[i0:i1] - zc[j]) ** 2, 0, None))
        S[i0:i1] += lente(s)
    # z con algún par solapado en el plano: se corrige con la unión por rayos
    marcar = np.zeros(len(zg), bool)
    for j in range(len(zc)):
        k = j + 1
        while k < len(zc) and zc[k] - zc[j] < rr[j] + rr[k]:
            cuerda = 2 * RW * abs(math.sin((th[j] - th[k]) / 2))
            if cuerda < rr[j] + rr[k]:
                lo_z, hi_z = max(zc[j] - rr[j], zc[k] - rr[k]), min(zc[j] + rr[j], zc[k] + rr[k])
                i0 = max(0, int(math.ceil((lo_z - zg[0]) / dz)))
                i1 = min(len(zg), int(math.floor((hi_z - zg[0]) / dz)) + 1)
                if i1 > i0:
                    z = zg[i0:i1]
                    sj = np.sqrt(np.clip(rr[j] ** 2 - (z - zc[j]) ** 2, 0, None))
                    sk = np.sqrt(np.clip(rr[k] ** 2 - (z - zc[k]) ** 2, 0, None))
                    marcar[i0:i1] |= (sj + sk) > cuerda
            k += 1
    U = S.copy()
    for i in np.nonzero(marcar)[0]:
        z = zg[i]
        a = np.nonzero(np.abs(zc - z) < rr)[0]
        s = np.sqrt(rr[a] ** 2 - (zc[a] - z) ** 2)
        # agrupar en racimos por solape angular (componentes conexas)
        n = len(a); padre = list(range(n))

        def raiz(x):
            while padre[x] != x:
                padre[x] = padre[padre[x]]; x = padre[x]
            return x
        for p in range(n):
            for q in range(p + 1, n):
                if 2 * RW * abs(math.sin((th[a[p]] - th[a[q]]) / 2)) < s[p] + s[q]:
                    padre[raiz(p)] = raiz(q)
        grupos = {}
        for p in range(n):
            grupos.setdefault(raiz(p), []).append(p)
        tot = 0.0
        for g in grupos.values():
            if len(g) == 1:
                tot += float(lente(s[g[0]]))
            else:
                tot += union_rayos(th[a[g]], s[g])
        U[i] = tot
    return U / A0, S / A0


TOPE = 'P'     # 'P': primer pliegue, lam <= pi/(2k); 'G': mínimo global en (0, pi/k)


def modo_seccion(a, dz, ell, nlam=120, tope=None):
    """Teoría lineal del modo de sección: devuelve (1 - R_1D, índice de c*, S_min(c))."""
    tope = tope or TOPE
    k = math.sqrt(1.5) / ell
    lams = np.linspace(2 * dz, (math.pi / k * 0.999) if tope == 'G' else (math.pi / (2 * k)), nlam)
    Smin = np.full(len(a), np.inf)
    for lam in lams:
        n = int(round(lam / dz))
        t = np.arange(-n, n + 1) * dz
        w = np.cos(k * t) * dz
        w[0] *= 0.5; w[-1] *= 0.5
        conv = fftconvolve(a, w, mode='same')
        S = 0.5 * k * conv / math.sin(k * n * dz)
        Smin = np.minimum(Smin, S)
    i = int(np.argmax(Smin))
    return Smin[i], i, Smin


def sorteo(rng, n, r, per=None):
    if per is not None:     # modo probeta: n_i y r_i de la probeta k
        n, r = per
    zc = np.sort(rng.uniform(0.0, 100.0, n))
    th = rng.uniform(0.0, 2 * math.pi, n)
    return zc, th, r


def analizar(zc, th, r, dz=0.005, ells=None):
    zg = np.arange(-1.5, 101.5 + 1e-9, dz)
    a, asum = perdida_z(zc, th, r, zg)
    ia = int(np.argmax(a))
    rmed = float(np.mean(r))
    fila = dict(amax=float(a[ia]), z_amax=float(zg[ia]), phi_real=float(a[(zg >= 0) & (zg <= 100)].mean()))
    for ell in (ells or ELLS):
        x, i, Smin = modo_seccion(a, dz, ell)
        xg, ig, _ = modo_seccion(a, dz, ell, tope='G')
        c = zg[i]
        lejos = np.abs(zg - c) > 2.6 * ell
        x2 = float(np.max(np.where(lejos, Smin, -1.0)))
        act = int(np.sum(np.abs(zc - c) < rmed + 1.28 * ell))
        fila[ell] = dict(R=1 - x, c=float(c), R2=1 - x2, coincide=abs(c - zg[ia]) <= rmed + 1.28 * ell, nact=act,
                         RG=1 - xg, cG=float(zg[ig]), a_c=float(a[i]))
    return fila


def main():
    nreal = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    grupos = [float(g) for g in sys.argv[2].split(',')] if len(sys.argv) > 2 else list(GRUPOS)
    modo = sys.argv[3] if len(sys.argv) > 3 else 'grupo'
    resumen = {}
    codigo = {'grupo': 1, 'probeta': 2, 'escala': 3}[modo]
    for g in grupos:
        n, r = GRUPOS[g]
        if modo == 'escala':          # n escalado para que el volumen quitado real iguale al phi declarado
            ph0 = np.mean([analizar(*sorteo(np.random.default_rng(900 + i), n, r), ells=(0.4307,))['phi_real']
                           for i in range(10)])
            n = int(round(n * (g / 100) / ph0))
            print(f'\n(escala) phi = {g} %: phi real con n medio = {100 * ph0:.3f} %; n escalado a {n}')
        t0 = time.time()
        filas = []
        dz = 0.005 if r < 0.3 else 0.01
        for kreal in range(nreal):
            per = (NP[g][kreal % 5], RP[g][kreal % 5]) if modo == 'probeta' else None
            # semilla de cada sorteo: (20260928, modo, 100*phi, k), para poder repetirlo
            rng = np.random.default_rng([20260928, codigo, int(round(100 * g)), kreal])
            zc, th, rr = sorteo(rng, n, r, per)
            filas.append(analizar(zc, th, rr, dz=dz))
        am = np.array([f['amax'] for f in filas]); ph = np.array([f['phi_real'] for f in filas])
        print(f'\n== phi = {g} % ({modo}): n = {n}, r = {r} mm ({r / 0.4307:.2f} ell), {nreal} sorteos de 100 mm, '
              f'{time.time() - t0:.0f} s')
        for ell in ELLS:
            dG = np.array([f[ell]['RG'] - f[ell]['R'] for f in filas])
            cG = np.mean([abs(f[ell]['cG'] - f[ell]['c']) > 0.5 for f in filas])
            print(f'  [pliegue] ell {ell:.4f}: mínimo global menos primer pliegue: media {dG.mean():+.4f},'
                  f' mín {dG.min():+.4f}; otra ventana en {100 * cG:.0f} % de los sorteos')
        print(f'  phi real (volumen quitado/volumen) media {100 * ph.mean():.3f} %; sección más débil: pérdida media '
              f'{100 * am.mean():.3f} %, s {100 * am.std(ddof=1):.3f}, p10/p50/p90 '
              f'{np.round(100 * np.percentile(am, [10, 50, 90]), 3)} %; R solo área p50 {1 - np.median(am):.4f}')
        res_g = dict(amax=am.tolist(), phi_real=ph.tolist())
        for ell in ELLS:
            R = np.array([f[ell]['R'] for f in filas]); R2 = np.array([f[ell]['R2'] for f in filas])
            co = np.mean([f[ell]['coincide'] for f in filas]); na = np.array([f[ell]['nact'] for f in filas])
            print(f'  ell = {ell:.4f}: R_1D media {R.mean():.4f}, s {R.std(ddof=1):.4f}, p10/p50/p90 '
                  f'{np.round(np.percentile(R, [10, 50, 90]), 4)} | ventana 1D = sección de área mínima en '
                  f'{100 * co:.0f} % | segunda ventana: R2 - R mediana {np.median(R2 - R):.4f} (p10 '
                  f'{np.percentile(R2 - R, 10):.4f}) | picaduras en el entorno activo: p10/p50/p90 '
                  f'{np.percentile(na, [10, 50, 90])}')
            res_g[str(ell)] = dict(R=R.tolist(), R2=R2.tolist(), c=[f[ell]['c'] for f in filas], nact=na.tolist(),
                                   RG=[f[ell]['RG'] for f in filas], cG=[f[ell]['cG'] for f in filas])
        # cambio de ventana con ell y efecto de K_Ic en cada sorteo (ELLS: 0.207, 0.336, 0.4307 y 0.704)
        E207, E58, E66, E84 = ELLS
        c66 = np.array([f[E66]['c'] for f in filas])
        for et, e in (('K_Ic 84 (ell 0.704)', E84), ('K_Ic 58 (ell 0.336)', E58), ('ell 0.207 (chi_p 0.75)', E207)):
            dR = np.array([f[e]['R'] - f[E66]['R'] for f in filas])
            ce = np.array([f[e]['c'] for f in filas])
            print(f'  {et}: dR_1D media {dR.mean():+.4f} (p10/p90 {np.percentile(dR, 10):+.4f}/'
                  f'{np.percentile(dR, 90):+.4f}); otra ventana (> 1 mm) en {100 * np.mean(np.abs(ce - c66) > 1):.0f} %')
        resumen[str(g)] = res_g
        sys.stdout.flush()
    etiqueta = '_'.join(str(g) for g in grupos)
    json.dump(resumen, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'mc100_1d_{modo}_{etiqueta}.json'),
                            'w'))


if __name__ == '__main__':
    main()
