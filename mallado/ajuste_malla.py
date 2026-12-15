"""
Malla de una ventana con control de calidad. Si quedan tetraedros con gamma < 0.1, gira las picaduras cercanas al
grupo de menor gamma (+-0.5, +-1, +-1.5 y +-2 grados; máximo 2 grados por picadura y 6 giros por malla) y acepta el
primer giro que despeja ese lugar sin aumentar el total de tetraedros malos.

Al final calcula el efecto de los giros en la pérdida de sección a(z) (geo_comun.perfil) y en la resistencia 1D del
centro de la ventana, con ell = 0.4307 mm. Para esto último toma el mínimo de S en todo lam < pi/k y supone la misma
boca y la misma razón p/a en todas las picaduras.

Uso: python ajuste_malla.py <caso.json> <carpeta de salida>
Deja <nombre>_corr.msh y <nombre>_ajuste.json en la carpeta de salida.
"""
import json, math, os, shutil, sys, time
sys.stdout.reconfigure(encoding='utf-8')
AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(RAIZ, 'sorteo_y_calculo_1d'))
import malla_netgen as M

PASOS = [0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0]
MAX_GIRO, MAX_AJUSTES, CERCA = 2.0, 6, 0.3


def lugar_resuelto(res, gr):
    for g in res['grupos']:
        if math.hypot(g['z'] - gr['z'], M.R * math.radians(((g['th'] - gr['th'] + 180) % 360) - 180)) < CERCA:
            return False
    return True


def efecto_1d(specs0, specs1):
    import numpy as np
    import geo_comun as G
    p0, p1 = M.pits_de(specs0), M.pits_de(specs1)
    a, pa = p0[0][0], p0[0][3] / p0[0][0]
    zs = np.arange(0.0, 20.0 + 1e-9, 0.005)
    out = []
    for P in (p0, p1):
        zc = np.array([q[1] for q in P]); tc = np.radians([q[2] for q in P])
        out.append(G.perfil(zc, tc, a, pa, zs, nth=2000))
    da = float(np.max(np.abs(out[1] - out[0])))
    r = []
    for prof in out:
        k = math.sqrt(1.5) / 0.4307
        dz = zs[1] - zs[0]
        best = None
        for lam in np.linspace(2 * dz, math.pi / k * 0.999, 120):
            n = int(round(lam / dz)); tt = np.arange(-n, n + 1) * dz
            w = np.cos(k * tt) * dz; w[0] *= 0.5; w[-1] *= 0.5
            S = 0.5 * k * np.convolve(prof, w[::-1], mode='same') / math.sin(k * n * dz)
            best = S if best is None else np.minimum(best, S)
        m = np.abs(zs - 10.0) <= 1.0
        r.append(float(np.max(best[m])))
    return dict(delta_a_max=da, uno_menos_R1D=r, delta_R1D=r[0] - r[1])


def main():
    caso = json.load(open(sys.argv[1], encoding='utf-8'))
    dest = sys.argv[2]
    os.makedirs(dest, exist_ok=True)
    nom = caso['nombre']
    tmp = os.path.join(dest, '_tmp_' + nom)
    t0 = time.time()
    giros, intentos = [], []
    res = M.malla(caso, tmp, giros)
    intentos.append(dict(giros=[], gamma_min=res.get('gamma_min'), bajo=res.get('bajo'), grupos=len(res.get('grupos', []))))
    print(f"{nom}: sin giros, {res.get('tets')} tetraedros, gamma min {res.get('gamma_min', 0):.4f}, bajo 0.1: {res.get('bajo')}, "
          f"{len(res.get('grupos', []))} grupos ({res.get('segundos')} s)", flush=True)
    if not res['ok']:
        print('el mallado falló'); return
    while not res['pasa'] and len(giros) < MAX_AJUSTES:
        gr = min(res['grupos'], key=lambda g: g['gamma'])
        arreglado = False
        for cand in gr['cerca']:
            i = cand['i']
            ya = sum(d for j, d in giros if j == i)
            for d in PASOS:
                if abs(ya + d) > MAX_GIRO + 1e-9:
                    continue
                prueba = giros + [(i, d)]
                r2 = M.malla(caso, tmp, prueba)
                intentos.append(dict(giros=prueba, gamma_min=r2.get('gamma_min'), bajo=r2.get('bajo'),
                                     grupos=len(r2.get('grupos', []))))
                print(f"  giro #{i} {d:+.1f} grados (z = {gr['z']:.3f}, theta = {gr['th']:.1f}): gamma min "
                      f"{r2.get('gamma_min', 0):.4f}, bajo 0.1: {r2.get('bajo')}", flush=True)
                if r2['ok'] and lugar_resuelto(r2, gr) and r2['bajo'] <= res['bajo']:
                    giros, res, arreglado = prueba, r2, True
                    break
            if arreglado:
                break
        if not arreglado:
            print(f"  el lugar z = {gr['z']:.3f}, theta = {gr['th']:.1f} no se arregla con giros de hasta {MAX_GIRO} grados")
            break
    final = os.path.join(dest, nom + '_corr.msh')
    shutil.move(tmp + '_corr.msh', final)
    if os.path.isfile(tmp + '.json'):
        os.remove(tmp + '.json')
    efecto = efecto_1d(caso['specs'], res['specs']) if giros else dict(delta_a_max=0.0, delta_R1D=0.0)
    out = dict(nombre=nom, pasa=res['pasa'], tets=res['tets'], gamma_min=res['gamma_min'], bajo=res['bajo'], md5=res['md5'],
               malla=os.path.basename(final), giros=[dict(picadura=i, spec_antes=caso['specs'][i], grados=d) for i, d in giros],
               specs=res['specs'], args=caso['args'], efecto_1d=efecto, intentos=intentos,
               minutos=round((time.time() - t0) / 60, 1), origen=caso.get('origen', ''))
    json.dump(out, open(os.path.join(dest, nom + '_ajuste.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f"{nom}: {'cumple gamma >= 0.1' if res['pasa'] else 'no cumple gamma >= 0.1'} con {len(giros)} giro(s); {res['tets']} tetraedros, gamma min "
          f"{res['gamma_min']:.4f}; delta a max {efecto['delta_a_max']:.5f}, delta R_1D {efecto['delta_R1D']:+.5f}; "
          f"{out['minutos']} min; md5 {res['md5'][:8]}", flush=True)


if __name__ == '__main__':
    main()
