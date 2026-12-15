"""
Genera la malla de una ventana y revisa su calidad.

Lee un caso en JSON con 'specs' (picaduras radio@z,angulo,profundidad) y 'args' (resto de los argumentos de
malla_alambre_netgen.py). Aplica los giros pedidos, genera la malla, corrige el manto con modelo/corregir_manto.py
(kappa = 0.07) y calcula la calidad gamma de los tetraedros. Los de gamma < 0.1 se agrupan (a menos de 0.3 mm) y de
cada grupo se informan la posición y las tres picaduras más cercanas.

Uso: python malla_netgen.py <caso.json> <salida, sin _corr.msh> [indice:grados ...]
Escribe <salida>_corr.msh y <salida>.json.
"""
import json, math, os, subprocess, sys, time, hashlib
sys.stdout.reconfigure(encoding='utf-8')
AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
R = 2.5


def pits_de(specs):
    out = []
    for s in specs:
        a, resto = s.split('@'); pp = resto.split(',')
        out.append([float(a), float(pp[0]), float(pp[1]), float(pp[2]) if len(pp) > 2 else float(a)])
    return out


def spec(p):
    a, z, th, pr = p
    return f'{a:g}@{z:.4f},{th % 360:.2f},{pr:g}'


def malla(caso, salida, giros):
    pits = pits_de(caso['specs'])
    for i, d in giros:
        pits[i][2] = (pits[i][2] + d) % 360
    specs = [spec(p) for p in pits]
    crudo, corr = salida + '.msh', salida + '_corr.msh'
    t0 = time.time()
    r = subprocess.run([sys.executable, '-B', os.path.join(AQUI, 'malla_alambre_netgen.py'), crudo, '--pits', *specs, *caso['args']],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode != 0 or not os.path.isfile(crudo):
        return dict(ok=False, error=((r.stdout or '') + (r.stderr or ''))[-800:], specs=specs)
    subprocess.run([sys.executable, '-B', os.path.join(RAIZ, 'modelo', 'corregir_manto.py'), crudo, corr, '--kappa', '0.07'],
                   capture_output=True, text=True)
    os.remove(crudo)
    import numpy as np
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
    gmsh.open(corr)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    idx = {int(t): k for k, t in enumerate(tags)}
    X = xyz.reshape(-1, 3)
    _, et, en = gmsh.model.mesh.getElements(3)
    et, en = et[0], en[0].reshape(-1, 4)
    g = np.array(gmsh.model.mesh.getElementQualities(et, 'gamma'))
    gmsh.finalize()
    malos = []
    for k in np.where(g < 0.1)[0]:
        c = X[[idx[int(t)] for t in en[k]]].mean(axis=0)
        malos.append((float(g[k]), float(c[2]), math.degrees(math.atan2(c[1], c[0])) % 360, float(math.hypot(c[0], c[1]))))
    grupos = []
    for m in sorted(malos):
        for gr in grupos:
            if math.hypot(m[1] - gr['z'], R * math.radians(((m[2] - gr['th'] + 180) % 360) - 180)) < 0.3:
                gr['n'] += 1; break
        else:
            grupos.append(dict(z=m[1], th=m[2], r=m[3], gamma=m[0], n=1))
    for gr in grupos:
        d = []
        for i, (a, z, th, pr) in enumerate(pits):
            ds = math.hypot(gr['z'] - z, R * math.radians(((gr['th'] - th + 180) % 360) - 180))
            d.append((round(ds - a, 4), i))
        d.sort()
        gr['cerca'] = [dict(i=i, borde_a=ds) for ds, i in d[:3]]
    res = dict(ok=True, tets=int(len(et)), gamma_min=float(g.min()), bajo=int((g < 0.1).sum()), grupos=grupos,
               pasa=bool(g.min() >= 0.1), segundos=round(time.time() - t0), md5=hashlib.md5(open(corr, 'rb').read()).hexdigest(),
               specs=specs, giros=[[i, d] for i, d in giros], malla=os.path.basename(corr))
    return res


if __name__ == '__main__':
    caso = json.load(open(sys.argv[1], encoding='utf-8'))
    salida = sys.argv[2]
    giros = [(int(x.split(':')[0]), float(x.split(':')[1])) for x in sys.argv[3:]]
    res = malla(caso, salida, giros)
    json.dump(res, open(salida + '.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    if not res['ok']:
        print('el mallado falló:', res['error']); sys.exit(1)
    print(f"{os.path.basename(salida)}: {res['tets']} tetraedros, gamma min {res['gamma_min']:.4f}, bajo 0.1: {res['bajo']}, "
          f"{len(res['grupos'])} grupos, {res['segundos']} s -> {'cumple gamma >= 0.1' if res['pasa'] else 'no cumple gamma >= 0.1'}")
    for gr in res['grupos']:
        print(f"  grupo: z = {gr['z']:.3f}, theta = {gr['th']:.1f}, r = {gr['r']:.3f}, gamma {gr['gamma']:.4f}, {gr['n']} tetraedros; "
              'picaduras: ' + '; '.join(f"#{c['i']} (borde a {c['borde_a']:+.3f} mm)" for c in gr['cerca']))
