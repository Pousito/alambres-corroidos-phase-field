"""
Malla de gmsh de un tramo de alambre con picaduras, con optimización posterior de la malla.

Es modelo/malla_alambre.py (misma geometría, mismos refinamientos y mismo formato de las picaduras) con las
opciones --netgen, --relocate y --opt-gmsh, que optimizan la malla después de generarla, y --algo3d y
--umbral-opt. La usa malla_netgen.py.

Uso: python malla_alambre_netgen.py una.msh --pits 0.55@10.0,0 --netgen 2
"""
import argparse
import math

import gmsh

p = argparse.ArgumentParser()
p.add_argument('salida')
p.add_argument('--D', type=float, default=5.0, help='diámetro, mm')
p.add_argument('--L', type=float, default=20.0, help='largo modelado, mm')
p.add_argument('--pits', nargs='*', default=[], help='picaduras: radio@z,angulo[,profundidad]')
p.add_argument('--h', type=float, default=0.5, help='tamaño de elemento lejos de las picaduras, mm')
p.add_argument('--h-pit', type=float, default=0.08, help='tamaño de elemento en la picadura, mm')
p.add_argument('--franja', default=None,
               help='h,semiancho: franja de tamaño h en |z - z0| <= semiancho, en toda la sección')
p.add_argument('--kb', type=float, default=2.2, help='radio de la bola fina, en veces el radio de la boca')
p.add_argument('--kt', type=float, default=1.5, help='espesor de transición de la bola fina, en veces el radio de la boca')
p.add_argument('--orientar', action='store_true', help='orienta cada esfera con la costura hacia el eje del alambre')
p.add_argument('--z-franja', type=float, default=None, help='centro de la franja, mm (por defecto, la primera picadura; sin picaduras, L/2)')
p.add_argument('--ver', action='store_true', help='abrir la GUI de gmsh al final')
p.add_argument('--sin-centros', action='store_true',
               help='no poner nodos en el eje de las caras extremas (los usa el apoyo deslizante de pf_elastoplastico.py)')
# optimización de la malla después de generarla
p.add_argument('--algo3d', type=int, default=10, help='Mesh.Algorithm3D: 10 HXT (por defecto), 1 Delaunay, 4 Frontal')
p.add_argument('--netgen', type=int, default=0, help='vueltas de optimize("Netgen") después de generar')
p.add_argument('--relocate', type=int, default=0, help='vueltas de optimize("Relocate3D") después de generar')
p.add_argument('--opt-gmsh', type=int, default=0, help='vueltas de optimize("") (optimizador de gmsh) después de generar')
p.add_argument('--umbral-opt', type=float, default=None, help='Mesh.OptimizeThreshold (gmsh usa 0.3 por defecto)')
args = p.parse_args()

R = args.D / 2
gmsh.initialize()
gmsh.option.setNumber('General.Terminal', 1)
gmsh.model.add('alambre')
occ = gmsh.model.occ
cil = occ.addCylinder(0, 0, 0, 0, 0, args.L, R)


def lee_pit(spec):
    """radio@z,angulo[,profundidad] -> (a, z, angulo en radianes, profundidad); sin profundidad, semiesfera (p = a)."""
    a, resto = spec.split('@')
    partes = resto.split(',')
    a, z, ang = float(a), float(partes[0]), math.radians(float(partes[1]))
    p = float(partes[2]) if len(partes) > 2 else a
    if not 0 < p <= a:
        raise SystemExit(f'picadura {spec}: la profundidad tiene que estar entre 0 y el radio de la boca')
    return a, z, ang, p


esferas = []
for spec in args.pits:
    a, z, ang, p = lee_pit(spec)
    if p == a:                                     # semiesfera
        rho, dc = a, R
    else:
        rho = (a * a + p * p) / (2.0 * p)          # radio de la esfera que da un casquete de boca a y profundidad p
        dc = R + rho - p                           # distancia del centro de la esfera al eje
    cx, cy = dc * math.cos(ang), dc * math.sin(ang)
    if args.orientar:
        # la esfera de OCC tiene los polos en su eje z local y la costura en su plano x local. Se orienta con el eje
        # polar tangente al manto (los polos quedan fuera del material) y la costura hacia el eje del alambre:
        # x -> -n, y -> z, z -> t, con n la normal exterior y t la tangente circunferencial.
        s = occ.addSphere(0.0, 0.0, 0.0, rho)
        c_, s_ = math.cos(ang), math.sin(ang)
        occ.affineTransform([(3, s)], [-c_, 0.0, -s_, cx, -s_, 0.0, c_, cy, 0.0, 1.0, 0.0, z])
        esferas.append((3, s))
    else:
        esferas.append((3, occ.addSphere(cx, cy, z, rho)))
if esferas:
    out, _ = occ.cut([(3, cil)], esferas, removeTool=True)
    vol = out[0][1]
else:
    vol = cil
occ.synchronize()

# ----- grupos físicos según la posición de cada cara
caras = gmsh.model.getBoundary([(3, vol)], oriented=False)
abajo, arriba, lateral = [], [], []
for dim, tag in caras:
    cx, cy, cz = gmsh.model.occ.getCenterOfMass(dim, tag)
    if abs(cz) < 1e-6 and abs(cx) < 1e-6 and abs(cy) < 1e-6:
        abajo.append(tag)
    elif abs(cz - args.L) < 1e-6 and abs(cx) < 1e-6 and abs(cy) < 1e-6:
        arriba.append(tag)
    else:
        lateral.append(tag)
# ----- nodos en el eje de las dos caras extremas: el apoyo deslizante fija ahí u_x = u_y = 0, que es exacto en tracción
if not args.sin_centros:
    centros = [occ.addPoint(0, 0, 0), occ.addPoint(0, 0, args.L)]
    occ.synchronize()
    gmsh.model.mesh.embed(0, [centros[0]], 2, abajo[0])
    gmsh.model.mesh.embed(0, [centros[1]], 2, arriba[0])
gmsh.model.addPhysicalGroup(3, [vol], tag=1); gmsh.model.setPhysicalName(3, 1, 'alambre')
gmsh.model.addPhysicalGroup(2, abajo, tag=2); gmsh.model.setPhysicalName(2, 2, 'abajo')
gmsh.model.addPhysicalGroup(2, arriba, tag=3); gmsh.model.setPhysicalName(2, 3, 'arriba')
gmsh.model.addPhysicalGroup(2, lateral, tag=4); gmsh.model.setPhysicalName(2, 4, 'lateral')

# ----- tamaño de malla: fino alrededor de cada picadura, grueso lejos
gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 0)
gmsh.option.setNumber('Mesh.MeshSizeFromPoints', 0)
gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 0)
f = gmsh.model.mesh.field
campos = []
for spec in args.pits:
    r, z, ang, _ = lee_pit(spec)                   # la bola fina se centra en la boca, con el radio de la boca
    b = f.add('Ball')
    f.setNumber(b, 'VIn', args.h_pit); f.setNumber(b, 'VOut', args.h)
    f.setNumber(b, 'XCenter', R * math.cos(ang)); f.setNumber(b, 'YCenter', R * math.sin(ang))
    f.setNumber(b, 'ZCenter', z); f.setNumber(b, 'Radius', args.kb * r); f.setNumber(b, 'Thickness', args.kt * r)
    campos.append(b)
if args.franja:
    # campo Box en toda la sección; VOut = --h, así que fuera de la franja no impone un techo menor
    h_f, semiancho = (float(v) for v in args.franja.split(','))
    if args.z_franja is not None:
        z0 = args.z_franja
    else:
        z0 = lee_pit(args.pits[0])[1] if args.pits else args.L / 2
    bx = f.add('Box')
    f.setNumber(bx, 'VIn', h_f); f.setNumber(bx, 'VOut', args.h)
    f.setNumber(bx, 'XMin', -R - 0.1); f.setNumber(bx, 'XMax', R + 0.1)
    f.setNumber(bx, 'YMin', -R - 0.1); f.setNumber(bx, 'YMax', R + 0.1)
    f.setNumber(bx, 'ZMin', z0 - semiancho); f.setNumber(bx, 'ZMax', z0 + semiancho)
    f.setNumber(bx, 'Thickness', 0.5)              # transición de h_f a --h en 0.5 mm
    campos.append(bx)
if campos:
    m = f.add('Min'); f.setNumbers(m, 'FieldsList', campos); f.setAsBackgroundMesh(m)
else:
    gmsh.option.setNumber('Mesh.MeshSizeMax', args.h)
gmsh.option.setNumber('Mesh.Algorithm3D', args.algo3d)   # 10 = HXT
gmsh.option.setNumber('Mesh.Optimize', 1)
if args.umbral_opt is not None:
    gmsh.option.setNumber('Mesh.OptimizeThreshold', args.umbral_opt)
gmsh.model.mesh.generate(3)


def _calidad(etiqueta):
    t = gmsh.model.mesh.getElements(3)[1][0]
    g = gmsh.model.mesh.getElementQualities(t, 'gamma')
    print(f'  [{etiqueta}] tetraedros {len(t)} | gamma mínimo {min(g):.4f} | bajo 0.1: {sum(x < 0.1 for x in g)}', flush=True)


if args.opt_gmsh or args.netgen or args.relocate:
    _calidad('después de generar')
for _ in range(args.opt_gmsh):
    gmsh.model.mesh.optimize('')
    _calidad('optimize de gmsh')
for _ in range(args.netgen):
    gmsh.model.mesh.optimize('Netgen')
    _calidad('optimize Netgen')
for _ in range(args.relocate):
    gmsh.model.mesh.optimize('Relocate3D')
    _calidad('optimize Relocate3D')
tets = gmsh.model.mesh.getElements(3)[1][0]
n_el = len(tets)
gmsh.write(args.salida)
gam = gmsh.model.mesh.getElementQualities(tets, 'gamma')
print(f'malla escrita: {args.salida}  |  tetraedros: {n_el}  |  picaduras: {len(args.pits)}  |  gamma mínimo '
      f'{min(gam):.3f}, bajo 0.1: {sum(g < 0.1 for g in gam)}, bajo 0.2: {sum(g < 0.2 for g in gam)}')
if args.ver:
    gmsh.fltk.run()
gmsh.finalize()
