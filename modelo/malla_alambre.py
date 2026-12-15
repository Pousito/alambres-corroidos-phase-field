"""
Malla de gmsh de un tramo de alambre con picaduras, para pf_elastoplastico.py.

El alambre es un cilindro de diámetro D y largo L. Cada picadura es una esfera que se resta del cilindro:
  - semiesfera con centro en el manto, como en Xue et al. (2021);
  - casquete esférico de boca a y profundidad p: esfera de radio rho = (a^2 + p^2) / (2p) con centro a
    R + rho - p del eje. Con p = a se recupera la semiesfera.
Grupos físicos: 1 (volumen), 2 (cara inferior), 3 (cara superior) y 4 (manto, 'lateral'). pf_elastoplastico.py
usa el 2 y el 3 para las condiciones de borde.

Formato de cada picadura: radio@z,angulo[,profundidad], con las longitudes en mm y el ángulo en grados.

Uso:
    python malla_alambre.py sano.msh
    python malla_alambre.py una.msh --pits 0.55@10.0,0
    python malla_alambre.py casquete.msh --pits 0.55@10,0,0.165 --h-pit 0.06

Refinamiento: una bola fina alrededor de cada picadura (--h-pit, --kb, --kt) y, si se pide, una franja fina en
toda la sección (--franja h,semiancho), donde se espera la grieta. Con --orientar, la costura de cada esfera queda
hacia el eje del alambre, lo que evita tetraedros muy planos en picaduras cercanas a +/-90 grados.
mallado/malla_alambre_netgen.py es este mismo generador con la optimización posterior de la malla.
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
gmsh.option.setNumber('Mesh.Algorithm3D', 10)      # HXT, rápido y robusto
gmsh.option.setNumber('Mesh.Optimize', 1)
gmsh.model.mesh.generate(3)
tets = gmsh.model.mesh.getElements(3)[1][0]
n_el = len(tets)
gmsh.write(args.salida)
gam = gmsh.model.mesh.getElementQualities(tets, 'gamma')
print(f'malla escrita: {args.salida}  |  tetraedros: {n_el}  |  picaduras: {len(args.pits)}  |  gamma mínimo '
      f'{min(gam):.3f}, bajo 0.1: {sum(g < 0.1 for g in gam)}, bajo 0.2: {sum(g < 0.2 for g in gam)}')
if args.ver:
    gmsh.fltk.run()
gmsh.finalize()
