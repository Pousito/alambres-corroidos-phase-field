"""
Modelo phase-field elastoplástico en 3D con FEniCSx. Unidades: N, mm, MPa.

Parte del cuaderno phase_field_elastoplastico_3D de L. Quinteros, del que vienen la formulación y las funciones
return_mapping, consistent_tangent, update_history, solve_damage y las iteraciones de Newton:
  - pequeñas deformaciones, eps = eps_e + eps_p;
  - plasticidad J2 con endurecimiento isótropo lineal (H_iso a partir de E_T), retorno radial en los puntos de
    Gauss y tangente consistente;
  - tensión degradada sigma = g(d) sigma_bar, con g(d) = (1 - d)^2 + kappa;
  - fuerza motriz psi_e+ + chi_p W_p, con la división volumétrica-desviadora de Amor y
    W_p = sigma_y0 p + H_iso p^2 / 2. Sin --cotas se usa su máximo histórico, H = max(H_n, psi_e+ + chi_p W_p);
    con --cotas se usa el valor actual y la irreversibilidad queda en las cotas del daño;
  - esquema escalonado (mecánica, fuerza motriz, daño) con relajación 0.75 e irreversibilidad d >= d_n.
En la memoria se agregaron el modelo AT1 con cotas, la lectura de mallas de gmsh con el apoyo deslizante, la
búsqueda lineal del Newton, la partición del incremento cuando no converge, los incrementos finos cerca del pico
y el daño nulo en los extremos.

Modelos de daño (--modelo):
  AT2  -Gc l Lap(d) + (Gc/l + 2H) d = 2H, el del cuaderno.
  AT1  densidad w(d) = d, con etapa elástica: no hay daño mientras la fuerza motriz no pase 3 Gc / (16 l)
       (Pham et al. 2011; Kristensen et al. 2021). Sin --cotas, el umbral se impone con el mínimo del campo
       histórico (Navidtehrani et al. 2021). Con --cotas, el daño minimiza la energía con d_n <= d <= 1
       (SNES-VI de PETSc); es el modelo de la memoria.

Casos (--caso):
  placa  placa de 10 x 20 x 2 mm con entalla lateral, la del cuaderno.
  barra  barra homogénea en tracción, con solución cerrada para verificar.
  sent   placa con entalla de Miehe et al. (2010) en deformación plana, para verificar el límite frágil.
  malla  malla de gmsh con grupos físicos 2 (abajo) y 3 (arriba). Es el caso del alambre.

Escribe curva_<caso>.csv en cada paso y los campos en campos.xdmf. Las factorizaciones LU usan MUMPS.
Los cálculos de la memoria se hicieron con DOLFINx 0.9.0; el programa admite también la interfaz de 0.10.
"""
import argparse, csv, inspect, os, time

import basix
import numpy as np
import ufl
import dolfinx
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, io, mesh
import dolfinx.fem.petsc as fem_petsc

# ----------------------------------------------------------------------------- argumentos
pa = argparse.ArgumentParser(description='Modelo phase-field elastoplástico (a partir del código de L. Quinteros)')
pa.add_argument('--caso', choices=['placa', 'barra', 'sent', 'malla'], default='placa',
                help='malla es el alambre; placa, barra y sent son casos de verificación')
pa.add_argument('--malla', default=None, help='archivo .msh para --caso malla')
pa.add_argument('--salida', default=None, help='carpeta de resultados (por defecto, salida_<caso>)')
pa.add_argument('--nx', type=int, help='elementos en x (placa y barra)')
pa.add_argument('--ny', type=int, help='elementos en y (placa y barra)')
pa.add_argument('--nz', type=int, help='elementos en z (placa y barra)')
pa.add_argument('--E', type=float, help='módulo de Young, MPa')
pa.add_argument('--nu', type=float, help='coeficiente de Poisson')
pa.add_argument('--sy0', type=float, help='tensión de fluencia inicial, MPa')
pa.add_argument('--ET', type=float, help='módulo tangente, MPa (H_iso = E E_T / (E - E_T))')
pa.add_argument('--Gc', type=float, help='tasa crítica de liberación de energía, N/mm')
pa.add_argument('--kappa', type=float, help='rigidez residual: g(d) = (1 - d)^2 + kappa')
pa.add_argument('--chi-p', type=float, help='fracción del trabajo plástico en la fuerza motriz')
pa.add_argument('--ell', type=float, help='longitud de regularización, mm')
pa.add_argument('--sigma-c', type=float,
                help='fija ell por la resistencia del modelo: AT2, ell = 27 E Gc / (256 sigma_c^2); '
                     'AT1, ell = 3 E Gc / (8 sigma_c^2)')
pa.add_argument('--modelo', choices=['AT2', 'AT1'], default='AT2',
                help='densidad de grieta: AT2 (w = d^2) o AT1 (w = d, con etapa elástica)')
pa.add_argument('--cotas', action='store_true',
                help='solo con --modelo AT1: daño con cotas d_n <= d <= 1, resuelto con SNES-VI')
pa.add_argument('--sin-plasticidad', action='store_true', help='sigma_y0 = 1e12: límite frágil del mismo código')
pa.add_argument('--plastico', action='store_true', help='barra con plasticidad (sigma_y0 = 450, E_T = 2000)')
pa.add_argument('--u-max', type=float, help='desplazamiento final impuesto, mm')
pa.add_argument('--n', type=int, help='incrementos iguales hasta u-max')
pa.add_argument('--rapido', action='store_true', help='sent: malla l/2.5 y protocolo corto')
pa.add_argument('--h-banda', type=float, help='sent: tamaño de elemento en la franja de la grieta, mm')
pa.add_argument('--entalla', choices=['geometrica', 'fase'], default='geometrica',
                help='sent: ranura en la malla o d = 1 en una fila de nodos')
pa.add_argument('--max-newton', type=int, default=25, help='iteraciones máximas del Newton de la mecánica')
pa.add_argument('--newton-rtol', type=float, default=1.0e-7, help='tolerancia relativa del residuo del Newton')
pa.add_argument('--newton-atol', type=float, default=1.0e-8, help='tolerancia absoluta del residuo del Newton')
pa.add_argument('--max-escalonado', type=int, default=3000, help='iteraciones máximas del escalonado en cada paso')
pa.add_argument('--tol-escalonado', type=float, default=2.0e-3,
                help='tolerancia del escalonado: mayor cambio de d entre dos iteraciones')
pa.add_argument('--relajacion', type=float, default=0.75, help='relajación del daño en el escalonado')
pa.add_argument('--grado-cuadratura', type=int, default=2, help='grado de la cuadratura de Gauss')
pa.add_argument('--xdmf-cada', type=int, default=None, help='escribe campos cada N pasos')
pa.add_argument('--parar-en', type=float, default=0.05, help='termina cuando F < fracción * F_max pasado el pico')
pa.add_argument('--apoyo', choices=['empotrado', 'deslizante'], default='empotrado',
                help='malla: empotrado (base fija; arriba u_x = u_y = 0) o deslizante (contracción lateral libre)')
pa.add_argument('--pasos-tras-pico', type=int, default=None,
                help='termina N pasos aceptados después del paso de la fuerza máxima, si la fuerza ya bajó del 98 %% del máximo')
pa.add_argument('--tiempo-max', type=float, default=None, help='termina ordenadamente pasados estos minutos')
pa.add_argument('--recortes', type=int, default=0,
                help='si el Newton no converge, reintenta el paso con el incremento partido en dos, hasta N veces')
pa.add_argument('--umbral-H', type=float, default=None,
                help='umbral de la fuerza motriz, MPa: H = max(H_n, <psi+ + chi_p W_p - H_c>). Sin umbral por defecto')
pa.add_argument('--busqueda-lineal', action='store_true',
                help='Newton con búsqueda lineal por retroceso (Armijo sobre la norma del residuo, alfa >= 1/64)')
pa.add_argument('--umbral-eps', type=float, default=None,
                help='fija H_c como el H de la tracción uniaxial en esa deformación (por ejemplo 0.0162)')
pa.add_argument('--fino-desde', type=float, default=None,
                help='malla: desde este desplazamiento, mm, los incrementos se dividen por --fino-factor hasta --u-max')
pa.add_argument('--fino-factor', type=int, default=5, help='divisor de los incrementos desde --fino-desde')
pa.add_argument('--sin-dano-extremos', type=float, default=None,
                help='malla: d = 0 en z < LE y en z > L - LE, con LE en mm')
args = pa.parse_args()
comm = MPI.COMM_WORLD
CASO = args.caso


def elige(valor, defecto):
    return defecto if valor is None else valor


# ----------------------------------------------------------------------------- parámetros por caso
if CASO == 'placa':
    L, H, T = 10.0, 20.0, 2.0
    NX, NY, NZ = elige(args.nx, 20), elige(args.ny, 40), elige(args.nz, 2)
    E, NU, SIGMA_Y0, E_T = elige(args.E, 210_000.0), elige(args.nu, 0.30), elige(args.sy0, 450.0), elige(args.ET, 2_000.0)
    GC, KAPPA, CHI_P = elige(args.Gc, 12.0), elige(args.kappa, 1.0e-7), elige(args.chi_p, 0.75)
    HX, HY, HZ = L / NX, H / NY, T / NZ
    H_MESH = max(HX, HY)
    ELL = elige(args.ell, 1.0)
    A0 = 2.5                   # largo de la entalla, mm
    NOTCH_HALF_WIDTH = 0.75 * HY
    protocolo = [(elige(args.u_max, 0.12) / elige(args.n, 60), elige(args.n, 60))]
elif CASO == 'barra':          # Barra: tracción uniaxial homogénea, solución cerrada
    L, H, T = 2.0, 4.0, 2.0
    NX, NY, NZ = elige(args.nx, 4), elige(args.ny, 8), elige(args.nz, 4)
    E, NU = elige(args.E, 210_000.0), elige(args.nu, 0.30)
    SIGMA_Y0 = elige(args.sy0, 450.0 if args.plastico else 1.0e12)
    E_T = elige(args.ET, 2_000.0)
    GC, KAPPA, CHI_P = elige(args.Gc, 12.0), elige(args.kappa, 1.0e-7), elige(args.chi_p, 0.75)
    HX, HY, HZ = L / NX, H / NY, T / NZ
    H_MESH = max(HX, HY)
    ELL = elige(args.ell, 2.0 * H_MESH)
    A0 = -1.0                  # sin entalla
    NOTCH_HALF_WIDTH = 0.75 * HY
    n_def = 120 if args.plastico else 60
    protocolo = [(elige(args.u_max, 0.06 if args.plastico else 0.030) / elige(args.n, n_def), elige(args.n, n_def))]
elif CASO == 'sent':           # Miehe, Hofacker y Welschinger (2010), en N-mm-MPa
    L = H = 1.0
    E, NU = elige(args.E, 210_000.0), elige(args.nu, 0.30)
    SIGMA_Y0 = elige(args.sy0, 1.0e12)       # límite frágil: no hay plasticidad
    E_T = elige(args.ET, 2_000.0)
    GC, KAPPA, CHI_P = elige(args.Gc, 2.7), elige(args.kappa, 1.0e-7), elige(args.chi_p, 0.0)
    ELL = elige(args.ell, 0.015)
    h_banda = elige(args.h_banda, 0.006 if args.rapido else 0.003)
    h_lejos = 0.05 if args.rapido else 0.03
    T = h_banda                                # lámina de una capa: tetraedros casi regulares en la franja
    H_MESH = h_banda
    A0 = 0.5 if args.entalla == 'fase' else -1.0   # con ranura geométrica no se impone d = 1 en ningún nodo
    NOTCH_HALF_WIDTH = 0.25 * h_banda
    protocolo = [(1e-4, 50), (2e-5, 60)] if args.rapido else [(1e-5, 500), (1e-6, 1300)]
    if args.u_max is not None:                     # alarga el segundo tramo hasta u_max, con el mismo incremento
        if not args.rapido:
            raise SystemExit('en sent, --u-max solo alarga el protocolo rápido: úsalo con --rapido')
        if args.u_max <= 5e-3:
            raise SystemExit('--u-max tiene que pasar de 5e-3 mm, el final del primer tramo del protocolo rápido')
        protocolo = [(1e-4, 50), (2e-5, int(round((args.u_max - 5e-3) / 2e-5)))]
else:                          # malla gmsh (alambre)
    # acero del alambre sano de Xue et al. (2021): E y sigma_y0 de los ensayos, E_T de la recta entre la fluencia
    # y (eps_u, sigma_u), y Gc = K_C^2 (1 - nu^2) / E con K_C = 65.7 MPa m^0.5. En cada corrida, chi_p se fija
    # con --chi-p y ell con --sigma-c (o con --ell)
    if args.malla is None:
        raise SystemExit('--caso malla necesita --malla archivo.msh')
    E, NU = elige(args.E, 200_559.0), elige(args.nu, 0.30)
    SIGMA_Y0, E_T = elige(args.sy0, 1665.4), elige(args.ET, 23_328.0)
    GC, KAPPA, CHI_P = elige(args.Gc, 19.59), elige(args.kappa, 1.0e-7), elige(args.chi_p, 0.75)
    ELL = elige(args.ell, 0.1408)
    A0 = -1.0
    NOTCH_HALF_WIDTH = 0.0
    protocolo = [(elige(args.u_max, 0.30) / elige(args.n, 60), elige(args.n, 60))]
    if args.fino_desde is not None:            # desde U = fino_desde, incrementos --fino-factor veces más chicos
        du, n_tot = protocolo[0]
        n1 = int(round(args.fino_desde / du))
        if not 0 < n1 < n_tot or args.fino_factor < 1:
            raise SystemExit('--fino-desde tiene que quedar entre el primer incremento y --u-max, con --fino-factor >= 1')
        protocolo = [(du, n1), (du / args.fino_factor, (n_tot - n1) * args.fino_factor)]
if args.fino_desde is not None and CASO != 'malla':
    raise SystemExit('--fino-desde es para --caso malla')
if args.sin_dano_extremos is not None and (CASO != 'malla' or args.sin_dano_extremos <= 0.0):
    raise SystemExit('--sin-dano-extremos es para --caso malla, con un largo positivo en mm')
AT1 = args.modelo == 'AT1'
COTAS = args.cotas
if COTAS and not AT1:
    raise SystemExit('--cotas es para --modelo AT1')
if args.sigma_c is not None:
    ELL = (3.0 * E * GC / (8.0 * args.sigma_c ** 2)) if AT1 else (27.0 * E * GC / (256.0 * args.sigma_c ** 2))
if args.sin_plasticidad:
    SIGMA_Y0 = 1.0e12
H_ISO = E * E_T / (E - E_T)
# resistencia de la barra homogénea en tracción (Pham et al. 2011; Kristensen et al. 2021, ec. 2.14)
SIGMA_C = np.sqrt(3.0 * E * GC / (8.0 * ELL)) if AT1 else 3.0 / 16.0 * np.sqrt(3.0 * E * GC / ELL)
# AT1: mínimo del campo histórico (Navidtehrani, Betegón y Martínez-Pañeda 2021): mientras la fuerza motriz no
# pase de 3 Gc / (16 ell) la ecuación del daño da d = 0; en AT2 no hay mínimo
H_MIN = 3.0 * GC / (16.0 * ELL) if AT1 else 0.0


def H_uniaxial(e):
    """Fuerza motriz psi+ + chi_p W_p de la tracción uniaxial homogénea, bilineal, carga monótona."""
    ey = SIGMA_Y0 / E
    if e <= ey:
        sb, pp = E * e, 0.0
    else:
        sb = SIGMA_Y0 + E_T * (e - ey)
        pp = (sb - SIGMA_Y0) / H_ISO
    return sb ** 2 / (2.0 * E) + CHI_P * (SIGMA_Y0 * pp + 0.5 * H_ISO * pp ** 2)


if args.umbral_H is not None and args.umbral_eps is not None:
    raise SystemExit('usa --umbral-H o --umbral-eps, no los dos')
if AT1 and (args.umbral_H is not None or args.umbral_eps is not None):
    raise SystemExit('--umbral-H y --umbral-eps son para AT2: AT1 ya tiene su umbral, 3 Gc / (16 ell)')
H_C = args.umbral_H if args.umbral_H is not None else (H_uniaxial(args.umbral_eps) if args.umbral_eps is not None else 0.0)
QUAD_DEGREE = args.grado_cuadratura
MAX_NEWTON, NEWTON_RTOL, NEWTON_ATOL = args.max_newton, args.newton_rtol, args.newton_atol
MAX_STAGGERED, STAGGERED_TOL, DAMAGE_RELAXATION = args.max_escalonado, args.tol_escalonado, args.relajacion
salida = args.salida or f'salida_{CASO}'
os.makedirs(salida, exist_ok=True)

# ----------------------------------------------------------------------------- malla
if CASO in ('placa', 'barra'):
    domain = mesh.create_box(comm, [np.array([0.0, 0.0, 0.0]), np.array([L, H, T])], [NX, NY, NZ],
                             cell_type=mesh.CellType.tetrahedron)
    ft = None
elif CASO == 'sent':
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    if comm.rank == 0:
        occ = gmsh.model.occ
        s = occ.addRectangle(0, 0, 0, L, H)
        if args.entalla == 'geometrica':
            # ranura en V: abertura de 0.002 mm en el borde izquierdo y punta en (0.5, 0.5)
            a = 0.001
            p1, p2, p3 = occ.addPoint(0, 0.5 - a, 0), occ.addPoint(0.5, 0.5, 0), occ.addPoint(0, 0.5 + a, 0)
            tri = occ.addPlaneSurface([occ.addCurveLoop([occ.addLine(p1, p2), occ.addLine(p2, p3), occ.addLine(p3, p1)])])
            out, _ = occ.cut([(2, s)], [(2, tri)])
        else:
            # línea incrustada en y = 0.5, para tener una fila de nodos donde imponer d = 1
            ln = occ.addLine(occ.addPoint(0, 0.5, 0), occ.addPoint(0.5, 0.5, 0))
            out, _ = occ.fragment([(2, s)], [(1, ln)])
        occ.synchronize()
        superficies = [(2, t_) for (d_, t_) in gmsh.model.getEntities(2)]
        fld = gmsh.model.mesh.field
        box = fld.add('Box')
        fld.setNumber(box, 'VIn', h_banda); fld.setNumber(box, 'VOut', h_lejos)
        fld.setNumber(box, 'XMin', 0.0); fld.setNumber(box, 'XMax', L)
        fld.setNumber(box, 'YMin', 0.5 - 0.06); fld.setNumber(box, 'YMax', 0.5 + 0.06)
        fld.setNumber(box, 'Thickness', 0.05)
        fld.setAsBackgroundMesh(box)
        for opcion in ('Mesh.MeshSizeExtendFromBoundary', 'Mesh.MeshSizeFromPoints', 'Mesh.MeshSizeFromCurvature'):
            gmsh.option.setNumber(opcion, 0)
        ext = occ.extrude(superficies, 0, 0, T, numElements=[1], recombine=False)
        occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [t_ for (d_, t_) in ext if d_ == 3], tag=1)
        gmsh.model.mesh.generate(3)
    try:                                            # DOLFINx 0.10+
        from dolfinx.io import gmsh as gmshio
        domain = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=3).mesh
    except (ImportError, AttributeError):           # DOLFINx 0.9
        from dolfinx.io import gmshio
        domain = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=3)[0]
    gmsh.finalize()
    ft = None
else:
    try:
        from dolfinx.io import gmsh as gmshio
        md = gmshio.read_from_msh(args.malla, comm, rank=0, gdim=3)
        domain, ft = md.mesh, md.facet_tags
    except (ImportError, AttributeError):
        from dolfinx.io import gmshio
        domain, _, ft = gmshio.read_from_msh(args.malla, comm, rank=0, gdim=3)

tdim = domain.topology.dim
fdim = tdim - 1
domain.topology.create_connectivity(fdim, tdim)
xg = domain.geometry.x
LY = comm.allreduce(np.max(xg[:, 1]), op=MPI.MAX)
LZ = comm.allreduce(np.max(xg[:, 2]), op=MPI.MAX)

# ----------------------------------------------------------------------------- espacios de funciones
Vu = fem.functionspace(domain, ("Lagrange", 1, (3,)))
Vd = fem.functionspace(domain, ("Lagrange", 1))
V0 = fem.functionspace(domain, ("DG", 0))

Qs_element = basix.ufl.quadrature_element(domain.basix_cell(), value_shape=(), scheme="default", degree=QUAD_DEGREE)
Qt_element = basix.ufl.quadrature_element(domain.basix_cell(), value_shape=(6,), scheme="default", degree=QUAD_DEGREE)
Qs = fem.functionspace(domain, Qs_element)
Qt = fem.functionspace(domain, Qt_element)

u = fem.Function(Vu, name="displacement")
u_n = fem.Function(Vu)
du = fem.Function(Vu)
delta_u = fem.Function(Vu)

d = fem.Function(Vd, name="phase_field")
d_trial_solution = fem.Function(Vd)

sigma = fem.Function(Qt)
sigma_n = fem.Function(Qt)
flow_n = fem.Function(Qt)
beta = fem.Function(Qs)

p = fem.Function(Qs)
p_n = fem.Function(Qs)
dp = fem.Function(Qs)

history = fem.Function(Qs)
history_n = fem.Function(Qs)
history_candidate = fem.Function(Qs)
if H_MIN > 0.0 and not COTAS:                 # con --cotas no hay piso: el umbral lo dan las cotas de d
    for campo in (history, history_n):
        campo.x.array[:] = H_MIN
        campo.x.scatter_forward()


def initial_notch(x):
    return np.where((x[0] <= A0) & (np.abs(x[1] - LY / 2.0) <= NOTCH_HALF_WIDTH), 1.0, 0.0)


d.interpolate(initial_notch)
d.x.scatter_forward()
notch_dofs = initial_notch(Vd.tabulate_dof_coordinates().T) > 0.5
# --sin-dano-extremos: nodos del daño en las dos zonas extremas, donde d queda en cero
extremo_idx, extremo_dofs = None, None
if args.sin_dano_extremos is not None:
    Z_MIN = comm.allreduce(np.min(xg[:, 2]), op=MPI.MIN)
    LE = args.sin_dano_extremos
    extremo_idx = fem.locate_dofs_geometrical(Vd, lambda x: (x[2] < Z_MIN + LE) | (x[2] > LZ - LE))
    extremo_dofs = np.zeros(Vd.dofmap.index_map.size_local + Vd.dofmap.index_map.num_ghosts, dtype=bool)
    extremo_dofs[extremo_idx] = True

# ----------------------------------------------------------------------------- condiciones de borde
Vux, _ = Vu.sub(0).collapse()
Vuy, _ = Vu.sub(1).collapse()
Vuz, _ = Vu.sub(2).collapse()


def bc_componente(i, V_i, facetas, valor=None):
    f = valor if valor is not None else fem.Function(V_i)
    dofs = fem.locate_dofs_topological((Vu.sub(i), V_i), fdim, facetas)
    return fem.dirichletbc(f, dofs, Vu.sub(i)), f


if CASO == 'malla':
    base_facets, top_facets = ft.find(2), ft.find(3)
    V_carga, i_carga = Vuz, 2
else:
    base_facets = mesh.locate_entities_boundary(domain, fdim, lambda x: np.isclose(x[1], 0.0))
    top_facets = mesh.locate_entities_boundary(domain, fdim, lambda x: np.isclose(x[1], LY))
    V_carga, i_carga = Vuy, 1

if CASO == 'malla' and args.apoyo == 'deslizante':
    # contracción lateral libre en las dos caras extremas; los movimientos de cuerpo rígido se quitan con nodos del eje
    # (u_x = u_y = 0) y con el nodo (R, 0, 0) de la base (u_y = 0): en tracción pura esos valores son los exactos
    bc_base, _ = bc_componente(2, Vuz, base_facets)
    bc_top, prescribed_du = bc_componente(2, Vuz, top_facets)
    bcs_u = [bc_base, bc_top]
    R_AL = comm.allreduce(np.max(np.hypot(xg[:, 0], xg[:, 1])), op=MPI.MAX)

    def en_punto(x0, y0, z0):
        return lambda x: (np.isclose(x[0], x0, atol=1e-8) & np.isclose(x[1], y0, atol=1e-8)
                          & np.isclose(x[2], z0, atol=1e-8))

    for (x0, y0, z0), comps in (((0.0, 0.0, 0.0), (0, 1)), ((0.0, 0.0, LZ), (0, 1)), ((R_AL, 0.0, 0.0), (1,))):
        for i in comps:
            V_i = (Vux, Vuy)[i]
            dofs = fem.locate_dofs_geometrical((Vu.sub(i), V_i), en_punto(x0, y0, z0))
            n_prop = comm.allreduce(int(np.sum(dofs[1] < V_i.dofmap.index_map.size_local)), op=MPI.SUM)
            if n_prop != 1:
                raise SystemExit(f'--apoyo deslizante necesita un nodo en ({x0:g}, {y0:g}, {z0:g}); hay {n_prop}. '
                                 'Genera la malla sin --sin-centros, para que tenga nodos en el eje.')
            bcs_u.append(fem.dirichletbc(fem.Function(V_i), dofs, Vu.sub(i)))
elif CASO == 'barra':
    # Barra: cada cara de simetría sostenida sólo en su dirección; contracción lateral libre, tensión homogénea
    left_facets = mesh.locate_entities_boundary(domain, fdim, lambda x: np.isclose(x[0], 0.0))
    back_facets = mesh.locate_entities_boundary(domain, fdim, lambda x: np.isclose(x[2], 0.0))
    bc_base, _ = bc_componente(1, Vuy, base_facets)
    bc_left, _ = bc_componente(0, Vux, left_facets)
    bc_back, _ = bc_componente(2, Vuz, back_facets)
    bc_top, prescribed_du = bc_componente(1, Vuy, top_facets)
    bcs_u = [bc_base, bc_left, bc_back, bc_top]
else:
    # placa, sent, malla: base empotrada; arriba, desplazamiento impuesto en la dirección de carga y las otras dos
    # componentes en el plano de la cara fijas (en la placa y en sent solo u_x).
    base_dofs = fem.locate_dofs_topological(Vu, fdim, base_facets)
    bc_base = fem.dirichletbc(np.zeros(3, dtype=PETSc.ScalarType), base_dofs, Vu)
    bc_top, prescribed_du = bc_componente(i_carga, V_carga, top_facets)
    bcs_u = [bc_base, bc_top]
    if CASO in ('placa', 'sent'):
        bcs_u.append(bc_componente(0, Vux, top_facets)[0])
    else:
        bcs_u.append(bc_componente(0, Vux, top_facets)[0])
        bcs_u.append(bc_componente(1, Vuy, top_facets)[0])
    if CASO == 'sent':
        # deformación plana: u_z = 0 en todos los nodos de la lámina
        todos_z = fem.locate_dofs_geometrical((Vu.sub(2), Vuz), lambda x: np.full(x.shape[1], True))
        bcs_u.append(fem.dirichletbc(fem.Function(Vuz), todos_z, Vu.sub(2)))

ncel = domain.topology.index_map(tdim).size_global
if CASO == 'malla':
    # la malla no es uniforme: en vez de ell/h se informan la arista más corta y la más larga (de la geometría de
    # los tetraedros, sin crear entidades nuevas en la topología)
    gx = domain.geometry.x
    gd = domain.geometry.dofmap[:domain.topology.index_map(tdim).size_local]
    ar = np.concatenate([np.linalg.norm(gx[gd[:, i]] - gx[gd[:, j]], axis=1)
                         for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))])
    ar_min = comm.allreduce(float(ar.min()) if ar.size else np.inf, op=MPI.MIN)
    ar_max = comm.allreduce(float(ar.max()) if ar.size else 0.0, op=MPI.MAX)
    texto_h = f"aristas de {ar_min:.3f} a {ar_max:.3f} mm"
else:
    texto_h = f"ell/h = {ELL/H_MESH:.2f}"
if comm.rank == 0:
    print(f"DOLFINx {dolfinx.__version__} | caso {CASO} | tetraedros {ncel} | ell = {ELL:.4f} mm | {texto_h}")
    print(f"E = {E:.0f} MPa | nu = {NU} | sigma_y0 = {SIGMA_Y0:.4g} MPa | E_T = {E_T:.0f} | H_iso = {H_ISO:.1f} | "
          f"Gc = {GC} N/mm | chi_p = {CHI_P} | sigma_c = {SIGMA_C:.1f} MPa"
          + (f" | entalla {args.entalla}" if CASO == 'sent' else '')
          + (f" | apoyo {args.apoyo}" if CASO == 'malla' else ''))
    if H_C > 0.0:
        print(f"umbral de la fuerza motriz: H_c = {H_C:.4f} MPa"
              + (f" (tracción uniaxial en eps = {100 * args.umbral_eps:.3f} %)" if args.umbral_eps is not None else ''))
    if args.busqueda_lineal:
        print(f"Newton con búsqueda lineal (Armijo, alfa >= 1/64) | tope {MAX_NEWTON} iteraciones")
    if AT1:
        print(f"modelo AT1{' con cotas (SNES-VI, fuerza motriz actual, sin piso)' if COTAS else ''}: "
              f"sin daño mientras psi+ + chi_p W_p < 3 Gc / (16 ell) = {H_MIN:.4f} MPa "
              f"(en tracción elástica, sigma < sigma_c = {SIGMA_C:.1f} MPa)")
n_entalla = comm.allreduce(int(np.sum(notch_dofs[:Vd.dofmap.index_map.size_local])), op=MPI.SUM)
if comm.rank == 0 and n_entalla:
    print(f"entalla: d = 1 impuesto en {n_entalla} nodos")
if extremo_dofs is not None:
    n_ext = comm.allreduce(int(np.sum(extremo_dofs[:Vd.dofmap.index_map.size_local])), op=MPI.SUM)
    if comm.rank == 0:
        print(f"sin daño en los extremos: d = 0 en z < {Z_MIN + LE:g} mm y en z > {LZ - LE:g} mm ({n_ext} nodos)")

# ----------------------------------------------------------------------------- ecuaciones del modelo
MU = E / (2.0 * (1.0 + NU))
LAMBDA = E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
BULK = LAMBDA + 2.0 * MU / 3.0
I = ufl.Identity(3)


def eps(v):
    return ufl.sym(ufl.grad(v))


def C(e):
    return LAMBDA * ufl.tr(e) * I + 2.0 * MU * e


def vec6(A):
    return ufl.as_vector([A[0, 0], A[1, 1], A[2, 2], A[0, 1], A[1, 2], A[0, 2]])


def ten6(v):
    return ufl.as_tensor([[v[0], v[3], v[5]], [v[3], v[1], v[4]], [v[5], v[4], v[2]]])


def g(alpha):
    return (1.0 - alpha) ** 2 + KAPPA


positive = lambda x: ufl.max_value(x, 0.0)


def return_mapping(strain_increment, old_sigma, old_p):
    sigma_trial = ten6(old_sigma) + C(strain_increment)
    s_trial = ufl.dev(sigma_trial)
    sigma_eq_trial = ufl.sqrt(1.5 * ufl.inner(s_trial, s_trial))
    f_trial = sigma_eq_trial - SIGMA_Y0 - H_ISO * old_p

    delta_p = positive(f_trial) / (3.0 * MU + H_ISO)
    plastic = ufl.conditional(ufl.gt(f_trial, 0.0), 1.0, 0.0)
    safe_eq = ufl.max_value(sigma_eq_trial, 1.0e-12)

    n_dir = plastic * s_trial / safe_eq
    beta_value = plastic * 3.0 * MU * delta_p / safe_eq
    sigma_new = sigma_trial - beta_value * s_trial

    return vec6(sigma_new), vec6(n_dir), beta_value, delta_p


sigma_expr, flow_expr, beta_expr, dp_expr = return_mapping(eps(du), sigma_n, p_n)

basix_cell = getattr(basix.CellType, domain.topology.cell_type.name)
quadrature_points, _ = basix.make_quadrature(basix_cell, QUAD_DEGREE)
cell_map = domain.topology.index_map(tdim)
local_cells = np.arange(cell_map.size_local + cell_map.num_ghosts, dtype=np.int32)


def interpolate_quadrature(expression, target):
    values = fem.Expression(expression, quadrature_points).eval(domain, local_cells)
    flat = np.asarray(values).reshape(-1)
    if flat.size != target.x.array.size:
        raise RuntimeError(f"Tamaño incompatible al interpolar: {flat.size} != {target.x.array.size}")
    target.x.array[:] = flat
    target.x.scatter_forward()


def update_constitutive():
    interpolate_quadrature(sigma_expr, sigma)
    interpolate_quadrature(flow_expr, flow_n)
    interpolate_quadrature(beta_expr, beta)
    interpolate_quadrature(dp_expr, dp)


def consistent_tangent(e):
    n = ten6(flow_n)
    return (C(e) - 3.0 * MU * (3.0 * MU / (3.0 * MU + H_ISO) - beta) * ufl.inner(n, e) * n
            - 2.0 * MU * beta * ufl.dev(e))


dxq = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": QUAD_DEGREE, "quadrature_scheme": "default"})

v = ufl.TestFunction(Vu)
w = ufl.TrialFunction(Vu)

residual_u = g(d) * ufl.inner(ten6(sigma), eps(v)) * dxq
tangent_u = g(d) * ufl.inner(consistent_tangent(eps(w)), eps(v)) * dxq

residual_form = fem.form(-residual_u)
tangent_form = fem.form(tangent_u)

ksp = PETSc.KSP().create(domain.comm)
ksp.setType(PETSc.KSP.Type.PREONLY)
ksp.getPC().setType(PETSc.PC.Type.LU)
try:
    ksp.getPC().setFactorSolverType("mumps")
except Exception:
    pass
ksp.setFromOptions()


def assemble_newton_system():
    A = fem_petsc.assemble_matrix(tangent_form, bcs=bcs_u)
    A.assemble()
    b = fem_petsc.assemble_vector(residual_form)
    fem_petsc.apply_lifting(b, [tangent_form], bcs=[bcs_u], x0=[du.x.petsc_vec], alpha=1.0)
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    fem_petsc.set_bc(b, bcs_u, x0=du.x.petsc_vec, alpha=1.0)
    return A, b


CONTADOR_BL = [0]          # iteraciones de Newton en que la búsqueda lineal acortó la corrección


def solve_mechanics(load_increment, initial_guess=None):
    prescribed_du.x.array[:] = load_increment
    prescribed_du.x.scatter_forward()

    if initial_guess is None:
        du.x.array[:] = 0.0
    else:
        du.x.array[:] = initial_guess
    du.x.scatter_forward()

    update_constitutive()
    A, b = assemble_newton_system()
    r0 = max(b.norm(), 1.0)

    converged = False
    for iteration in range(1, MAX_NEWTON + 1):
        residual_norm = b.norm()
        if residual_norm < NEWTON_ATOL or residual_norm / r0 < NEWTON_RTOL:
            converged = True
            break

        delta_u.x.array[:] = 0.0
        ksp.setOperators(A)
        ksp.solve(b, delta_u.x.petsc_vec)
        delta_u.x.scatter_forward()

        if not args.busqueda_lineal:
            du.x.petsc_vec.axpy(1.0, delta_u.x.petsc_vec)
            du.x.scatter_forward()

            A.destroy()
            b.destroy()

            update_constitutive()
            A, b = assemble_newton_system()
        else:
            # búsqueda lineal: se acepta la corrección completa si el residuo baja lo suficiente (Armijo); si no,
            # se prueba la mitad, hasta 1/64. El retorno radial parte del estado aceptado del paso, así que el
            # estado constitutivo depende solo de du
            A.destroy()
            b.destroy()
            base = du.x.array.copy()
            alfa = 1.0
            while True:
                du.x.array[:] = base + alfa * delta_u.x.array
                du.x.scatter_forward()
                update_constitutive()
                A, b = assemble_newton_system()
                if b.norm() <= (1.0 - 1.0e-4 * alfa) * residual_norm or alfa <= 1.0 / 64.0:
                    break
                A.destroy()
                b.destroy()
                alfa *= 0.5
            if alfa < 1.0:
                CONTADOR_BL[0] += 1

    final_residual = b.norm()
    A.destroy()
    b.destroy()

    if not converged:
        raise RuntimeError("Newton no convergió")

    update_constitutive()
    return du.x.array.copy(), iteration, final_residual


sigma_tensor = ten6(sigma)
s_eff = ufl.dev(sigma_tensor)

psi_plus = positive(ufl.tr(sigma_tensor)) ** 2 / (18.0 * BULK) + ufl.inner(s_eff, s_eff) / (4.0 * MU)
plastic_work = SIGMA_Y0 * p + 0.5 * H_ISO * p ** 2
history_expr = psi_plus + CHI_P * plastic_work
if H_C > 0.0:
    # umbral en la fuerza motriz (tipo Miehe et al. 2015 y Borden et al. 2016): no hay daño mientras
    # psi+ + chi_p W_p < H_c
    history_expr = ufl.max_value(history_expr - H_C, 0.0)

q = ufl.TestFunction(Vd)
alpha = ufl.TrialFunction(Vd)

if not AT1:
    # AT2: energía de fractura (Gc/2)(d^2/ell + ell |grad d|^2)
    a_d = (GC * ELL * ufl.dot(ufl.grad(alpha), ufl.grad(q)) + (GC / ELL + 2.0 * history) * alpha * q) * dxq
    L_d = 2.0 * history * q * dxq
else:
    # AT1: energía de fractura (3 Gc/8)(d/ell + ell |grad d|^2); con history >= 3 Gc/(16 ell) la solución homogénea
    # es d = 1 - 3 Gc / (16 ell H), que vale 0 en el mínimo
    a_d = (0.75 * GC * ELL * ufl.dot(ufl.grad(alpha), ufl.grad(q)) + 2.0 * history * alpha * q) * dxq
    L_d = (2.0 * history - 3.0 * GC / (8.0 * ELL)) * q * dxq

opciones_lu = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}


_CON_PREFIJO = 'petsc_options_prefix' in inspect.signature(fem_petsc.LinearProblem.__init__).parameters


def linear_problem(a, L_, u_, prefijo, opciones, bcs=None):
    extra = {} if bcs is None else {'bcs': bcs}
    if _CON_PREFIJO:                        # DOLFINx 0.10+
        return fem_petsc.LinearProblem(a, L_, u=u_, petsc_options_prefix=prefijo, petsc_options=opciones, **extra)
    return fem_petsc.LinearProblem(a, L_, u=u_, petsc_options=opciones, **extra)   # DOLFINx 0.9


# --sin-dano-extremos sin --cotas: d = 0 como condición de Dirichlet del problema del daño
bcs_d = None if extremo_idx is None else [fem.dirichletbc(PETSc.ScalarType(0.0), extremo_idx, Vd)]
damage_problem = linear_problem(a_d, L_d, d_trial_solution, "ductile_pf_damage_",
                                dict(opciones_lu, ksp_error_if_not_converged=True), bcs=bcs_d)

if COTAS:
    # AT1 con cotas (Pham et al. 2011): el daño minimiza la energía, cuadrática en d, con d_n <= d <= 1. El residuo es
    # a_d(d) - L_d y el jacobiano a_d; con la fuerza motriz bajo 3 Gc/(16 ell) el mínimo libre sería d < 0 y la cota
    # inferior lo deja en d_n. Se resuelve con el SNES-VI vinewtonrsls de PETSc
    d_lb = fem.Function(Vd)
    d_ub = fem.Function(Vd)
    d_ub.x.array[:] = 1.0
    if extremo_dofs is not None:
        d_ub.x.array[extremo_dofs] = 0.0     # --sin-dano-extremos: la cota superior deja d = 0 en las zonas extremas
    residuo_d = fem.form(ufl.action(a_d, d_trial_solution) - L_d)
    jacobiano_d = fem.form(a_d)
    b_vi = fem_petsc.create_vector(residuo_d)
    A_vi = fem_petsc.create_matrix(jacobiano_d)
    x_vi = b_vi.duplicate()        # iterado propio del SNES: el residuo escribe en d_trial_solution
    # tolerancia absoluta: 1e-10 por la norma del término 3 Gc/(8 ell) integrado contra q
    ref_vi = fem_petsc.assemble_vector(fem.form(3.0 * GC / (8.0 * ELL) * q * dxq))
    ref_vi.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    ATOL_VI = 1.0e-10 * ref_vi.norm()

    def _residuo_vi(snes, x, b):
        x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        x.copy(d_trial_solution.x.petsc_vec)
        d_trial_solution.x.scatter_forward()
        with b.localForm() as bl:
            bl.set(0.0)
        fem_petsc.assemble_vector(b, residuo_d)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

    def _jacobiano_vi(snes, x, A, P):
        A.zeroEntries()
        fem_petsc.assemble_matrix(A, jacobiano_d)
        A.assemble()

    snes_vi = PETSc.SNES().create(comm)
    snes_vi.setFunction(_residuo_vi, b_vi)
    snes_vi.setJacobian(_jacobiano_vi, A_vi)
    snes_vi.setType('vinewtonrsls')
    snes_vi.setTolerances(rtol=1.0e-9, atol=ATOL_VI, max_it=50)
    snes_vi.setVariableBounds(d_lb.x.petsc_vec, d_ub.x.petsc_vec)
    ksp_vi = snes_vi.getKSP()
    ksp_vi.setType('preonly')
    ksp_vi.getPC().setType('lu')
    try:
        ksp_vi.getPC().setFactorSolverType('mumps')
    except Exception:
        pass


def update_history():
    p.x.array[:] = p_n.x.array + dp.x.array
    p.x.scatter_forward()
    interpolate_quadrature(history_expr, history_candidate)
    if COTAS:
        # AT1 con cotas: la fuerza motriz es la actual; la irreversibilidad la ponen las cotas de d
        history.x.array[:] = history_candidate.x.array.real
    else:
        history.x.array[:] = np.maximum(history_n.x.array.real, history_candidate.x.array.real)
    history.x.scatter_forward()


def solve_damage(lower_bound, old_staggered_damage):
    if COTAS:
        d_lb.x.array[:] = lower_bound
        d_lb.x.scatter_forward()
        d_trial_solution.x.array[:] = np.clip(old_staggered_damage, lower_bound, 1.0)
        d_trial_solution.x.scatter_forward()
        d_trial_solution.x.petsc_vec.copy(x_vi)      # estimación inicial, factible
        try:
            snes_vi.solve(None, x_vi)
        except PETSc.Error as e:                     # falla del programa, no de convergencia
            raise SystemExit(f'error dentro del SNES-VI del daño: {e}')
        razon = snes_vi.getConvergedReason()
        x_vi.copy(d_trial_solution.x.petsc_vec)
        if razon <= 0:
            if comm.rank == 0:
                print(f'   el SNES-VI del daño no convergió: razón {razon}, '
                      f'{snes_vi.getIterationNumber()} iteraciones', flush=True)
            raise RuntimeError('SNES-VI del daño no convergió')
    else:
        damage_problem.solve()
    d_trial_solution.x.scatter_forward()

    candidate = np.clip(d_trial_solution.x.array.real, 0.0, 1.0)
    relaxed = (1.0 - DAMAGE_RELAXATION) * old_staggered_damage + DAMAGE_RELAXATION * candidate
    d.x.array[:] = np.maximum(lower_bound, relaxed)
    d.x.array[:] = np.clip(d.x.array.real, 0.0, 1.0)
    d.x.scatter_forward()


x = ufl.SpatialCoordinate(domain)
if CASO == 'malla':
    virtual_u = ufl.as_vector((0.0, 0.0, x[2] / LZ))
else:
    virtual_u = ufl.as_vector((0.0, x[1] / LY, 0.0))
reaction_form = fem.form(g(d) * ufl.inner(sigma_tensor, eps(virtual_u)) * dxq)

von_mises = ufl.sqrt(1.5 * ufl.inner(s_eff, s_eff))
p_vis = fem.Function(V0, name="equivalent_plastic_strain")
vm_vis = fem.Function(V0, name="effective_von_mises_stress")
z = ufl.TestFunction(V0)
z_trial = ufl.TrialFunction(V0)
mass_0 = z_trial * z * dxq
p_projection = linear_problem(mass_0, p * z * dxq, p_vis, "project_p_", opciones_lu)
vm_projection = linear_problem(mass_0, von_mises * z * dxq, vm_vis, "project_vm_", opciones_lu)


def global_scalar(form):
    return domain.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)


# ----------------------------------------------------------------------------- solución cerrada de la barra homogénea
AREA = L * T if CASO in ('placa', 'barra', 'sent') else None


def barra_cerrada(U):
    """Barra homogénea en tracción uniaxial: sigma_bar(eps) elastoplástica 1D, H = psi+ + chi_p W_p (carga monótona),
    d = 2H / (Gc/l + 2H) en AT2 o d = 1 - 3 Gc / (16 l H) en AT1 (daño homogéneo, grad d = 0) y F = g(d) sigma_bar A."""
    e = U / H
    ey = SIGMA_Y0 / E
    if e <= ey:
        sb, pp = E * e, 0.0
    else:
        sb = SIGMA_Y0 + E_T * (e - ey)
        pp = (sb - SIGMA_Y0) / H_ISO
    Hh = sb ** 2 / (2.0 * E) + CHI_P * (SIGMA_Y0 * pp + 0.5 * H_ISO * pp ** 2)
    Hh = max(Hh - H_C, 0.0)                    # umbral de la fuerza motriz (cero por defecto)
    if AT1:
        dd = 1.0 - H_MIN / max(Hh, H_MIN)      # AT1 homogéneo: d = 1 - 3 Gc / (16 ell H), cero bajo el mínimo
    else:
        dd = 2.0 * Hh / (GC / ELL + 2.0 * Hh)
    return ((1.0 - dd) ** 2 + KAPPA) * sb * AREA, dd, pp


# ----------------------------------------------------------------------------- bucle de carga
xdmf_cada = args.xdmf_cada or (20 if CASO == 'sent' else 1)
csv_path = os.path.join(salida, f'curva_{CASO}.csv')
if comm.rank == 0:
    fcsv = open(csv_path, 'w', newline='')
    wr = csv.writer(fcsv)
    cab = ['paso', 'U_mm', 'F_N', 'p_max', 'd_max_fuera_entalla', 'newton', 'escalonado', 't_s']
    if CASO == 'sent':
        cab.append('F_kN_por_mm')
    if CASO == 'barra':
        cab += ['F_cerrada_N', 'error_pct', 'd_cerrada', 'd_medio']
    wr.writerow(cab)

xdmf = io.XDMFFile(domain.comm, os.path.join(salida, 'campos.xdmf'), 'w')
xdmf.write_mesh(domain)

volumen = global_scalar(fem.form(1.0 * dxq))
d_medio_form = fem.form(d * dxq)
start = time.time()
previous_load = 0.0
paso = 0
F_max = 0.0
paso_pico = 0
sin_converger = []
fin = False
for incremento_por_paso, n_pasos in protocolo:
    for _ in range(n_pasos):
        # tramos del paso: (incremento, nivel de recorte); con --recortes un paso puede dividirse en varios
        tramos = [(incremento_por_paso, 0)]
        while tramos:
            incremento_actual, nivel = tramos.pop(0)
            paso += 1
            load = previous_load + incremento_actual
            increment = load - previous_load
            damage_lower_bound = d.x.array.real.copy()
            mechanical_guess = None
            staggered_ok = False

            try:
                for staggered_iteration in range(1, MAX_STAGGERED + 1):
                    damage_old = d.x.array.real.copy()
                    mechanical_guess, newton_iterations, _ = solve_mechanics(increment, mechanical_guess)
                    update_history()
                    solve_damage(damage_lower_bound, damage_old)
                    damage_error = domain.comm.allreduce(np.max(np.abs(d.x.array.real - damage_old)), op=MPI.MAX)
                    if damage_error < STAGGERED_TOL:
                        staggered_ok = True
                        break
            except RuntimeError:
                if nivel < args.recortes:
                    # se vuelve al estado aceptado del paso anterior y se reintenta con dos incrementos de la mitad
                    d.x.array[:] = damage_lower_bound
                    history.x.array[:] = history_n.x.array
                    p.x.array[:] = p_n.x.array
                    for campo in (d, history, p):
                        campo.x.scatter_forward()
                    paso -= 1
                    tramos = [(incremento_actual / 2.0, nivel + 1)] * 2 + tramos
                    if comm.rank == 0:
                        print(f'recorte: el paso no convergió en U = {load:.6f} mm (iteración escalonada '
                              f'{staggered_iteration}); se reintenta con incrementos de {incremento_actual / 2.0:.3e} mm',
                              flush=True)
                    continue
                # sin más recortes posibles, la corrida termina y quedan los resultados hasta el paso anterior
                if comm.rank == 0:
                    print(f'fin: sin convergencia (tope de {MAX_NEWTON} iteraciones de Newton) en el paso {paso} (U = {load:.6f} mm, '
                          f'iteración escalonada {staggered_iteration}). Quedan el CSV y los campos hasta el paso {paso - 1}.',
                          flush=True)
                fin = True
                break

            u.x.array[:] = u_n.x.array + du.x.array
            u.x.scatter_forward()

            reaction = float(np.real(global_scalar(reaction_form)))
            p_max = domain.comm.allreduce(np.max(p.x.array.real), op=MPI.MAX)
            d_fuera = d.x.array.real[~notch_dofs]
            d_max = domain.comm.allreduce(np.max(d_fuera) if d_fuera.size else 0.0, op=MPI.MAX)
            F_max = max(F_max, reaction)
            if not staggered_ok:
                sin_converger.append(paso)

            # campos cada xdmf_cada pasos y en todos los pasos posteriores al pico, para que el último paso convergido
            # quede siempre guardado si la corrida se detiene
            if paso % xdmf_cada == 0 or (F_max > 0 and reaction < F_max):
                p_projection.solve()
                vm_projection.solve()
                for campo in (u, d, p_vis, vm_vis):
                    xdmf.write_function(campo, float(load))

            # aceptar el incremento
            u_n.x.array[:] = u.x.array
            sigma_n.x.array[:] = sigma.x.array
            p_n.x.array[:] = p.x.array
            history_n.x.array[:] = history.x.array
            for field in (u_n, sigma_n, p_n, history_n):
                field.x.scatter_forward()
            previous_load = load

            t_s = time.time() - start
            if comm.rank == 0:
                fila = [paso, f'{load:.7f}', f'{reaction:.6e}', f'{p_max:.6e}', f'{d_max:.5f}', newton_iterations,
                        staggered_iteration, f'{t_s:.1f}']
                if CASO == 'sent':
                    fila.append(f'{reaction / T / 1000.0:.6e}')
                if CASO == 'barra':
                    Fc, dc, _pc = barra_cerrada(load)
                    d_med = global_scalar(d_medio_form) / volumen
                    fila += [f'{Fc:.6e}', f'{100 * (reaction / Fc - 1):+.4f}', f'{dc:.5f}', f'{d_med:.5f}']
                wr.writerow(fila)
                fcsv.flush()
                texto_F = f'F = {reaction / T / 1000.0:.4f} kN/mm' if CASO == 'sent' else f'F = {reaction:10.2f} N'
                if (CASO != 'sent') or paso % 20 == 0 or staggered_iteration >= 20 or reaction < 0.9 * F_max:
                    print(f'paso {paso:4d} | U = {load:.6f} mm | {texto_F} | p_max = {p_max:.4f} | d_max = {d_max:.3f} | '
                          f'Newton = {newton_iterations:2d} | escalonado = {staggered_iteration:4d} | t = {t_s:6.0f} s', flush=True)
                if not staggered_ok:
                    print(f'   AVISO: el escalonado agotó las {MAX_STAGGERED} iteraciones (error {damage_error:.1e})', flush=True)

            if CASO in ('sent', 'malla') and F_max > 0 and reaction < args.parar_en * F_max:
                if comm.rank == 0:
                    print(f'fin: la reacción bajó del {100 * args.parar_en:.0f} % del máximo')
                fin = True
                break
            if reaction >= F_max:
                paso_pico = paso
            if (args.pasos_tras_pico is not None and reaction < 0.98 * F_max
                    and paso - paso_pico >= args.pasos_tras_pico):
                if comm.rank == 0:
                    print(f'fin: {args.pasos_tras_pico} pasos después del pico (paso {paso_pico})')
                fin = True
                break
            if args.tiempo_max is not None and time.time() - start > 60.0 * args.tiempo_max:
                if comm.rank == 0:
                    print(f'fin: se alcanzó el tiempo máximo de {args.tiempo_max:.0f} min')
                fin = True
                break
        if fin:
            break
    if fin:
        break

xdmf.close()
if comm.rank == 0:
    fcsv.close()
    unidad = f'{F_max / T / 1000.0:.4f} kN (por mm de espesor)' if CASO == 'sent' else f'{F_max:.1f} N'
    print(f'F_max = {unidad} | curva en {csv_path} | {time.time() - start:.0f} s')
    print(f'pasos sin converger el escalonado (tope {MAX_STAGGERED}): {len(sin_converger)} {sin_converger[:10]}')
    if args.busqueda_lineal:
        print(f'búsqueda lineal: acortó la corrección en {CONTADOR_BL[0]} iteraciones de Newton')
