"""
Corrige el área de las secciones de una malla del alambre.

Las facetas planas del manto hacen que cada sección discreta sea un polígono inscrito, de área menor que pi R^2, y
la diferencia crece con el tamaño de los elementos. Cada nodo del manto se mueve hacia afuera en
delta = kappa c^2 / R, con c^2 el promedio del cuadrado de la extensión circunferencial de las facetas que tocan
el nodo. Las picaduras no cambian de forma (los nodos del borde de la boca se mueven décimas de micra). El nodo
(R, 0, 0) de la base recibe el delta máximo para seguir siendo el de mayor radio: el apoyo deslizante de
pf_elastoplastico.py lo usa para fijar u_y = 0.

Uso: python corregir_manto.py entrada.msh salida.msh [--kappa 0.0625]
Las mallas de la memoria se corrigieron con --kappa 0.07 (lo pasa mallado/malla_netgen.py).
"""
import argparse
import numpy as np
import gmsh

p = argparse.ArgumentParser()
p.add_argument('entrada')
p.add_argument('salida')
p.add_argument('--R', type=float, default=2.5, help='radio del alambre, mm')
p.add_argument('--kappa', type=float, default=1.0 / 16.0, help='delta = kappa c^2 / R')
args = p.parse_args()
R = args.R

gmsh.initialize()
gmsh.option.setNumber('General.Terminal', 0)
gmsh.open(args.entrada)
tags, coords, _ = gmsh.model.mesh.getNodes()
tags = tags.astype(np.int64)
X = coords.reshape(-1, 3)
fila = {t: i for i, t in enumerate(tags)}
rho = np.hypot(X[:, 0], X[:, 1])
en_manto = np.abs(rho - R) < 1e-6
theta = np.arctan2(X[:, 1], X[:, 0])

# triángulos de frontera cuyos tres nodos están en el manto
suma_c2 = np.zeros(len(tags)); n_c2 = np.zeros(len(tags))
for dim, ent in gmsh.model.getEntities(2):
    tipos, _, nodos = gmsh.model.mesh.getElements(dim, ent)
    for tipo, nd in zip(tipos, nodos):
        if tipo != 2:                                      # solo triángulos lineales
            continue
        tri = np.array([fila[t] for t in nd.astype(np.int64)]).reshape(-1, 3)
        tri = tri[en_manto[tri].all(axis=1)]
        if len(tri) == 0:
            continue
        th = theta[tri]
        d01 = np.angle(np.exp(1j * (th[:, 0] - th[:, 1])))
        d02 = np.angle(np.exp(1j * (th[:, 0] - th[:, 2])))
        d12 = np.angle(np.exp(1j * (th[:, 1] - th[:, 2])))
        c = R * np.max(np.abs(np.stack([d01, d02, d12], axis=1)), axis=1)
        for k in range(3):
            np.add.at(suma_c2, tri[:, k], c ** 2)
            np.add.at(n_c2, tri[:, k], 1.0)

delta = np.zeros(len(tags))
tiene = en_manto & (n_c2 > 0)
delta[tiene] = args.kappa * suma_c2[tiene] / n_c2[tiene] / R
# el nodo (R, 0, 0) de la base, el del apoyo deslizante, queda con el delta máximo
base = np.where(en_manto & (np.abs(X[:, 2]) < 1e-9) & (np.abs(X[:, 1]) < 1e-9) & (X[:, 0] > 0))[0]
if len(base) != 1:
    raise SystemExit(f'se esperaba un nodo en (R, 0, 0) de la base y hay {len(base)}')
delta[base[0]] = delta.max()

Y = X.copy()
m = en_manto
Y[m, 0] *= (R + delta[m]) / rho[m]
Y[m, 1] *= (R + delta[m]) / rho[m]
for i in np.where(m)[0]:
    gmsh.model.mesh.setNode(int(tags[i]), Y[i].tolist(), [])
gmsh.write(args.salida)
gmsh.finalize()
print(f'{args.salida}: {int(m.sum())} nodos del manto movidos; delta entre {1e3 * delta[m].min():.2f} y '
      f'{1e3 * delta[m].max():.2f} um (mediana {1e3 * np.median(delta[m]):.2f} um); kappa = {args.kappa:.4f}')
