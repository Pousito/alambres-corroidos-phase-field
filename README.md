# Alambres de acero corroídos: modelo phase-field elastoplástico en FEniCSx

Código de la memoria *Predicción de integridad en alambres de cables de acero corroídos mediante el método
phase-field* (Ignacio Alejandro Araya Lillo, Ingeniería Civil, Universidad de Chile, 2026).

El modelo es un campo de fase elastoplástico en 3D: daño AT1 con cotas, plasticidad J2 sobre la tensión efectiva y
esquema escalonado. En 3D solo se modela una ventana de 20 mm centrada en la sección más débil del alambre. Esa
sección sale de un cálculo 1D del alambre completo de 100 mm, con las picaduras sorteadas al azar. El caso de
estudio son los ensayos de tracción de Xue et al. (2021).

## Contenido

- `modelo/pf_elastoplastico.py`: programa de elementos finitos (capítulo 4 y anexos A y B de la memoria). Además
  del alambre (`--caso malla`) trae tres casos de verificación: `barra`, `sent` y `placa`.
- `modelo/malla_alambre.py` y `modelo/corregir_manto.py`: malla del alambre con picaduras y corrección del área de
  las secciones.
- `mallado/`: el mismo generador con optimización Netgen (`malla_alambre_netgen.py`), la malla de una ventana con
  su control de calidad (`malla_netgen.py`) y el ajuste con giros de picaduras (`ajuste_malla.py`) (anexo G).
- `sorteo_y_calculo_1d/`: geometría de las picaduras (`geo_comun.py`), sorteo y cálculo 1D de la sección más débil
  (`monte_carlo_100mm_1d.py`) y los seis sorteos del caso de estudio (`regenera_sorteos.py`) (capítulo 3 y anexo C).
- `datos/`: resultados de los 144 casos y datos de los sorteos. `ejemplo/`: un caso completo.

El programa y los generadores de malla son los de los cálculos de la memoria (anexo A); para publicarlos se
revisaron los comentarios, los textos de ayuda y los mensajes.

## Entorno

    conda env create -f environment.yml
    conda activate alambres-pf

Python 3.12, DOLFINx 0.9.0, PETSc 3.24.4 con MUMPS 5.8.1 y gmsh 4.15.2, de conda-forge. Los cálculos se hicieron en
Linux, con un proceso. El mallado y el cálculo 1D también corren en Windows.

## Ejemplo

Caso `G642_k43_a018_pm5_chi0`: grado de corrosión de 6,42 %, sorteo 43, casquetes con p/r = 0,18, zona de ±5 mm
(42 picaduras) y chi_p = 0. El JSON trae las picaduras (`specs`, formato radio@z,ángulo,profundidad) y los
parámetros de la malla (`args`).

    python mallado/ajuste_malla.py ejemplo/G642_k43_a018_pm5_chi0.json mallas
    python modelo/pf_elastoplastico.py --malla mallas/G642_k43_a018_pm5_chi0_corr.msh --caso malla --apoyo deslizante \
      --modelo AT1 --cotas --chi-p 0 --sigma-c 1849.6 --busqueda-lineal --max-newton 50 --u-max 0.40 --n 160 \
      --fino-desde 0.23 --fino-factor 5 --recortes 2 --max-escalonado 1000 --parar-en 0.01 --xdmf-cada 5 \
      --salida resultados/G642_k43_a018_pm5_chi0

La primera línea genera la malla: en la memoria, 431 750 tetraedros y gamma mínimo de 0,1316 después de tres giros
de +0,5°. La segunda corre la simulación con el acero por defecto de `--caso malla` (E = 200 559 MPa, nu = 0,3,
sigma_y0 = 1665,4 MPa, E_T = 23 328 MPa, Gc = 19,59 N/mm) y ell = 0,4307 mm, que sale de `--sigma-c`. Al terminar
imprime la fuerza máxima y deja la curva fuerza-desplazamiento en `curva_malla.csv` y los campos en `campos.xdmf`.

En la memoria esta corrida dio F_max = 35 619 N (1814,1 MPa sobre A0 = 19,635 mm2) y R = 0,98027, y tardó unas
8 horas. R es F_max dividida por la fuerza máxima del alambre sano con el mismo chi_p. Las mallas y los resultados
no se incluyen en el repositorio.

## Datos

Archivos CSV con punto decimal y codificación UTF-8.

- `matriz_144_casos.csv`: los 144 casos de la memoria (6 grados de corrosión, 4 formas de picadura, 3 anchos de la
  zona de picaduras y 2 valores de chi_p), con su fuerza máxima, la tensión sobre A0 y R.
  - `forma`: `a018`, `a032` y `a051` son casquetes con p/r = 0,18, 0,32 y 0,51; `a1` es la semiesfera.
  - `ancho_zona`: `zona_inicial`, `pm3.5mm` (±3,5 mm) o `pm5mm` (±5 mm) alrededor de la sección elegida.
  - `sorteo`: `k<N>` es el sorteo de índice N; `q50` es el sorteo mediano de 1,36 % (índice 184).
  - `seccion_c_mm`: posición del centro de la ventana en el alambre de 100 mm.
  - `R_fuerza_relativa`: F_max sobre la del alambre sano con el mismo chi_p (36 336 N con chi_p = 0 y 36 323 N
    con chi_p = 1).
  - `estado`: `válida` o `no válida`. Los 4 casos no válidos (corrida `nula` en `estado_corrida`) van sin fuerza,
    tensión ni R: la banda de daño se formó fuera de la zona de picaduras modelada o de la franja fina de la malla
    (anexo E).
  - `caso`: nombre de la simulación, `G<grado x 100>_k<sorteo>_a<forma>[_pm35 o _pm5]_chi<chi_p>`. La zona inicial
    no lleva ancho y algunos de sus casos con chi_p = 0 tampoco llevan `_chi0`; con chi_p = 1 se agrega `_l1767`
    (ell = 0,1767 mm). Los sufijos `f2`, `m2`, `m3`, `d2`, `r66` y `or` identifican la malla cuando un caso se
    malló más de una vez: `f2` es la repetición con la franja fina ensanchada y `or`, la malla con `--orientar`.
- `ventanas_picaduras.csv`: picaduras de la ventana 3D de 120 de los 144 casos (faltan 16 de la zona inicial, 3 de
  ±3,5 mm y 5 de ±5 mm). `z_mm` es la posición dentro de la ventana de 20 mm, con la sección elegida en z = 10 mm.
  `angulo_theta_deg` incluye los giros del mallado: hasta 2° en el ajuste de calidad y, en 18,98 %, giros de hasta
  11,34° en picaduras cuyas bocas casi se tocaban, para separarlas.
- `sorteos_100mm.csv`: picaduras de los seis sorteos en el alambre de 100 mm (posición axial, ángulo y radio de
  boca).
- `secciones_1d.csv`: sección más débil de cada sorteo según el cálculo 1D con semiesferas, ell = 0,4307 mm y
  chi_p = 0. `R_1D_segunda_ventana` es la resistencia de una segunda ventana, a más de 2,6 ell de la primera, y
  `picaduras_en_zona_inicial`, las picaduras a menos de r + 1,28 ell de la sección.

Los dos últimos archivos se regeneran, sin diferencias, con
`python sorteo_y_calculo_1d/regenera_sorteos.py carpeta_de_salida` (unos 30 segundos).

En 0,01 % y 0,08 % la ventana de las simulaciones no está centrada en la sección de `secciones_1d.csv`, sino en
6,066 y 24,066 mm: en esos dos grupos la sección se eligió con el cálculo 1D para ell = 0,2072 mm, el valor de
chi_p = 0,75.

## Créditos y licencia

`modelo/pf_elastoplastico.py` parte del cuaderno `phase_field_elastoplastico_3D` del profesor guía, Leonel Quinteros
(retorno radial, tangente consistente, fuerza motriz, problema del daño e iteraciones de Newton), y se publica con
su autorización. Licencia MIT (`LICENSE`). Si se usa el código, citar la memoria y, para los ensayos, a
Xue et al. (2021), *Structures*, 33, 720-727.
