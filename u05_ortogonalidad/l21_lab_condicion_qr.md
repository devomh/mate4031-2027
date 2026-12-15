---
title: "Lab: El número de condición: por qué QR y no las ecuaciones normales"
unit: "V"
lesson: 21
type: lab
tags: [punto flotante, épsilon de la máquina, cancelación, número de condición, ecuaciones normales, factorización QR, lstsq, matriz de Hilbert, casas de Ames, pingüinos]
difficulty: intermediate
duration: "60 mins"
---

# Lab: El número de condición: por qué QR y no las ecuaciones normales

**Meta:** ver qué hace el punto flotante con una cuenta; calcular el número de condición $\kappa(A)$ y medir con él cuánto
puede cambiar una solución; resolver un problema de mínimos cuadrados por tres caminos, las ecuaciones normales, con $QR$ y
con `lstsq`, y comparar cada uno con la solución exacta, primero en una matriz pequeña y después con los años de construcción
de las casas de Ames. Acompaña a la página de conceptos
[El número de condición: por qué QR y no las ecuaciones normales](l21_concept_condicion_qr.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u05_ortogonalidad/l21_lab_condicion_qr.ipynb)

## Preparación

Colab ya tiene todo lo que usa este laboratorio: no hay nada que instalar.

Las casas de Ames son las de la lección 20, del mismo archivo, con dos columnas nuevas: el año de construcción
(`year_built`) y el área del sótano (`total_bsmt_sf`). El *área total* es el área habitable más la del sótano, en pies
cuadrados. Los pingüinos son los de las lecciones 19 y 20; de ellos se usan la aleta (`aleta`, en mm) y la masa (`masa`, en
gramos). `scipy.linalg` da la matriz de Hilbert de la lección 8, y SymPy calcula la *solución exacta* de las ecuaciones
normales con fracciones, lo que solo se puede hacer si los datos son números enteros: la última línea lo comprueba.

Los errores de este laboratorio pasan por el álgebra lineal de NumPy, que en otra máquina puede hacer las cuentas en otro
orden. En Colab, la última cifra de un error, de un peso de `lstsq` o del número de condición de una matriz casi singular
puede salir distinta de la que se muestra aquí. Por eso cada lectura habla de lo que dio esta corrida y compara órdenes de
magnitud, no la última cifra.

```python
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg
import sympy as sp

RUTA = Path("data/ames.csv")
URL = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u05_ortogonalidad/data/ames.csv"
casas = pd.read_csv(RUTA if RUTA.exists() else URL)
precio = casas["saleprice"].to_numpy(dtype=float)                 # dolares
area = casas["gr_liv_area"].to_numpy(dtype=float)                 # pies cuadrados habitables
total = area + casas["total_bsmt_sf"].to_numpy(dtype=float)       # con el sotano
anio = casas["year_built"].to_numpy(dtype=float)                  # anio de construccion
n = len(casas)
uno = np.ones(n)
RUTA_P = Path("../u01_vectores/data/penguins.csv")
URL_P = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u01_vectores/data/penguins.csv"
pinguinos = pd.read_csv(RUTA_P if RUTA_P.exists() else URL_P)
VARIABLES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
completos = pinguinos.dropna(subset=VARIABLES).reset_index(drop=True)
aleta = completos["flipper_length_mm"].to_numpy(dtype=float)
masa = completos["body_mass_g"].to_numpy(dtype=float)
print("casas:", n, "  construidas de", int(anio.min()), "a", int(anio.max()), "  media:", anio.mean().round(1))
enteros = all(np.all(v == np.round(v)) for v in (precio, area, total, anio, aleta, masa))
print("pinguinos completos:", len(masa), "  todos enteros, sin NaN:", enteros)   # para exacta
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
casas: 2001   construidas de 1872 a 2010   media: 1967.5
pinguinos completos: 342   todos enteros, sin NaN: True
~~~
</details>

Las 2001 casas se construyeron entre 1872 y 2010, y el año medio es 1967.5: los años son números grandes y cercanos entre sí,
y eso es lo que el Paso 4 va a sentir. Cada columna que se usa, de las casas y de los pingüinos, tiene solo números enteros,
así que la solución exacta se puede calcular con fracciones.
<!-- #endregion -->

## Paso 1: unas 16 cifras

Un número de punto flotante de doble precisión guarda unas 16 cifras. El épsilon de la máquina, $\varepsilon$, es la
distancia entre 1 y el siguiente número que se puede guardar; al guardar un número, o el resultado de una operación, el
error relativo es a lo sumo $\varepsilon/2$. La celda mide $\varepsilon$, mira dos sumas que no dan lo que da el álgebra, y
calcula $(1 + h)^2 - 1$ de dos maneras para $h = 10^{-8}$: con la resta y con $h(2 + h)$, que es lo mismo en álgebra.

```python
eps = np.finfo(float).eps
print("epsilon de la maquina:", eps, "  2**-52:", 2.0**-52)
print("0.1 + 0.2 - 0.3 =", 0.1 + 0.2 - 0.3)
print("1 + 1e-16 == 1:", 1 + 1e-16 == 1, "  1 + 1e-15 == 1:", 1 + 1e-15 == 1)
h = 1e-8
resta = (1 + h)**2 - 1              # se resta 1 de un numero casi igual a 1
sin_resta = h * (2 + h)             # lo mismo en algebra, sin la resta
print("(1 + h)^2 - 1 =", resta, "  h(2 + h) =", sin_resta)
print("error relativo de la resta:", f"{abs(resta - sin_resta) / sin_resta:.1e}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
epsilon de la maquina: 2.220446049250313e-16   2**-52: 2.220446049250313e-16
0.1 + 0.2 - 0.3 = 5.551115123125783e-17
1 + 1e-16 == 1: True   1 + 1e-15 == 1: False
(1 + h)^2 - 1 = 1.999999987845058e-08   h(2 + h) = 2.00000001e-08
error relativo de la resta: 1.1e-08
~~~
</details>

- $\varepsilon = 2^{-52} \approx 2.2 \times 10^{-16}$. Ni 0.1, ni 0.2, ni 0.3 se guardan exactos, porque en base 2 no tienen
  una cantidad finita de cifras; $0.1 + 0.2 - 0.3$ deja ver esos errores de guardado, $5.6 \times 10^{-17}$ en lugar de 0.
- $10^{-16}$ es menos que $\varepsilon/2 \approx 1.1 \times 10^{-16}$, así que $1 + 10^{-16}$ se redondea a 1: el
  $10^{-16}$ se pierde entero. $10^{-15}$ es más que $\varepsilon/2$, y $1 + 10^{-15}$ ya es otro número.
- Con la resta, el resultado tiene un error relativo de $1.1 \times 10^{-8}$: de unas 16 cifras quedan unas 8. La resta
  misma no comete error, porque el resultado de restar dos números tan cercanos se guarda exacto. El error ya estaba antes:
  al guardar $1 + h$ y al redondear el cuadrado se pierde un poco cerca de 1, y ese poco es grande comparado con $h$. La
  resta quita el 1 y deja ese error a la vista. $h(2 + h)$ no resta nada y conserva casi todas las cifras.
<!-- #endregion -->

Ahora tú. **(a)** Con un ciclo sobre $k = 1, \ldots, 19$, encuentra el primer $k$ con `1000 + 10.0**-k == 1000`.
¿Por qué ese $k$? Piensa en la distancia entre 1000 y el siguiente número que se puede guardar. **(b)** Calcula, como en
la celda, el error relativo de la resta para $h = 10^{-4}$ y $h = 10^{-12}$. ¿Cuál pierde más, y cuántas cifras quedan en
cada caso, más o menos?

```python
# Completa las lineas marcadas con ____ y quita los # para ejecutarlas.
# (a) El primer k con 1000 + 10^-k == 1000
# iguales = [k for k in range(1, 20) if ____]
# print("primer k con 1000 + 10^-k == 1000:", iguales[0])
# print("hueco en 1000, 2^9 eps:", f"{2**9 * eps:.1e}", "  la mitad:", f"{2**8 * eps:.1e}")
# (b) El error relativo de la resta para dos valores de h
# for h_b in (1e-4, 1e-12):
#     con_resta = ____
#     sin_la_resta = ____
#     print(f"h = {h_b:g}   error relativo de la resta: {____:.1e}")
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
primer k con 1000 + 10^-k == 1000: 14
hueco en 1000, 2^9 eps: 1.1e-13   la mitad: 5.7e-14
h = 0.0001   error relativo de la resta: 4.1e-13
h = 1e-12   error relativo de la resta: 8.9e-05
~~~

Una solución:

~~~python
iguales = [k for k in range(1, 20) if 1000 + 10.0**-k == 1000]
print("primer k con 1000 + 10^-k == 1000:", iguales[0])
print("hueco en 1000, 2^9 eps:", f"{2**9 * eps:.1e}", "  la mitad:", f"{2**8 * eps:.1e}")
for h_b in (1e-4, 1e-12):
    con_resta = (1 + h_b)**2 - 1
    sin_la_resta = h_b * (2 + h_b)
    print(f"h = {h_b:g}   error relativo de la resta: {abs(con_resta - sin_la_resta) / sin_la_resta:.1e}")
~~~

**(a)** $k = 14$. Como $2^9 = 512 \le 1000 < 1024 = 2^{10}$, los números que se pueden guardar cerca de 1000 están a
$2^9\varepsilon \approx 1.1 \times 10^{-13}$ uno del otro, 512 veces más separados que cerca de 1. Una suma se redondea al
número guardado más cercano: $10^{-14}$ es menos que la mitad de ese hueco, $5.7 \times 10^{-14}$, y la suma vuelve a dar
1000; $10^{-13}$ es más que la mitad, y la suma pasa al número siguiente. La cota del error relativo de guardar,
$\varepsilon/2$, es la misma cerca de 1 y cerca de 1000; lo que crece con el número es la distancia entre dos números
guardados.

**(b)** Con $h = 10^{-4}$ el error relativo es $4.1 \times 10^{-13}$: quedan unas 12 cifras. Con $h = 10^{-12}$ es
$8.9 \times 10^{-5}$: quedan unas 4. Pierde más el $h$ más pequeño: lo que se pierde al guardar $1 + h$ y al redondear el
cuadrado es del orden de $10^{-16}$ en los dos casos, y es una parte mayor de un $h$ más pequeño.
</details>
<!-- #endregion -->

## Paso 2: el número de condición

El número de condición de $A$ es $\kappa(A)$, lo más que estira $A$ a un vector de longitud 1 entre lo menos que estira a
otro. Si $A$ es invertible, $A\mathbf{x} = \mathbf{b}$ con $\mathbf{b} \neq \mathbf{0}$ y
$A(\mathbf{x} + \Delta\mathbf{x}) = \mathbf{b} + \Delta\mathbf{b}$, entonces

$$\frac{\|\Delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa(A)\,\frac{\|\Delta\mathbf{b}\|}{\|\mathbf{b}\|}.$$

La celda resuelve $A\mathbf{x} = \mathbf{b}$ con $A = \begin{pmatrix} 1.01 & 1 \\ 1 & 1.01 \end{pmatrix}$,
$\mathbf{b} = (2.01, 2.01)$, y otra vez con $\mathbf{b}_2 = (2.02, 2.00)$, y compara el cociente de los cambios relativos
con `np.linalg.cond(A)`, que calcula $\kappa(A)$. Después mira tres matrices de lecciones anteriores y las matrices de
Hilbert de la lección 8.

```python
A = np.array([[1.01, 1],
              [1, 1.01]])
b = np.array([2.01, 2.01])
b2 = np.array([2.02, 2.00])                      # b cambia en la segunda cifra decimal
x = np.linalg.solve(A, b)
x2 = np.linalg.solve(A, b2)
cambio_b = np.linalg.norm(b2 - b) / np.linalg.norm(b)
cambio_x = np.linalg.norm(x2 - x) / np.linalg.norm(x)
print("x:", x.round(6) + 0.0, "  x2:", x2.round(6) + 0.0)
print("cambio relativo de b:", round(cambio_b, 6), "  de x:", round(cambio_x, 6))
print("cociente:", round(cambio_x / cambio_b, 2), "  kappa(A):", np.linalg.cond(A).round(2))
for nombre, M in [("L06: pivote 1e-20", np.array([[1e-20, 1], [1, 1]])),
                  ("L15: (1 1000; 0 1)", np.array([[1, 1000], [0, 1]])),
                  ("0.1 I de 400 x 400", 0.1 * np.eye(400))]:
    print(f"{nombre:22} kappa: {np.linalg.cond(M):.3g}")
for m in (8, 10, 12):
    print(f"Hilbert de {m:2d} x {m:2d}     kappa: {np.linalg.cond(scipy.linalg.hilbert(m)):.1e}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
x: [1. 1.]   x2: [2. 0.]
cambio relativo de b: 0.004975   de x: 1.0
cociente: 201.0   kappa(A): 201.0
L06: pivote 1e-20      kappa: 2.62
L15: (1 1000; 0 1)     kappa: 1e+06
0.1 I de 400 x 400     kappa: 1
Hilbert de  8 x  8     kappa: 1.5e+10
Hilbert de 10 x 10     kappa: 1.6e+13
Hilbert de 12 x 12     kappa: 1.8e+16
~~~
</details>

- Un cambio de menos de 0.5 % en $\mathbf{b}$ cambió $\mathbf{x}$ en un 100 %: de $(1, 1)$ a $(2, 0)$. El cociente de los
  dos cambios relativos es 201, el mismo $\kappa(A)$: con este $\mathbf{b}$ y este $\Delta\mathbf{b}$ la cota se alcanza.
  Las columnas de $A$ son casi paralelas, y por eso $A$ estira muy poco a algunos vectores.
- La matriz con el pivote $10^{-20}$ de la lección 6 tiene $\kappa = 2.62$: la matriz no tenía la culpa. El problema de esa
  lección era el método, eliminar con un pivote diminuto sin intercambiar filas.
- El determinante no mide esto. $\begin{pmatrix} 1 & 1000 \\ 0 & 1 \end{pmatrix}$, de la lección 15, tiene determinante 1
  y $\kappa = 10^6$; $\frac{1}{10}I$ de $400 \times 400$ tiene determinante $10^{-400}$ y $\kappa = 1$, porque estira a
  todos los vectores lo mismo.
- Las matrices de Hilbert sí tienen la culpa: $\kappa$ pasa de $1.5 \times 10^{10}$ a $1.8 \times 10^{16}$ entre el orden
  8 y el 12. Con la regla práctica, una solución puede perder hasta unas $\log_{10}\kappa$ cifras: hasta unas 10 con la de
  orden 8 y hasta unas 16, todas, con la de orden 12. La lección 8 solo miró residuos, y el de `solve` fue diminuto;
  el Ejercicio 3, al final, mide cuántas cifras de $\mathbf{x}$ quedan.
<!-- #endregion -->

Ahora tú. **(a)** Calcula con `np.linalg.cond` el número de condición de
$\operatorname{diag}\left(10, \frac{1}{10}\right)$, de la rotación por $\pi/6$, de $A/10$ (la $A$ de la celda) y de
$\begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix}$, y compara cada uno con la definición: ¿cuánto estira, como mucho y como
poco, cada matriz? **(b)** Cambia $\mathbf{b}$ por $\mathbf{b}_3 = (2.02, 2.02)$ en lugar de $\mathbf{b}_2$. Calcula
$\mathbf{x}_3$ y el cociente de los cambios relativos. ¿Por qué es tan distinto del de la celda?

```python
# Completa las lineas marcadas con ____ y quita los # para ejecutarlas.
# (a) kappa de cuatro matrices
# c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
# rotacion = np.array([[c, -s],
#                      [s, c]])
# for nombre, M2 in [("diag(10, 1/10)", np.array([[10, 0], [0, 0.1]])),
#                    ("rotacion pi/6", rotacion),
#                    ("A / 10", ____),
#                    ("(1 2; 2 4)", ____)]:
#     print(f"{nombre:15} kappa: {____:.3g}")
# (b) Otro cambio de b, del mismo tamano
# b3 = np.array([2.02, 2.02])
# x3 = ____
# cambio_b3 = ____
# cambio_x3 = ____
# print("x3:", x3.round(6) + 0.0)
# print("cambio relativo de b:", round(cambio_b3, 6), "  de x:", round(cambio_x3, 6),
#       "  cociente:", round(cambio_x3 / cambio_b3, 2))
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
diag(10, 1/10)  kappa: 100
rotacion pi/6   kappa: 1
A / 10          kappa: 201
(1 2; 2 4)      kappa: 2.52e+16
x3: [1.004975 1.004975]
cambio relativo de b: 0.004975   de x: 0.004975   cociente: 1.0
~~~

Una solución:

~~~python
c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
rotacion = np.array([[c, -s],
                     [s, c]])
for nombre, M2 in [("diag(10, 1/10)", np.array([[10, 0], [0, 0.1]])),
                   ("rotacion pi/6", rotacion),
                   ("A / 10", A / 10),
                   ("(1 2; 2 4)", np.array([[1, 2], [2, 4]]))]:
    print(f"{nombre:15} kappa: {np.linalg.cond(M2):.3g}")
b3 = np.array([2.02, 2.02])
x3 = np.linalg.solve(A, b3)
cambio_b3 = np.linalg.norm(b3 - b) / np.linalg.norm(b)
cambio_x3 = np.linalg.norm(x3 - x) / np.linalg.norm(x)
print("x3:", x3.round(6) + 0.0)
print("cambio relativo de b:", round(cambio_b3, 6), "  de x:", round(cambio_x3, 6),
      "  cociente:", round(cambio_x3 / cambio_b3, 2))
~~~

**(a)** En orden, $\kappa$ es 100, 1, 201 y $2.5 \times 10^{16}$. $\operatorname{diag}\left(10, \frac{1}{10}\right)$ estira a $\mathbf{e}_1$ por 10 y a $\mathbf{e}_2$ por
$\frac{1}{10}$, y ningún vector de longitud 1 sale más largo o más corto: $\kappa = 100$. La rotación tiene columnas
ortonormales y no cambia ninguna longitud: $\kappa = 1$. $A/10$ estira todo 10 veces menos que $A$, lo más y lo menos, y
el cociente queda igual: 201. $\begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix}$ tiene columnas dependientes y manda
$(2, -1)$ a $\mathbf{0}$: lo menos que estira es 0, y $\kappa = \infty$. La máquina imprime un número enorme,
$2.5 \times 10^{16}$ en esta corrida, o `inf` en otra: lo finito es redondeo.

**(b)** $\mathbf{x}_3 = (1.004975, 1.004975)$ y el cociente es 1. $\Delta\mathbf{b}$ tiene el mismo tamaño que en la celda,
$0.01\sqrt{2}$, pero ahora va en la dirección de $(1, 1)$, la que $A$ más estira (por 2.01); el de la celda iba en la de
$(1, -1)$, la que $A$ menos estira (por 0.01). Un mismo tamaño de cambio puede dar un cociente de 1 o de 201: $\kappa$
mide el peor caso, y la dirección del cambio decide cuánto se acerca a él.
</details>
<!-- #endregion -->

## Paso 3: tres caminos, dos matrices

Las tres funciones de la celda resuelven un problema de mínimos cuadrados: `normales` forma $A^TA$ y resuelve las ecuaciones
normales; `con_qr` resuelve $R\mathbf{x} = Q^T\mathbf{b}$; `con_lstsq` llama a `np.linalg.lstsq`, que trabaja con $A$ sin
formar $A^TA$. Se prueban con

$$A_\delta = \begin{pmatrix} 1 & 1 \\ \delta & 0 \\ 0 & \delta \end{pmatrix}, \qquad \mathbf{b} = (2, \delta, \delta),$$

cuya solución exacta es $\hat{\mathbf{x}} = (1, 1)$, para $\delta = 0.1$ y $\delta = 10^{-8}$. Sus dos columnas tienen la
misma longitud, así que $\kappa(A_\delta^TA_\delta) = \kappa(A_\delta)^2$
([sección 3 de la página de conceptos](l21_concept_condicion_qr.qmd)), mientras que $QR$ trabaja con una $R$ que tiene el mismo
$\kappa$ que $A_\delta$.

```python
def normales(A, b):
    """Minimos cuadrados por las ecuaciones normales: forma A^T A."""
    return np.linalg.solve(A.T @ A, A.T @ b)

def con_qr(A, b):
    """Minimos cuadrados con A = QR: resuelve Rx = Q^T b."""
    Q, R = np.linalg.qr(A)
    return np.linalg.solve(R, Q.T @ b)

def con_lstsq(A, b):
    """Minimos cuadrados con np.linalg.lstsq: no forma A^T A."""
    return np.linalg.lstsq(A, b, rcond=None)[0]

for d in (0.1, 1e-8):
    A_d = np.array([[1, 1], [d, 0], [0, d]])
    b_d = np.array([2, d, d])                     # la solucion exacta es (1, 1)
    print(f"delta = {d:g}   kappa(A): {np.linalg.cond(A_d):.4g}",
          f"  kappa(A)^2: {np.linalg.cond(A_d)**2:.4g}")
    print("  A^T A en punto flotante:", (A_d.T @ A_d).tolist())
    try:
        print("  normales:", normales(A_d, b_d).round(6) + 0.0)
    except np.linalg.LinAlgError as error:
        print("  normales: LinAlgError:", error)
    print("  QR:", con_qr(A_d, b_d).round(6) + 0.0, "  lstsq:", con_lstsq(A_d, b_d).round(6) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
delta = 0.1   kappa(A): 14.18   kappa(A)^2: 201
  A^T A en punto flotante: [[1.01, 1.0], [1.0, 1.01]]
  normales: [1. 1.]
  QR: [1. 1.]   lstsq: [1. 1.]
delta = 1e-08   kappa(A): 1.414e+08   kappa(A)^2: 2e+16
  A^T A en punto flotante: [[1.0, 1.0], [1.0, 1.0]]
  normales: LinAlgError: Singular matrix
  QR: [1. 1.]   lstsq: [1. 1.]
~~~
</details>

- Con $\delta = 0.1$, $A^TA$ es la matriz del Paso 2, con $\kappa = 201$, el cuadrado de $\kappa(A_{0.1}) = 14.18$. Los tres
  caminos dan $(1, 1)$ a seis decimales.
- Con $\delta = 10^{-8}$, cada entrada de la diagonal de $A^TA$ es $1 + \delta^2 = 1 + 10^{-16}$, que se guarda como 1, igual
  que en el Paso 1. La $A^TA$ calculada es la matriz de unos, singular, y `np.linalg.solve` se detiene: las ecuaciones
  normales ya no tienen solución única. El problema mismo no se volvió singular: $\kappa(A_\delta)$ es
  $1.414 \times 10^{8}$, lejos de $1/\varepsilon \approx 4.5 \times 10^{15}$. Al formar $A^TA$, el número de condición
  pasa a $2 \times 10^{16}$, y lo que se pierde ya no se recupera.
- $QR$ y `lstsq` trabajan con $A_\delta$ y dan $(1, 1)$ a seis decimales: con $\kappa = 1.414 \times 10^{8}$, la regla
  práctica dice que pueden perder hasta unas 8 de sus 16 cifras, y a seis decimales no se ve ninguna pérdida.
<!-- #endregion -->

Ahora tú. **(a)** Para $\delta = 10^{-2}, 10^{-4}, 10^{-6}, 10^{-7}$, imprime $\kappa(A_\delta)$, $\kappa(A_\delta)^2$ y
`np.linalg.cond` de la $A^TA$ calculada, con `.4g`. ¿Hasta dónde coinciden las dos últimas? **(b)** La última fila no
coincide. Para $\delta = 10^{-7}$ imprime `(1 + d**2) - 1` (llámalo $d'$), `d**2` y $(2 + d')/d'$, el $\kappa$ exacto de la
$A^TA$ guardada. Explica la diferencia.

```python
# Completa las lineas marcadas con ____ y quita los # para ejecutarlas.
# (a) kappa(A), kappa(A)^2 y kappa de la A^T A calculada, para cuatro valores de delta
# for d in (1e-2, 1e-4, 1e-6, 1e-7):
#     Ad = np.array([[1, 1], [d, 0], [0, d]])
#     print(f"delta = {d:g}   kappa(A): {____:.4g}   kappa(A)^2: {____:.4g}",
#           f"  kappa(A^T A): {____:.4g}")
# (b) La ultima fila, de cerca
# d = 1e-7
# d_prima = ____
# print("(1 + d^2) - 1:", d_prima, "  d^2:", d**2)
# print("kappa exacto de la A^T A guardada:", f"{____:.4g}")
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
delta = 0.01   kappa(A): 141.4   kappa(A)^2: 2e+04   kappa(A^T A): 2e+04
delta = 0.0001   kappa(A): 1.414e+04   kappa(A)^2: 2e+08   kappa(A^T A): 2e+08
delta = 1e-06   kappa(A): 1.414e+06   kappa(A)^2: 2e+12   kappa(A^T A): 2e+12
delta = 1e-07   kappa(A): 1.414e+07   kappa(A)^2: 2e+14   kappa(A^T A): 1.99e+14
(1 + d^2) - 1: 9.992007221626409e-15   d^2: 9.999999999999998e-15
kappa exacto de la A^T A guardada: 2.002e+14
~~~

Una solución:

~~~python
for d in (1e-2, 1e-4, 1e-6, 1e-7):
    Ad = np.array([[1, 1], [d, 0], [0, d]])
    print(f"delta = {d:g}   kappa(A): {np.linalg.cond(Ad):.4g}   kappa(A)^2: {np.linalg.cond(Ad)**2:.4g}",
          f"  kappa(A^T A): {np.linalg.cond(Ad.T @ Ad):.4g}")
d = 1e-7
d_prima = (1 + d**2) - 1
print("(1 + d^2) - 1:", d_prima, "  d^2:", d**2)
print("kappa exacto de la A^T A guardada:", f"{(2 + d_prima) / d_prima:.4g}")
~~~

**(a)** Las dos últimas columnas coinciden a cuatro cifras en $10^{-2}$, $10^{-4}$ y $10^{-6}$: $\kappa(A_\delta^TA_\delta)$
es $\kappa(A_\delta)^2$. Cada vez que $\delta$ baja 100 veces, $\kappa(A_\delta)$ sube 100 veces y $\kappa(A_\delta^TA_\delta)$
sube $10^4$ veces. En $10^{-7}$ dejan de coincidir: $2 \times 10^{14}$ y $1.99 \times 10^{14}$.

**(b)** $d' = 9.992007221626409 \times 10^{-15}$, y $\delta^2$ es $9.999999999999998 \times 10^{-15}$: al guardar
$1 + \delta^2$, el $\delta^2$ cambió en su cuarta cifra, como el $h$ del Paso 1. La $A^TA$ guardada es otra matriz, con
$1 + d'$ en la diagonal, y su $\kappa$ exacto es $(2 + d')/d' = 2.002 \times 10^{14}$. `np.linalg.cond` da
$1.99 \times 10^{14}$, distinto de los dos: con $\kappa \approx 10^{14}$, su propio cálculo conserva solo unas pocas
cifras: aquí coincide con el $\kappa$ exacto en dos.
</details>
<!-- #endregion -->

## Paso 4: las casas por año

Ahora con datos. La celda define `exacta(X, y)`, la solución exacta de las ecuaciones normales con fracciones de SymPy, y
`errores(X, y)`, que devuelve $\kappa(X)$, el error relativo $\|\tilde{\mathbf{x}} - \hat{\mathbf{x}}\|/\|\hat{\mathbf{x}}\|$
de cada camino frente a la exacta y el rango que usó `lstsq`. Antes de los modelos mira dos pares de columnas: $\mathbf{1}$
y el año, cada una dividida por su longitud, y el área con el área total, estandarizadas. Después ajusta cuatro modelos al
precio: el área y el área total; una parábola y una cúbica en el año; y la parábola en `t`, el año menos 1970. En
`exacta`, `X.astype(np.int64)` pasa los datos a enteros para que SymPy trabaje con fracciones exactas, `.LUsolve` resuelve
el sistema con esas fracciones, y `.ravel()` convierte en un vector la columna que devuelve.

```python
def exacta(X, y):
    """La solucion de las ecuaciones normales con fracciones (X y y de numeros enteros)."""
    Xe = sp.Matrix(X.astype(np.int64))
    ye = sp.Matrix(y.astype(np.int64))
    return np.array((Xe.T * Xe).LUsolve(Xe.T * ye), dtype=float).ravel()

def errores(X, y):
    """kappa(X), el error relativo de cada camino frente a la exacta, y el rango que usa lstsq."""
    xe = exacta(X, y)
    err = [np.linalg.norm(f(X, y) - xe) / np.linalg.norm(xe) for f in (normales, con_qr, con_lstsq)]
    return np.linalg.cond(X), err, np.linalg.lstsq(X, y, rcond=None)[2]

U = np.column_stack([uno / np.linalg.norm(uno), anio / np.linalg.norm(anio)])
Z = np.column_stack([(v - v.mean()) / v.std(ddof=1) for v in (area, total)])
print("coseno de 1 y el anio:", (U[:, 0] @ U[:, 1]).round(7),
      "  kappa de [1 anio], columnas de largo 1:", np.linalg.cond(U).round(1))
print("r de area y area total:", np.corrcoef(area, total)[0, 1].round(2),
      "  kappa del par estandarizado:", np.linalg.cond(Z).round(2))
t = anio - 1970                                   # 1970 esta cerca de la media
modelos = [("area y area total", [uno, area, total]),
           ("anio, parabola", [uno, anio, anio**2]),
           ("anio, cubica", [uno, anio, anio**2, anio**3]),
           ("anio - 1970, parabola", [uno, t, t**2])]
print(f"{'modelo':22} {'kappa':>8}   normales  QR     lstsq   rango de lstsq")
for nombre, columnas in modelos:
    kappa, err, rango = errores(np.column_stack(columnas), precio)
    print(f"{nombre:22} {kappa:8.1e}   " + "  ".join(f"{e:.0e}" for e in err), f"   {rango} de {len(columnas)}")
print("limite de lstsq, 1/(eps n):", f"{1 / (eps * n):.1e}")
Xp = np.column_stack([uno, anio, anio**2])
print("residuo relativo de la parabola:", (np.linalg.norm(precio - Xp @ con_qr(Xp, precio)) / np.linalg.norm(precio)).round(2))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
coseno de 1 y el anio: 0.9998854   kappa de [1 anio], columnas de largo 1: 132.1
r de area y area total: 0.87   kappa del par estandarizado: 3.79
modelo                    kappa   normales  QR     lstsq   rango de lstsq
area y area total       1.1e+04   2e-15  5e-15  2e-15    3 de 3
anio, parabola          1.5e+10   5e-09  7e-13  3e-13    3 de 3
anio, cubica            1.8e+15   5e-05  3e-09  1e+00    3 de 4
anio - 1970, parabola   1.9e+03   2e-16  5e-16  5e-17    3 de 3
limite de lstsq, 1/(eps n): 2.3e+12
residuo relativo de la parabola: 0.29
~~~
</details>

Fila por fila, en esta corrida:

- **$\mathbf{1}$ y el año.** El coseno del ángulo entre las dos columnas es 0.9998854: son casi paralelas, porque los años,
  de 1872 a 2010, están lejos de 0 comparados con lo que varían. Aun con las dos columnas de longitud 1, $\kappa = 132.1$.
- **El área y el área total.** Su correlación es 0.87, alta, pero el par estandarizado tiene $\kappa = 3.79$: una
  correlación alta no basta para que $\kappa$ sea grande. Con el área y el área total en pies cuadrados, $\kappa$ es
  $1.1 \times 10^{4}$, y los tres caminos tienen errores menores que $10^{-14}$.
- **La parábola en el año.** $\kappa = 1.5 \times 10^{10}$. Las ecuaciones normales tienen un error de
  $5 \times 10^{-9}$; $QR$ y `lstsq`, de $7 \times 10^{-13}$ y $3 \times 10^{-13}$, unas cuatro cifras más. El residuo
  relativo de la parábola es 0.29, que no es pequeño, así que la regla práctica no se aplica a este problema: los errores se
  comparan como se midieron.
- **La cúbica en el año.** $\kappa = 1.8 \times 10^{15}$, más que el límite de `lstsq`, $1/(\varepsilon m) = 2.3 \times 10^{12}$,
  con $m = 2001$ filas (`n` en el código). Por eso `lstsq` trata las columnas como dependientes, usa rango 3 de 4, y su error es $10^{0}$: sus pesos no se parecen a
  los exactos. Las ecuaciones normales tienen un error de $5 \times 10^{-5}$ y $QR$, de $3 \times 10^{-9}$.
- **La parábola en el año menos 1970.** Restar 1970, cerca de la media, baja $\kappa$ de $1.5 \times 10^{10}$ a
  $1.9 \times 10^{3}$, y los tres caminos quedan con errores menores que $10^{-15}$. Las columnas
  $\mathbf{1}, t, t^2$ generan el mismo subespacio que $\mathbf{1}$, el año y su cuadrado, así que las predicciones son las
  mismas; cambian los pesos.

Ahora tú. Ajusta la cúbica en `t`: la matriz de diseño `X3`, de $2001 \times 4$, con columnas $\mathbf{1}, t, t^2, t^3$.
**(a)** Con `errores`, calcula $\kappa$, los tres errores y el rango. **(b)** Compara sus predicciones con `con_qr` con las
predicciones exactas de la cúbica en el año sin desplazar: la mayor diferencia, en dólares. Las predicciones exactas se
calculan en SymPy, `Xe * (Xe.T * Xe).LUsolve(Xe.T * ye)`, y se pasan a números decimales.

```python
# Completa las lineas marcadas con ____ y quita los # para ejecutarlas.
# (a) La cubica en t = anio - 1970
# X3 = np.column_stack([uno, t, ____, ____])
# kappa3, err3, rango3 = errores(____, precio)
# print(f"kappa: {kappa3:.1e}   errores:", "  ".join(f"{e:.0e}" for e in err3), f"  rango de lstsq: {rango3} de 4")
# (b) Sus predicciones frente a las exactas de la cubica en el anio
# Xc = np.column_stack([uno, anio, anio**2, anio**3])
# Xe = sp.Matrix(Xc.astype(np.int64))
# ye = sp.Matrix(precio.astype(np.int64))
# pred_exacta = np.array(____, dtype=float).ravel()
# dif3 = np.abs(____ - pred_exacta).max()
# print("mayor diferencia con las predicciones exactas:", f"{dif3:.0e}", "dolares")
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
kappa: 1.4e+05   errores: 2e-16  7e-18  8e-14   rango de lstsq: 4 de 4
mayor diferencia con las predicciones exactas: 3e-10 dolares
~~~

Una solución:

~~~python
X3 = np.column_stack([uno, t, t**2, t**3])
kappa3, err3, rango3 = errores(X3, precio)
print(f"kappa: {kappa3:.1e}   errores:", "  ".join(f"{e:.0e}" for e in err3), f"  rango de lstsq: {rango3} de 4")
Xc = np.column_stack([uno, anio, anio**2, anio**3])
Xe = sp.Matrix(Xc.astype(np.int64))
ye = sp.Matrix(precio.astype(np.int64))
pred_exacta = np.array(Xe * (Xe.T * Xe).LUsolve(Xe.T * ye), dtype=float).ravel()
dif3 = np.abs(X3 @ con_qr(X3, precio) - pred_exacta).max()
print("mayor diferencia con las predicciones exactas:", f"{dif3:.0e}", "dolares")
~~~

**(a)** $\kappa = 1.4 \times 10^{5}$, contra $1.8 \times 10^{15}$ de la cúbica sin desplazar. Los errores son
$2 \times 10^{-16}$, $7 \times 10^{-18}$ y $8 \times 10^{-14}$, y `lstsq` usa rango 4 de 4: los tres caminos sirven.

**(b)** La mayor diferencia es de $3 \times 10^{-10}$ dólares: las mismas predicciones. Cada potencia de
$t = \text{año} - 1970$ es una combinación de $1$, el año, su cuadrado y su cubo, y al revés, así que las dos matrices de
diseño tienen el mismo espacio columna y la misma proyección de $\mathbf{y}$. Desplazar el año cambia los pesos y
$\kappa$, no el ajuste.
</details>
<!-- #endregion -->

## Tu turno

### Ejercicio 1: ¿lstsq siempre?

Alguien afirma: "`lstsq` no forma $A^TA$, así que sus pesos para la cúbica de los años son los buenos". Trabaja con la
cúbica en el año sin desplazar, columnas $\mathbf{1}$, el año, su cuadrado y su cubo.

**(a)** Imprime los pesos de `lstsq` y los exactos, con 4 cifras.

**(b)** Calcula las predicciones exactas como en el Paso 4 (b). Da la mayor diferencia con ellas, en dólares, de las
predicciones de `lstsq` y de las de `con_qr`.

**(c)** Calcula $\|\mathbf{y} - X\mathbf{w}\|$ con los pesos de `lstsq` y con los exactos.

**(d)** Veredicto: ¿es cierta la afirmación con estos datos? ¿Qué conviene revisar, y qué hacer?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
pesos de lstsq: 57.95 3.774e+04 -39.07 0.01013
pesos exactos:  -1.396e+08 2.521e+05 -148.8 0.02884
mayor diferencia de predicciones, lstsq: 7141   QR: 2e-05
||y - Xw||, lstsq: 2503612   exactos: 2503472
rango de lstsq: 3   kappa: 1.8e+15
~~~

Una solución:

~~~python
Xc = np.column_stack([uno, anio, anio**2, anio**3])
Xe = sp.Matrix(Xc.astype(np.int64))
ye = sp.Matrix(precio.astype(np.int64))
pred_exacta = np.array(Xe * (Xe.T * Xe).LUsolve(Xe.T * ye), dtype=float).ravel()
w_l = con_lstsq(Xc, precio)
w_e = exacta(Xc, precio)
print("pesos de lstsq:", " ".join(f"{w:.4g}" for w in w_l))
print("pesos exactos: ", " ".join(f"{w:.4g}" for w in w_e))
dif_l = np.abs(Xc @ w_l - pred_exacta).max()
dif_q = np.abs(Xc @ con_qr(Xc, precio) - pred_exacta).max()
print("mayor diferencia de predicciones, lstsq:", f"{dif_l:.0f}", "  QR:", f"{dif_q:.0e}")
print("||y - Xw||, lstsq:", f"{np.linalg.norm(precio - Xc @ w_l):.0f}",
      "  exactos:", f"{np.linalg.norm(precio - pred_exacta):.0f}")
print("rango de lstsq:", np.linalg.lstsq(Xc, precio, rcond=None)[2], "  kappa:", f"{np.linalg.cond(Xc):.1e}")
~~~

**(a)** Los pesos de `lstsq` son $57.95$, $3.774 \times 10^{4}$, $-39.07$ y $0.01013$; los exactos,
$-1.396 \times 10^{8}$, $2.521 \times 10^{5}$, $-148.8$ y $0.02884$. Son muy distintos: el primero ni siquiera tiene el
mismo signo.

**(b)** Las predicciones de `lstsq` se alejan de las exactas hasta 7141 dólares en una casa; las de `con_qr`, a lo sumo
$2 \times 10^{-5}$ dólares, en esta corrida.

**(c)** $\|\mathbf{y} - X\mathbf{w}\|$ es 2503612 con los pesos de `lstsq` y 2503472 con los exactos. La solución por mínimos
cuadrados es la de menor residuo, y el de `lstsq` es mayor: sus pesos no son la solución por mínimos cuadrados de este
problema.

**(d)** Falsa con estos datos. $\kappa = 1.8 \times 10^{15}$ pasa el límite de `lstsq`, $2.3 \times 10^{12}$: `lstsq`
trató las columnas como dependientes, usó rango 3, y resolvió otro problema. No formar $A^TA$ no basta. Conviene revisar
el rango que devuelve `lstsq`, `np.linalg.lstsq(X, y, rcond=None)[2]`: si es menor que el número de columnas, los pesos no
son los de este $X$. Lo que da el ajuste bueno es bajar $\kappa$, con el año desplazado del Paso 4; en esta corrida $QR$
también lo dio.
</details>
<!-- #endregion -->

### Ejercicio 2: la masa y la aleta, al cubo

Los 342 pingüinos de la preparación: la aleta va de 172 a 231 mm, con media 200.9 mm, así que 200 está cerca de la media.

**(a)** Ajusta la masa a una cúbica en la aleta, columnas $\mathbf{1}, a, a^2, a^3$, y da con `errores` $\kappa$, los tres
errores y el rango. Construye la columna de unos con `np.ones(len(masa))`: `uno` tiene la longitud de las casas.

**(b)** Lo mismo con $a - 200$ en lugar de $a$.

**(c)** ¿En qué camino confiarías en (a)? ¿Por qué cambia eso en (b)?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
aleta: min 172.0  max 231.0  media 200.9
aleta        kappa: 2.3e+10   errores: 7e-09  4e-14  2e-11   rango: 4 de 4
aleta - 200  kappa: 1.0e+04   errores: 1e-16  7e-16  1e-15   rango: 4 de 4
limite de lstsq, 1/(eps m): 1.3e+13
~~~

Una solución:

~~~python
print("aleta: min", aleta.min(), " max", aleta.max(), " media", aleta.mean().round(1))
unos = np.ones(len(masa))
for nombre, a in [("aleta", aleta), ("aleta - 200", aleta - 200)]:
    Xa = np.column_stack([unos, a, a**2, a**3])
    kappa_a, err_a, rango_a = errores(Xa, masa)
    print(f"{nombre:12} kappa: {kappa_a:.1e}   errores:", "  ".join(f"{e:.0e}" for e in err_a),
          f"  rango: {rango_a} de 4")
print("limite de lstsq, 1/(eps m):", f"{1 / (eps * len(masa)):.1e}")
~~~

**(a)** $\kappa = 2.3 \times 10^{10}$, y los errores son $7 \times 10^{-9}$ con las ecuaciones normales,
$4 \times 10^{-14}$ con $QR$ y $2 \times 10^{-11}$ con `lstsq`, que usa rango 4 de 4: $\kappa$ queda por debajo de su límite,
$1/(\varepsilon m) = 1.3 \times 10^{13}$ con $m = 342$ filas.

**(b)** Con $a - 200$, $\kappa = 1.0 \times 10^{4}$, y los tres errores son menores que $2 \times 10^{-15}$.

**(c)** En (a) confiaría en $QR$: en esta corrida guardó unas cinco cifras más que las ecuaciones normales, y `lstsq`
entre dos y tres más que ellas. Las ecuaciones normales trabajan con $\kappa(X)^2$, del orden de $10^{20}$, más que
$1/\varepsilon$; la regla da el peor caso, y en esta corrida conservaron unas 8 cifras, y $QR$ unas 13. En
(b), restar 200, cerca de la media, baja $\kappa$ unas $10^{6}$ veces, y los tres caminos coinciden con la solución exacta
en unas 15 cifras: con la aleta desplazada da igual el camino. Lo que conviene es desplazar.
</details>
<!-- #endregion -->

### Ejercicio 3: un residuo diminuto

En la lección 8, `np.linalg.solve` resolvió un sistema con la matriz de Hilbert $H$ de $12 \times 12$. Alguien afirma:
"`solve` dejó un residuo de $10^{-16}$ con la matriz de Hilbert de $12 \times 12$, así que su $\mathbf{x}$ es correcto en
15 cifras". Toma $\mathbf{b} = H\mathbf{1}$, cuya solución exacta es $\mathbf{1}$.

**(a)** Resuelve con `np.linalg.solve` y calcula tú la norma del residuo $\mathbf{r} = \mathbf{b} - H\tilde{\mathbf{x}}$
(no tomes la de la lección 8 como cierta) y el error relativo de $\tilde{\mathbf{x}}$.

**(b)** Calcula la cota $\kappa(H)\,\|\mathbf{r}\|/\|\mathbf{b}\|$.

**(c)** Veredicto.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
residuo: 6.4e-16
error relativo de x: 3.2e-01
cota kappa ||r|| / ||b||: 2.1e+00
~~~

Una solución:

~~~python
H = scipy.linalg.hilbert(12)
b_h = H @ np.ones(12)
x_h = np.linalg.solve(H, b_h)
res_h = np.linalg.norm(b_h - H @ x_h)
print("residuo:", f"{res_h:.1e}")
print("error relativo de x:", f"{np.linalg.norm(x_h - 1) / np.linalg.norm(np.ones(12)):.1e}")
print("cota kappa ||r|| / ||b||:", f"{np.linalg.cond(H) * res_h / np.linalg.norm(b_h):.1e}")
~~~

**(a)** El residuo es $6.4 \times 10^{-16}$, el mismo de la lección 8: diminuto. El error relativo de $\tilde{\mathbf{x}}$,
en esta corrida, es $3.2 \times 10^{-1}$: ni una cifra correcta.

**(b)** La cota es $2.1$. Con $\Delta\mathbf{b} = -\mathbf{r}$, la cota del Paso 2 dice que el error relativo es a lo sumo
$\kappa(H)\|\mathbf{r}\|/\|\mathbf{b}\|$, y $0.32$ está por debajo de $2.1$.

**(c)** Falsa. El error está muy lejos de $10^{-15}$, y por debajo de la cota. Un residuo pequeño solo asegura un error
pequeño si $\kappa$ es moderado: con $\kappa(H) = 1.8 \times 10^{16}$, más que $1/\varepsilon$, la cota es mayor que 1, y un
residuo diminuto no asegura nada sobre $\tilde{\mathbf{x}}$.
</details>
<!-- #endregion -->

## Resumen

- En punto flotante, guardar un número o el resultado de una operación comete un error relativo de a lo sumo
  $\varepsilon/2 \approx 1.1 \times 10^{-16}$, con $\varepsilon$ = `np.finfo(float).eps`. Restar dos números casi iguales
  no añade error, pero deja a la vista los errores que ya traían: $(1 + h)^2 - 1$ conservó unas 8 cifras con $h = 10^{-8}$.
- $\kappa(A)$, lo más que estira $A$ entre lo menos que estira, acota cuánto puede crecer un cambio relativo:
  $\|\Delta\mathbf{x}\|/\|\mathbf{x}\| \le \kappa(A)\|\Delta\mathbf{b}\|/\|\mathbf{b}\|$. `np.linalg.cond(A)` lo calcula.
  Un determinante pequeño o una correlación alta no lo deciden; las columnas casi paralelas sí lo hacen grande.
- Las ecuaciones normales trabajan con $\kappa(A^TA) = \kappa(A)^2$ (con dos columnas de la misma longitud se demuestra en
  el [Ejercicio 11 de la página de ejercicios](l21_exercises_condicion_qr.qmd); en general, en la Unidad VII), y $QR$ con
  $\kappa(R) = \kappa(A)$. Con $A_\delta$ y $\delta = 10^{-8}$, la $A^TA$ guardada fue singular, y $QR$ y `lstsq` dieron
  $(1, 1)$.
- `lstsq` trata las columnas como dependientes cuando $\kappa$ pasa de $1/(\varepsilon m)$; el rango que devuelve,
  `np.linalg.lstsq(X, y, rcond=None)[2]`, lo dice. Con la cúbica de los años, sus pesos fueron otros.
- Restar a una variable un número cerca de su media antes de elevarla a potencias baja $\kappa$ y deja las mismas
  predicciones: de $1.8 \times 10^{15}$ a $1.4 \times 10^{5}$ con la cúbica de los años.
- Un residuo diminuto no asegura una solución correcta cuando $\kappa$ es grande: con Hilbert de orden 12, un residuo de
  $6.4 \times 10^{-16}$ y ni una cifra correcta.
- La próxima unidad empieza con los valores y vectores propios. Qué direcciones descarta `lstsq`, y por qué
  $\kappa(A^TA) = \kappa(A)^2$ con cualquier $A$, se verán con la SVD, en la Unidad VII.
