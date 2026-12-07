---
title: "Lab: Composición de transformaciones, cambio de base y matrices semejantes"
unit: "IV"
lesson: 14
type: lab
tags: [composición, transformación inversa, cambio de base, coordenadas, matriz de una transformación en una base, matrices semejantes, numpy, sympy, matplotlib, pinguinos, censo]
difficulty: intermediate
duration: "90 mins"
---

# Lab: Composición de transformaciones, cambio de base y matrices semejantes

**Meta:** componer transformaciones del plano multiplicando sus matrices y ver en el dibujo por qué
el orden importa; deshacer una transformación con su inversa; cambiar las coordenadas de un vector
de una base a otra con `np.linalg.solve`; hallar la matriz de una transformación en una base donde
es simple; y leer la nube de los pingüinos en la cuadrícula de sus diagonales, para ver qué cambia y
qué no al cambiar de base. Acompaña a la página de conceptos
[Composición de transformaciones, cambio de base y matrices semejantes](l14_concept_composicion_cambio_base.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u04_transformaciones/l14_lab_composicion_cambio_base.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy, pandas, SymPy y Matplotlib. La celda carga
los pingüinos de Palmer (licencia CC0), la misma copia de la Unidad I, arma la tabla $Z$ de la aleta
y la masa estandarizadas, como en la L13, y define dos funciones de la L13 sin cambios:
`plot_transform`, que dibuja lo que una matriz de $2 \times 2$ le hace al cuadrado y a la
circunferencia unitarios, y `rotacion`, la matriz de rotación por un ángulo en grados. Ejecútala cada
vez que abras el laboratorio.

```python
# Preparacion: bibliotecas, datos y las funciones de la L13. Seguro de ejecutar de nuevo.
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp

# Los pinguinos de Palmer (Gorman, Williams y Fraser, 2014; CC0), la copia de la Unidad I.
RUTA = Path("../u01_vectores/data/penguins.csv")
URL = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u01_vectores/data/penguins.csv"
pinguinos = pd.read_csv(RUTA if RUTA.exists() else URL)

# Las cuatro medidas; se descartan los 2 pinguinos que no tienen medidas.
VARIABLES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
completos = pinguinos.dropna(subset=VARIABLES).reset_index(drop=True)
aleta = completos["flipper_length_mm"].to_numpy()
masa = completos["body_mass_g"].to_numpy()
n = len(completos)
medidas = np.column_stack([aleta, masa])                       # (mm, g), un pinguino por fila
Z = (medidas - medidas.mean(axis=0)) / medidas.std(axis=0, ddof=1)   # estandarizadas (L04)


def plot_transform(A, puntos=None, ax=None, titulo=None):
    """Dibuja el cuadrado y la circunferencia unitarios (gris) y sus imagenes por A (color),
    con las flechas A e1 y A e2; si se da una nube (una observacion por fila), tambien la
    nube (gris) y su imagen puntos @ A.T (morada). Devuelve el eje."""
    A = np.array(A, dtype=float)
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    t = np.linspace(0, 2 * np.pi, 200)
    circulo = np.column_stack([np.cos(t), np.sin(t)])      # una fila por punto
    cuadrado = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])   # las cuatro esquinas
    if puntos is not None:
        ax.scatter(puntos[:, 0], puntos[:, 1], s=8, color="lightgray")
        imagen = puntos @ A.T
        ax.scatter(imagen[:, 0], imagen[:, 1], s=8, color="tab:purple", alpha=0.6)
    ax.fill(cuadrado[:, 0], cuadrado[:, 1], color="lightgray", alpha=0.5)
    ax.plot(circulo[:, 0], circulo[:, 1], color="gray", lw=1)
    esquinas = cuadrado @ A.T
    ax.fill(esquinas[:, 0], esquinas[:, 1], color="tab:orange", alpha=0.35)
    elipse = circulo @ A.T
    ax.plot(elipse[:, 0], elipse[:, 1], color="tab:orange", lw=2)
    ax.arrow(0, 0, A[0, 0], A[1, 0], color="tab:blue", width=0.03,
             length_includes_head=True)                      # A e1, la columna 1
    ax.arrow(0, 0, A[0, 1], A[1, 1], color="tab:red", width=0.03,
             length_includes_head=True)                      # A e2, la columna 2
    ax.set_aspect("equal")
    if titulo is not None:
        ax.set_title(titulo)
    return ax


def rotacion(grados):
    t = np.radians(grados)
    return np.array([[np.cos(t), -np.sin(t)],
                     [np.sin(t), np.cos(t)]])


print("pinguinos:", n, "  Z:", Z.shape)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos: 342   Z: (342, 2)
~~~
</details>

Los 342 pingüinos con las cuatro medidas, como en la L13. $Z$ tiene una fila por pingüino y dos
columnas, la aleta y la masa estandarizadas: cada pingüino es un punto del plano.
<!-- #endregion -->

## Paso 1: componer es multiplicar

Aplicar primero $S$ y después $T$ es la **composición** $T \circ S$, con
$(T \circ S)(\mathbf{x}) = T(S(\mathbf{x}))$. Si $S(\mathbf{x}) = B\mathbf{x}$ y
$T(\mathbf{y}) = A\mathbf{y}$, la matriz de $T \circ S$ es el producto $AB$: la que actúa primero va
a la derecha. La celda toma dos transformaciones de la L13, la rotación por $90^\circ$, $R$, y la
reflexión sobre el eje $x$, $F$, escritas con entradas enteras, y las compone en los dos órdenes.

```python
R = np.array([[0, -1],
              [1, 0]])        # rotacion por 90 grados
F = np.array([[1, 0],
              [0, -1]])       # reflexion sobre el eje x
p = np.array([2, 1])
print("primero R, despues F: F @ R =", (F @ R).tolist(), "  (2, 1) ->", F @ (R @ p))
print("primero F, despues R: R @ F =", (R @ F).tolist(), "  (2, 1) ->", R @ (F @ p))
print("F @ R igual a R @ F:", np.array_equal(F @ R, R @ F))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
primero R, despues F: F @ R = [[0, -1], [-1, 0]]   (2, 1) -> [-1 -2]
primero F, despues R: R @ F = [[0, 1], [1, 0]]   (2, 1) -> [1 2]
F @ R igual a R @ F: False
~~~
</details>

Los dos órdenes dan matrices distintas. $FR = \begin{pmatrix} 0 & -1 \\ -1 & 0 \end{pmatrix}$ manda
$(2, 1)$ a $(-1, -2)$: es la reflexión sobre la recta $y = -x$. $RF = \begin{pmatrix} 0 & 1 \\ 1 & 0
\end{pmatrix}$ manda $(2, 1)$ a $(1, 2)$: es la reflexión sobre la recta $y = x$.
<!-- #endregion -->

Los cuatro dibujos, en una cuadrícula de $2 \times 2$ ejes (`ejes.flat` los recorre, como en la
L13), con `plot_transform` y el mismo rango en los cuatro.

```python
fig, ejes = plt.subplots(2, 2, figsize=(8, 8), layout="constrained")
mapas = [("R: rotacion 90", R), ("F: reflexion eje x", F),
         ("F @ R: primero R", F @ R), ("R @ F: primero F", R @ F)]
for ax, (nombre, A) in zip(ejes.flat, mapas):
    plot_transform(A, ax=ax, titulo=nombre)
    ax.set_xlim(-1.6, 1.6)      # el mismo rango en los cuatro dibujos
    ax.set_ylim(-1.6, 1.6)
plt.show()
```

<!-- #region -->
Se puede seguir cada flecha. Con "primero $R$, después $F$", $\mathbf{e}_1$ va a $\mathbf{e}_2$ y
$F$ lo manda a $(0, -1)$; $\mathbf{e}_2$ va a $(-1, 0)$, y $F$ lo deja ahí. El cuadrado termina en el
tercer cuadrante. Con "primero $F$, después $R$", $\mathbf{e}_1$ queda fijo con $F$ y $R$ lo manda a
$\mathbf{e}_2$; $\mathbf{e}_2$ va a $-\mathbf{e}_2$ y $R$ lo manda a $\mathbf{e}_1$. El cuadrado queda
en su lugar con las flechas intercambiadas. Son dos reflexiones distintas.
<!-- #endregion -->

En la nube, una fila $\mathbf{z}^T$ pasa a $(R\mathbf{z})^T = \mathbf{z}^T R^T$, así que transformar
por $R$ y después por $F$ es `Z @ R.T @ F.T`. Como $(FR)^T = R^T F^T$ (L05), eso debe ser
`Z @ (F @ R).T`, la nube transformada de una vez por la matriz de la composición.

```python
en_turno = Z @ R.T @ F.T          # primero R a cada fila, despues F
de_una_vez = Z @ (F @ R).T        # la matriz de la composicion
print("iguales:", np.allclose(en_turno, de_una_vez))
print("pinguino 0:", np.round(Z[0], 3), "->", np.round(de_una_vez[0], 3))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
iguales: True
pinguino 0: [-1.416 -0.563] -> [0.563 1.416]
~~~
</details>

La reflexión sobre $y = -x$ manda $(a, b)$ a $(-b, -a)$: el pingüino 0 pasa de
$(-1.416, -0.563)$ a $(0.563, 1.416)$.
<!-- #endregion -->

**Completa:** la composición también se define entre espacios distintos. $S(\mathbf{x}) = B\mathbf{x}$
va de $\mathbb{R}^2$ a $\mathbb{R}^3$ y $T(\mathbf{y}) = A\mathbf{y}$ va de $\mathbb{R}^3$ a
$\mathbb{R}^2$. Calcula $AB$ y $BA$ con sus formas, y comprueba que $(AB)\mathbf{x} = A(B\mathbf{x})$
con $\mathbf{x} = (1, 2)$. Quita los `#` y completa.

```python
# A = np.array([[1, -1, 2],
#               [0, 1, 1]])          # T: R^3 -> R^2
# B = np.array([[1, 0],
#               [2, 1],
#               [0, -1]])            # S: R^2 -> R^3
# x = np.array([1, 2])
# print("A @ B =", (A @ B).tolist(), "  forma", (A @ B).shape)
# print("B @ A =", ____, "  forma", (B @ A).shape)
# print("S(x) =", B @ x, "  T(S(x)) =", A @ (B @ x), "  (AB)x =", ____)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
A @ B = [[-1, -3], [2, 0]]   forma (2, 2)
B @ A = [[1, -1, 2], [2, -1, 5], [0, -1, -1]]   forma (3, 3)
S(x) = [ 1  4 -2]   T(S(x)) = [-7  2]   (AB)x = [-7  2]
~~~

Una solución:

~~~python
A = np.array([[1, -1, 2],
              [0, 1, 1]])          # T: R^3 -> R^2
B = np.array([[1, 0],
              [2, 1],
              [0, -1]])            # S: R^2 -> R^3
x = np.array([1, 2])
print("A @ B =", (A @ B).tolist(), "  forma", (A @ B).shape)
print("B @ A =", (B @ A).tolist(), "  forma", (B @ A).shape)
print("S(x) =", B @ x, "  T(S(x)) =", A @ (B @ x), "  (AB)x =", (A @ B) @ x)
~~~

$T \circ S$ va de $\mathbb{R}^2$ a $\mathbb{R}^2$ y su matriz $AB$ es de $2 \times 2$; $S \circ T$ va
de $\mathbb{R}^3$ a $\mathbb{R}^3$ y su matriz $BA$ es de $3 \times 3$. Aplicar $S$ y luego $T$ a
$(1, 2)$ da $(-7, 2)$, lo mismo que $AB$ de una vez.
</details>
<!-- #endregion -->

## Paso 2: la transformación inversa

$T$ es **invertible** si hay una transformación $T^{-1}$ que la deshace:
$T^{-1}(T(\mathbf{x})) = \mathbf{x}$ y $T(T^{-1}(\mathbf{y})) = \mathbf{y}$. Si $A$ es la matriz de $T$,
eso pasa exactamente cuando $A$ es invertible, y la matriz de $T^{-1}$ es $A^{-1}$
(`np.linalg.inv`, L08). Para deshacer una composición se deshace en el orden inverso, como con las
medias y los zapatos de la L08: $(FR)^{-1} = R^{-1}F^{-1}$. Como en la L08, la celda redondea a 12
decimales y suma `0.0`, que cambia el `-0.0` del redondeo por `0.0`.

```python
H = np.array([[1, 1],
              [0, 1]])        # la cizalla de la L13
Hinv = np.linalg.inv(H)
print("inversa de H:", (np.round(Hinv, 12) + 0.0).tolist())
print("(2, 1) -> H ->", H @ p, "-> H^-1 ->", Hinv @ (H @ p))
print("inv(F @ R)      =", (np.round(np.linalg.inv(F @ R), 12) + 0.0).tolist())
print("inv(R) @ inv(F) =", (np.round(np.linalg.inv(R) @ np.linalg.inv(F), 12) + 0.0).tolist())
print("inv(F) @ inv(R) =", (np.round(np.linalg.inv(F) @ np.linalg.inv(R), 12) + 0.0).tolist())
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
inversa de H: [[1.0, -1.0], [0.0, 1.0]]
(2, 1) -> H -> [3 1] -> H^-1 -> [2. 1.]
inv(F @ R)      = [[0.0, -1.0], [-1.0, 0.0]]
inv(R) @ inv(F) = [[0.0, -1.0], [-1.0, 0.0]]
inv(F) @ inv(R) = [[0.0, 1.0], [1.0, 0.0]]
~~~
</details>

- La inversa de la cizalla $\begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}$ es la cizalla
  $\begin{pmatrix} 1 & -1 \\ 0 & 1 \end{pmatrix}$, que inclina hacia el otro lado: $(2, 1)$ va a
  $(3, 1)$ y regresa a $(2, 1)$.
- `inv(R) @ inv(F)` coincide con `inv(F @ R)`; `inv(F) @ inv(R)`, en el orden de lectura, da $RF$,
  otra matriz.
- $(FR)^{-1} = FR$: la reflexión sobre $y = -x$ se deshace a sí misma.
<!-- #endregion -->

Una proyección sobre una recta no tiene inversa: manda a un mismo punto todos los vectores que difieren en un vector
de su núcleo, y no hay manera de saber de cuál vino. La proyección de la L13 sobre la recta de
$\mathbf{u} = (1, 1)/\sqrt{2}$ manda $(2, 1)$ y $(1, 2) = (2, 1) + (-1, 1)$ al mismo punto. Cuando
`np.linalg.inv` recibe una matriz singular, lanza un error, `LinAlgError`; `try` y `except`, como en
la L07, lo atrapan para leer su mensaje. Pero con decimales, `inv` no siempre se da cuenta: la
proyección sobre la recta de $\mathbf{w} = (3/5, 4/5)$ también es singular, y el redondeo la deja
casi singular. El rango, que `np.linalg.matrix_rank` decide con una tolerancia (L12), sí lo dice.

```python
u = np.array([1, 1]) / np.sqrt(2)
Pu = np.outer(u, u)                   # la proyeccion sobre la recta de u (L13)
print("Pu(2, 1) =", np.round(Pu @ np.array([2, 1]), 12), "  Pu(1, 2) =", np.round(Pu @ np.array([1, 2]), 12))
try:
    np.linalg.inv(Pu)
except np.linalg.LinAlgError as error:
    print("inv(Pu):", error)
w = np.array([3, 4]) / 5
Pw = np.outer(w, w)                   # la proyeccion sobre la recta de w (L13)
print(f"inv(Pw) no avisa: su mayor entrada es {np.abs(np.linalg.inv(Pw)).max():.0e}")
print("rango de Pu:", np.linalg.matrix_rank(Pu), "  rango de Pw:", np.linalg.matrix_rank(Pw))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Pu(2, 1) = [1.5 1.5]   Pu(1, 2) = [1.5 1.5]
inv(Pu): Singular matrix
inv(Pw) no avisa: su mayor entrada es 1e+16
rango de Pu: 1   rango de Pw: 1
~~~
</details>

Con $P_{\mathbf{u}}$, `inv` encuentra un pivote 0 y lanza el error. Con $P_{\mathbf{w}}$ el pivote
queda en un número del orden de $10^{-16}$ en lugar de 0, e `inv` devuelve una matriz con entradas
del orden de $10^{16}$: la inversa de la matriz redondeada que quedó guardada, que por el redondeo no
es exactamente singular, y no la de la proyección, que no tiene. Las dos proyecciones tienen rango 1,
así que ninguna es invertible. Para decidir si una matriz de decimales tiene
inversa, se mira el rango, no si `inv` protesta.
<!-- #endregion -->

**Completa:** dos rotaciones se componen en otra rotación. Comprueba que girar $30^\circ$ y después
$45^\circ$ es girar $75^\circ$, que en este par el orden no importa, y que la inversa de la rotación
por $75^\circ$ es la rotación por $-75^\circ$. Quita los `#` y completa.

```python
# R30, R45 = rotacion(30), rotacion(45)
# print("primero 30, despues 45, es rotacion(75):", np.allclose(____, rotacion(75)))
# print("R30 @ R45 igual a R45 @ R30:", np.allclose(R30 @ R45, R45 @ R30))
# print("inversa de rotacion(75) es rotacion(-75):", np.allclose(np.linalg.inv(rotacion(75)), ____))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
primero 30, despues 45, es rotacion(75): True
R30 @ R45 igual a R45 @ R30: True
inversa de rotacion(75) es rotacion(-75): True
~~~

Una solución:

~~~python
R30, R45 = rotacion(30), rotacion(45)
print("primero 30, despues 45, es rotacion(75):", np.allclose(R45 @ R30, rotacion(75)))
print("R30 @ R45 igual a R45 @ R30:", np.allclose(R30 @ R45, R45 @ R30))
print("inversa de rotacion(75) es rotacion(-75):", np.allclose(np.linalg.inv(rotacion(75)), rotacion(-75)))
~~~

"Primero $30^\circ$, después $45^\circ$" es `R45 @ R30`: la que actúa primero va a la derecha. Dos
rotaciones conmutan, porque los ángulos se suman en cualquier orden. Es un par que conmuta; $F$ y $R$
no lo eran.
</details>
<!-- #endregion -->

## Paso 3: coordenadas en otra base

Si las columnas de $P_{\mathcal{B}}$ son los vectores de una base $\mathcal{B}$ de $\mathbb{R}^2$,
$\mathbf{x} = P_{\mathcal{B}}[\mathbf{x}]_{\mathcal{B}}$ (L10), y por eso
$[\mathbf{x}]_{\mathcal{B}} = P_{\mathcal{B}}^{-1}\mathbf{x}$. En código no se invierte: se resuelve
el sistema $P_{\mathcal{B}}\mathbf{c} = \mathbf{x}$ con `np.linalg.solve(PB, x)`, como en la L08. La
celda usa la base $\mathcal{B} = \{(2, 1), (1, 2)\}$ de la L10, con $\mathbf{x} = (4, 5)$, y una
segunda base, $\mathcal{C} = \{(1, 0), (1, 1)\}$.

La matriz de cambio de coordenadas de $\mathcal{B}$ a $\mathcal{C}$, $P_{\mathcal{C} \leftarrow
\mathcal{B}}$, tiene por columnas las coordenadas en $\mathcal{C}$ de los vectores de $\mathcal{B}$,
y es $P_{\mathcal{C}}^{-1}P_{\mathcal{B}}$. `np.linalg.solve` acepta una matriz como lado derecho:
`np.linalg.solve(PC, PB)` resuelve un sistema por cada columna de `PB`. Con SymPy, `PC.solve(PB)`
hace lo mismo con fracciones exactas.

```python
PB = np.array([[2, 1],
               [1, 2]])       # columnas b1 = (2, 1) y b2 = (1, 2): la base de la L10
PC = np.array([[1, 1],
               [0, 1]])       # columnas c1 = (1, 0) y c2 = (1, 1)
x = np.array([4, 5])
xB = np.linalg.solve(PB, x)
print("[x]_B =", xB, "  de vuelta, P_B [x]_B =", PB @ xB)
print("si [y]_B = (3, -1), y =", PB @ np.array([3, -1]))
PCB = np.linalg.solve(PC, PB)
print("P_{C<-B} =", PCB.tolist())
print("con SymPy:", sp.Matrix(PC).solve(sp.Matrix(PB)).tolist())
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[x]_B = [1. 2.]   de vuelta, P_B [x]_B = [4. 5.]
si [y]_B = (3, -1), y = [5 1]
P_{C<-B} = [[1.0, -1.0], [1.0, 2.0]]
con SymPy: [[1, -1], [1, 2]]
~~~
</details>

- $[\mathbf{x}]_{\mathcal{B}} = (1, 2)$: $\mathbf{x} = 1\,(2, 1) + 2\,(1, 2) = (4, 5)$, la respuesta
  de la L10.
- $P_{\mathcal{C} \leftarrow \mathcal{B}} = \begin{pmatrix} 1 & -1 \\ 1 & 2 \end{pmatrix}$: su primera
  columna dice que $(2, 1) = 1\,(1, 0) + 1\,(1, 1)$ y la segunda, que $(1, 2) = -1\,(1, 0) + 2\,(1, 1)$.
<!-- #endregion -->

Una base es una cuadrícula sobre el mismo plano. `plot_transform(PB)` dibuja la celda de
$\mathcal{B}$: el cuadrado unitario va al paralelogramo de lados $\mathbf{b}_1$ y $\mathbf{b}_2$. La
función `cuadricula` traza las rectas de la cuadrícula de una base: las paralelas a una columna que
pasan por los múltiplos enteros de la otra. El punto negro es $\mathbf{x} = (4, 5)$, el mismo en los
dos dibujos.

```python
def cuadricula(ax, P, k=9):
    """Las rectas de la cuadricula de la base en las columnas de P (gris claro)."""
    for b, c in [(P[:, 0], P[:, 1]), (P[:, 1], P[:, 0])]:
        for j in range(-k, k + 1):
            ini, fin = -k * b + j * c, k * b + j * c      # la recta j c + t b
            ax.plot([ini[0], fin[0]], [ini[1], fin[1]], color="lightgray", lw=0.8, zorder=0)


fig, ejes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
for ax, P, nombre in zip(ejes, [PB, PC], ["la cuadricula de B", "la cuadricula de C"]):
    cuadricula(ax, P)
    plot_transform(P, ax=ax, titulo=nombre)
    ax.scatter(x[0], x[1], s=60, color="black", zorder=3)
    ax.set_xlim(-1.5, 6.5)
    ax.set_ylim(-1.5, 6.5)
plt.show()
```

<!-- #region -->
En la cuadrícula de $\mathcal{B}$, $(4, 5)$ está a un paso a lo largo de $\mathbf{b}_1$ (la flecha
azul) y dos a lo largo de $\mathbf{b}_2$ (la roja): sus coordenadas $(1, 2)$. En la de $\mathcal{C}$
el punto es el mismo, pero sus coordenadas son otras: la completación las calcula, y el dibujo sirve
para comprobarlas.
<!-- #endregion -->

**Completa:** calcula $[\mathbf{x}]_{\mathcal{C}} = P_{\mathcal{C} \leftarrow \mathcal{B}}
[\mathbf{x}]_{\mathcal{B}}$ y comprueba que $P_{\mathcal{C}}[\mathbf{x}]_{\mathcal{C}}$ es otra vez
$(4, 5)$. Luego vuelve de $\mathcal{C}$ a $\mathcal{B}$ con $P_{\mathcal{B} \leftarrow \mathcal{C}} =
(P_{\mathcal{C} \leftarrow \mathcal{B}})^{-1}$. Quita los `#` y completa.

```python
# xC = ____ @ xB                       # de B a C
# print("[x]_C =", xC, "  comprobacion, P_C [x]_C =", PC @ xC)
# PBC = np.linalg.inv(PCB)             # de C a B
# print("P_{B<-C} =", np.round(PBC, 4).tolist(), "  [x]_B de vuelta:", np.round(____, 12))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[x]_C = [-1.  5.]   comprobacion, P_C [x]_C = [4. 5.]
P_{B<-C} = [[0.6667, 0.3333], [-0.3333, 0.3333]]   [x]_B de vuelta: [1. 2.]
~~~

Una solución:

~~~python
xC = PCB @ xB                       # de B a C
print("[x]_C =", xC, "  comprobacion, P_C [x]_C =", PC @ xC)
PBC = np.linalg.inv(PCB)             # de C a B
print("P_{B<-C} =", np.round(PBC, 4).tolist(), "  [x]_B de vuelta:", np.round(PBC @ xC, 12))
~~~

$[\mathbf{x}]_{\mathcal{C}} = (-1, 5)$: $-1\,(1, 0) + 5\,(1, 1) = (4, 5)$. En la cuadrícula de
$\mathcal{C}$ es un paso hacia atrás a lo largo de $\mathbf{c}_1$ y cinco a lo largo de
$\mathbf{c}_2$. $P_{\mathcal{B} \leftarrow \mathcal{C}} = \frac{1}{3}\begin{pmatrix} 2 & 1 \\ -1 & 1
\end{pmatrix}$ devuelve $(1, 2)$. Las coordenadas cambiaron; el vector, no.
</details>
<!-- #endregion -->

## Paso 4: la matriz de una transformación en una base

La matriz de $T$ en la base $\mathcal{B}$, $[T]_{\mathcal{B}}$, tiene por columnas las coordenadas en
$\mathcal{B}$ de $T(\mathbf{b}_1)$ y $T(\mathbf{b}_2)$, y es $P^{-1}AP$, con $P = P_{\mathcal{B}}$ y
$A$ la matriz estándar. Las columnas de `A @ P` son $T(\mathbf{b}_1)$ y $T(\mathbf{b}_2)$, y
`np.linalg.solve(P, A @ P)` da sus coordenadas, sin invertir $P$. La celda lo hace para
$A = \begin{pmatrix} 2 & 1 \\ 0 & 3 \end{pmatrix}$ y para la rotación $R$, las dos en la base
$\mathcal{C}$ del paso 3.

```python
A = np.array([[2, 1],
              [0, 3]])
P = PC                                      # la base C = {(1, 0), (1, 1)}
TC = np.linalg.solve(P, A @ P)              # P^-1 A P, sin invertir
print("A P =", (A @ P).tolist(), "   [T]_C =", (np.round(TC, 12) + 0.0).tolist())
xC = np.array([1, 2])
print("[x]_C = (1, 2):  [T(x)]_C =", TC @ xC, "  T(x) =", A @ (P @ xC), "= P [T(x)]_C =", P @ (TC @ xC))
RC = np.linalg.solve(P, R @ P)
print("[R]_C =", (np.round(RC, 12) + 0.0).tolist())
print("rangos: A", np.linalg.matrix_rank(A), "  [T]_C", np.linalg.matrix_rank(TC),
      "  R", np.linalg.matrix_rank(R), "  [R]_C", np.linalg.matrix_rank(RC))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
A P = [[2, 3], [0, 3]]    [T]_C = [[2.0, 0.0], [0.0, 3.0]]
[x]_C = (1, 2):  [T(x)]_C = [2. 6.]   T(x) = [8 6] = P [T(x)]_C = [8. 6.]
[R]_C = [[-1.0, -2.0], [1.0, 1.0]]
rangos: A 2   [T]_C 2   R 2   [R]_C 2
~~~
</details>

- $A\mathbf{c}_1 = (2, 0) = 2\mathbf{c}_1$ y $A\mathbf{c}_2 = (3, 3) = 3\mathbf{c}_2$, así que
  $[T]_{\mathcal{C}} = \operatorname{diag}(2, 3)$. La matriz que parecía una cizalla con un
  escalamiento estira 2 veces en la dirección de $\mathbf{c}_1$ y 3 veces en la de $\mathbf{c}_2$.
  `A @ P`, con las imágenes en coordenadas canónicas, no es esa matriz.
- Con $[T]_{\mathcal{C}}$ se calcula sin salir de las coordenadas: $[T(\mathbf{x})]_{\mathcal{C}} =
  (2, 6)$, que es el vector $(8, 6)$, el mismo que da $A$.
- La rotación en $\mathcal{C}$ es $\begin{pmatrix} -1 & -2 \\ 1 & 1 \end{pmatrix}$: una rotación que
  no parece una. La base decide el aspecto de la matriz.
- $A$ y $[T]_{\mathcal{C}}$ son **semejantes** ($[T]_{\mathcal{C}} = P^{-1}AP$), y también $R$ y
  $[R]_{\mathcal{C}}$. Cada par tiene el mismo rango.
<!-- #endregion -->

Se puede ir al revés: armar la matriz estándar desde una base en la que $T$ es simple. La reflexión
sobre la recta de $(1, 2)$ deja fijo $(1, 2)$ y cambia de signo a su perpendicular $(-2, 1)$; en esa
base su matriz es $\operatorname{diag}(1, -1)$, y la matriz estándar es
$P\operatorname{diag}(1, -1)P^{-1}$. Con SymPy, exacta: `sp.diag(1, -1)` arma la matriz diagonal, como
`np.diag` en NumPy, y `*` multiplica matrices de SymPy. El control es la fórmula de la L13,
$2\mathbf{w}\mathbf{w}^T - I$ con $\mathbf{w} = (1, 2)/\sqrt{5}$; para que todo quede en fracciones,
la celda escribe $\mathbf{w}\mathbf{w}^T = \mathbf{v}\mathbf{v}^T/5$, con $\mathbf{v} = (1, 2)$.

```python
Pr = sp.Matrix([[1, -2],
                [2, 1]])                    # columnas (1, 2) y (-2, 1): la recta y su perpendicular
reflexion = Pr * sp.diag(1, -1) * Pr.inv()
v = sp.Matrix([1, 2])                       # w = v / raiz 5, asi que w w^T = v v^T / 5
print("P diag(1, -1) P^-1 =", reflexion.tolist())
print("2 w w^T - I        =", (2 * v * v.T / 5 - sp.eye(2)).tolist())
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
P diag(1, -1) P^-1 = [[-3/5, 4/5], [4/5, 3/5]]
2 w w^T - I        = [[-3/5, 4/5], [4/5, 3/5]]
~~~
</details>

Las dos dan $\frac{1}{5}\begin{pmatrix} -3 & 4 \\ 4 & 3 \end{pmatrix}$, la matriz del
ejercicio 8 de la L13, ahora sin fórmula: solo con lo que la reflexión le hace a dos direcciones.
<!-- #endregion -->

**Completa:** la proyección sobre la recta de $(1, 3)$ deja fijo $(1, 3)$ y manda su perpendicular
$(-3, 1)$ a $\mathbf{0}$. Arma su matriz estándar desde esa base y compárala con
$\mathbf{w}\mathbf{w}^T$, $\mathbf{w} = (1, 3)/\sqrt{10}$. Quita los `#` y completa.

```python
# Q = sp.Matrix([[1, -3],
#                [3, 1]])                    # columnas (1, 3) y (-3, 1)
# proyeccion = Q * sp.diag(____, ____) * Q.inv()
# vq = sp.Matrix([1, 3])                     # w = vq / raiz 10
# print("la proyeccion =", proyeccion.tolist())
# print("igual a w w^T:", proyeccion == vq * vq.T / 10, "  rango:", proyeccion.rank())
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
la proyeccion = [[1/10, 3/10], [3/10, 9/10]]
igual a w w^T: True   rango: 1
~~~

Una solución:

~~~python
Q = sp.Matrix([[1, -3],
               [3, 1]])                    # columnas (1, 3) y (-3, 1)
proyeccion = Q * sp.diag(1, 0) * Q.inv()
vq = sp.Matrix([1, 3])                     # w = vq / raiz 10
print("la proyeccion =", proyeccion.tolist())
print("igual a w w^T:", proyeccion == vq * vq.T / 10, "  rango:", proyeccion.rank())
~~~

En la base $\{(1, 3), (-3, 1)\}$ la proyección es $\operatorname{diag}(1, 0)$: "conserva la primera
coordenada, borra la segunda". Su matriz estándar es $\frac{1}{10}\begin{pmatrix} 1 & 3 \\ 3 & 9
\end{pmatrix}$, la $\mathbf{w}\mathbf{w}^T$ de la L13, de rango 1, como $\operatorname{diag}(1, 0)$.
</details>
<!-- #endregion -->

## Paso 5: los pingüinos en otra base

La nube estandarizada de los pingüinos está alargada a lo largo de la diagonal, porque la aleta y la
masa tienen correlación $r = 0.8712$ (L04). La base
$\mathcal{U} = \{(1, 1)/\sqrt{2}, (-1, 1)/\sqrt{2}\}$ es la cuadrícula de las dos diagonales. Su
matriz $P_{\mathcal{U}}$ es la rotación por $45^\circ$ de la L13, así que pasar a coordenadas en
$\mathcal{U}$, $P_{\mathcal{U}}^{-1}$, gira la nube $-45^\circ$. Para todos los pingüinos a la vez:
`np.linalg.solve(PU, Z.T)` resuelve un sistema por cada columna de `Z.T`, es decir, por cada
pingüino, y `.T` vuelve a poner un pingüino por fila. `np.cov(..., rowvar=False)` da la matriz de
covarianzas de las columnas (L05).

```python
PU = np.array([[1, -1],
               [1, 1]]) / np.sqrt(2)        # columnas (1, 1)/raiz 2 y (-1, 1)/raiz 2
print("P_U es la rotacion por 45 grados:", np.allclose(PU, rotacion(45)))
ZU = np.linalg.solve(PU, Z.T).T             # [z]_U de cada pinguino, uno por fila
cov_Z = np.cov(Z, rowvar=False)
cov_U = np.cov(ZU, rowvar=False)
print("en Z: varianzas", np.round(np.diag(cov_Z), 4), f"  covarianza {cov_Z[0, 1]:.4f}")
print("en U: varianzas", np.round(np.diag(cov_U), 4), "  covarianza 0 salvo redondeo:", np.allclose(cov_U[0, 1], 0))
print("parte de la varianza total en la primera coordenada:",
      round(cov_U[0, 0] / (cov_U[0, 0] + cov_U[1, 1]), 4))
for k in [6, 337]:
    print(f"pinguino {k}: z = {np.round(Z[k], 3)}   [z]_U = {np.round(ZU[k], 3)}")
plot_transform(np.linalg.inv(PU), puntos=Z, titulo="pasar a U: la nube gira -45 grados")
plt.show()
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
P_U es la rotacion por 45 grados: True
en Z: varianzas [1. 1.]   covarianza 0.8712
en U: varianzas [1.8712 0.1288]   covarianza 0 salvo redondeo: True
parte de la varianza total en la primera coordenada: 0.9356
pinguino 6: z = [-0.421  0.59 ]   [z]_U = [0.12  0.715]
pinguino 337: z = [ 0.433 -0.252]   [z]_U = [ 0.128 -0.484]
~~~
</details>

- En $\mathcal{U}$ las varianzas son $1 + r = 1.8712$ y $1 - r = 0.1288$, y la covarianza es 0 salvo
  el redondeo: las dos coordenadas no están correlacionadas. En $Z$ la covarianza era $r = 0.8712$.
- El 93.56% de la varianza total queda en la primera coordenada, la de la diagonal $(1, 1)/\sqrt{2}$.
- Las coordenadas de los pingüinos 6 y 337 en $\mathcal{U}$ son las de la L13: la primera es la
  coordenada sobre la recta de $(1, 1)/\sqrt{2}$, $0.120$ y $0.128$, y la segunda, la componente que la
  proyección perdía, $0.715$ y $-0.484$.
- En el dibujo, la nube morada es la gris girada $-45^\circ$: alargada a lo largo del eje horizontal.
<!-- #endregion -->

En $\mathcal{U}$, algunas transformaciones de la L13 se vuelven diagonales y otras no. Y los vecinos
más cercanos calculados con las coordenadas: `vecinos` es la de la L13 (para cada pingüino, la lista
de sus vecinos más cercanos, con las distancias redondeadas a 9 decimales para que un empate siga
siendo empate). Se comparan con $\mathcal{U}$ y con la base $\{(10, 0), (0, 1000)\}$ de la nube en
(mm, g): sus coordenadas son las medidas en centímetros y en kilogramos.

```python
for nombre, M in [("proyeccion sobre u", np.outer(u, u)), ("reflexion y = x", np.array([[0, 1], [1, 0]])),
                  ("cizalla", H)]:
    print(f"{nombre} en U:", (np.round(np.linalg.solve(PU, M @ PU), 4) + 0.0).tolist())


def vecinos(M):
    """Para cada fila de M, la lista de sus vecinos mas cercanos (varios si empatan)."""
    resultado = []
    for i in range(len(M)):
        d = np.round(np.linalg.norm(M - M[i], axis=1), 9)   # 9 decimales: un empate sigue siendo empate
        d[i] = np.inf                                       # nadie es su propio vecino
        menor = d.min()
        resultado.append([j for j in range(len(M)) if d[j] == menor])
    return resultado


cambian = sum([a != b for a, b in zip(vecinos(Z), vecinos(ZU))])
print(f"base U: {cambian} de {n} pinguinos cambian de vecinos mas cercanos")
unidades = np.diag([10, 1000])              # columnas (10, 0) y (0, 1000): 1 cm y 1 kg
cm_kg = np.linalg.solve(unidades, medidas.T).T
print("primer pinguino:", medidas[0], "->", cm_kg[0])
cambian = sum([a != b for a, b in zip(vecinos(medidas), vecinos(cm_kg))])
print(f"base de unidades: {cambian} de {n} pinguinos cambian de vecinos mas cercanos")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
proyeccion sobre u en U: [[1.0, 0.0], [0.0, 0.0]]
reflexion y = x en U: [[1.0, 0.0], [0.0, -1.0]]
cizalla en U: [[1.5, 0.5], [-0.5, 0.5]]
base U: 0 de 342 pinguinos cambian de vecinos mas cercanos
primer pinguino: [ 181. 3750.] -> [18.1   3.75]
base de unidades: 237 de 342 pinguinos cambian de vecinos mas cercanos
~~~
</details>

- En $\mathcal{U}$, la proyección sobre $\mathbf{u}$ es $\operatorname{diag}(1, 0)$, "conservar la
  primera coordenada", y la reflexión sobre $y = x$ es $\operatorname{diag}(1, -1)$, "cambiar el signo
  de la segunda". La cizalla no se simplifica: una base le sirve a unas transformaciones y no a otras.
- Con las coordenadas en $\mathcal{U}$, ningún pingüino cambia de vecinos: pasar a $\mathcal{U}$ es
  una rotación, y una rotación conserva las distancias (L13).
- Con las coordenadas en centímetros y kilogramos, 237 de los 342 cambian. Los pingüinos no se
  movieron: cambió la base, y la distancia calculada con las coordenadas mide otra cosa. Un centímetro
  de aleta pesa ahora lo mismo que un kilogramo de masa, donde antes un milímetro pesaba lo mismo que
  un gramo.
<!-- #endregion -->

**Completa:** los pesos de una recta también son coordenadas. Las predicciones $X\mathbf{w}$, con
$X = [\mathbf{1}\ \mathbf{a}]$, están en $\operatorname{Col} X$, y los pesos $\mathbf{w} = (-5800, 50)$
de la L13 son sus coordenadas en la base $\{\mathbf{1}, \mathbf{a}\}$. Con la aleta centrada,
$\mathbf{a}_c = \mathbf{a} - \bar a\,\mathbf{1}$, la base $\{\mathbf{1}, \mathbf{a}_c\}$ genera el
mismo espacio. Como $\mathbf{a} = \bar a\,\mathbf{1} + \mathbf{a}_c$, las columnas de $P_{\mathcal{C}
\leftarrow \mathcal{B}}$ son $(1, 0)$ y $(\bar a, 1)$. Calcula los pesos en la base nueva y compara las
342 predicciones. Quita los `#` y completa.

```python
# media = aleta.mean()
# X1 = np.column_stack([np.ones(n), aleta])            # base {1, a}
# Xc = np.column_stack([np.ones(n), aleta - media])    # base {1, a_c}
# P_pesos = np.array([[1, media],
#                     [0, 1]])                         # P_{C<-B}, una cizalla
# pesos = np.array([-5800, 50])
# pesos_c = ____ @ pesos
# print("media de la aleta:", round(media, 4), "  pesos en {1, a_c}:", np.round(pesos_c, 2))
# print("las mismas predicciones:", np.allclose(X1 @ pesos, ____),
#       f"  mayor diferencia {np.abs(X1 @ pesos - ____).max():.1e}")
# print("primera prediccion:", (X1 @ pesos)[0], "g")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
media de la aleta: 200.9152   pesos en {1, a_c}: [4245.76   50.  ]
las mismas predicciones: True   mayor diferencia 9.1e-13
primera prediccion: 3250.0 g
~~~

Una solución:

~~~python
media = aleta.mean()
X1 = np.column_stack([np.ones(n), aleta])            # base {1, a}
Xc = np.column_stack([np.ones(n), aleta - media])    # base {1, a_c}
P_pesos = np.array([[1, media],
                    [0, 1]])                         # P_{C<-B}, una cizalla
pesos = np.array([-5800, 50])
pesos_c = P_pesos @ pesos
print("media de la aleta:", round(media, 4), "  pesos en {1, a_c}:", np.round(pesos_c, 2))
print("las mismas predicciones:", np.allclose(X1 @ pesos, Xc @ pesos_c),
      f"  mayor diferencia {np.abs(X1 @ pesos - Xc @ pesos_c).max():.1e}")
print("primera prediccion:", (X1 @ pesos)[0], "g")
~~~

Los pesos pasan de $(-5800, 50)$ a $(4245.76, 50)$, y las 342 predicciones son las mismas (la mayor
diferencia es redondeo). La pendiente no cambia; el intercepto sí, y cambia lo que significa: $-5800$ g
era la masa predicha para una aleta de 0 mm, y $4245.76$ g es la masa predicha para un pingüino de
aleta media, $200.9152$ mm. Nada se ajustó: la recta es la misma, escrita en otra base.
</details>
<!-- #endregion -->

## Tu turno

### Ejercicio 1: la cuadrícula hexagonal

Los puntos de una cuadrícula hexagonal son las combinaciones enteras de $\mathbf{b}_1 = (1, 0)$ y
$\mathbf{b}_2 = (1/2, \sqrt{3}/2)$. En Matplotlib, `plt.hexbin` agrupa datos en celdas
hexagonales.

1. Halla las coordenadas de $(2, \sqrt{3})$ en $\mathcal{B} = \{\mathbf{b}_1, \mathbf{b}_2\}$.
2. Halla $[R_{60}]_{\mathcal{B}}$, la matriz de la rotación por $60^\circ$ en $\mathcal{B}$, con
   `np.linalg.solve`. `np.linalg.matrix_power(M, k)` calcula la potencia $M^k$: calcula el cubo y la
   sexta potencia, y explica cada una con la rotación.
3. Los seis vecinos del origen tienen coordenadas $(1, 0)$, $(0, 1)$, $(-1, 1)$, $(-1, 0)$,
   $(0, -1)$ y $(1, -1)$ en $\mathcal{B}$. Compara el largo verdadero de cada uno,
   $\lVert c_1\mathbf{b}_1 + c_2\mathbf{b}_2 \rVert$, con la fórmula $\sqrt{c_1^2 + c_2^2}$ aplicada a
   las coordenadas.

```python
Phex = np.array([[1, 1 / 2],
                 [0, np.sqrt(3) / 2]])      # columnas b1 y b2
seis = np.array([[1, 0], [0, 1], [-1, 1], [-1, 0], [0, -1], [1, -1]])   # en coordenadas de B
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[(2, raiz 3)]_B = [1. 2.]
[R60]_B = [[0.0, -1.0], [1.0, 1.0]]
cubo: [[-1.0, 0.0], [0.0, -1.0]]   sexta: [[1.0, 0.0], [0.0, 1.0]]
[1 0]: largo 1.0000   formula 1.0000
[0 1]: largo 1.0000   formula 1.0000
[-1  1]: largo 1.0000   formula 1.4142
[-1  0]: largo 1.0000   formula 1.0000
[ 0 -1]: largo 1.0000   formula 1.0000
[ 1 -1]: largo 1.0000   formula 1.4142
~~~

Una solución:

~~~python
print("[(2, raiz 3)]_B =", np.round(np.linalg.solve(Phex, np.array([2, np.sqrt(3)])), 12) + 0.0)
M60 = np.linalg.solve(Phex, rotacion(60) @ Phex)
print("[R60]_B =", (np.round(M60, 12) + 0.0).tolist())
print("cubo:", (np.round(np.linalg.matrix_power(M60, 3), 12) + 0.0).tolist(),
      "  sexta:", (np.round(np.linalg.matrix_power(M60, 6), 12) + 0.0).tolist())
for c in seis:
    print(f"{c}: largo {np.linalg.norm(Phex @ c):.4f}   formula {np.linalg.norm(c):.4f}")
~~~

- $(2, \sqrt{3}) = 1\,\mathbf{b}_1 + 2\,\mathbf{b}_2$: un punto de la cuadrícula.
- $[R_{60}]_{\mathcal{B}} = \begin{pmatrix} 0 & -1 \\ 1 & 1 \end{pmatrix}$: la rotación manda
  $\mathbf{b}_1$ a $\mathbf{b}_2$ y $\mathbf{b}_2$ a $\mathbf{b}_2 - \mathbf{b}_1$. En $\mathcal{B}$
  sus entradas son enteras, donde la matriz estándar tiene $\sqrt{3}/2$: manda puntos de la cuadrícula
  a puntos de la cuadrícula.
- El cubo es $-I$ (girar $180^\circ$) y la sexta potencia es $I$ (girar $360^\circ$).
- Los seis vecinos están a distancia 1, pero la fórmula da $\sqrt{2} \approx 1.4142$ para $(-1, 1)$ y
  $(1, -1)$. Con estas coordenadas el largo es $\sqrt{c_1^2 + c_1c_2 + c_2^2}$: sumar coordenadas o
  rotar con $[R_{60}]_{\mathcal{B}}$ se puede hacer en $\mathcal{B}$; medir largos con la fórmula
  de siempre, no.
</details>
<!-- #endregion -->

### Ejercicio 2: el censo en dos bases

En la L10, la parábola por los censos de Puerto Rico de 1990, 2000 y 2010 (U.S. Census Bureau,
dominio público), con $s = (\text{año} - 2000)/10$, tiene coordenadas
$(3\,808\,610,\ 101\,876,\ -184\,697)$ en la base canónica $\mathcal{E} = \{1, s, s^2\}$ de
$\mathbb{P}_2$, y sus coordenadas en la base de Lagrange $\mathcal{L}$ de los nodos $-1$, $0$ y $1$
son los tres censos.

1. Arma la matriz de Vandermonde $V$, de filas $(1, s_i, s_i^2)$, como en la L10, y comprueba que
   $V$ manda las coordenadas en $\mathcal{E}$ a las coordenadas en $\mathcal{L}$: $V =
   P_{\mathcal{L} \leftarrow \mathcal{E}}$. ¿Por qué sus columnas son $[1]_{\mathcal{L}}$,
   $[s]_{\mathcal{L}}$ y $[s^2]_{\mathcal{L}}$?
2. Vuelve de $\mathcal{L}$ a $\mathcal{E}$ con `np.linalg.solve`.
3. Calcula $P_{\mathcal{E} \leftarrow \mathcal{L}} = V^{-1}$ exacta con SymPy. ¿Qué son sus columnas?

```python
censos = np.array([3522037, 3808610, 3725789])      # 1990, 2000, 2010
s = np.array([-1, 0, 1])                             # los nodos, s = (anio - 2000) / 10
coef = np.array([3808610, 101876, -184697])          # [p]_E, de la L10
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
V [p]_E = [3522037. 3808610. 3725789.]   los censos: True
[p]_E de vuelta: [3808610.  101876. -184697.]
V^-1 = [[0, 1, 0], [-1/2, 0, 1/2], [1/2, -1, 1/2]]
~~~

Una solución:

~~~python
V = np.column_stack([np.ones(3), s, s ** 2])
print("V [p]_E =", V @ coef, "  los censos:", np.array_equal(V @ coef, censos))
print("[p]_E de vuelta:", np.round(np.linalg.solve(V, censos), 6))
print("V^-1 =", sp.Matrix([[1, -1, 1], [1, 0, 0], [1, 1, 1]]).inv().tolist())
~~~

- $V[p]_{\mathcal{E}}$ da los tres censos, $[p]_{\mathcal{L}}$. La columna $j$ de $V$ son los valores
  de $1$, $s$ o $s^2$ en los tres nodos, y las coordenadas de un polinomio en la base de Lagrange son
  sus valores en los nodos (L10): esa columna es $[1]_{\mathcal{L}}$, $[s]_{\mathcal{L}}$ o
  $[s^2]_{\mathcal{L}}$.
- $V^{-1} = \frac{1}{2}\begin{pmatrix} 0 & 2 & 0 \\ -1 & 0 & 1 \\ 1 & -2 & 1 \end{pmatrix}$. Sus
  columnas son las coordenadas en $\mathcal{E}$ de $L_1 = (s^2 - s)/2$, $L_2 = 1 - s^2$ y
  $L_3 = (s^2 + s)/2$: los polinomios de Lagrange escritos con coeficientes.
</details>
<!-- #endregion -->

### Ejercicio 3: predice antes de dibujar

La matriz $\begin{pmatrix} 1 & 2 \\ 2 & 1 \end{pmatrix}$ no es una de las del catálogo de la L13. Antes
de dibujarla, calcula su matriz en la base de las rectas $y = x$ y $y = -x$,
$\{(1, 1), (-1, 1)\}$, y escribe tu predicción: ¿qué le hace a la circunferencia y a
las flechas $\mathbf{e}_1$, $\mathbf{e}_2$? Luego dibújala con `plot_transform` y comprueba.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
en la base de las diagonales: [[3.0, 0.0], [0.0, -1.0]]
S(1, 1) = [3 3]   S(-1, 1) = [ 1 -1]
~~~

Una solución:

~~~python
S = np.array([[1, 2],
              [2, 1]])
Pd = np.array([[1, -1],
               [1, 1]])                     # columnas (1, 1) y (-1, 1)
print("en la base de las diagonales:", (np.round(np.linalg.solve(Pd, S @ Pd), 12) + 0.0).tolist())
print("S(1, 1) =", S @ np.array([1, 1]), "  S(-1, 1) =", S @ np.array([-1, 1]))
plot_transform(S, titulo="(1 2; 2 1)")
plt.show()
~~~

En esa base la matriz es $\operatorname{diag}(3, -1)$: estira 3 veces a lo largo de $y = x$ y voltea
la dirección de $y = -x$ sin cambiarle el largo. La predicción: la circunferencia se vuelve una
elipse con su eje largo, de semieje 3, sobre la recta $y = x$, y semieje 1 sobre $y = -x$. Al
correr la celda, el dibujo lo confirma: la flecha azul, $(1, 2)$, y la roja, $(2, 1)$, quedan a los dos lados de la recta
$y = x$, en el orden contrario al de $\mathbf{e}_1$ y $\mathbf{e}_2$.
</details>
<!-- #endregion -->

## Resumen

- La matriz de "primero $S$, después $T$" es $AB$: la que actúa primero va a la derecha. En general
  $AB \neq BA$: $FR$ es la reflexión sobre $y = -x$ y $RF$, la reflexión sobre $y = x$. En una nube
  con una observación por fila, `Z @ R.T @ F.T` es `Z @ (F @ R).T`.
- La inversa de una composición deshace en el orden inverso: `inv(F @ R)` es `inv(R) @ inv(F)`. Una
  proyección sobre una recta no tiene inversa; con decimales, `inv` no siempre lo avisa, y el rango lo decide.
- Las coordenadas se resuelven: `np.linalg.solve(PB, x)` da $[\mathbf{x}]_{\mathcal{B}}$,
  `np.linalg.solve(PC, PB)` da $P_{\mathcal{C} \leftarrow \mathcal{B}}$ y
  `np.linalg.solve(P, A @ P)` da $[T]_{\mathcal{B}}$. Para una nube, `np.linalg.solve(P, Z.T).T`.
- En una base adecuada la matriz es diagonal: $\begin{pmatrix} 2 & 1 \\ 0 & 3 \end{pmatrix}$ es
  $\operatorname{diag}(2, 3)$ en $\{(1, 0), (1, 1)\}$, y una reflexión o una proyección se arman
  desde una recta y su perpendicular.
- Cambiar de base cambia las coordenadas, no los vectores: las predicciones de la recta y los rangos
  quedan; los pesos y el aspecto de la matriz cambian. Los vecinos más cercanos calculados con las
  coordenadas quedan en $\mathcal{U}$ (0 de 342 cambian) y no en la base de unidades (237).
- Una matriz que estira, encoge o voltea el plano según la dirección es lo que sigue: la L15 mide
  cuánto cambia el área.
