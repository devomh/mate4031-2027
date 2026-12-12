---
title: "Lab: Bases ortonormales, matrices ortogonales y proyección sobre un vector"
unit: "V"
lesson: 17
type: lab
tags: [proyección sobre un vector, conjunto ortogonal, base ortonormal, matriz ortogonal, coordenadas, varianza total, numpy, pandas, matplotlib, pinguinos]
difficulty: intermediate
duration: "90 mins"
---

# Lab: Bases ortonormales, matrices ortogonales y proyección sobre un vector

**Meta:** proyectar un vector sobre otro y calcular coordenadas en una base ortogonal con productos punto,
sin resolver un sistema; decidir con $Q^TQ$ si las columnas de una matriz son ortonormales, y resolver
$Q\mathbf{x} = \mathbf{b}$ con la transpuesta; y ver con los pingüinos que una media es el coeficiente de
una proyección y que una base ortonormal conserva los vecinos y la varianza total de una nube. Acompaña a
la página de conceptos
[Bases ortonormales, matrices ortogonales y proyección sobre un vector](l17_concept_bases_ortonormales.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u05_ortogonalidad/l17_lab_bases_ortonormales.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy, pandas y Matplotlib. La celda carga los pingüinos
de Palmer (Gorman, Williams y Fraser, 2014; licencia CC0), la misma copia de la Unidad I. Se queda con los
que tienen las cuatro medidas (largo y profundidad del pico, aleta y masa, en ese orden) y las
estandariza, como en la L04. Ejecútala cada vez que abras el laboratorio.

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUTA = Path("../u01_vectores/data/penguins.csv")
URL = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u01_vectores/data/penguins.csv"
pinguinos = pd.read_csv(RUTA if RUTA.exists() else URL)
VARIABLES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
completos = pinguinos.dropna(subset=VARIABLES).reset_index(drop=True)
medidas = completos[VARIABLES].to_numpy()
Z = (medidas - medidas.mean(axis=0)) / medidas.std(axis=0, ddof=1)   # estandarizadas (L04)
n = len(Z)
print("pinguinos:", n, "  Z:", Z.shape)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos: 342   Z: (342, 4)
~~~
</details>

$Z$ es una tabla de $342 \times 4$: una fila por pingüino y una columna por medida. Cada fila es un punto de
$\mathbb{R}^4$ y cada columna, un vector de $\mathbb{R}^{342}$. El Paso 4 cambia de base las filas.
<!-- #endregion -->

La función `plot_transform(A)`, de la L13, dibuja en gris el cuadrado y la circunferencia unitarios y en
color sus imágenes por una matriz de $2 \times 2$, con las flechas $A\mathbf{e}_1$ (azul) y
$A\mathbf{e}_2$ (roja). La usa el Paso 2. Esta celda solo la define: no imprime nada.

```python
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
```

## Paso 1: proyecciones y coordenadas

La proyección de $\mathbf{v}$ sobre $\mathbf{u} \neq \mathbf{0}$ es $\operatorname{proj}_{\mathbf{u}}(\mathbf{v}) =
\frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|^2}\,\mathbf{u}$. La función `proyeccion(u, v)` escribe esa
fórmula con los argumentos en el orden de la notación: primero el vector sobre el que se proyecta. La
celda proyecta $\mathbf{v} = (5, 5)$ sobre $\mathbf{u} = (2, 1)$, calcula el resto
$\mathbf{v} - \operatorname{proj}_{\mathbf{u}}(\mathbf{v})$ y su producto con $\mathbf{u}$, y repite la proyección con
$(4, 2)$, otro vector de la misma recta.

```python
def proyeccion(u, v):
    """La proyeccion de v sobre u (u no es el vector cero)."""
    return (u @ v) / (u @ u) * u


u = np.array([2, 1])
v = np.array([5, 5])
p = proyeccion(u, v)
resto = v - p
print("proyeccion sobre (2, 1):", p)
print("resto:", resto, "  u . resto:", u @ resto)
print("proyeccion sobre (4, 2):", proyeccion(np.array([4, 2]), v))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
proyeccion sobre (2, 1): [6. 3.]
resto: [-1.  2.]   u . resto: 0.0
proyeccion sobre (4, 2): [6. 3.]
~~~
</details>

El coeficiente es $15/5 = 3$ y la proyección, $3(2, 1) = (6, 3)$. El resto, $(-1, 2)$, es perpendicular a
$\mathbf{u}$. Con $(4, 2)$ el coeficiente cambia a $3/2$, pero la proyección es la misma: depende de la
recta y no del vector que se use para describirla.
<!-- #endregion -->

Si los vectores de una base son perpendiculares de dos en dos, cada coordenada de $\mathbf{x}$ es el
coeficiente de una proyección, $c_i = \frac{\mathbf{x} \cdot \mathbf{u}_i}{\mathbf{u}_i \cdot
\mathbf{u}_i}$. Con los vectores en las columnas de $U$, `U.T @ x` da todos los numeradores a la vez, y la
diagonal de `U.T @ U`, todos los denominadores. La función `coordenadas` divide unos entre otros. La
base es $\mathbf{u}_1 = (1, 1, 1)$, $\mathbf{u}_2 = (1, 0, -1)$, $\mathbf{u}_3 = (1, -2, 1)$, y el vector,
$\mathbf{x} = (6, 1, 2)$.

```python
def coordenadas(U, x):
    """x . u_i / u_i . u_i para cada columna u_i de U. Solo si son ortogonales."""
    return (U.T @ x) / np.diag(U.T @ U)

U = np.array([[1, 1, 1],
              [1, 0, -2],
              [1, -1, 1]])          # u1, u2, u3 por columnas
x = np.array([6, 1, 2])
print(U.T @ U)
print("coordenadas:", coordenadas(U, x))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[3 0 0]
 [0 2 0]
 [0 0 6]]
coordenadas: [3. 2. 1.]
~~~
</details>

Los ceros fuera de la diagonal de $U^TU$ dicen que los tres vectores son perpendiculares de dos en dos, así
que los cocientes son las coordenadas. La diagonal, $3, 2, 6$, trae las longitudes al cuadrado: ninguno de los
tres es unitario, y por eso hay que dividir.
<!-- #endregion -->

Dos comprobaciones: reconstruir $\mathbf{x}$ con `U @ c`, y resolver el sistema $U\mathbf{c} = \mathbf{x}$,
que es como se calculaban las coordenadas en la L14.

```python
c = coordenadas(U, x)
print("U @ c =", U @ c, "  x =", x)
print("con np.linalg.solve:", np.round(np.linalg.solve(U, x), 10))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
U @ c = [6. 1. 2.]   x = [6 1 2]
con np.linalg.solve: [3. 2. 1.]
~~~
</details>

$3\mathbf{u}_1 + 2\mathbf{u}_2 + \mathbf{u}_3 = (6, 1, 2)$, y el sistema da los mismos tres números. Cada
cociente usa $\mathbf{x}$ y su propio vector $\mathbf{u}_i$; el sistema usa los tres vectores a la vez.
<!-- #endregion -->

**Completa:** la matriz $V$ tiene por columnas $\mathbf{v}_1 = (1, 1, 1, 1)$, $\mathbf{v}_2 = (3, -1, -1,
-1)$, $\mathbf{v}_3 = (0, 2, -1, -1)$ y $\mathbf{v}_4 = (0, 0, 1, -1)$, y el vector es $\mathbf{x} = (5,
-1, 5, -1)$. Imprime $V^TV$ y di qué significan sus ceros y su diagonal; calcula las coordenadas de
$\mathbf{x}$ con `coordenadas`, y comprueba que reconstruyen $\mathbf{x}$. Quita los `#` y completa.

```python
# V = np.array([[1, 3, 0, 0],
#               [1, -1, 2, 0],
#               [1, -1, -1, 1],
#               [1, -1, -1, -1]])     # v1, v2, v3, v4 por columnas
# x = np.array([5, -1, 5, -1])
# print(____)                         # todos los productos v_i . v_j
# c = ____
# print("coordenadas:", c)
# print("V @ c =", ____)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[ 4  0  0  0]
 [ 0 12  0  0]
 [ 0  0  6  0]
 [ 0  0  0  2]]
coordenadas: [ 2.  1. -1.  3.]
V @ c = [ 5. -1.  5. -1.]
~~~

Una solución:

~~~python
V = np.array([[1, 3, 0, 0],
              [1, -1, 2, 0],
              [1, -1, -1, 1],
              [1, -1, -1, -1]])     # v1, v2, v3, v4 por columnas
x = np.array([5, -1, 5, -1])
print(V.T @ V)                      # todos los productos v_i . v_j
c = coordenadas(V, x)
print("coordenadas:", c)
print("V @ c =", V @ c)
~~~

Los ceros son los productos de dos columnas distintas: las cuatro son perpendiculares de dos en dos, y
$V$ tiene columnas ortogonales. La diagonal, $4, 12, 6, 2$, son las longitudes al cuadrado: las columnas no son
unitarias, así que el conjunto es ortogonal y no ortonormal. Las coordenadas son $(2, 1, -1, 3)$, y $2\mathbf{v}_1 +
\mathbf{v}_2 - \mathbf{v}_3 + 3\mathbf{v}_4 = (5, -1, 5, -1)$.
</details>
<!-- #endregion -->

## Paso 2: matrices ortogonales

La entrada $(i, j)$ de $M^TM$ es el producto de las columnas $i$ y $j$ de $M$. Las columnas son
ortonormales cuando esa tabla es la identidad: ceros fuera de la diagonal (perpendiculares) y unos en ella
(unitarias). La función `columnas_ortonormales` hace esa comparación con `np.allclose`, porque los tercios
se redondean. La identidad lleva el tamaño del número de columnas, `M.shape[1]`. La celda la prueba con

$$Q = \frac{1}{3}\begin{pmatrix} 2 & -2 & 1 \\ 1 & 2 & 2 \\ 2 & 1 & -2 \end{pmatrix}$$

y con $K$, sus dos primeras columnas; mira también $MM^T$; y resuelve $Q\mathbf{x} = \mathbf{b}$ con
$\mathbf{b} = (3, 6, 0)$ multiplicando por $Q^T$.

```python
def columnas_ortonormales(M):
    return np.allclose(M.T @ M, np.eye(M.shape[1]))

Q = np.array([[2, -2, 1],
              [1, 2, 2],
              [2, 1, -2]]) / 3
K = Q[:, :2]                        # las dos primeras columnas
for nombre, M in [("Q", Q), ("K", K)]:
    print(nombre, M.shape, " M^T M = I:", columnas_ortonormales(M),
          " M M^T = I:", np.allclose(M @ M.T, np.eye(len(M))))
b = np.array([3, 6, 0])
print("solucion de Qx = b:", np.round(Q.T @ b, 10))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Q (3, 3)  M^T M = I: True  M M^T = I: True
K (3, 2)  M^T M = I: True  M M^T = I: False
solucion de Qx = b: [4. 2. 5.]
~~~
</details>

Las dos matrices tienen columnas ortonormales, pero solo $Q$ es una matriz ortogonal, porque es cuadrada:
$Q^T$ es su inversa por los dos lados. Con $K$, de $3 \times 2$, $K^TK = I$ y $KK^T \neq I$; qué hace
$KK^T$ lo adelanta **Para leer después**, en la página de conceptos, y lo estudia la L18. Como $Q^{-1} = Q^T$, la solución de $Q\mathbf{x} = \mathbf{b}$ es
$Q^T\mathbf{b} = (4, 2, 5)$: un producto, sin eliminación.
<!-- #endregion -->

Una matriz ortogonal conserva las longitudes, así que $\mathbf{x}$ y $Q\mathbf{x} = \mathbf{b}$ deben medir
lo mismo. La celda lo comprueba, compara $Q^T$ con la inversa que calcula `np.linalg.inv` (L08) y calcula
$\lvert \det Q \rvert$ (L15).

```python
x = Q.T @ b
print("longitud de b:", round(np.linalg.norm(b), 4), "  longitud de x:", round(np.linalg.norm(x), 4))
print("la inversa es la transpuesta:", np.allclose(np.linalg.inv(Q), Q.T))
print("|det Q| =", round(abs(np.linalg.det(Q)), 10))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
longitud de b: 6.7082   longitud de x: 6.7082
la inversa es la transpuesta: True
|det Q| = 1.0
~~~
</details>

Las dos longitudes son $\sqrt{45} \approx 6.7082$. El determinante sale de la regla del producto (L15):
$(\det Q)^2 = \det(Q^T) \det(Q) = \det(Q^TQ) = \det I = 1$, así que $\det Q$ es $1$ o $-1$.
<!-- #endregion -->

En el plano se ve qué quiere decir conservar longitudes. La celda dibuja tres matrices,

$$R = \frac{1}{5}\begin{pmatrix} 3 & -4 \\ 4 & 3 \end{pmatrix}, \qquad
F = \frac{1}{5}\begin{pmatrix} 3 & 4 \\ 4 & -3 \end{pmatrix}, \qquad
C = \begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix},$$

con los mismos límites, y escribe en cada título lo que dice `columnas_ortonormales`. Antes de ejecutarla,
decide con las columnas cuáles son ortogonales.

```python
R = np.array([[3, -4], [4, 3]]) / 5
F = np.array([[3, 4], [4, -3]]) / 5
C = np.array([[1, 1], [0, 1]])
fig, ejes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
for ax, (nombre, M) in zip(ejes, [("R", R), ("F", F), ("C", C)]):
    plot_transform(M, ax=ax, titulo=f"{nombre}: columnas ortonormales: {columnas_ortonormales(M)}")
    ax.set_xlim(-2, 3)      # los mismos limites en los tres dibujos
    ax.set_ylim(-2, 3)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
plt.show()
```

<!-- #region -->
Con $R$ y con $F$ la circunferencia unitaria cae sobre sí misma (en el dibujo, la anaranjada cubre a la gris) y el
cuadrado sigue siendo un cuadrado del mismo tamaño. $R$ lo gira: la flecha roja queda a $90^\circ$ de la azul en
sentido contrario a las manecillas del reloj, como $\mathbf{e}_2$ de $\mathbf{e}_1$. $F$ lo refleja: la flecha roja queda del otro lado. Con $C$, la
cizalla, la circunferencia se vuelve una elipse y el cuadrado, un paralelogramo: sus columnas, $(1, 0)$ y
$(1, 1)$, no son perpendiculares, y la segunda no es unitaria. Como $\det C = 1$, un determinante de valor
absoluto $1$ no basta para que una matriz sea ortogonal.
<!-- #endregion -->

**Completa:** ¿es ortogonal la matriz

$$P = \frac{1}{9}\begin{pmatrix} 1 & 8 & -4 \\ 4 & -4 & -7 \\ 8 & 1 & 4 \end{pmatrix}?$$

Con $\mathbf{b} = (9, 9, 0)$, resuelve $P\mathbf{x} = \mathbf{b}$ con un solo producto, comprueba
$P\mathbf{x}$ y compara las longitudes de $\mathbf{b}$ y de $\mathbf{x}$. El `+ 0.0` cambia un `-0.0` del redondeo
por `0.0`, como en la L08. Quita los `#` y completa.

```python
# P = np.array([[1, 8, -4],
#               [4, -4, -7],
#               [8, 1, 4]]) / 9
# b = np.array([9, 9, 0])
# print("forma:", P.shape, "  P^T P = I:", ____)
# x = ____                            # un solo producto
# print("x =", np.round(x, 10), "  P x =", np.round(____, 10) + 0.0)
# print("longitud de b:", round(np.linalg.norm(b), 4), "  longitud de x:", round(____, 4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
forma: (3, 3)   P^T P = I: True
x = [  5.   4. -11.]   P x = [9. 9. 0.]
longitud de b: 12.7279   longitud de x: 12.7279
~~~

Una solución:

~~~python
P = np.array([[1, 8, -4],
              [4, -4, -7],
              [8, 1, 4]]) / 9
b = np.array([9, 9, 0])
print("forma:", P.shape, "  P^T P = I:", columnas_ortonormales(P))
x = P.T @ b                         # un solo producto
print("x =", np.round(x, 10), "  P x =", np.round(P @ x, 10) + 0.0)
print("longitud de b:", round(np.linalg.norm(b), 4), "  longitud de x:", round(np.linalg.norm(x), 4))
~~~

Sí: es cuadrada y $P^TP = I$. Entonces $P^{-1} = P^T$ y la solución es $\mathbf{x} = P^T\mathbf{b} = (5, 4,
-11)$. Las dos longitudes son $\sqrt{162} \approx 12.7279$, como tiene que ser: $P$ conserva las longitudes, y
$\mathbf{b} = P\mathbf{x}$.
</details>
<!-- #endregion -->

## Paso 3: las medias son coeficientes

La proyección de una variable $\mathbf{x}$ sobre el vector $\mathbf{1}$ tiene coeficiente
$\frac{\mathbf{1} \cdot \mathbf{x}}{\mathbf{1} \cdot \mathbf{1}} = \frac{x_1 + \cdots + x_n}{n} =
\bar{x}$. Una columna indicadora de especie tiene unos en los pingüinos de esa especie y ceros en los
demás, así que el cociente suma las masas de la especie y divide entre cuántos son. Las tres indicadoras son
perpendiculares (L16), y `coordenadas` da los tres cocientes de una vez. ¿Qué tres números esperas?

```python
masa = completos["body_mass_g"].to_numpy()
S = pd.get_dummies(completos["species"]).astype(float).to_numpy()   # Adelie, Chinstrap, Gentoo
print("sobre el vector 1:", round(masa.sum() / n, 1))
print("sobre cada especie:", coordenadas(S, masa).round(1))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
sobre el vector 1: 4201.8
sobre cada especie: [3700.7 3733.1 5076. ]
~~~
</details>

Sobre $\mathbf{1}$, el coeficiente es la masa media de los 342 pingüinos, $4201.8$ g. Sobre las
indicadoras, son las masas medias de Adelie, Chinstrap y Gentoo: $3700.7$, $3733.1$ y $5076.0$ g.
<!-- #endregion -->

Para comprobarlo, las mismas tres medias por el camino de pandas, con `groupby`:

```python
print(completos.groupby("species")["body_mass_g"].mean().round(1))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
species
Adelie       3700.7
Chinstrap    3733.1
Gentoo       5076.0
Name: body_mass_g, dtype: float64
~~~
</details>

Son los mismos tres números: aquí, `groupby` con `mean` y los tres cocientes calculan lo mismo.
<!-- #endregion -->

**Completa:** sea $\mathbf{l}$ el largo del pico en mm, y $\mathbf{p} = 400\,\mathbf{1} + 90\,\mathbf{l}$ una
predicción de la masa en gramos (los pesos 400 y 90 se eligieron a mano; la L20 los ajusta). Calcula los
cocientes de $\mathbf{p}$ (a) sobre $\mathbf{1}$ y $\mathbf{l}_c = \mathbf{l} - \bar{l}\,\mathbf{1}$, y (b) sobre
$\mathbf{1}$ y $\mathbf{l}$. ¿Con cuál de las dos parejas reconstruyen los cocientes a $\mathbf{p}$, y por qué?
¿Qué significa el cociente sobre $\mathbf{1}$? Quita los `#` y completa.

```python
# largo = completos["bill_length_mm"].to_numpy()
# largo_c = largo - largo.mean()
# unos = np.ones(n)
# p = 400 + 90 * largo                # las predicciones, en gramos
# print("prediccion del primer pinguino:", round(p[0], 1))
# for nombre, otra in [("(a) 1 y l_c", largo_c), ("(b) 1 y l", largo)]:
#     M = np.column_stack([unos, otra])
#     c = ____                        # los dos cocientes
#     hecho = ____                    # la combinacion con esos cocientes
#     print(nombre, " cocientes:", c.round(2))
#     print("   reconstruye p:", np.allclose(hecho, p), "  primer pinguino:", round(hecho[0], 1))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
prediccion del primer pinguino: 3919.0
(a) 1 y l_c  cocientes: [4352.97   90.  ]
   reconstruye p: True   primer pinguino: 3919.0
(b) 1 y l  cocientes: [4352.97   98.97]
   reconstruye p: False   primer pinguino: 8222.7
~~~

Una solución:

~~~python
largo = completos["bill_length_mm"].to_numpy()
largo_c = largo - largo.mean()
unos = np.ones(n)
p = 400 + 90 * largo                # las predicciones, en gramos
print("prediccion del primer pinguino:", round(p[0], 1))
for nombre, otra in [("(a) 1 y l_c", largo_c), ("(b) 1 y l", largo)]:
    M = np.column_stack([unos, otra])
    c = coordenadas(M, p)           # los dos cocientes
    hecho = M @ c                   # la combinacion con esos cocientes
    print(nombre, " cocientes:", c.round(2))
    print("   reconstruye p:", np.allclose(hecho, p), "  primer pinguino:", round(hecho[0], 1))
~~~

La pareja (a) reconstruye $\mathbf{p}$, porque $\mathbf{1} \perp \mathbf{l}_c$: las componentes de
$\mathbf{l}_c$ suman $0$ (L04). Sus cocientes son las coordenadas, $\mathbf{p} = 4352.97\,\mathbf{1} +
90.00\,\mathbf{l}_c$. El de $\mathbf{1}$ es la predicción media, en gramos, y también la predicción para un
pico de largo medio, donde $\mathbf{l}_c$ vale $0$.

La pareja (b) no: $\mathbf{1}$ y $\mathbf{l}$ no son perpendiculares, porque $\mathbf{1} \cdot \mathbf{l}$ es
la suma de los largos, que no es $0$. Las coordenadas de $\mathbf{p}$ en esa pareja son $400$ y $90$, y los cocientes,
$4352.97$ y $98.97$, son otros números. Con ellos, al primer pingüino le tocan $8222.7$ g en vez de
$3919.0$ g.
</details>
<!-- #endregion -->

## Paso 4: la nube de cuatro medidas

Cada fila de $Z$ es un pingüino en $\mathbb{R}^4$. La celda calcula las coordenadas de los 342 en tres bases:

- $Q_G$: cuatro vectores perpendiculares y unitarios. El primero va en la dirección de $(1, -1, 1, 1)$,
  pico largo y poco profundo, aleta larga y mucha masa: lo llamamos *el tamaño*.
- $G$: los mismos cuatro vectores sin normalizar, perpendiculares y de longitudes $2, \sqrt 2, \sqrt 2, 2$.
- $B$: el primer vector de $Q_G$ con $\mathbf{e}_2, \mathbf{e}_3, \mathbf{e}_4$, unitarios y no perpendiculares.

Las coordenadas salen con `np.linalg.solve(P, Z.T).T`, como en la L14, que sirve para cualquier base. Con
cada tabla de coordenadas se mide si las distancias son las de $Z$: cuántos pingüinos cambian de vecinos
más cercanos, con `vecinos` (L13), y cuánto vale la **varianza total**, la suma de las varianzas de las
columnas. La de $Z$ es $4$, una por cada medida estandarizada. Antes de ejecutar, decide qué bases
conservan las dos cosas.

```python
G = np.array([[1, 1, 0, 1],
              [-1, 1, 0, -1],
              [1, 0, 1, -1],
              [1, 0, -1, -1]])                       # perpendiculares, de longitudes distintas
QG = G / np.linalg.norm(G, axis=0)                   # normalizadas: base ortonormal
B = np.column_stack([QG[:, 0], np.eye(4)[:, 1:]])    # unitarias, no perpendiculares

def vecinos(M):
    """Para cada fila de M, la lista de sus vecinos mas cercanos (varios si empatan)."""
    resultado = []
    for i in range(len(M)):
        d = np.round(np.linalg.norm(M - M[i], axis=1), 9)   # 9 decimales: un empate sigue siendo empate
        d[i] = np.inf                                       # nadie es su propio vecino
        menor = d.min()
        resultado.append([j for j in range(len(M)) if d[j] == menor])
    return resultado

originales = vecinos(Z)
for nombre, P in [("QG", QG), ("G", G), ("B", B)]:
    C = np.linalg.solve(P, Z.T).T                    # una fila de coordenadas por pinguino
    cambian = sum([a != b for a, b in zip(originales, vecinos(C))])
    print(f"{nombre:2}  cambian de vecinos: {cambian:3}   varianza total: {C.var(axis=0, ddof=1).sum():.4f}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
QG  cambian de vecinos:   0   varianza total: 4.0000
G   cambian de vecinos:  77   varianza total: 1.2234
B   cambian de vecinos: 172   varianza total: 7.0273
~~~
</details>

Con $Q_G$ ningún pingüino cambia de vecinos y la varianza total sigue siendo $4$. A $G$ le falta la segunda
condición: cada coordenada es la de $Q_G$ dividida entre la longitud de su vector. Cambian de vecinos 77
pingüinos y la varianza total baja a $1.2234$. A $B$ le falta la primera: cambian 172 de los 342 y la varianza total sube a
$7.0273$. En $G$ y en $B$ las distancias calculadas con las coordenadas no son las de $Z$.
<!-- #endregion -->

Con $Q_G$ no hace falta resolver: la fila de coordenadas de un pingüino $\mathbf{z}$ es
$(Q_G^T\mathbf{z})^T = \mathbf{z}^TQ_G$, y las de todos, `Z @ QG`. La celda calcula la varianza de cada
columna de coordenadas y qué parte del total lleva.

```python
C = Z @ QG                          # cada fila por Q: la transpuesta en lugar de resolver
varianzas = C.var(axis=0, ddof=1)
print("varianzas:", varianzas.round(4), "  suma:", round(varianzas.sum(), 4))
print("parte de cada una:", (varianzas / varianzas.sum()).round(4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
varianzas: [2.7067 0.7649 0.1288 0.3996]   suma: 4.0
parte de cada una: [0.6767 0.1912 0.0322 0.0999]
~~~
</details>

El total es el mismo, $4$, pero repartido de otro modo. En $Z$ cada medida lleva $1$, la cuarta parte. En
$Q_G$, la coordenada del tamaño lleva $2.7067$, el $67.7\%$, y la tercera, aleta contra masa, $0.1288$: al
estandarizar, los pingüinos tienen la aleta y la masa parecidas, y su diferencia varía poco.
<!-- #endregion -->

La figura dibuja cada pingüino con sus dos primeras coordenadas en $Q_G$, con un color por especie y la
misma escala en los dos ejes.

```python
fig, ax = plt.subplots(figsize=(8, 6.4))
for especie, color in [("Adelie", "tab:blue"), ("Chinstrap", "tab:orange"), ("Gentoo", "tab:green")]:
    filas = (completos["species"] == especie).to_numpy()
    ax.scatter(C[filas, 0], C[filas, 1], s=14, color=color, alpha=0.7, label=especie)
ax.set_xlim(-4, 4)
ax.set_ylim(-3, 3)
ax.set_aspect("equal")
ax.set_xlabel("coordenada 1 en QG (sin unidades)")
ax.set_ylabel("coordenada 2 en QG (sin unidades)")
ax.set_title("Los 342 pinguinos en la base QG")
ax.legend(loc="upper left")
plt.show()
```

<!-- #region -->
Los Gentoo quedan aparte a la derecha, a lo largo de la primera coordenada: todos pasan de $0.8$, y
ningún Adelie ni Chinstrap llega a $0.6$. La segunda coordenada es $(z_1 + z_2)/\sqrt{2}$, con $z_1$ el largo y
$z_2$ la profundidad del pico, estandarizados: junta las dos medidas del pico. Los Adelie y los Chinstrap comparten un tramo de la
primera coordenada; en la segunda, los Chinstrap quedan en promedio más arriba que los Adelie.
<!-- #endregion -->

**Completa:** (a) calcula la distancia entre los dos primeros pingüinos con las filas de $Z$, con las de `C`
(las coordenadas en $Q_G$) y con las de sus coordenadas en $G$. ¿Cuáles coinciden, y por qué? (b) ¿Qué por
ciento de la varianza total llevan juntas las dos primeras coordenadas de $Q_G$? (c) ¿Por qué dos de las
medidas originales, estandarizadas, llevarían exactamente el $50\%$? Quita los `#` y completa.

```python
# CG = ____                           # las coordenadas de los pinguinos en G
# for nombre, T in [("Z", Z), ("QG", C), ("G", CG)]:
#     print(nombre, " distancia:", round(____, 4))
# dos = ____                          # la parte de las dos primeras
# print("dos primeras coordenadas de QG:", round(100 * dos, 1), "%")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Z  distancia: 0.7543
QG  distancia: 0.7543
G  distancia: 0.4425
dos primeras coordenadas de QG: 86.8 %
~~~

Una solución:

~~~python
CG = np.linalg.solve(G, Z.T).T      # las coordenadas de los pinguinos en G
for nombre, T in [("Z", Z), ("QG", C), ("G", CG)]:
    print(nombre, " distancia:", round(np.linalg.norm(T[0] - T[1]), 4))
dos = varianzas[:2].sum() / varianzas.sum()   # la parte de las dos primeras
print("dos primeras coordenadas de QG:", round(100 * dos, 1), "%")
~~~

**(a)** Coinciden la de $Z$ y la de $Q_G$, $0.7543$, porque $Q_G$ es ortonormal. La de $G$, $0.4425$, no es la
verdadera: los vectores de $G$ son perpendiculares, pero no unitarios.

**(b)** Las dos primeras coordenadas de
$Q_G$ llevan el $86.8\%$.

**(c)** Cada medida estandarizada tiene varianza $1$, y el total es $4$: dos llevan
$2/4$, el $50\%$, sean las que sean.
</details>
<!-- #endregion -->

## Tu turno

### Ejercicio 1: ocho horas en tres números

Las visitas a una página web en ocho horas seguidas, en miles (datos inventados), son $\mathbf{x} = (20, 18,
20, 10, 18, 20, 29, 25)$. Esta base de $\mathbb{R}^8$ es ortogonal; cada vector, salvo el primero, compara unas
horas con otras:

- $\mathbf{h}_1 = (1, 1, 1, 1, 1, 1, 1, 1)$
- $\mathbf{h}_2 = (1, 1, 1, 1, -1, -1, -1, -1)$
- $\mathbf{h}_3 = (1, 1, -1, -1, 0, 0, 0, 0)$
- $\mathbf{h}_4 = (0, 0, 0, 0, 1, 1, -1, -1)$
- $\mathbf{h}_5 = (1, -1, 0, 0, 0, 0, 0, 0)$
- $\mathbf{h}_6 = (0, 0, 1, -1, 0, 0, 0, 0)$
- $\mathbf{h}_7 = (0, 0, 0, 0, 1, -1, 0, 0)$
- $\mathbf{h}_8 = (0, 0, 0, 0, 0, 0, 1, -1)$

Hay que guardar el día con tres números en vez de ocho.

1. Calcula las coordenadas de $\mathbf{x}$ en $H$, la matriz con esas columnas, y en $H$ normalizada.
2. Con cada una de las dos listas, conserva las tres coordenadas más grandes en valor absoluto y deja las
   otras cinco en $0$. Reconstruye $\hat{\mathbf{x}}$ con esa base y mide el error
   $\|\mathbf{x} - \hat{\mathbf{x}}\|^2$.
3. ¿Cuál de las dos listas debe decidir qué se conserva? ¿Cómo se lee el error en ella, sin reconstruir?

**Pista:** `np.argsort(-np.abs(c))[:3]` da las posiciones de las tres más grandes en valor absoluto, contadas desde 0;
empieza con `np.zeros(8)` y copia ahí esas tres.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
en H: [20. -3.  2. -4.  1.  5. -1.  2.]
en H normalizada: [56.569 -8.485  4.    -8.     1.414  7.071 -1.414  2.828]
H  quedan: [1, 4, 6]   error: 100.0
H normalizada  quedan: [1, 2, 4]   error: 78.0
cuadrados de las cinco que quedan fuera: 78.0
~~~

Una solución:

~~~python
H = np.array([[1, 1, 1, 1, 1, 1, 1, 1],
              [1, 1, 1, 1, -1, -1, -1, -1],
              [1, 1, -1, -1, 0, 0, 0, 0],
              [0, 0, 0, 0, 1, 1, -1, -1],
              [1, -1, 0, 0, 0, 0, 0, 0],
              [0, 0, 1, -1, 0, 0, 0, 0],
              [0, 0, 0, 0, 1, -1, 0, 0],
              [0, 0, 0, 0, 0, 0, 1, -1]]).T     # h1, ..., h8 por columnas
x = np.array([20, 18, 20, 10, 18, 20, 29, 25])
HQ = H / np.linalg.norm(H, axis=0)
c = coordenadas(H, x)
cq = HQ.T @ x
print("en H:", c)
print("en H normalizada:", cq.round(3))
for nombre, M, lista in [("H", H, c), ("H normalizada", HQ, cq)]:
    quedan = np.argsort(-np.abs(lista))[:3]
    recorte = np.zeros(8)
    recorte[quedan] = lista[quedan]
    resto = x - M @ recorte
    print(nombre, " quedan:", sorted((quedan + 1).tolist()), "  error:", round(resto @ resto, 4))
print("cuadrados de las cinco que quedan fuera:", round(cq @ cq - recorte @ recorte, 4))
~~~

En $H$ las coordenadas son $(20, -3, 2, -4, 1, 5, -1, 2)$ y las tres más grandes en valor
absoluto son las $1, 4, 6$, con error $100$. Normalizada, la lista es $56.569, -8.485, 4.000, -8.000, 1.414, 7.071, -1.414, 2.828$, y las tres
más grandes en valor absoluto son las $1, 2, 4$, con error $78$.

Decide la lista normalizada. En ella cada coordenada es, salvo el signo, la longitud de su parte de
$\mathbf{x}$, y por eso se pueden comparar; en $H$ el número depende también de la longitud del vector. La
coordenada $5$ de $\mathbf{h}_6$ parece más grande que la $-3$ de $\mathbf{h}_2$, pero $\mathbf{h}_6$ compara
dos horas y mide $\sqrt 2$, y $\mathbf{h}_2$ compara las ocho y mide $\sqrt 8$: sus partes miden $7.071$ y
$8.485$.

Como la base normalizada es ortonormal, $\|\mathbf{x} - \hat{\mathbf{x}}\|^2$ es la suma de los cuadrados de
las cinco coordenadas que se dejan fuera. Aquí, $4^2 + 1.414^2 + 7.071^2 + 1.414^2 + 2.828^2 = 16 + 2 + 50 + 2 + 8
= 78$.
</details>
<!-- #endregion -->

### Ejercicio 2: polinomios ortogonales

En $\mathbb{P}_3$, el producto interno de evaluación en $t = -2, -1, 0, 1, 2$ es el producto punto de los
valores en esos cinco puntos (L16). Sea $V$ la matriz de $5 \times 4$ con los valores de $1$, $t$, $t^2 - 2$ y
$5t^3 - 17t$ en sus columnas.

1. ¿Son ortogonales esos cuatro polinomios para ese producto interno? ¿Son ortonormales?
2. Calcula las coordenadas de $p(t) = 2t^3 - t^2 + 4$ en esa base a partir de sus cinco valores.
3. Normaliza las columnas de $V$ y llama $Q$ a la matriz que resulta. Calcula $Q^TQ$ y $QQ^T$. ¿Es $Q$ una
   matriz ortogonal?

**Pista:** con `t = np.array([-2, -1, 0, 1, 2])`, la columna de $t^2 - 2$ es `t**2 - 2`.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[  5.   0.   0.   0.]
 [  0.  10.   0.   0.]
 [  0.   0.  14.   0.]
 [  0.   0.   0. 360.]]
valores de p: [-16   1   4   5  16]
coordenadas de p: [ 2.   6.8 -1.   0.4]
forma de Q: (5, 4)   Q^T Q = I: True   Q Q^T = I: False
~~~

Una solución:

~~~python
t = np.array([-2, -1, 0, 1, 2])
V = np.column_stack([np.ones(5), t, t**2 - 2, 5 * t**3 - 17 * t])
print(V.T @ V)
valores = 2 * t**3 - t**2 + 4
print("valores de p:", valores)
print("coordenadas de p:", coordenadas(V, valores).round(4))
Q = V / np.linalg.norm(V, axis=0)
print("forma de Q:", Q.shape, "  Q^T Q = I:", columnas_ortonormales(Q),
      "  Q Q^T = I:", np.allclose(Q @ Q.T, np.eye(5)))
~~~

1. $V^TV$ tiene en la entrada $(i, j)$ el producto $\langle \cdot, \cdot \rangle$ de los polinomios $i$ y $j$.
   Fuera de la diagonal hay ceros: son ortogonales. En la diagonal están $5, 10, 14, 360$, las longitudes al
   cuadrado, y ninguna es $1$: no son ortonormales.
2. Los valores de $p$ son $(-16, 1, 4, 5, 16)$ y las coordenadas, $(2, 34/5, -1, 2/5)$. En efecto, $2 +
   \frac{34}{5}t - (t^2 - 2) + \frac{2}{5}(5t^3 - 17t) = 2t^3 - t^2 + 4$.
3. $Q^TQ = I$ y $QQ^T \neq I$. $Q$ tiene columnas ortonormales, pero no es una matriz ortogonal: es
   de $5 \times 4$, y una matriz ortogonal es cuadrada.
</details>
<!-- #endregion -->

### Ejercicio 3: una rotación redondeada

Un programa gira puntos con la matriz $R$ de la rotación de $30^\circ$, redondeada a dos decimales con
`np.round(..., 2)`. La aplica 120 veces seguidas al punto $(3, 1)$: diez vueltas completas.

1. Antes de calcular, escribe en un comentario dónde debería terminar el punto y a qué distancia del origen.
2. Calcula $R^TR$ con la $R$ redondeada. ¿Cuál de las dos condiciones falla, perpendiculares o unitarios?
3. Calcula la longitud del vector que va del origen al punto, dividida entre la inicial, después de 1 aplicación y después de 120.
4. Normaliza las columnas de $R$ y repite. ¿Qué se repara y qué no? ¿Sirve la $R$ redondeada para un giro de
   $30^\circ$? ¿Y para los 120?

**Pista:** `np.linalg.matrix_power(R, 120)` es $R^{120}$. El ángulo entre el punto inicial y el final sale del
coseno (L03).

```python
# TODO: tu prediccion en un comentario, y tu codigo
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
R = [[0.87, -0.5], [0.5, 0.87]]
R^T R = [[1.0069, 0.0], [0.0, 1.0069]]
veces: 1   punto: [2.11 2.37]   longitud / inicial: 1.0034
veces: 120   punto: [4.7604 0.4013]   longitud / inicial: 1.5107
normalizada, 120: [3.1511 0.2656]   longitud / inicial: 1.0
grados que faltan: 13.6
~~~

Una solución:

~~~python
# Prediccion: diez vueltas completas, asi que termina en (3, 1), a raiz de 10 del origen.
a = np.radians(30)
R = np.round(np.array([[np.cos(a), -np.sin(a)],
                       [np.sin(a), np.cos(a)]]), 2)
inicio = np.array([3, 1])
print("R =", R.tolist())
print("R^T R =", (R.T @ R).round(4).tolist())
for k in [1, 120]:
    fin = np.linalg.matrix_power(R, k) @ inicio
    razon = np.linalg.norm(fin) / np.linalg.norm(inicio)
    print("veces:", k, "  punto:", fin.round(4), "  longitud / inicial:", round(razon, 4))
RN = R / np.linalg.norm(R, axis=0)
fin = np.linalg.matrix_power(RN, 120) @ inicio
razon = np.linalg.norm(fin) / np.linalg.norm(inicio)
print("normalizada, 120:", fin.round(4), "  longitud / inicial:", round(razon, 4))
coseno = inicio @ fin / (np.linalg.norm(inicio) * np.linalg.norm(fin))
print("grados que faltan:", round(np.degrees(np.arccos(coseno)), 1))
~~~

1. Con la rotación exacta, en el punto de partida, $(3, 1)$, a distancia $\sqrt{10}$ del origen.
2. $R^TR$ tiene $1.0069$ en la diagonal y $0$ fuera: las columnas siguen siendo perpendiculares, pero no son
   unitarias.
3. Una aplicación multiplica la longitud por $1.0034$; 120, por $1.5107$. El punto termina en $(4.7604,
   0.4013)$, un $51\%$ más lejos del origen.
4. Con las columnas normalizadas la matriz es ortogonal y la longitud es exacta, pero el punto termina en
   $(3.1511, 0.2656)$: se queda corto por $13.6$ grados. Normalizar repara la longitud y no el ángulo, porque
   las columnas conservan su dirección, y la de $(0.87, 0.50)$ no es exactamente la de $30^\circ$.
   Para un giro, la $R$ redondeada sirve: la longitud cambia un $0.3\%$, y el ángulo, cerca de una décima de
   grado. Para 120, no: el error de cada giro se acumula.
</details>
<!-- #endregion -->

## Resumen

- `proyeccion(u, v)` es `(u @ v) / (u @ u) * u`, la proyección de $\mathbf{v}$ sobre $\mathbf{u}$. El resto es
  perpendicular a $\mathbf{u}$.
- Si las columnas de $U$ son perpendiculares y forman una base, `(U.T @ x) / np.diag(U.T @ U)` da las
  coordenadas de $\mathbf{x}$, las mismas que `np.linalg.solve(U, x)`. Si no son perpendiculares, los
  cocientes pueden no serlo: con $\mathbf{1}$ y el largo del pico no reconstruyen la predicción.
- `np.allclose(M.T @ M, np.eye(M.shape[1]))` decide si las columnas de $M$ son ortonormales. Si además $M$ es
  cuadrada, es una matriz ortogonal, y $M\mathbf{x} = \mathbf{b}$ se resuelve con `M.T @ b`.
- Una media es el coeficiente de una proyección sobre $\mathbf{1}$; las medias por especie, los
  cocientes sobre las tres indicadoras.
- En la base ortonormal $Q_G$ los pingüinos conservan sus vecinos y la varianza total es la misma, $4$,
  repartida de otro modo. Con $G$ (no unitaria) y con $B$ (no perpendicular) cambian las dos cosas.
- Para resumir un vector con pocas coordenadas, se comparan, en valor absoluto, las de la base normalizada: el error al cuadrado
  es la suma de los cuadrados de las que se dejan fuera.
- La próxima lección proyecta sobre un subespacio entero, y explica qué hace $QQ^T$ cuando $Q$ no es
  cuadrada.
