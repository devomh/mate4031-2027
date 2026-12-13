---
title: "Lab: Proyección sobre un subespacio, vector más cercano y matriz de proyección"
unit: "V"
lesson: 18
type: lab
tags: [proyección sobre un subespacio, descomposición ortogonal, vector más cercano, matriz de proyección, distancia a un subespacio, varianza total, numpy, pandas, matplotlib, pinguinos]
difficulty: intermediate
duration: "90 mins"
---

# Lab: Proyección sobre un subespacio, vector más cercano y matriz de proyección

**Meta:** proyectar un vector sobre un subespacio con una base ortogonal, comprobar la proyección y medir la
distancia que queda; construir la matriz $P$ que hace esa proyección y reconocer otras con $P^2 = P$ y
$P^T = P$; y usar las dos cosas con los pingüinos: proyectar una columna de $\mathbb{R}^{342}$ sobre lo que
generan otras pocas columnas, y una nube de puntos sobre un plano. Acompaña a la página de conceptos
[Proyección sobre un subespacio, vector más cercano y matriz de proyección](l18_concept_proyeccion_subespacio.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u05_ortogonalidad/l18_lab_proyeccion_subespacio.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy, pandas y Matplotlib. La celda carga los pingüinos
de Palmer (Gorman, Williams y Fraser, 2014; licencia CC0), la misma copia de la Unidad I, y se queda con los
que tienen las cuatro medidas. Ejecútala cada vez que abras el laboratorio.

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
largo, profundidad, aleta, masa = completos[VARIABLES].to_numpy().T   # cuatro vectores de R^342
n = len(completos)
uno = np.ones(n)
S = pd.get_dummies(completos["species"]).astype(float).to_numpy()     # Adelie, Chinstrap, Gentoo
print("pinguinos:", n, "  S:", S.shape)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos: 342   S: (342, 3)
~~~
</details>

Cada medida es un vector de $\mathbb{R}^{342}$, con una componente por pingüino: el largo del pico
$\mathbf{l}$ (`largo`) y su profundidad $\mathbf{p}$ (`profundidad`), en milímetros; la aleta $\mathbf{a}$
(`aleta`), en milímetros; y la masa $\mathbf{m}$ (`masa`), en gramos. `uno` es el vector $\mathbf{1}$, todo
unos. Las tres columnas de $S$ son las indicadoras de especie de la L16: un $1$ en las filas de su especie y
un $0$ en las demás, en el orden Adelie, Chinstrap, Gentoo. Los pingüinos se numeran por su fila, desde $0$.
<!-- #endregion -->

## Paso 1: proyectar sobre un subespacio

Sea $W$ el plano de $\mathbb{R}^3$ generado por $\mathbf{u}_1 = (1, 1, 1)$ y $\mathbf{u}_2 = (1, 0, -1)$, y sea
$\mathbf{x} = (6, 1, 2)$, que no está en $W$. Como $\mathbf{u}_1 \cdot \mathbf{u}_2 = 0$, la proyección de
$\mathbf{x}$ sobre $W$ es la suma de las proyecciones sobre los dos vectores. Los cocientes son los de la L17, y
los calcula la misma función `coordenadas`; `proyectar` combina con ellos las columnas de $U$. Después hay que
comprobar que lo que queda, $\mathbf{z} = \mathbf{x} - \mathbf{w}$, es ortogonal a las dos columnas.

```python
def coordenadas(U, x):
    """x . u_i / u_i . u_i para cada columna u_i de U. Solo si son ortogonales."""
    return (U.T @ x) / np.diag(U.T @ U)

def proyectar(U, x):
    """La proyeccion de x sobre Col U. Solo si las columnas de U son ortogonales."""
    return U @ coordenadas(U, x)

U = np.array([[1, 1],
              [1, 0],
              [1, -1]])                 # u1, u2 por columnas
x = np.array([6, 1, 2])
w = proyectar(U, x)
z = x - w
print("w =", w, "  z =", z)
print("U^T z =", U.T @ z, "  distancia:", round(np.linalg.norm(z), 4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
w = [5. 3. 1.]   z = [ 1. -2.  1.]
U^T z = [0. 0.]   distancia: 2.4495
~~~
</details>

$\mathbf{x}$ queda partido en $\mathbf{w} = (5, 3, 1)$, que está en $W$ porque es una combinación de las
columnas de $U$, y $\mathbf{z} = (1, -2, 1)$, que está en $W^{\perp}$: los dos ceros de $U^T\mathbf{z}$ son sus
productos punto con $\mathbf{u}_1$ y $\mathbf{u}_2$. Con las dos comprobaciones, $\mathbf{w}$ es la proyección de
$\mathbf{x}$ sobre $W$. La distancia de $\mathbf{x}$ al plano es $\|\mathbf{z}\| = \sqrt{6}$.
<!-- #endregion -->

Esa distancia tiene que ser la menor: ningún otro vector de $W$ está tan cerca de $\mathbf{x}$ como
$\mathbf{w}$. La celda prueba tres. Cada uno se construye con dos coeficientes, `U @ c`, así que está en el
plano. Se comparan las distancias al cuadrado, que en este ejemplo son enteros; la distancia es la raíz.

```python
for c in [(3, 3), (4, 1), (3, 0)]:
    v = U @ np.array(c)                 # un vector del plano W
    d2 = (x - v) @ (x - v)              # distancia al cuadrado
    print("v =", v, "  al cuadrado:", d2, "  distancia:", round(np.sqrt(d2), 4))
print("w =", w, "  al cuadrado:", round(z @ z, 4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
v = [6 3 0]   al cuadrado: 8   distancia: 2.8284
v = [5 4 3]   al cuadrado: 11   distancia: 3.3166
v = [3 3 3]   al cuadrado: 14   distancia: 3.7417
w = [5. 3. 1.]   al cuadrado: 6.0
~~~
</details>

Los tres, $(6, 3, 0)$, $(5, 4, 3)$ y $(3, 3, 3)$, están más lejos: $8$, $11$ y $14$ contra $6$. Tres ejemplos no
demuestran que $\mathbf{w}$ gane siempre. Lo demuestra el teorema de Pitágoras, en la sección 2 de la página de conceptos: para un vector $\mathbf{v}$ de $W$,
la distancia al cuadrado es $6 + \|\mathbf{w} - \mathbf{v}\|^2$.
<!-- #endregion -->

**Completa.** Ahora el subespacio está en $\mathbb{R}^5$: lo generan $\mathbf{v}_1 = (1, 0, 1, 0, 1)$,
$\mathbf{v}_2 = (1, 1, -1, -1, 0)$ y $\mathbf{v}_3 = (0, 1, 0, 1, 0)$, las columnas de $V$, y
$\mathbf{x} = (1, 3, 5, 3, 0)$. Mira primero $V^TV$: ¿se puede usar la fórmula? Luego calcula $\mathbf{w}$,
$\mathbf{z}$ y la distancia de $\mathbf{x}$ a $\operatorname{Col} V$. Al final, súmale a $\mathbf{w}$ un vector
cualquiera de $\operatorname{Col} V$ que no sea $\mathbf{0}$ y compara. Quita los `#` y completa.

```python
# V = np.array([[1, 1, 0],
#               [0, 1, 1],
#               [1, -1, 0],
#               [0, -1, 1],
#               [1, 0, 0]])             # v1, v2, v3 por columnas
# x5 = np.array([1, 3, 5, 3, 0])
# print(V.T @ V)
# w5 = ____
# z5 = ____
# print("w =", w5, "  z =", z5)
# print("V^T z =", ____)
# print("distancia:", round(np.linalg.norm(z5), 4))
# otro = w5 + V @ np.array([1, 0, 0])   # cambia los tres coeficientes; no todos 0
# print("otro:", otro, "  distancia:", round(np.linalg.norm(x5 - otro), 4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[3 0 0]
 [0 4 0]
 [0 0 2]]
w = [1. 2. 3. 4. 2.]   z = [ 0.  1.  2. -1. -2.]
V^T z = [0. 0. 0.]
distancia: 3.1623
otro: [2. 2. 4. 4. 3.]   distancia: 3.6056
~~~

Una solución:

~~~python
V = np.array([[1, 1, 0],
              [0, 1, 1],
              [1, -1, 0],
              [0, -1, 1],
              [1, 0, 0]])             # v1, v2, v3 por columnas
x5 = np.array([1, 3, 5, 3, 0])
print(V.T @ V)
w5 = proyectar(V, x5)
z5 = x5 - w5
print("w =", w5, "  z =", z5)
print("V^T z =", V.T @ z5)
print("distancia:", round(np.linalg.norm(z5), 4))
otro = w5 + V @ np.array([1, 0, 0])   # cambia los tres coeficientes; no todos 0
print("otro:", otro, "  distancia:", round(np.linalg.norm(x5 - otro), 4))
~~~

$V^TV$ es diagonal: las tres columnas son ortogonales de dos en dos y la fórmula sirve. Salen
$\mathbf{w} = (1, 2, 3, 4, 2)$ y $\mathbf{z} = (0, 1, 2, -1, -2)$. Los tres ceros de $V^T\mathbf{z}$ dicen que
$\mathbf{z}$ es ortogonal a todo $\operatorname{Col} V$, y la distancia es $\|\mathbf{z}\| = \sqrt{10} \approx 3.1623$.

Con $\mathbf{w} + \mathbf{v}_1$ la distancia sube. Con tus coeficientes también: si al vector $\mathbf{w}$ le sumas
$\mathbf{e} \neq \mathbf{0}$ de $\operatorname{Col} V$, la distancia al cuadrado es $10 + \|\mathbf{e}\|^2$, porque
$\mathbf{z} \perp \mathbf{e}$.
</details>
<!-- #endregion -->

## Paso 2: la matriz de proyección

Para proyectar muchos vectores sobre el mismo $W$ conviene tener la matriz $P$ que lo hace. Con una base
ortogonal, $P$ es la suma de las matrices $\frac{1}{\|\mathbf{u}_i\|^2}\,\mathbf{u}_i\mathbf{u}_i^T$. En NumPy,
`U / np.diag(U.T @ U)` divide cada columna de $U$ por su longitud al cuadrado, y `@ U.T` hace los
productos columna por fila y los suma, todo en una línea.

La celda construye la del plano $W$ del Paso 1 y escribe $6P$, que tiene entradas enteras. La función
`es_proyeccion` revisa las dos igualdades que reconocen a una matriz de proyección, $P^2 = P$ y $P^T = P$. Se
prueba con $P$, con $I - P$ y con $C$, una matriz de $2 \times 2$ que manda todo $\mathbb{R}^2$ a una recta.

```python
def matriz_proyeccion(U):
    """La matriz P de la proyeccion sobre Col U. Solo si las columnas de U son ortogonales."""
    return (U / np.diag(U.T @ U)) @ U.T

def es_proyeccion(M):
    return np.allclose(M @ M, M) and np.allclose(M.T, M)

P = matriz_proyeccion(U)
print(np.round(6 * P, 10))
print("P x =", np.round(P @ x, 10), "  rango:", np.linalg.matrix_rank(P))
C = np.array([[1, 0],
              [0.5, 0]])                # oblicua
for nombre, M in [("P", P), ("I - P", np.eye(3) - P), ("C", C)]:
    print(nombre, "  M M = M:", np.allclose(M @ M, M), "  proyeccion:", es_proyeccion(M))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[ 5.  2. -1.]
 [ 2.  2.  2.]
 [-1.  2.  5.]]
P x = [5. 3. 1.]   rango: 2
P   M M = M: True   proyeccion: True
I - P   M M = M: True   proyeccion: True
C   M M = M: True   proyeccion: False
~~~
</details>

$P\mathbf{x}$ es el mismo $\mathbf{w} = (5, 3, 1)$ del Paso 1, y el rango de $P$ es la dimensión de $W$.

$C$ cumple $C^2 = C$ y no es simétrica: es una proyección oblicua. Manda $(x_1, x_2)$ a
$\left(x_1, \frac{1}{2}x_1\right)$, un punto de la recta de $(2, 1)$, y deja fijos los puntos que ya están en la
recta; por eso aplicarla dos veces es aplicarla una. Pero mueve cada punto en vertical, y no en perpendicular a la
recta: si el punto no estaba en la recta, no llega al más cercano. $C^2 = C$ sola no basta para que una matriz
sea de proyección.
<!-- #endregion -->

$I - P$ también pasó la prueba. Proyecta sobre $W^{\perp}$, así que aplicada a $\mathbf{x}$ tiene que dar lo
que queda.

```python
print("(I - P) x =", np.round((np.eye(3) - P) @ x, 10), "  z =", z)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
(I - P) x = [ 1. -2.  1.]   z = [ 1. -2.  1.]
~~~
</details>

Es el mismo $\mathbf{z}$ del Paso 1. Las dos matrices se reparten el vector: $P\mathbf{x} + (I - P)\mathbf{x} =
\mathbf{x}$.
<!-- #endregion -->

**Completa.** Sea $W$ el subespacio de los vectores de $\mathbb{R}^4$ con $x_1 + x_2 = x_3 + x_4$. Su complemento
es una recta, la de la normal $\mathbf{n} = (1, 1, -1, -1)$.

**(a)** Construye la matriz $P$ de la proyección sobre $W$ por el complemento. La función `matriz_proyeccion` espera una
matriz, no un vector: `normal.reshape(-1, 1)` escribe el vector como una columna.

**(b)** Constrúyela otra vez con $(1, -1, 0, 0)$, $(0, 0, 1, -1)$ y $(1, 1, 1, 1)$. Antes comprueba que son ortogonales
de dos en dos y que están en $W$. Compara las dos matrices.

**(c)** Pásale `es_proyeccion`, calcula su rango y proyecta $\mathbf{x} = (5, 3, 1, -1)$. ¿Cumple el resultado la
ecuación de $W$?

Quita los `#` y completa.

```python
# normal = np.array([1, 1, -1, -1])
# P_a = ____                            # por el complemento
# V4 = np.array([[1, 0, 1],
#                [-1, 0, 1],
#                [0, 1, 1],
#                [0, -1, 1]])           # la base, por columnas
# print(V4.T @ V4)
# print("normal por la base:", normal @ V4)
# P_b = ____
# print(4 * P_a)
# print("iguales:", np.allclose(P_a, P_b))
# print("proyeccion:", es_proyeccion(P_a), "  rango:", ____)
# x4 = np.array([5, 3, 1, -1])
# w4 = ____
# print("w =", w4, "  x1 + x2:", w4[0] + w4[1], "  x3 + x4:", w4[2] + w4[3])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[2 0 0]
 [0 2 0]
 [0 0 4]]
normal por la base: [0 0 0]
[[ 3. -1.  1.  1.]
 [-1.  3.  1.  1.]
 [ 1.  1.  3. -1.]
 [ 1.  1. -1.  3.]]
iguales: True
proyeccion: True   rango: 3
w = [3. 1. 3. 1.]   x1 + x2: 4.0   x3 + x4: 4.0
~~~

Una solución:

~~~python
normal = np.array([1, 1, -1, -1])
P_a = np.eye(4) - matriz_proyeccion(normal.reshape(-1, 1))   # por el complemento
V4 = np.array([[1, 0, 1],
               [-1, 0, 1],
               [0, 1, 1],
               [0, -1, 1]])           # la base, por columnas
print(V4.T @ V4)
print("normal por la base:", normal @ V4)
P_b = matriz_proyeccion(V4)
print(4 * P_a)
print("iguales:", np.allclose(P_a, P_b))
print("proyeccion:", es_proyeccion(P_a), "  rango:", np.linalg.matrix_rank(P_a))
x4 = np.array([5, 3, 1, -1])
w4 = P_a @ x4
print("w =", w4, "  x1 + x2:", w4[0] + w4[1], "  x3 + x4:", w4[2] + w4[3])
~~~

`matriz_proyeccion` da aquí la matriz de la recta de la normal, y al restarla de $I$ queda la de la proyección sobre $W$.

$V_4^TV_4$ es diagonal y los tres productos con la normal son $0$: los tres vectores son una base ortogonal de
$W$, que tiene dimensión $3$. Los dos caminos dan la misma matriz,

$$
P = \frac{1}{4}\begin{pmatrix} 3 & -1 & 1 & 1 \\ -1 & 3 & 1 & 1 \\ 1 & 1 & 3 & -1 \\ 1 & 1 & -1 & 3 \end{pmatrix},
$$

de rango $3$. La proyección de $\mathbf{x}$ es $(3, 1, 3, 1)$, y cumple la ecuación: $3 + 1 = 3 + 1$.
</details>
<!-- #endregion -->

## Paso 3: la masa de 342 pingüinos

Las mismas funciones sirven en $\mathbb{R}^{342}$. La pregunta cambia de forma: si a cada pingüino solo se le
puede poner un número que dependa de su especie, ¿qué tres números quedan más cerca de las masas reales? Los
vectores con un solo número por especie son las combinaciones de las columnas de $S$, es decir, el subespacio
$W_{\text{esp}} = \operatorname{Col} S$. El más cercano a la masa $\mathbf{m}$ es su proyección.

Para leer el resultado en gramos se usa la **distancia típica**, $\|\mathbf{x} - \mathbf{w}\| / \sqrt{n}$: la raíz
de la media de los cuadrados de las entradas de $\mathbf{z}$. Es el tamaño de lo que queda, por pingüino.

La celda compara tres vectores: la proyección sobre $\operatorname{Gen}\{\mathbf{1}\}$, un mismo número para todos; la
proyección sobre $W_{\text{esp}}$; y el vector que le pone a cada pingüino la mediana de su especie, que también
está en $W_{\text{esp}}$.

```python
def distancia_tipica(x, w):
    return np.linalg.norm(x - w) / np.sqrt(len(x))

U1 = uno.reshape(-1, 1)                 # el vector 1 como matriz de una columna
medianas = completos.groupby("species")["body_mass_g"].transform("median").to_numpy()
print("media:", coordenadas(U1, masa).round(1), "  por especie:", coordenadas(S, masa).round(1))
for nombre, w in [("Gen{1}", proyectar(U1, masa)), ("W_esp", proyectar(S, masa)), ("medianas", medianas)]:
    print(f"{nombre:9} distancia tipica: {distancia_tipica(masa, w):.1f} g")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
media: [4201.8]   por especie: [3700.7 3733.1 5076. ]
Gen{1}    distancia tipica: 800.8 g
W_esp     distancia tipica: 460.2 g
medianas  distancia tipica: 462.7 g
~~~
</details>

Los coeficientes son medias, como en la L17: la media de todos, $4201.8$ g, y las medias por especie, $3700.7$,
$3733.1$ y $5076.0$ g. Con un número por especie la distancia típica baja de $800.8$ a $460.2$ g. Las medianas
quedan un poco más lejos, a $462.7$ g: son otro vector de $W_{\text{esp}}$, y el más cercano es uno solo, el de las
medias. Eso vale para esta distancia, la que suma cuadrados.
<!-- #endregion -->

Dentro de una especie, todos los pingüinos tienen todavía el mismo número. La aleta los puede distinguir, pero
no es ortogonal a las columnas de $S$, y la fórmula pide una base ortogonal. Se añade entonces solo lo que $S$ no
tiene de ella, $\mathbf{r} = \mathbf{a} - \operatorname{proj}_{W_{\text{esp}}}(\mathbf{a})$: cuánto se aparta la aleta de cada
pingüino de la media de su especie. Las tres indicadoras y $\mathbf{r}$ generan $W_4$.

```python
r = aleta - proyectar(S, aleta)         # lo que queda de la aleta
U4 = np.column_stack([S, r])
print("S^T r = 0:", np.allclose(S.T @ r, 0))
print("coeficientes:", coordenadas(U4, masa).round(1))
print(f"distancia tipica: {distancia_tipica(masa, proyectar(U4, masa)):.1f} g")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
S^T r = 0: True
coeficientes: [3700.7 3733.1 5076.    40.7]
distancia tipica: 373.3 g
~~~
</details>

Los tres primeros coeficientes no cambiaron, porque $\mathbf{r}$ es ortogonal a las indicadoras. El cuarto va en
gramos por milímetro: a cada pingüino se le suman $40.7$ g por cada milímetro que su aleta pasa de la media de su
especie, y se le restan si le faltan. La distancia típica baja de $460.2$ a $373.3$ g.
<!-- #endregion -->

Para decir cuánto ayudó la aleta se compara la distancia **al cuadrado** con y sin ella: la aleta le quita
exactamente su término, el cuadrado de la longitud de la proyección sobre $\mathbf{r}$.

```python
sin_aleta = distancia_tipica(masa, proyectar(S, masa))
con_aleta = distancia_tipica(masa, proyectar(U4, masa))
print(f"la distancia al cuadrado baja un {100 * (1 - (con_aleta / sin_aleta) ** 2):.1f}%")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
la distancia al cuadrado baja un 34.2%
~~~
</details>

La aleta quita un $34.2\%$ de la distancia al cuadrado que dejaban las medias por especie. El $\sqrt{n}$ no
cuenta: se cancela en el cociente. La distancia misma baja menos de una quinta parte.
<!-- #endregion -->

La figura pone la masa de cada pingüino contra su aleta, con un color por especie, y en negro el número que le da la
proyección sobre $W_4$.

```python
colores = {"Adelie": "tab:blue", "Chinstrap": "tab:orange", "Gentoo": "tab:green"}
fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
for especie, color in colores.items():
    es = (completos["species"] == especie).to_numpy()
    ax.scatter(aleta[es], masa[es], s=14, alpha=0.5, color=color, label=especie)
ax.scatter(aleta, proyectar(U4, masa), s=8, color="black", label="lo que da W4")
ax.set_xlim(168, 235)
ax.set_ylim(2500, 6500)
ax.set_xlabel("aleta (mm)")
ax.set_ylabel("masa (g)")
ax.set_title("Masa contra aleta, por especie")
ax.legend(loc="upper left")
plt.show()
```

Los puntos negros caen en tres rectas paralelas, una por especie. Las tres tienen la misma pendiente, $40.7$ g por
milímetro, porque hay un solo coeficiente para $\mathbf{r}$; cada una pasa por la aleta media y la masa media de su
especie. La distancia vertical de un punto de color a su punto negro es, sin el signo, la entrada de $\mathbf{z}$ de
ese pingüino.

**Completa.** Haz lo mismo con el largo del pico $\mathbf{l}$, en milímetros.

**(a)** Calcula sus proyecciones sobre $\operatorname{Gen}\{\mathbf{1}\}$ y sobre $W_{\text{esp}}$, y las dos distancias
típicas. Dilas en palabras.

**(b)** En lo que queda después de proyectar sobre $W_{\text{esp}}$, busca el pingüino con la entrada mayor en valor
absoluto. ¿Qué dice esa entrada?

**(c)** Sin calcular: ¿podrían otros tres números, uno por especie, quedar más cerca de $\mathbf{l}$?

Quita los `#` y completa.

```python
# l_1 = ____                            # la proyeccion sobre Gen{1}
# l_esp = ____                          # la proyeccion sobre W_esp
# print("por especie:", coordenadas(S, largo).round(1))
# for nombre, w in [("Gen{1}", l_1), ("W_esp", l_esp)]:
#     print(f"{nombre:7} distancia tipica: {distancia_tipica(largo, w):.2f} mm")
# z_l = largo - l_esp
# k = ____                              # la fila de la entrada mayor en valor absoluto
# print("fila:", k, completos["species"][k], "  largo:", largo[k], "  entrada:", z_l[k].round(1))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
por especie: [38.8 48.8 47.5]
Gen{1}  distancia tipica: 5.45 mm
W_esp   distancia tipica: 2.95 mm
fila: 184 Gentoo   largo: 59.6   entrada: 12.1
~~~

Una solución:

~~~python
l_1 = proyectar(U1, largo)            # la proyeccion sobre Gen{1}
l_esp = proyectar(S, largo)           # la proyeccion sobre W_esp
print("por especie:", coordenadas(S, largo).round(1))
for nombre, w in [("Gen{1}", l_1), ("W_esp", l_esp)]:
    print(f"{nombre:7} distancia tipica: {distancia_tipica(largo, w):.2f} mm")
z_l = largo - l_esp
k = np.abs(z_l).argmax()              # la fila de la entrada mayor en valor absoluto
print("fila:", k, completos["species"][k], "  largo:", largo[k], "  entrada:", z_l[k].round(1))
~~~

**(a)** Si a todos se les pone el largo medio, lo que queda es de $5.45$ mm por pingüino; si a cada uno se le pone la
media de su especie ($38.8$, $48.8$ y $47.5$ mm), es de $2.95$ mm.

**(b)** Es el pingüino de la fila $184$, un Gentoo con un pico de $59.6$ mm. Su entrada, $12.1$ mm, es lo que su
pico pasa de la media de los Gentoo. Es positiva: está por encima.

**(c)** No. Tres números, uno por especie, dan un vector de $W_{\text{esp}}$, y la proyección es el más cercano de ese
subespacio. Además es el único: cualquier otro trío queda más lejos.
</details>
<!-- #endregion -->

## Paso 4: la nube sobre un plano

Ahora se proyectan filas. Cada pingüino, con sus cuatro medidas estandarizadas, es un punto de $\mathbb{R}^4$, una
fila de $Z$. Se proyecta la nube entera sobre el plano de dos vectores ortogonales de la L17,
$\mathbf{g}_1 = (1, -1, 1, 1)$ y $\mathbf{g}_2 = (1, 1, 0, 0)$.

Si $\mathbf{f}$ es uno de esos puntos, escrito como columna, su proyección es $P\mathbf{f}$. Aquí los puntos son filas, y la fila
proyectada es $\mathbf{f}^TP^T = \mathbf{f}^TP$, porque $P$ es simétrica. Por eso `Z @ P_G` proyecta todas las filas a la vez. La
distancia de un pingüino al plano es la longitud de su fila en $Z - ZP$.

```python
medidas = completos[VARIABLES].to_numpy()
Z = (medidas - medidas.mean(axis=0)) / medidas.std(axis=0, ddof=1)    # estandarizadas (L04)
G = np.array([[1, 1],
              [-1, 1],
              [1, 0],
              [1, 0]])                  # g1, g2 (L17)
P_G = matriz_proyeccion(G)
ZP = Z @ P_G                            # cada fila, proyectada
print(4 * P_G)
lejos = np.linalg.norm(Z - ZP, axis=1)  # distancia de cada pinguino al plano
print("varianza total:", ZP.var(axis=0, ddof=1).sum().round(4), "+", (Z - ZP).var(axis=0, ddof=1).sum().round(4))
print("el mas lejano:", lejos.argmax(), completos["species"][lejos.argmax()], "  a distancia", lejos.max().round(4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[ 3.  1.  1.  1.]
 [ 1.  3. -1. -1.]
 [ 1. -1.  1.  1.]
 [ 1. -1.  1.  1.]]
varianza total: 3.4716 + 0.5284
el mas lejano: 291 Chinstrap   a distancia 2.2176
~~~
</details>

La varianza total de $Z$ es $4$, una unidad por medida estandarizada, y se reparte: $3.4716$ en la nube proyectada y
$0.5284$ en lo que queda. El plano conserva el $86.8\%$. El pingüino más lejano es el de la fila $291$, un Chinstrap
a distancia $2.2176$ del plano.
<!-- #endregion -->

¿Qué tiene de raro ese pingüino? La celda muestra sus medidas, su fila de $Z$ y su fila de $ZP$.

```python
i = lejos.argmax()
print("medidas:    ", medidas[i])
print("fila de Z:  ", Z[i].round(2))
print("fila de ZP: ", ZP[i].round(2))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
medidas:     [  58.    17.8  181.  3700. ]
fila de Z:   [ 2.58  0.33 -1.42 -0.63]
fila de ZP:  [1.51 1.4  0.05 0.05]
~~~
</details>

Tiene un pico muy largo, $58$ mm, y una aleta corta, $181$ mm: en unidades estándar, muy por encima de la media en el
largo y por debajo en la aleta. El plano no admite esa combinación. Sus vectores son $s\,\mathbf{g}_1 + t\,\mathbf{g}_2 =
(s + t, t - s, s, s)$: la aleta y la masa valen lo mismo, la mitad de la diferencia entre el largo y la profundidad. Un
pico largo y poco profundo pide una aleta larga. La proyección cede en las cuatro medidas: acorta el pico y alarga la
aleta, hasta el punto del plano más cercano.
<!-- #endregion -->

**Completa.** Compara ese plano con otros dos: $\operatorname{Gen}\{\mathbf{e}_3, \mathbf{e}_4\}$, que conserva la aleta y la
masa y borra lo demás, y $\operatorname{Gen}\{\mathbf{g}_1, \mathbf{g}_4\}$, con $\mathbf{g}_4 = (1, -1, -1, -1)$, también de
la L17. Para cada uno calcula $P$, la varianza total que conserva y la distancia típica de un pingüino al plano,
la raíz de la suma de los cuadrados de las distancias dividida entre $n$. ¿Cuál de los tres planos está más cerca de
la nube? ¿Por qué las dos medidas los ordenan igual? Quita los `#` y completa.

```python
# E34 = np.array([[0, 0],
#                 [0, 0],
#                 [1, 0],
#                 [0, 1]])              # e3, e4
# G14 = ____                            # g1, g4 por columnas
# print("g1 . g4 =", G14[:, 0] @ G14[:, 1])
# print(matriz_proyeccion(E34))
# print(2 * matriz_proyeccion(G14))
# for nombre, M in [("g1 y g2", G), ("aleta y masa", E34), ("g1 y g4", G14)]:
#     ZM = ____                         # la nube proyectada
#     conserva = ____                   # su varianza total
#     queda = (Z - ZM).var(axis=0, ddof=1).sum()
#     tipica = np.sqrt(((Z - ZM) ** 2).sum() / n)
#     print(f"{nombre:13} conserva {conserva:.4f}  queda {queda:.4f}  distancia {tipica:.4f}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
g1 . g4 = 0
[[0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 1. 0.]
 [0. 0. 0. 1.]]
[[ 1. -1.  0.  0.]
 [-1.  1.  0.  0.]
 [ 0.  0.  1.  1.]
 [ 0.  0.  1.  1.]]
g1 y g2       conserva 3.4716  queda 0.5284  distancia 0.7258
aleta y masa  conserva 2.0000  queda 2.0000  distancia 1.4121
g1 y g4       conserva 3.1063  queda 0.8937  distancia 0.9440
~~~

Una solución:

~~~python
E34 = np.array([[0, 0],
                [0, 0],
                [1, 0],
                [0, 1]])              # e3, e4
G14 = np.array([[1, 1],
                [-1, -1],
                [1, -1],
                [1, -1]])             # g1, g4 por columnas
print("g1 . g4 =", G14[:, 0] @ G14[:, 1])
print(matriz_proyeccion(E34))
print(2 * matriz_proyeccion(G14))
for nombre, M in [("g1 y g2", G), ("aleta y masa", E34), ("g1 y g4", G14)]:
    ZM = Z @ matriz_proyeccion(M)     # la nube proyectada
    conserva = ZM.var(axis=0, ddof=1).sum()   # su varianza total
    queda = (Z - ZM).var(axis=0, ddof=1).sum()
    tipica = np.sqrt(((Z - ZM) ** 2).sum() / n)
    print(f"{nombre:13} conserva {conserva:.4f}  queda {queda:.4f}  distancia {tipica:.4f}")
~~~

De estos tres, el plano más cercano a la nube es el de $\mathbf{g}_1$ y $\mathbf{g}_2$: conserva más varianza
total, $3.4716$, y tiene la menor distancia típica, $0.7258$. Quedarse con la aleta y la masa conserva $2$, las dos
medidas que deja intactas. El de $\mathbf{g}_1$ y $\mathbf{g}_4$ conserva $3.1063$: su matriz cambia la aleta y la masa
por la media de las dos.

Las dos medidas ordenan igual los planos porque lo que se conserva y lo que queda siempre suman $4$. La distancia
típica mide lo que queda: su cuadrado es esa varianza, salvo que divide entre $n$ y no entre $n - 1$. Conservar más es
quedar más cerca.
</details>
<!-- #endregion -->

## Tu turno

### Ejercicio 1: ¿una columna más siempre ayuda?

En el Paso 3, añadir la aleta acercó la proyección a la masa. A $W_4$ se le añade ahora una quinta columna, siempre
como allí: no la columna misma, sino lo que queda de ella después de proyectarla sobre $W_4$.

**(a)** Añade la profundidad del pico, `profundidad`. ¿Qué por ciento baja la distancia al cuadrado a la masa? ¿Cuál es la
nueva distancia típica?

**(b)** Repítelo con 200 columnas de números al azar, cada una añadida sola a $W_4$, sin la profundidad ni las
demás: `rng = np.random.default_rng(4031)` y, en un ciclo, `rng.standard_normal(n)`. ¿Cuántas bajan la distancia?
¿Cuánto es la bajada media, y cuánto la mayor?

**(c)** ¿Es "quedó más cerca" una razón para conservar una columna? Escribe un criterio y aplícalo a la profundidad.

**(d)** Sin calcular: ¿cuál sería la distancia con 342 columnas independientes?

**Pista:** escribe una función que reciba una columna y devuelva la distancia típica con ella. `U4` ya está definida en
el Paso 3.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
profundidad: baja 22.6%, distancia tipica 328.3 g
columnas al azar que bajan la distancia: 200
bajada media: 0.32%   la mayor: 2.54%
~~~

Una solución:

~~~python
def distancia_con(columna):
    """Distancia tipica a la masa al anadir a W_4 lo que queda de la columna."""
    resto = columna - proyectar(U4, columna)
    U5 = np.column_stack([U4, resto])
    return distancia_tipica(masa, proyectar(U5, masa))

antes = distancia_tipica(masa, proyectar(U4, masa))
d5 = distancia_con(profundidad)
print(f"profundidad: baja {100 * (1 - (d5 / antes) ** 2):.1f}%, distancia tipica {d5:.1f} g")

rng = np.random.default_rng(4031)
bajas = []
for j in range(200):
    d = distancia_con(rng.standard_normal(n))
    bajas.append(100 * (1 - (d / antes) ** 2))
bajas = np.array(bajas)
print("columnas al azar que bajan la distancia:", (bajas > 0).sum())
print(f"bajada media: {bajas.mean():.2f}%   la mayor: {bajas.max():.2f}%")
~~~

**(a)** La profundidad baja la distancia al cuadrado un $22.6\%$, y la distancia típica queda en $328.3$ g.

**(b)** Las $200$ la bajan, un $0.32\%$ de media y un $2.54\%$ la que más, aunque ninguna mide nada de los pingüinos.

**(c)** No. Una columna más nunca aleja la proyección, y estas, que son puro azar, también la acercaron. Hace falta
comparar. Un criterio: conservar la columna solo si baja la distancia claramente más que cualquiera de las columnas al
azar. La profundidad lo cumple de sobra: su $22.6\%$ es más de ocho veces la mayor bajada del azar, $2.54\%$.

**(d)** $0$, midan lo que midan. Trescientos cuarenta y dos vectores independientes de $\mathbb{R}^{342}$ lo generan entero,
así que la masa está en el subespacio y su proyección es ella misma. Esa distancia $0$ no dice nada de los
pingüinos.
</details>
<!-- #endregion -->

### Ejercicio 2: el ciclo de un año

Estos son los visitantes de una playa en cada mes de un año, de enero a diciembre, en miles (datos inventados):

$$
\mathbf{x} = (14, 13, 18, 20, 23, 30, 31, 28, 22, 21, 15, 17).
$$

Se busca el ciclo anual más cercano a los datos. Sea $W$ el subespacio de $\mathbb{R}^{12}$ generado por $\mathbf{1}$ y por
los vectores de componentes $\cos(2\pi t/12)$ y $\operatorname{sen}(2\pi t/12)$, con $t = 0, 1, \ldots, 11$: el par
(coseno, seno) da una vuelta al círculo en doce pasos, uno por mes. La celda define los datos y los dibuja.

```python
visitantes = np.array([14, 13, 18, 20, 23, 30, 31, 28, 22, 21, 15, 17])   # miles, enero a diciembre
t = np.arange(12)
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
ax.scatter(t + 1, visitantes, color="tab:blue")
ax.set_xlim(0.5, 12.5)
ax.set_ylim(10, 34)
ax.set_xlabel("mes (1 = enero)")
ax.set_ylabel("visitantes (miles)")
ax.set_title("Visitantes de una playa, de enero a diciembre")
plt.show()
```

Los datos suben hacia la mitad del año y bajan en los extremos, sin ser una curva limpia.

**(a)** ¿Son ortogonales de dos en dos los tres vectores?

**(b)** Calcula los tres coeficientes, la proyección $\mathbf{w}$ y la distancia típica.

**(c)** ¿En qué mes es más alto el ciclo $\mathbf{w}$, y en cuál más bajo? ¿Qué mes se aparta más del ciclo, y qué dice su
entrada de $\mathbf{z}$? Dibuja los datos y el ciclo contra el mes.

**Pista:** `np.cos(2 * np.pi * t / 12)`. Los meses se numeran desde $1$ y las posiciones desde $0$.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
ortogonales: True   diagonal: [12.  6.  6.]
coeficientes: [21.   -7.87  0.24]
w = [13.1 14.3 17.3 21.2 25.1 27.9 28.9 27.7 24.7 20.8 16.9 14.1]
distancia tipica: 1.77 miles
mes mas alto del ciclo: 7   mas bajo: 1
mes mas apartado: 12   entrada de z: 2.94
~~~

Una solución:

~~~python
ciclo = np.column_stack([np.ones(12), np.cos(2 * np.pi * t / 12), np.sin(2 * np.pi * t / 12)])
T = ciclo.T @ ciclo
print("ortogonales:", np.allclose(T, np.diag(np.diag(T))), "  diagonal:", np.diag(T).round(2))
print("coeficientes:", coordenadas(ciclo, visitantes).round(2))
w12 = proyectar(ciclo, visitantes)
z12 = visitantes - w12
print("w =", w12.round(1))
print(f"distancia tipica: {distancia_tipica(visitantes, w12):.2f} miles")
print("mes mas alto del ciclo:", w12.argmax() + 1, "  mas bajo:", w12.argmin() + 1)
m = np.abs(z12).argmax()
print("mes mas apartado:", m + 1, "  entrada de z:", z12[m].round(2))

fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
for j in range(12):
    ax.plot([j + 1, j + 1], [w12[j], visitantes[j]], color="tab:red", ls="--")
ax.plot(t + 1, w12, color="tab:green", marker="o", label="ciclo w")
ax.scatter(t + 1, visitantes, color="tab:blue", label="visitantes x")
ax.set_xlim(0.5, 12.5)
ax.set_ylim(10, 34)
ax.set_xlabel("mes (1 = enero)")
ax.set_ylabel("visitantes (miles)")
ax.set_title("Los visitantes y su ciclo anual")
ax.legend(loc="upper left")
plt.show()
~~~

**(a)** Sí: la matriz de los productos es diagonal, con $12$, $6$ y $6$. La fórmula sirve.

**(b)** Los coeficientes son $21.00$, $-7.87$ y $0.24$. El primero es la media mensual, en miles. El segundo manda en el
ciclo: es negativo porque el coseno vale $1$ en enero, cuando hay pocos visitantes, y $-1$ en julio, cuando hay muchos.
La distancia típica es de $1.77$ miles.

**(c)** El ciclo es más alto en julio, el mes $7$, y más bajo en enero, el mes $1$. El mes que más se aparta es diciembre, el
$12$: tuvo $2.94$ miles de visitantes más que los que le da su ciclo. En la figura que dibuja la solución es el trazo rojo más largo, y el punto
azul queda por encima del verde. La proyección no dice por qué; señala dónde preguntar.
</details>
<!-- #endregion -->

### Ejercicio 3: tres candidatos a ser el más cercano

Sea $W = \operatorname{Gen}\{\mathbf{1}, \mathbf{a}\}$: los vectores que se calculan con la aleta y una constante. Hay dos
candidatos a ser el vector de $W$ más cercano a la masa $\mathbf{m}$:

- **(A)** la suma de las proyecciones de $\mathbf{m}$ sobre $\mathbf{1}$ y sobre $\mathbf{a}$;
- **(B)** $-5800\,\mathbf{1} + 50\,\mathbf{a}$, con los pesos elegidos a mano en la L13 y la L14.

**(a)** Calcula la distancia típica de cada uno a la masa.

**(b)** Demuestra, sin usar otro candidato, que ninguno de los dos es el más cercano.

**(c)** Encuentra el más cercano, (C), y sus pesos sobre $\mathbf{1}$ y $\mathbf{a}$.

**(d)** ¿Qué falló en (A)? ¿Es (B) suficientemente bueno?

**Pista para (b):** si un vector $\mathbf{w}$ de $W$ fuera el más cercano, ¿qué valdrían los productos de
$\mathbf{m} - \mathbf{w}$ con $\mathbf{1}$ y con $\mathbf{a}$? **Para (c):** cambia $\mathbf{a}$ por lo que queda de ella
después de proyectarla sobre $\mathbf{1}$.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
(A) distancia tipica: 4267.1 g
    productos con 1 y con a: -1446609 y -288715149
(B) distancia tipica: 395.6 g
    productos con 1 y con a: -15050 y -3044975
(C) distancia tipica: 393.1 g
    productos menores que 0.001: True
    pesos: -5780.83 sobre 1 y 49.69 sobre a
~~~

Una solución:

~~~python
Ua = np.column_stack([uno, aleta])
w_a = Ua @ coordenadas(Ua, masa)            # (A): la suma de las dos proyecciones
w_b = -5800 * uno + 50 * aleta              # (B)
for nombre, w in [("(A)", w_a), ("(B)", w_b)]:
    resto = masa - w
    print(f"{nombre} distancia tipica: {distancia_tipica(masa, w):.1f} g")
    print(f"    productos con 1 y con a: {uno @ resto:.0f} y {aleta @ resto:.0f}")

Uc = np.column_stack([uno, aleta - aleta.mean()])
w_c = proyectar(Uc, masa)                   # (C)
c = coordenadas(Uc, masa)
print(f"(C) distancia tipica: {distancia_tipica(masa, w_c):.1f} g")
print("    productos menores que 0.001:", np.abs(Ua.T @ (masa - w_c)).max() < 0.001)
print(f"    pesos: {c[0] - c[1] * aleta.mean():.2f} sobre 1 y {c[1]:.2f} sobre a")
~~~

**(a)** (A) queda a $4267.1$ g y (B), a $395.6$ g.

**(b)** Los dos están en $W$. Si uno fuera el más cercano, lo que queda sería ortogonal a $\mathbf{1}$ y a $\mathbf{a}$, y los
dos productos serían $0$. Los de (A) son $-1446609$ y $-288715149$, y los de (B), $-15050$ y $-3044975$. Ninguno de los
cuatro es $0$, y no es redondeo: los de (C), en valor absoluto, no llegan a $0.001$.

**(c)** $\mathbf{a} - \bar{a}\,\mathbf{1}$ es ortogonal a $\mathbf{1}$ y genera con él el mismo $W$, así que con esa base la
fórmula sirve. El más cercano está a $393.1$ g. Al deshacer el cambio, $c_1\mathbf{1} + c_2(\mathbf{a} - \bar{a}\,\mathbf{1}) =
(c_1 - c_2\bar{a})\,\mathbf{1} + c_2\,\mathbf{a}$, y los pesos son $-5780.83$ y $49.69$.

**(d)** En (A) se usó la fórmula con una base que no es ortogonal. Las aletas miden todas entre $172$ y $231$ mm, de modo que
$\mathbf{a}$ es casi un múltiplo de $\mathbf{1}$, y las dos proyecciones traen casi lo mismo: la masa media se cuenta dos
veces. Por eso (A) se pasa, en promedio, en más de $4$ kg por pingüino.

El candidato (B) no es el más cercano, pero está a $395.6$ g contra $393.1$ g. Esa diferencia es pequeña al lado de los cientos de
gramos que quedan con cualquiera de los dos: para estimar la masa, sirve.
</details>
<!-- #endregion -->

## Resumen

- `proyectar(U, x)` suma las proyecciones de $\mathbf{x}$ sobre las columnas de $U$. Si son ortogonales, es la
  proyección sobre $\operatorname{Col} U$; si no, puede no serlo: mira antes `U.T @ U`.
- Para comprobar una proyección: $\mathbf{w}$ está en $W$, y $\mathbf{z} = \mathbf{x} - \mathbf{w}$ es ortogonal a cada vector de
  una base de $W$. Entonces $\mathbf{w}$ es el vector de $W$ más cercano a $\mathbf{x}$, y la distancia es $\|\mathbf{z}\|$.
- `matriz_proyeccion(U)` construye $P$. Cuando el complemento es una recta, es más corto restar de
  $I$ la matriz de esa recta. Una matriz es de proyección si cumple las dos igualdades, $P^2 = P$ y $P^T = P$.
- Con datos, la proyección de una variable es el vector más cercano entre los que se construyen con unas pocas columnas.
  Entre los que dan un número por especie, es el de las medias.
- Una columna nueva entra por lo que queda de ella, y nunca aleja. Acercarse no basta para conservarla: compara con lo que
  bajan columnas al azar.
- `Z @ P` proyecta una nube, fila por fila. Lo que conserva y lo que queda suman la varianza total.
- Aquí la base ortogonal estaba dada, o bastaba con lo que queda de un vector. La próxima lección construye una a partir
  de cualquier base.
