---
title: "Lab: El determinante: área, volumen, orientación e invertibilidad"
unit: "IV"
lesson: 15
type: lab
tags: [determinante, cofactores, área, volumen, orientación, invertibilidad, regla de Cramer, envolvente convexa, numpy, sympy, scipy, matplotlib, pinguinos]
difficulty: intermediate
duration: "90 mins"
---

# Lab: El determinante: área, volumen, orientación e invertibilidad

**Meta:** medir con `np.linalg.det` y con un polígono cuánto agranda una matriz las áreas y si voltea
el plano; programar el desarrollo por cofactores y contar sus multiplicaciones; seguir el
determinante a lo largo de la eliminación; decidir con SymPy para qué valor de un parámetro una
matriz es singular; ver el volumen de un cubo transformado y escribir la regla de Cramer; y medir la
envolvente convexa de los pingüinos en dos sistemas de unidades, para ver qué dice un determinante
calculado y qué no. Acompaña a la página de conceptos
[El determinante: área, volumen, orientación e invertibilidad](l15_concept_determinante.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u04_transformaciones/l15_lab_determinante.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy, pandas, SymPy, SciPy y Matplotlib. La celda
carga los pingüinos de Palmer (licencia CC0), la misma copia de la Unidad I, arma la tabla $Z$ de la
aleta y la masa estandarizadas, como en la L13, y define dos funciones de la L13 sin cambios:
`plot_transform`, que dibuja lo que una matriz de $2 \times 2$ le hace al cuadrado y a la
circunferencia unitarios, y `rotacion`, la matriz de rotación por un ángulo en grados. De SciPy usa
`scipy.linalg`, como en la L08, y `ConvexHull`, que el Paso 4 presenta. Ejecútala cada vez que abras
el laboratorio.

```python
# Preparacion: bibliotecas, datos y las funciones de la L13. Seguro de ejecutar de nuevo.
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.linalg
import sympy as sp
from scipy.spatial import ConvexHull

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

Los 342 pingüinos con las cuatro medidas, como en la L13 y la L14. $Z$ tiene una fila por pingüino y
dos columnas, la aleta y la masa estandarizadas: cada pingüino es un punto del plano.
<!-- #endregion -->

## Paso 1: área y orientación

El determinante de una matriz de $2 \times 2$ es $\det A = ad - bc$, el número de la L08.
`np.linalg.det` lo calcula en punto flotante, para matrices cuadradas de cualquier tamaño; según su
documentación, lo hace con una factorización $LU$ (L08). La celda lo compara con $ad - bc$ en la matriz
$A = \begin{pmatrix} 3 & 1 \\ 1 & 2 \end{pmatrix}$ de la página de conceptos.

```python
A = np.array([[3, 1],
              [1, 2]])
print("ad - bc =", A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])
print("np.linalg.det(A) =", np.linalg.det(A))
print("redondeado:", round(np.linalg.det(A), 10))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
ad - bc = 5
np.linalg.det(A) = 5.000000000000001
redondeado: 5.0
~~~
</details>

$ad - bc = 3 \cdot 2 - 1 \cdot 1 = 5$ en enteros. `np.linalg.det` da $5.000000000000001$: el
redondeo del punto flotante otra vez (L07), del tamaño de $10^{-15}$. Por eso las celdas que siguen
redondean a 10 decimales antes de imprimir.
<!-- #endregion -->

El catálogo de la L13, con las mismas matrices. La página de conceptos predice cada determinante:
$1$ para una rotación, $-1$ para una reflexión, $k_1k_2$ para un escalamiento, $1$ para una cizalla y
$0$ para una proyección. Sumarle `0.0` al número redondeado cambia un $-0.0$ por $0.0$.

```python
w = np.array([3, 4]) / 5                     # una direccion unitaria
catalogo = {
    "rotacion (3/5, 4/5)": np.array([[3, -4], [4, 3]]) / 5,
    "rotacion 90": rotacion(90),
    "reflexion eje x": np.array([[1, 0], [0, -1]]),
    "reflexion eje y": np.array([[-1, 0], [0, 1]]),
    "reflexion y = x": np.array([[0, 1], [1, 0]]),
    "escala diag(2, 1/2)": np.diag([2, 0.5]),
    "cizalla (1 1; 0 1)": np.array([[1, 1], [0, 1]]),
    "proyeccion sobre w": np.outer(w, w),
}
for nombre, M in catalogo.items():
    print(f"{nombre:22s} det = {round(np.linalg.det(M), 10) + 0.0}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
rotacion (3/5, 4/5)    det = 1.0
rotacion 90            det = 1.0
reflexion eje x        det = -1.0
reflexion eje y        det = -1.0
reflexion y = x        det = -1.0
escala diag(2, 1/2)    det = 1.0
cizalla (1 1; 0 1)     det = 1.0
proyeccion sobre w     det = 0.0
~~~
</details>

Cuatro de las ocho tienen determinante $1$, y tres, $-1$: esas siete conservan el área del cuadrado. Las
tres reflexiones tienen signo negativo: voltean el plano. La proyección tiene determinante $0$: aplasta
el plano sobre una recta. El escalamiento $\operatorname{diag}(2, 1/2)$ y la cizalla tienen
determinante $1$ sin ser rotaciones: estiran la circunferencia en una elipse.
<!-- #endregion -->

Ahora el área de la imagen del cuadrado, medida sin el determinante. Un polígono con vértices
$\mathbf{p}_1, \ldots, \mathbf{p}_N$, en orden a lo largo del borde, tiene área con signo
$$
\tfrac{1}{2}\left[(x_1y_2 - x_2y_1) + (x_2y_3 - x_3y_2) + \cdots + (x_Ny_1 - x_1y_N)\right],
$$
positiva si los vértices van contra las manecillas del reloj y negativa si van a favor: es la
*fórmula del área de Gauss*, que la página de conceptos explica en "Para leer después". Cada paréntesis
es un determinante de $2 \times 2$. `np.roll(y, -1)` corre las entradas un lugar hacia atrás,
$(y_2, \ldots, y_N, y_1)$, así que `x * np.roll(y, -1)` tiene las entradas $x_iy_{i+1}$ (con
$y_{N+1} = y_1$).

```python
def area_poligono(P):
    """Area con signo del poligono de vertices P (una fila por vertice, en orden):
    positiva si se recorren contra las manecillas del reloj, negativa si a favor."""
    x, y = P[:, 0], P[:, 1]
    return (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2


cuadrado = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])    # en orden, contra las manecillas
A_cambiada = np.array([[1, 3],
                       [2, 1]])                          # las columnas de A, intercambiadas
print("cuadrado:", area_poligono(cuadrado))
print("su imagen por A:", area_poligono(cuadrado @ A.T))
print("su imagen por A_cambiada:", area_poligono(cuadrado @ A_cambiada.T),
      "  det:", round(np.linalg.det(A_cambiada), 10))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
cuadrado: 1.0
su imagen por A: 5.0
su imagen por A_cambiada: -5.0   det: -5.0
~~~
</details>

La imagen del cuadrado por $A$ es el paralelogramo de las columnas $(3, 1)$ y $(1, 2)$, de área
$5 = \det A$. Con las columnas intercambiadas el paralelogramo es el mismo, pero sus esquinas salen en
el sentido de las manecillas: área con signo $-5$, igual que el determinante.
<!-- #endregion -->

Los dos dibujos, con `plot_transform` y el mismo rango en los dos.

```python
fig, ejes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
plot_transform(A, ax=ejes[0], titulo="A = (3 1; 1 2): det 5")
plot_transform(A_cambiada, ax=ejes[1], titulo="columnas intercambiadas: det -5")
for ax in ejes:
    ax.set_xlim(-3.5, 4.5)
    ax.set_ylim(-3.5, 4.5)
plt.show()
```

<!-- #region -->
En el dibujo de la izquierda, el giro corto de la flecha azul ($A\mathbf{e}_1 = (3, 1)$) a la roja
($A\mathbf{e}_2 = (1, 2)$) va contra las manecillas, como el de $\mathbf{e}_1$ a $\mathbf{e}_2$. En el de
la derecha las flechas cambian de lugar y el giro va a favor de las manecillas: la matriz voltea el
plano. El paralelogramo naranja es el mismo en los dos.
<!-- #endregion -->

**Completa:** el área de cualquier región se multiplica por $\lvert\det A\rvert$, no solo la del
cuadrado. Aproxima el círculo unitario por el polígono de 200 vértices sobre la circunferencia
(`np.linspace(0, 2 * np.pi, 201)[:200]` toma 201 ángulos de $0$ a $2\pi$ y deja fuera el último, $2\pi$,
que repetiría el primer vértice), calcula el área de su
imagen por $A$ y el cociente. Quita los `#` y completa.

```python
# t = np.linspace(0, 2 * np.pi, 201)[:200]
# circulo = np.column_stack([np.cos(t), np.sin(t)])        # 200 vertices, en orden
# area_imagen = ____
# print("poligono de 200 lados:", round(area_poligono(circulo), 6), "  pi =", round(np.pi, 6))
# print("su imagen por A:", round(area_imagen, 6), "  5 pi =", round(5 * np.pi, 6))
# print("cociente:", round(area_imagen / area_poligono(circulo), 6))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
poligono de 200 lados: 3.141076   pi = 3.141593
su imagen por A: 15.70538   5 pi = 15.707963
cociente: 5.0
~~~

Una solución:

~~~python
t = np.linspace(0, 2 * np.pi, 201)[:200]
circulo = np.column_stack([np.cos(t), np.sin(t)])        # 200 vertices, en orden
area_imagen = area_poligono(circulo @ A.T)
print("poligono de 200 lados:", round(area_poligono(circulo), 6), "  pi =", round(np.pi, 6))
print("su imagen por A:", round(area_imagen, 6), "  5 pi =", round(5 * np.pi, 6))
print("cociente:", round(area_imagen / area_poligono(circulo), 6))
~~~

El polígono tiene un área un poco menor que $\pi$, y su imagen, un poco menor que $5\pi$: el cociente es
exactamente 5 (a seis decimales), aunque el polígono no sea un cuadrado. La imagen del círculo es una
elipse de área $5\pi$.
</details>
<!-- #endregion -->

## Paso 2: el desarrollo por cofactores

Para una matriz de $n \times n$, el determinante se define con los de matrices más pequeñas:
$\det A = a_{11}C_{11} + a_{12}C_{12} + \cdots + a_{1n}C_{1n}$, con el cofactor
$C_{1j} = (-1)^{1+j}\det A_{1j}$ y $A_{1j}$ la submatriz que queda al quitar la fila 1 y la columna
$j$. La función `det_cofactores` sigue esa definición al pie de la letra: para calcular un determinante
de $n \times n$ se llama a sí misma con los $n$ de $(n - 1) \times (n - 1)$ (una función **recursiva**),
hasta llegar a uno de $1 \times 1$. `cuenta` es una lista con un número, para que todas las llamadas
sumen en el mismo contador: suma 1 por cada producto $a_{1j}C_{1j}$. En Python el índice $j$ empieza en 0,
así que el signo $(-1)^{1+j}$ se escribe `(-1) ** j`. `sp.Matrix(...).det()` da el determinante exacto.

```python
def det_cofactores(A, cuenta):
    """Determinante de A (una lista de filas) por desarrollo a lo largo de la primera fila.
    cuenta es una lista con un numero: suma 1 por cada producto a_1j * C_1j."""
    n = len(A)
    if n == 1:
        return A[0][0]
    total = 0
    for j in range(n):
        menor = [fila[:j] + fila[j + 1:] for fila in A[1:]]   # A_1j, la submatriz; su determinante es el menor (1, j)
        cuenta[0] = cuenta[0] + 1
        total = total + (-1) ** j * A[0][j] * det_cofactores(menor, cuenta)
    return total


A3 = [[0, 1, 2],
      [1, 3, 1],
      [2, 1, 4]]
cuenta = [0]
print("det A3 por cofactores:", det_cofactores(A3, cuenta), "  multiplicaciones:", cuenta[0])
print("SymPy:", sp.Matrix(A3).det())
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
det A3 por cofactores: -12   multiplicaciones: 9
SymPy: -12
~~~
</details>

$\det A_3 = -12$ por los dos caminos. Para una $3 \times 3$ hacen falta 9 multiplicaciones: 3 en la
primera fila y 2 en cada uno de los tres determinantes de $2 \times 2$.
<!-- #endregion -->

Los tres términos, uno por uno. `M.minor_submatrix(i, j)` da la submatriz de una matriz de SymPy sin la
fila `i` ni la columna `j`, contadas desde 0.

```python
M3 = sp.Matrix(A3)
for j in range(3):
    menor = M3.minor_submatrix(0, j)          # la submatriz A_1j (j desde 0); su det es el menor
    C = (-1) ** j * menor.det()
    print(f"j = {j + 1}: A_1{j + 1} = {menor.tolist()}   det {menor.det()}   C_1{j + 1} = {C}"
          f"   a_1{j + 1} C_1{j + 1} = {M3[0, j] * C}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
j = 1: A_11 = [[3, 1], [1, 4]]   det 11   C_11 = 11   a_11 C_11 = 0
j = 2: A_12 = [[1, 1], [2, 4]]   det 2   C_12 = -2   a_12 C_12 = -2
j = 3: A_13 = [[1, 3], [2, 1]]   det -5   C_13 = -5   a_13 C_13 = -10
~~~
</details>

Los menores son $11$, $2$ y $-5$; con los signos $+, -, +$, los cofactores son $11$, $-2$ y $-5$, y los
términos, $0 - 2 - 10 = -12$. El primer término es 0 porque $a_{11} = 0$: con un cero en la fila, su
cofactor no hace falta.
<!-- #endregion -->

¿Cuánto cuesta? `mult_eliminacion(n)` cuenta las multiplicaciones y divisiones de la eliminación de la L06
hasta una forma triangular, más las del producto de los pivotes: debajo del pivote de la columna $k$ hay
`debajo` filas, y cada una necesita un multiplicador y una multiplicación por cada una de las `debajo`
entradas a la derecha del pivote.

```python
def mult_eliminacion(n):
    """Multiplicaciones y divisiones de la eliminacion de una n x n hasta una triangular,
    mas las del producto de los n pivotes."""
    m = 0
    for k in range(n - 1):            # la columna del pivote
        debajo = n - k - 1            # filas debajo del pivote, y entradas a su derecha
        m = m + debajo * (1 + debajo)   # por fila: el multiplicador y una por entrada
    return m + (n - 1)                # el producto de los n pivotes


print("n = 3: cofactores", cuenta[0], "  eliminacion", mult_eliminacion(3))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
n = 3: cofactores 9   eliminacion 10
~~~
</details>

Para una $3 \times 3$ el desarrollo por cofactores hace 9 multiplicaciones y la eliminación, 10: casi lo
mismo.
<!-- #endregion -->

**Completa:** cuenta las multiplicaciones de los dos métodos para $n = 2, \ldots, 8$, con matrices de unos
(`np.ones((k, k)).tolist()`; el conteo no depende de las entradas). Para $n = 20$, `det_cofactores`
tardaría demasiado: usa la recursión de la función, $M(k) = k\,(M(k - 1) + 1)$ con $M(1) = 0$, y
calcula cuántos años (de 365.25 días) tardaría una computadora que hace $10^9$ multiplicaciones por segundo. Quita los
`#` y completa.

```python
# for k in range(2, 9):
#     cuenta = [0]
#     det_cofactores(np.ones((k, k)).tolist(), cuenta)
#     print(f"n = {k}: cofactores {cuenta[0]:>6}   eliminacion {____:>4}")
# m = 0
# for k in range(2, 21):
#     m = ____                   # M(k) = k (M(k - 1) + 1)
# anios = ____
# print(f"n = 20: cofactores {m:.2e}, eliminacion {mult_eliminacion(20)}")
# print(f"a 10^9 multiplicaciones por segundo: {anios:.0f} anios")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
n = 2: cofactores      2   eliminacion    3
n = 3: cofactores      9   eliminacion   10
n = 4: cofactores     40   eliminacion   23
n = 5: cofactores    205   eliminacion   44
n = 6: cofactores   1236   eliminacion   75
n = 7: cofactores   8659   eliminacion  118
n = 8: cofactores  69280   eliminacion  175
n = 20: cofactores 4.18e+18, eliminacion 2679
a 10^9 multiplicaciones por segundo: 132 anios
~~~

Una solución:

~~~python
for k in range(2, 9):
    cuenta = [0]
    det_cofactores(np.ones((k, k)).tolist(), cuenta)
    print(f"n = {k}: cofactores {cuenta[0]:>6}   eliminacion {mult_eliminacion(k):>4}")
m = 0
for k in range(2, 21):
    m = k * (m + 1)                   # M(k) = k (M(k - 1) + 1)
anios = m / 1e9 / (3600 * 24 * 365.25)
print(f"n = 20: cofactores {m:.2e}, eliminacion {mult_eliminacion(20)}")
print(f"a 10^9 multiplicaciones por segundo: {anios:.0f} anios")
~~~

Para $n = 2$ y $n = 3$ el desarrollo por cofactores hace menos multiplicaciones; desde $n = 4$ la
eliminación gana, y la distancia crece muy rápido. Desde $n = 3$, el desarrollo hace más de $n!$
multiplicaciones (para
$n = 8$: $69\,280$ contra $8! = 40\,320$); la eliminación, unas $n^3/3$. Para una $20 \times 20$, el
desarrollo necesita $4.18 \times 10^{18}$ multiplicaciones, unos 132 años, y la eliminación, 2679.
Por eso el desarrollo por cofactores es una definición y un método para matrices pequeñas o con muchos
ceros, y la regla de Cramer (Paso 4), que necesita $n + 1$ determinantes, es un resultado teórico.
</details>
<!-- #endregion -->

## Paso 3: las operaciones de fila y las propiedades

Un reemplazo no cambia el determinante, un intercambio le cambia el signo, y multiplicar una fila por
$c$ lo multiplica por $c$. La celda hace la eliminación de $A_3$ de la página de conceptos con las
operaciones de fila de la L06 sobre un arreglo, e imprime el determinante después de cada una.

```python
M = np.array(A3, dtype=float)
print("A3:            det", round(np.linalg.det(M), 10) + 0.0)
M[[0, 1]] = M[[1, 0]]                 # F1 <-> F2
print("F1 <-> F2:     det", round(np.linalg.det(M), 10) + 0.0)
M[2] = M[2] - 2 * M[0]                # F3 -> F3 - 2 F1
print("F3 - 2 F1:     det", round(np.linalg.det(M), 10) + 0.0)
M[2] = M[2] + 5 * M[1]                # F3 -> F3 + 5 F2
print("F3 + 5 F2:     det", round(np.linalg.det(M), 10) + 0.0)
print("forma escalonada:", M.tolist())
print("(-1)^1 por el producto de los pivotes:", -1 * M[0, 0] * M[1, 1] * M[2, 2])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
A3:            det -12.0
F1 <-> F2:     det 12.0
F3 - 2 F1:     det 12.0
F3 + 5 F2:     det 12.0
forma escalonada: [[1.0, 3.0, 1.0], [0.0, 1.0, 2.0], [0.0, 0.0, 12.0]]
(-1)^1 por el producto de los pivotes: -12.0
~~~
</details>

El intercambio cambia $-12$ en $12$; los dos reemplazos lo dejan en $12$. La forma escalonada es
triangular, con pivotes $1$, $1$ y $12$, y su determinante es el producto de la diagonal. Con un
intercambio, $\det A_3 = (-1)^1 \cdot 1 \cdot 1 \cdot 12 = -12$.
<!-- #endregion -->

La matriz de la L08, $A = \begin{pmatrix} 2 & 1 & -1 \\ 4 & 5 & 0 \\ -2 & 8 & 11 \end{pmatrix}$, se
factoriza sin intercambios como $A = LU$ con la diagonal de $U$ igual a $2, 3, 4$: $\det A = 24$.
`scipy.linalg.lu` usa pivoteo parcial (L08) y devuelve $P$, $L$ y $U$ con $A = PLU$. Por la regla del
producto, $\det A = \det P \cdot \det L \cdot \det U$, y $\det L = 1$ (una triangular con unos en la
diagonal); $\det P$ es $1$ o $-1$, según el número de intercambios. `np.diag` saca la diagonal de una
matriz (L05).

```python
A8 = np.array([[2, 1, -1],
               [4, 5, 0],
               [-2, 8, 11]])
P8, L8, U8 = scipy.linalg.lu(A8)
print("P:", P8.tolist())
print("diagonal de U:", np.round(np.diag(U8), 4))
print("det P:", round(np.linalg.det(P8), 10) + 0.0)
print("det P por el producto de la diagonal de U:",
      round(np.linalg.det(P8) * U8[0, 0] * U8[1, 1] * U8[2, 2], 10))
print("np.linalg.det(A8):", round(np.linalg.det(A8), 10))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
P: [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
diagonal de U: [ 4.     10.5     0.5714]
det P: 1.0
det P por el producto de la diagonal de U: 24.0
np.linalg.det(A8): 24.0
~~~
</details>

SciPy intercambió filas, así que su $U$ no es la de la L08: su diagonal es $4$, $10.5$ y $0.5714$. $P$
reordena las tres filas con dos intercambios, y $\det P = 1$. El producto de la diagonal de $U$ por
$\det P$ es $24$, el mismo determinante: la factorización cambia, el determinante no.
<!-- #endregion -->

**Completa:** comprueba las propiedades en dos matrices de $3 \times 3$ con entradas enteras al azar
(con semilla, para que salgan siempre las mismas): $\det(AB) = \det A \det B$, $\det A^T = \det A$,
$\det(2A) = 2^3\det A$, y que $\det(A + B)$ no es $\det A + \det B$. Quita los `#` y completa.

```python
# rng = np.random.default_rng(4031)
# Ar = rng.integers(-3, 4, size=(3, 3))
# Br = rng.integers(-3, 4, size=(3, 3))
# d = np.linalg.det
# print("Ar =", Ar.tolist(), "  Br =", Br.tolist())
# print("det Ar =", round(d(Ar), 6) + 0.0, "  det Br =", round(d(Br), 6) + 0.0)
# print("det(Ar Br) =", round(d(Ar @ Br), 6) + 0.0, "  det Ar det Br =", round(d(Ar) * d(Br), 6) + 0.0)
# print("det(Ar^T) =", round(____, 6) + 0.0)
# print("det(2 Ar) =", round(d(2 * Ar), 6) + 0.0, "  2^3 det Ar =", round(8 * d(Ar), 6) + 0.0)
# print("det(Ar + Br) =", round(d(Ar + Br), 6) + 0.0, "  det Ar + det Br =", round(____, 6) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Ar = [[-3, 1, 3], [1, -2, -3], [-3, 3, -1]]   Br = [[2, -1, 0], [1, 3, -2], [3, 3, 1]]
det Ar = -32.0   det Br = 25.0
det(Ar Br) = -800.0   det Ar det Br = -800.0
det(Ar^T) = -32.0
det(2 Ar) = -256.0   2^3 det Ar = -256.0
det(Ar + Br) = 6.0   det Ar + det Br = -7.0
~~~

Una solución:

~~~python
rng = np.random.default_rng(4031)
Ar = rng.integers(-3, 4, size=(3, 3))
Br = rng.integers(-3, 4, size=(3, 3))
d = np.linalg.det
print("Ar =", Ar.tolist(), "  Br =", Br.tolist())
print("det Ar =", round(d(Ar), 6) + 0.0, "  det Br =", round(d(Br), 6) + 0.0)
print("det(Ar Br) =", round(d(Ar @ Br), 6) + 0.0, "  det Ar det Br =", round(d(Ar) * d(Br), 6) + 0.0)
print("det(Ar^T) =", round(d(Ar.T), 6) + 0.0)
print("det(2 Ar) =", round(d(2 * Ar), 6) + 0.0, "  2^3 det Ar =", round(8 * d(Ar), 6) + 0.0)
print("det(Ar + Br) =", round(d(Ar + Br), 6) + 0.0, "  det Ar + det Br =", round(d(Ar) + d(Br), 6) + 0.0)
~~~

El producto cumple la regla: $(-32)(25) = -800$. La transpuesta tiene el mismo determinante. Multiplicar
la matriz entera por 2 multiplica cada una de sus 3 filas por 2, así que el determinante se multiplica por
$2^3 = 8$, no por 2. Y $\det(A_r + B_r) = 6$, mientras que $\det A_r + \det B_r = -7$: el determinante no
respeta la suma.
</details>
<!-- #endregion -->

## Paso 4: invertibilidad, volumen y la regla de Cramer

Una matriz cuadrada es invertible exactamente cuando su determinante no es 0. Con un parámetro, SymPy
calcula el determinante como una expresión en $k$: `sp.symbols("k")` crea la letra (L11),
`.det()` da el determinante, `sp.solve(expr, k)` da la lista de valores de $k$ que hacen
`expr` igual a 0, y `.subs(k, 9)` pone $k = 9$ (L12).

```python
k = sp.symbols("k")
Ak = sp.Matrix([[1, 2, 3],
                [4, 5, 6],
                [7, 8, k]])
det_k = Ak.det()
print("det =", det_k, "  es 0 si k =", sp.solve(det_k, k))
A9 = Ak.subs(k, 9)
print("k = 9: det", A9.det(), "  rango", A9.rank(), "  Nul:", [list(v) for v in A9.nullspace()])
A10 = Ak.subs(k, 10)
print("k = 10: det", A10.det(), "  rango", A10.rank())
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
det = 27 - 3*k   es 0 si k = [9]
k = 9: det 0   rango 2   Nul: [[1, -2, 1]]
k = 10: det -3   rango 3
~~~
</details>

$\det = 27 - 3k$ es 0 solo para $k = 9$. Ahí el rango es 2 y $\operatorname{Nul}$ está generado por
$(1, -2, 1)$: la primera columna menos dos veces la segunda más la tercera da $\mathbf{0}$, así que
las tres columnas están en un plano. Para cualquier otro $k$, como $k = 10$, la matriz es invertible.
<!-- #endregion -->

En $\mathbb{R}^3$, $\lvert\det A\rvert$ es el factor de volumen: el cubo unitario, de volumen 1, va al
paralelepípedo de las columnas de $A$, de volumen $\lvert\det A\rvert$. `ConvexHull(P)` calcula el menor
sólido convexo que contiene los puntos de `P`, y en $\mathbb{R}^3$ `.volume` es su volumen (en el plano, su
área: el Paso 5 lo usa así). La imagen del cubo es el menor sólido convexo que contiene sus ocho vértices,
así que `ConvexHull` mide su volumen.

```python
V = np.array([[2, 1, 0],
              [0, 1, 1],
              [0, 0, 3]])
cubo = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                 [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]])   # los 8 vertices del cubo unitario
imagen = cubo @ V.T
print("det V:", round(np.linalg.det(V), 10))
print("volumen del cubo:", ConvexHull(cubo).volume)
print("volumen de su imagen:", round(ConvexHull(imagen).volume, 10))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
det V: 6.0
volumen del cubo: 1.0
volumen de su imagen: 6.0
~~~
</details>

$V$ es triangular: $\det V = 2 \cdot 1 \cdot 3 = 6$, y la imagen del cubo tiene volumen 6. Su base es el
paralelogramo de $(2, 0, 0)$ y $(1, 1, 0)$, de área 2, y su altura es 3.
<!-- #endregion -->

El dibujo, con ejes en 3D: `plt.figure` crea una figura vacía, `fig.add_subplot(projection="3d")` le
pone un eje con tres coordenadas, `ax.plot(x, y, z)` traza en él, y `ax.set_zlim` fija el rango del
tercer eje, como `set_xlim` el del primero. `dibuja_cubo` traza las 12 aristas del cubo y las de su imagen, y las
tres columnas de la matriz.

```python
ARISTAS = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7),
           (0, 4), (1, 5), (2, 6), (3, 7)]      # pares de vertices que difieren en una coordenada


def dibuja_cubo(M, ax=None, titulo=None):
    """El cubo unitario (gris) y su imagen por la 3 x 3 M (naranja), con las columnas de M
    (azul, rojo, verde). Devuelve el eje."""
    M = np.array(M, dtype=float)
    if ax is None:
        fig = plt.figure(figsize=(5, 5))
        ax = fig.add_subplot(projection="3d")
    img = cubo @ M.T
    for i, j in ARISTAS:
        ax.plot(cubo[[i, j], 0], cubo[[i, j], 1], cubo[[i, j], 2], color="gray")
        ax.plot(img[[i, j], 0], img[[i, j], 1], img[[i, j], 2], color="tab:orange")
    for c, color in zip(range(3), ["tab:blue", "tab:red", "tab:green"]):
        ax.plot([0, M[0, c]], [0, M[1, c]], [0, M[2, c]], color=color, lw=3)
    if titulo is not None:
        ax.set_title(titulo)
    return ax


ax = dibuja_cubo(V, titulo="el cubo unitario y su imagen por V: volumen 6")
ax.set_xlim(0, 3)
ax.set_ylim(0, 3)
ax.set_zlim(0, 3)
plt.show()
```

<!-- #region -->
El cubo gris se convierte en el paralelepípedo naranja: la base se inclina en el plano $z = 0$ (la
columna azul, $(2, 0, 0)$, y la roja, $(1, 1, 0)$) y la tercera arista, la verde, $(0, 1, 3)$, lo levanta
hasta la altura 3. Con $k = 9$ la matriz de arriba manda el cubo a un sólido plano, de volumen 0.
<!-- #endregion -->

La **regla de Cramer** escribe la solución de $A\mathbf{x} = \mathbf{b}$, si $\det A \neq 0$, como
$x_i = \det A_i(\mathbf{b}) / \det A$, con $A_i(\mathbf{b})$ la matriz $A$ con la columna $i$ cambiada por
$\mathbf{b}$. La adjunta, que la página de conceptos presenta en "Para leer después", da la inversa:
$A^{-1} = \operatorname{adj} A / \det A$. `M.adjugate()` la calcula en SymPy.

```python
adj = M3.adjugate()
print("adj A3 =", adj.tolist())
print("adj A3 / det A3 es la inversa:", adj / M3.det() == M3.inv())
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
adj A3 = [[11, -2, -5], [-2, -4, 2], [-5, 2, -1]]
adj A3 / det A3 es la inversa: True
~~~
</details>

La primera columna de $\operatorname{adj} A_3$ son los cofactores de la primera fila del Paso 2, $11$,
$-2$ y $-5$: la adjunta tiene los cofactores $C_{ij}$ en la posición $(j, i)$.
<!-- #endregion -->

**Completa:** escribe `cramer(A, b)`, que resuelve $A\mathbf{x} = \mathbf{b}$ con la regla de Cramer, y
compárala con `np.linalg.solve` en $A_3\mathbf{x} = (3, 0, 9)$. Quita los `#` y completa.

```python
# def cramer(A, b):
#     """La solucion de A x = b por la regla de Cramer (A cuadrada, det A distinto de 0)."""
#     A = np.array(A, dtype=float)
#     detA = np.linalg.det(A)
#     x = []
#     for i in range(len(b)):
#         Ai = A.copy()
#         Ai[:, i] = b                  # A_i(b): A con la columna i cambiada por b
#         x.append(____ / detA)
#     return np.array(x)
#
#
# b3 = np.array([3, 0, 9])
# print("Cramer:", np.round(cramer(A3, b3), 10) + 0.0)
# print("solve: ", np.round(np.linalg.solve(np.array(A3), b3), 10) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Cramer: [ 1. -1.  2.]
solve:  [ 1. -1.  2.]
~~~

Una solución:

~~~python
def cramer(A, b):
    """La solucion de A x = b por la regla de Cramer (A cuadrada, det A distinto de 0)."""
    A = np.array(A, dtype=float)
    detA = np.linalg.det(A)
    x = []
    for i in range(len(b)):
        Ai = A.copy()
        Ai[:, i] = b                  # A_i(b): A con la columna i cambiada por b
        x.append(np.linalg.det(Ai) / detA)
    return np.array(x)


b3 = np.array([3, 0, 9])
print("Cramer:", np.round(cramer(A3, b3), 10) + 0.0)
print("solve: ", np.round(np.linalg.solve(np.array(A3), b3), 10) + 0.0)
~~~

Los tres determinantes son $\det A_1(\mathbf{b}) = -12$, $\det A_2(\mathbf{b}) = 12$ y
$\det A_3(\mathbf{b}) = -24$; divididos entre $\det A_3 = -12$ dan $\mathbf{x} = (1, -1, 2)$, la misma
solución que `np.linalg.solve`. `cramer` calcula $n + 1$ determinantes; con el desarrollo por
cofactores, para una $3 \times 3$ son 4 determinantes de 9 multiplicaciones, 36, contra las 17 multiplicaciones y divisiones de resolver
el sistema por eliminación y sustitución hacia atrás, y la diferencia crece con $n$.
</details>
<!-- #endregion -->

## Paso 5: el determinante con los pingüinos

La nube $Z$ no es un cuadrado ni un círculo. Su **envolvente convexa** es el menor polígono convexo que
la contiene, el que formaría una liga estirada alrededor de los puntos. `ConvexHull(Z)` la calcula:
`.vertices` son los índices de los pingüinos que forman sus esquinas, en orden contra las manecillas,
y en el plano `.volume` es su área (y `.area`, su perímetro: los nombres piensan en tres dimensiones).

```python
casco = ConvexHull(Z)
borde = Z[casco.vertices]             # los vertices del casco, en orden contra las manecillas
print("vertices del casco:", len(casco.vertices))
print("area: ConvexHull", round(casco.volume, 4), "  area_poligono", round(area_poligono(borde), 4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
vertices del casco: 10
area: ConvexHull 8.7901   area_poligono 8.7901
~~~
</details>

La envolvente tiene 10 esquinas, 10 pingüinos, y área 8.7901 medida de las dos maneras.
<!-- #endregion -->

La imagen de un polígono por una matriz es el polígono de las imágenes de sus vértices, así que el área
de la envolvente transformada se mide con `area_poligono(borde @ M.T)`. La celda la compara con el
determinante, para las transformaciones de la L13 y la matriz $A$ del Paso 1.

```python
u = np.array([1, 1]) / np.sqrt(2)
mapas = {
    "rotacion 45": rotacion(45),
    "reflexion eje x": catalogo["reflexion eje x"],
    "cizalla (1 1; 0 1)": catalogo["cizalla (1 1; 0 1)"],
    "escala diag(2, 1/2)": catalogo["escala diag(2, 1/2)"],
    "A = (3 1; 1 2)": A,
    "proyeccion sobre u": np.outer(u, u),
}
area_Z = area_poligono(borde)
for nombre, M in mapas.items():
    area = area_poligono(borde @ M.T)          # la imagen del casco: sus vertices por M
    print(f"{nombre:20s} det {round(np.linalg.det(M), 10) + 0.0:+.4f}   area con signo {area:+8.4f}"
          f"   cociente {round(area / area_Z, 10) + 0.0:+.6f}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
rotacion 45          det +1.0000   area con signo  +8.7901   cociente +1.000000
reflexion eje x      det -1.0000   area con signo  -8.7901   cociente -1.000000
cizalla (1 1; 0 1)   det +1.0000   area con signo  +8.7901   cociente +1.000000
escala diag(2, 1/2)  det +1.0000   area con signo  +8.7901   cociente +1.000000
A = (3 1; 1 2)       det +5.0000   area con signo +43.9506   cociente +5.000000
proyeccion sobre u   det +0.0000   area con signo  +0.0000   cociente +0.000000
~~~
</details>

En las seis, el cociente de las áreas con signo es el determinante, a seis decimales, en una región
irregular. La reflexión da área con signo $-8.7901$: sus vértices salen en el sentido de las manecillas.
La proyección manda la nube a una recta y la envolvente a un segmento, de área 0 (`ConvexHull` ni
siquiera acepta esa nube: da un error, porque sus puntos no forman un polígono).
<!-- #endregion -->

El área se conserva con la cizalla, pero los puntos no quedan donde estaban. El dibujo muestra la nube,
su envolvente y la imagen de las dos por la cizalla.

```python
Sh = catalogo["cizalla (1 1; 0 1)"]
fig, ejes = plt.subplots(1, 2, figsize=(9, 4.5), layout="constrained")
for ax, (nombre, M) in zip(ejes, [("Z y su envolvente", np.eye(2)), ("la cizalla: area igual", Sh)]):
    nube = Z @ M.T
    contorno = borde @ M.T
    ax.scatter(nube[:, 0], nube[:, 1], s=8, color="tab:purple", alpha=0.6)
    ax.fill(contorno[:, 0], contorno[:, 1], color="tab:orange", alpha=0.3)
    ax.set_aspect("equal")
    ax.set_title(nombre)
plt.show()
```

<!-- #region -->
La cizalla inclina la nube: cada pingüino se corre en horizontal tanto como vale su masa estandarizada
(a la derecha si es positiva, a la izquierda si es negativa).
La envolvente naranja cambia de forma y conserva el área. Conservar el área no es conservar las
distancias: la L13 contó que la cizalla cambia los vecinos más cercanos de 128 de los 342 pingüinos.
<!-- #endregion -->

Las unidades. En (mm, g) la envolvente mide milímetros por gramos; en (cm, kg), centímetros por
kilogramos. Pasar de una a otra es multiplicar cada pingüino por $D = \operatorname{diag}(1/10, 1/1000)$,
de determinante $10^{-4}$.

```python
casco_mm = ConvexHull(medidas)
en_cm_kg = medidas / np.array([10, 1000])            # aleta en cm, masa en kg
area_mm = casco_mm.volume
area_ck = ConvexHull(en_cm_kg).volume
s = medidas.std(axis=0, ddof=1)
print("los mismos pinguinos en el borde:",
      sorted(casco_mm.vertices) == sorted(casco.vertices))
print(f"(mm, g): {area_mm:.1f}   (cm, kg): {area_ck:.4f}   cociente {area_ck / area_mm:.2e}")
print(f"det diag(1/10, 1/1000) = {np.linalg.det(np.diag([1 / 10, 1 / 1000])):.2e}")
print(f"area (mm, g) / (s_a s_m): {area_mm / (s[0] * s[1]):.4f}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
los mismos pinguinos en el borde: True
(mm, g): 99125.0   (cm, kg): 9.9125   cociente 1.00e-04
det diag(1/10, 1/1000) = 1.00e-04
area (mm, g) / (s_a s_m): 8.7901
~~~
</details>

Los mismos 10 pingüinos forman la envolvente en las dos unidades. Su área pasa de $99\,125\ \text{mm} \cdot \text{g}$ a
$9.9125\ \text{cm} \cdot \text{kg}$: se multiplica por $10^{-4} = \det D$, y los pingüinos no cambiaron. Estandarizar centra,
que solo traslada la nube y no cambia áreas, y divide cada columna por su desviación estándar: el área
se divide entre $s_a s_m$ y queda la $8.7901$ de $Z$.
<!-- #endregion -->

Las matrices de covarianzas. Para dos columnas estandarizadas, la matriz de covarianzas es
$\begin{pmatrix} 1 & r \\ r & 1 \end{pmatrix}$, así que su determinante es $1 - r^2$. Un cambio de
unidades multiplica cada covarianza por los factores de sus dos variables (L04): la matriz pasa de $C$ a
$DCD$, y por la regla del producto su determinante se multiplica por $(\det D)^2$.

```python
r = np.corrcoef(aleta, masa)[0, 1]
C_Z = np.cov(Z, rowvar=False)
C_mm = np.cov(medidas, rowvar=False)
C_ck = np.cov(en_cm_kg, rowvar=False)
D = np.diag([1 / 10, 1 / 1000])
print("cov(Z):", np.round(C_Z, 4).tolist())
print(f"det cov(Z) = {np.linalg.det(C_Z):.4f}   1 - r^2 = {1 - r ** 2:.4f}")
print(f"det cov (mm, g) = {np.linalg.det(C_mm):.1f}   det cov (cm, kg) = {np.linalg.det(C_ck):.6f}")
print("cov (cm, kg) es D cov (mm, g) D:", np.allclose(C_ck, D @ C_mm @ D))
print(f"cociente {np.linalg.det(C_ck) / np.linalg.det(C_mm):.1e}   (det D)^2 = {np.linalg.det(D) ** 2:.1e}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
cov(Z): [[1.0, 0.8712], [0.8712, 1.0]]
det cov(Z) = 0.2410   1 - r^2 = 0.2410
det cov (mm, g) = 30648309.2   det cov (cm, kg) = 0.306483
cov (cm, kg) es D cov (mm, g) D: True
cociente 1.0e-08   (det D)^2 = 1.0e-08
~~~
</details>

Con $r = 0.8712$, $\det\operatorname{cov}(Z) = 1 - r^2 = 0.2410$. El de la matriz en (mm, g) es
$30\,648\,309.2$, y en (cm, kg), $0.306483$: $10^{-8}$ veces menor, el cuadrado de $\det D$. Los
pingüinos y su correlación son los mismos en las dos unidades; solo cambió la escala.
<!-- #endregion -->

**Completa:** un determinante calculado, ¿decide si una matriz es singular? Toma la matriz de
covarianzas de la L08, la de la aleta en mm, la aleta en cm y la masa, y calcula su determinante con
`np.linalg.det`, su rango con `np.linalg.matrix_rank` (que decide con una tolerancia) y su determinante y
rango exactos con SymPy, con las medidas como fracciones (L07). Compárala con la matriz de covarianzas de
la aleta, el largo del pico y la masa en (m, m, kg). Quita los `#` y completa.

```python
# X3 = np.column_stack([aleta, aleta / 10, masa])          # la de la L08: (mm, cm, g)
# C3 = np.cov(X3, rowvar=False)
# print(f"(mm, cm, g): np.linalg.det {np.linalg.det(C3):.2e}   matrix_rank {np.linalg.matrix_rank(C3)}")
# a_e = [sp.Rational(int(v)) for v in aleta]               # la aleta en mm, exacta
# columnas = [a_e, [v / 10 for v in a_e], [sp.Rational(int(v)) for v in masa]]
# centradas = sp.Matrix([[v - sum(col) / n for v in col] for col in columnas]).T   # 342 x 3
# C3_exacta = centradas.T @ centradas / (n - 1)
# print("SymPy, exacto: det", ____, "  rango", C3_exacta.rank())
# pico = completos["bill_length_mm"].to_numpy()
# X_m = np.column_stack([aleta / 1000, pico / 1000, masa / 1000])   # (m, m, kg)
# C_m = np.cov(X_m, rowvar=False)
# print(f"(m, m, kg): np.linalg.det {np.linalg.det(C_m):.2e}   matrix_rank {____}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
(mm, cm, g): np.linalg.det 1.36e-08   matrix_rank 2
SymPy, exacto: det 0   rango 2
(m, m, kg): np.linalg.det 5.18e-10   matrix_rank 3
~~~

Una solución:

~~~python
X3 = np.column_stack([aleta, aleta / 10, masa])          # la de la L08: (mm, cm, g)
C3 = np.cov(X3, rowvar=False)
print(f"(mm, cm, g): np.linalg.det {np.linalg.det(C3):.2e}   matrix_rank {np.linalg.matrix_rank(C3)}")
a_e = [sp.Rational(int(v)) for v in aleta]               # la aleta en mm, exacta
columnas = [a_e, [v / 10 for v in a_e], [sp.Rational(int(v)) for v in masa]]
centradas = sp.Matrix([[v - sum(col) / n for v in col] for col in columnas]).T   # 342 x 3
C3_exacta = centradas.T @ centradas / (n - 1)
print("SymPy, exacto: det", C3_exacta.det(), "  rango", C3_exacta.rank())
pico = completos["bill_length_mm"].to_numpy()
X_m = np.column_stack([aleta / 1000, pico / 1000, masa / 1000])   # (m, m, kg)
C_m = np.cov(X_m, rowvar=False)
print(f"(m, m, kg): np.linalg.det {np.linalg.det(C_m):.2e}   matrix_rank {np.linalg.matrix_rank(C_m)}")
~~~

La matriz de la L08 es exactamente singular: la columna en cm es la de mm dividida entre 10, y SymPy da
determinante 0 y rango 2. `np.linalg.det` da $1.36 \times 10^{-8}$, que no es 0: es un número del tamaño
del redondeo, y en otra computadora puede salir otro. La matriz en (m, m, kg) es invertible (rango 3)
y su determinante calculado, $5.18 \times 10^{-10}$, es más pequeño. Un determinante calculado no decide
si una matriz es singular, y su tamaño no dice qué tan cerca está de serlo: un cambio de unidades lo
multiplica a voluntad. Lo decide el rango exacto.
</details>
<!-- #endregion -->

## Tu turno

### Ejercicio 1: el área de un terreno

Un terreno tiene cinco esquinas, en metros: $(0, 0)$, $(40, 0)$, $(55, 30)$, $(20, 50)$ y $(-5, 25)$, en
el orden del borde contra las manecillas (las coordenadas son inventadas).

1. Calcula su área con `area_poligono`, y con las esquinas al revés.
2. Las notas de un agrimensor listan las esquinas en el orden en que las caminó: 1, 2, 4, 3, 5. Calcula
   el área con ese orden. ¿Es el área del terreno?
3. En cada esquina del recorrido, el **giro** es el determinante
   $\det(\mathbf{p}_{i+1} - \mathbf{p}_i,\ \mathbf{p}_{i+2} - \mathbf{p}_{i+1})$ de los dos lados que se
   encuentran ahí: positivo si el camino dobla a la izquierda, negativo si dobla a la derecha. Escribe
   `giros(P)`, que da los $N$ giros de un recorrido de $N$ esquinas (después de la última vuelve a la
   primera: usa `%`, el residuo de la división, para los índices), y compara los dos órdenes. ¿Cuál lista
   de esquinas puedes creer?

```python
esquinas = np.array([[0, 0], [40, 0], [55, 30], [20, 50], [-5, 25]])   # metros (inventadas)
caminado = esquinas[[0, 1, 3, 2, 4]]                     # el orden 1, 2, 4, 3, 5
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
area: 2050.0   al reves: -2050.0
orden caminado: 687.5
giros, orden verdadero: [1200, 1350, 1375, 750, 1000]
giros, orden caminado:  [2000, -1350, -1375, 1525, 1000]
~~~

Una solución:

~~~python
def giros(P):
    """El determinante de giro det(p_(i+1) - p_i, p_(i+2) - p_(i+1)) para i = 1, ..., N."""
    N = len(P)
    lista = []
    for i in range(N):
        u = P[(i + 1) % N] - P[i]
        v = P[(i + 2) % N] - P[(i + 1) % N]
        lista.append(int(u[0] * v[1] - u[1] * v[0]))     # ad - bc, en enteros
    return lista


print("area:", area_poligono(esquinas), "  al reves:", area_poligono(esquinas[::-1]))
print("orden caminado:", area_poligono(caminado))
print("giros, orden verdadero:", giros(esquinas))
print("giros, orden caminado: ", giros(caminado))
~~~

- El terreno mide $2050\ \text{m}^2$. Al revés, la fórmula da $-2050$: el signo dice en qué sentido se
  recorrió el borde, no el tamaño.
- En el orden caminado la fórmula da $687.5$, un número que no es el área: el camino de la esquina 2
  a la 4 y el de la 3 a la 5 se cruzan. El recorrido encierra dos regiones, una contra las manecillas y
  otra a favor, y la fórmula resta el área de la segunda.
- En el orden verdadero los cinco giros son positivos: el recorrido dobla siempre a la izquierda, como
  el borde de un terreno convexo recorrido contra las manecillas. En el orden caminado hay dos giros
  negativos: el camino dobla a la derecha y se cruza. La fórmula necesita las esquinas en el orden del
  borde. En un terreno convexo, como este, un giro con el signo cambiado avisa que la lista no está en
  ese orden. Lo contrario no vale: en el orden 1, 3, 5, 2, 4 los cinco giros son positivos y la cuenta
  da 1262.5; hay que saber además que los lados no se cruzan.
</details>
<!-- #endregion -->

### Ejercicio 2: un parámetro y una matriz diagonal grande

1. ¿Para qué valores de $k$ es singular $B = \begin{pmatrix} k & 1 & 1 \\ 1 & k & 1 \\ 1 & 1 & k
   \end{pmatrix}$? Usa `sp.solve`, y da el rango de $B$ en cada uno.
2. $0.1\,I_{400}$, la identidad de $400 \times 400$ por $0.1$, es invertible: su inversa es $10\,I_{400}$, y
   su determinante es exactamente $0.1^{400} = 10^{-400}$. Calcula `np.linalg.det(0.1 * np.eye(400))`.
   `np.linalg.slogdet(M)` da dos números, el signo del determinante y el logaritmo natural de su valor
   absoluto, sin calcular el determinante mismo; compáralos con $400 \ln 0.1$
   (`np.log` es el logaritmo natural).

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
det = k**3 - 3*k + 2   es 0 si k = [-2, 1]
k = -2: rango 2
k = 1: rango 1
np.linalg.det: 0.0
slogdet: signo 1.0   logaritmo -921.03   400 log(0.1) = -921.03
~~~

Una solución:

~~~python
Bk = sp.Matrix([[k, 1, 1],
                [1, k, 1],
                [1, 1, k]])
print("det =", Bk.det(), "  es 0 si k =", sp.solve(Bk.det(), k))
for valor in sp.solve(Bk.det(), k):
    print(f"k = {valor}: rango {Bk.subs(k, valor).rank()}")
I400 = 0.1 * np.eye(400)
signo, logdet = np.linalg.slogdet(I400)
print("np.linalg.det:", np.linalg.det(I400))
print("slogdet: signo", signo, f"  logaritmo {logdet:.2f}", f"  400 log(0.1) = {400 * np.log(0.1):.2f}")
~~~

- $\det B = k^3 - 3k + 2 = (k - 1)^2(k + 2)$, que es 0 para $k = 1$ y $k = -2$. Con $k = 1$ las tres filas
  son iguales y el rango es 1; con $k = -2$, el rango es 2. Para cualquier otro $k$, $B$ es invertible.
- `np.linalg.det` da $0.0$ para una matriz invertible: $10^{-400}$ es más pequeño que el menor número
  positivo que guarda el punto flotante, y el producto se redondea a 0. `slogdet` da el
  signo $1$ y el logaritmo $-921.03 = 400 \ln 0.1$, sin perder nada. Otra vez, el número calculado no
  decide la singularidad.
</details>
<!-- #endregion -->

### Ejercicio 3: predice antes de calcular

Escoge una matriz $W$ de $3 \times 3$. Antes de calcular con la computadora, predice a mano el volumen de
la imagen del cubo (por ejemplo, desarrollando a lo largo de una línea con ceros) y si $W$ invierte la
orientación. Comprueba con `np.linalg.det`, con
`ConvexHull(cubo @ W.T).volume` y con `dibuja_cubo(W)`. Después predice $\det(VW)$ y $\det(WV)$, con la
$V$ del Paso 4, y compruébalos.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

Una respuesta posible, con $W = \begin{pmatrix} 1 & 2 & 0 \\ 0 & 1 & 0 \\ 1 & 0 & -2 \end{pmatrix}$:

~~~text
det W: -2.0
volumen de la imagen del cubo: 2.0
det(V W): -12.0   det(W V): -12.0
~~~

~~~python
W = np.array([[1, 2, 0],
              [0, 1, 0],
              [1, 0, -2]])
print("det W:", round(np.linalg.det(W), 10))
print("volumen de la imagen del cubo:", round(ConvexHull(cubo @ W.T).volume, 10))
print("det(V W):", round(np.linalg.det(V @ W), 10), "  det(W V):", round(np.linalg.det(W @ V), 10))
dibuja_cubo(W, titulo="W: volumen 2, orientacion invertida")
plt.show()
~~~

La predicción: la tercera columna, $(0, 0, -2)$, tiene dos ceros, así que conviene desarrollar a lo
largo de ella: $\det W = -2 \det\begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix} = -2$. El volumen de la
imagen del cubo es $2$, y el signo negativo dice que $W$ invierte la orientación. Por la regla del producto, $\det(VW) = \det(WV) = 6 \cdot (-2) = -12$, aunque
$VW \neq WV$: los factores de volumen se multiplican en cualquier orden.
</details>
<!-- #endregion -->

## Resumen

- `np.linalg.det` calcula el determinante en punto flotante: $5.000000000000001$ para
  $\begin{pmatrix} 3 & 1 \\ 1 & 2 \end{pmatrix}$. `sp.Matrix(...).det()` lo da exacto, también con un
  parámetro.
- $\lvert\det A\rvert$ es el factor por el que $A$ multiplica las áreas, de cualquier región: el cuadrado,
  el polígono de 200 lados y la envolvente de los pingüinos. El signo dice si $A$ voltea el plano; con
  `area_poligono`, el área con signo lo muestra en el orden de los vértices.
- El desarrollo por cofactores es la definición y sirve para matrices pequeñas o con ceros: desde
  $n = 3$ hace más de $n!$ multiplicaciones, y la eliminación, unas $n^3/3$. Por eliminación,
  $\det A = (-1)^s$ por el producto de la diagonal de una forma escalonada obtenida con $s$
  intercambios y reemplazos.
- $\det(AB) = \det A \det B$ y $\det A^T = \det A$; $\det(cA) = c^n\det A$; $\det(A + B)$ en general no
  es $\det A + \det B$.
- $\det A \neq 0$ exactamente cuando $A$ es invertible; en $\mathbb{R}^3$, $\lvert\det A\rvert$ es el factor
  de volumen. La regla de Cramer escribe la solución con determinantes; es un resultado teórico.
- Un cambio de unidades multiplica el área de la nube por $\det D$ y el determinante de la matriz de
  covarianzas por $(\det D)^2$, sin cambiar a los pingüinos. Un determinante calculado no decide la
  singularidad: $1.36 \times 10^{-8}$ para una matriz singular, $0.0$ para una invertible. Lo decide el
  rango exacto.
- La Unidad V mide qué tan cerca de ser singular está una matriz con otro número, el número de condición.
