---
title: "Lab: Sistemas y eliminación"
unit: "II"
lesson: 6
type: lab
tags: [sistemas de ecuaciones lineales, eliminación gaussiana, forma escalonada reducida, numpy, sympy, pinguinos, punto flotante]
difficulty: introductory
duration: "60 mins"
---

# Lab: Sistemas y eliminación

**Meta:** resolver sistemas con `np.linalg.solve`, hacer la eliminación de la panadería paso a
paso con operaciones de fila sobre un arreglo, comprobar la forma escalonada reducida con SymPy,
ajustar rectas exactas por pares de pingüinos y ver qué hace un pivote muy pequeño. Acompaña a la
página de conceptos
[Sistemas de ecuaciones lineales: eliminación gaussiana y forma escalonada reducida](l06_concept_eliminacion_gaussiana.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u02_matrices_sistemas/l06_lab_eliminacion_gaussiana.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy, pandas, SymPy y Matplotlib. SymPy hace
cuentas exactas, con fracciones; aquí sirve para comprobar el trabajo a mano. La celda de
preparación importa las bibliotecas, fija la semilla y carga los pingüinos de Palmer (licencia
CC0), la misma copia de la Unidad I. Ejecútala cada vez que abras el laboratorio.

```python
# Preparacion: bibliotecas, semilla y datos. Seguro de ejecutar de nuevo.
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
import matplotlib.pyplot as plt

rng = np.random.default_rng(4031)

# Los pinguinos de Palmer (Gorman, Williams y Fraser, 2014; CC0), la copia de la Unidad I.
RUTA = Path("../u01_vectores/data/penguins.csv")
URL = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u01_vectores/data/penguins.csv"
pinguinos = pd.read_csv(RUTA if RUTA.exists() else URL)

# Las cuatro medidas; se descartan los 2 pinguinos que no tienen medidas.
VARIABLES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
completos = pinguinos.dropna(subset=VARIABLES).reset_index(drop=True)
medidas = completos[VARIABLES].to_numpy()
n = len(medidas)

print("pinguinos:", medidas.shape)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos: (342, 4)
~~~
</details>

`medidas` es la matriz de datos de la Unidad I: 342 pingüinos por 4 variables, el largo y la
profundidad del pico (mm), el largo de la aleta (mm) y la masa (g).
<!-- #endregion -->

## Paso 1: un sistema, con NumPy

Las notas de la página de conceptos: dos estudiantes, con sus notas del salón y del hogar en las
filas de `A`, y sus notas del examen en `b`. `np.linalg.solve(A, b)` resuelve $A\mathbf{w} =
\mathbf{b}$. Después se comprueba la solución de las dos maneras: por filas, `A @ w` debe dar `b`;
por columnas, `w[0]` veces la primera columna más `w[1]` veces la segunda también.

```python
A = np.array([[80, 90], [60, 100]])     # salon y hogar de dos estudiantes
b = np.array([83, 72])                   # sus notas del examen
w = np.linalg.solve(A, b)

print("w:", w)
print("por filas, A @ w:", A @ w)
print("por columnas:    ", w[0] * A[:, 0] + w[1] * A[:, 1])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
w: [0.7 0.3]
por filas, A @ w: [83. 72.]
por columnas:     [83. 72.]
~~~
</details>

Los pesos son $0.7$ y $0.3$, el 70-30 de la L05, y las dos comprobaciones dan las notas $83$ y
$72$.
<!-- #endregion -->

## Paso 2: la eliminación de la panadería, paso a paso

`np.linalg.solve` da la respuesta, pero no muestra el camino. Aquí la eliminación de la página de
conceptos se hace con operaciones de fila sobre la matriz aumentada `M`. En NumPy, `M[1]` es la
segunda fila (se cuenta desde 0): `M[1] = 2 * M[1]` es el escalamiento $F_2 \to 2F_2$, y
`M[[0, 1]] = M[[1, 0]]` intercambia las dos primeras filas. Cada columna antes de la última es una
receta (pan, bizcocho, galletas), cada fila un ingrediente (harina, azúcar, mantequilla), y la
última columna, lo que se usó el lunes.

```python
M = np.array([[2, 1, 1, 9],
              [0.5, 1, 0.5, 3.5],
              [0.5, 0.5, 1, 4]])        # la matriz aumentada de la panaderia
M[1] = 2 * M[1]                         # F2 -> 2 F2
M[2] = 2 * M[2]                         # F3 -> 2 F3
M[[0, 1]] = M[[1, 0]]                   # F1 <-> F2
print(M)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[1. 2. 1. 7.]
 [2. 1. 1. 9.]
 [1. 1. 2. 8.]]
~~~
</details>

Es la matriz de la página de conceptos después del primer intercambio: los decimales se fueron, y
la columna 1 tiene un 1 como pivote.
<!-- #endregion -->

Ahora los reemplazos: `M[1] = M[1] - 2 * M[0]` es $F_2 \to F_2 - 2F_1$. La última línea comprueba
que $(3, 1, 2)$, la solución del lunes, sigue siendo solución del sistema nuevo: la parte de los
coeficientes por $(3, 1, 2)$ debe dar la última columna.

```python
M[1] = M[1] - 2 * M[0]                  # F2 -> F2 - 2 F1
M[2] = M[2] - M[0]                      # F3 -> F3 - F1
M[[1, 2]] = M[[2, 1]]                   # F2 <-> F3
print(M)
print(M[:, :3] @ np.array([3, 1, 2]), M[:, 3])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[ 1.  2.  1.  7.]
 [ 0. -1.  1.  1.]
 [ 0. -3. -1. -5.]]
[ 7.  1. -5.] [ 7.  1. -5.]
~~~
</details>

La columna 1 ya tiene ceros debajo del pivote, y la columna 2 tiene el pivote $-1$. Los dos
vectores de la última línea son iguales: las ecuaciones cambiaron, la solución no. Es el teorema
de la página de conceptos.
<!-- #endregion -->

Falta un reemplazo para hacer cero el $-3$ debajo del pivote de la columna 2. Completa la línea
marcada, quita los `#` y ejecuta: las otras líneas hacen la sustitución hacia atrás, de la última
fila a la primera.

```python
# M[2] = ____                           # <- completa: F3 -> F3 - 3 F2
# t3 = M[2, 3] / M[2, 2]
# t2 = (M[1, 3] - M[1, 2] * t3) / M[1, 1]
# t1 = (M[0, 3] - M[0, 1] * t2 - M[0, 2] * t3) / M[0, 0]
# print(M)
# print("tandas:", t1, t2, t3)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[ 1.  2.  1.  7.]
 [ 0. -1.  1.  1.]
 [ 0.  0. -4. -8.]]
tandas: 3.0 1.0 2.0
~~~
</details>

Una solución para la línea marcada:

~~~python
M[2] = M[2] - 3 * M[1]
~~~

La forma escalonada de la página de conceptos, y la misma respuesta: 3 tandas de pan, 1 de
bizcocho y 2 de galletas. `t3` sale de la última fila; `t2` y `t1`, de despejar en las filas de
arriba.
<!-- #endregion -->

La comprobación, con la matriz `R` de la L05 (una fila por receta, una columna por ingrediente):
el sistema es $R^T\mathbf{t} = (9, 3.5, 4)$, y `np.linalg.solve` debe dar las mismas tandas.

```python
R = np.array([[2, 0.5, 0.5], [1, 1, 0.5], [1, 0.5, 1]])   # recetas x ingredientes (L05)
lunes = np.array([9, 3.5, 4])
print("np.linalg.solve:", np.linalg.solve(R.T, lunes))
print("R.T @ (3, 1, 2):", R.T @ np.array([3, 1, 2]))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
np.linalg.solve: [3. 1. 2.]
R.T @ (3, 1, 2): [9.  3.5 4. ]
~~~
</details>

`R.T @ (3, 1, 2)` es la comprobación por columnas: 3 veces los ingredientes del pan, más 1 vez los
del bizcocho, más 2 veces los de las galletas, son los ingredientes del lunes.
<!-- #endregion -->

**Una trampa: arreglos de enteros.** `M` tenía decimales (el 0.5), así que NumPy la guardó como
números decimales. Si la matriz tiene solo enteros, NumPy la guarda como enteros, y cada fila nueva
se trunca al guardarla, sin avisar.

```python
E = np.array([[2, 1, 1, 9], [1, 2, 1, 7], [1, 1, 2, 8]])   # solo enteros
E[1] = E[1] - 0.5 * E[0]                # F2 -> F2 - (1/2) F1
print(E.dtype, E[1])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
int64 [0 1 0 2]
~~~
</details>

La fila correcta es $(0, 1.5, 0.5, 2.5)$, pero `E` es de enteros (`int64`) y guardó $(0, 1, 0,
2)$. Para eliminar, crea la matriz con `dtype=float`, por ejemplo
`np.array([[2, 1, 1, 9], ...], dtype=float)`.
<!-- #endregion -->

## Paso 3: la forma escalonada reducida, con SymPy

`sp.Matrix` es una matriz de SymPy, que hace las cuentas con fracciones exactas. Su método
`.rref()` da dos cosas: la forma escalonada reducida y la lista de las columnas pivote, contadas
desde 0.

```python
Mb = sp.Matrix([[2, 1, 1, 9], [1, 2, 1, 7], [1, 1, 2, 8]])
F, pivotes = Mb.rref()
print(F)
print("columnas pivote:", pivotes)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Matrix([[1, 0, 0, 3], [0, 1, 0, 1], [0, 0, 1, 2]])
columnas pivote: (0, 1, 2)
~~~
</details>

Es la forma reducida de la página de conceptos, a la que se llegó con Gauss-Jordan: la identidad a
la izquierda y la solución $(3, 1, 2)$ en la última columna. Las columnas pivote son las tres
primeras.
<!-- #endregion -->

Con fracciones exactas, SymPy no redondea. Completa las líneas marcadas, quita los `#` y ejecuta:
la forma reducida del sistema de las notas del Paso 1, y la de una matriz de $3 \times 4$ que tiene
una columna sin pivote.

```python
# notas = sp.Matrix([[80, 90, 83], [60, 100, 72]])
# print(____)                           # <- completa: la forma reducida de notas
# K = sp.Matrix([[1, 2, 1, 1], [2, 4, 0, 6], [3, 6, 1, 7]])
# FK, pivotes_K = ____                  # <- completa
# print(FK)
# print("columnas pivote:", pivotes_K)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Matrix([[1, 0, 7/10], [0, 1, 3/10]])
Matrix([[1, 2, 0, 3], [0, 0, 1, -2], [0, 0, 0, 0]])
columnas pivote: (0, 2)
~~~
</details>

Una solución para las líneas marcadas:

~~~python
print(notas.rref()[0])
FK, pivotes_K = K.rref()
~~~

Los pesos de las notas salen como fracciones exactas, $\frac{7}{10}$ y $\frac{3}{10}$. En `K`, los
pivotes están en las columnas 0 y 2 (contadas desde 0, como en Python), la 1 y la 3 de la página de conceptos: la segunda y
la cuarta columnas no tienen pivote, y la última fila es de ceros. Si `K` fuera la matriz aumentada
de un sistema con tres incógnitas, la segunda incógnita no tendría pivote: es uno de los casos de
la L07.
<!-- #endregion -->

## Paso 4: una recta por dos pingüinos

En la página de conceptos, la recta $\text{masa} = w_0 + w_1 \cdot \text{aleta}$ que pasa por los
dos primeros pingüinos sale de un sistema de $2 \times 2$. La función `recta_por(i, j)` arma ese
sistema para los pingüinos `i` y `j` y lo resuelve. Después se compara cada recta con la de la
L05 por el **error medio**, cuánto se aleja en promedio la predicción de la masa medida en los 342
pingüinos, como en la L05. En el `print`, `f"({i}, {j}): w ="` es una cadena con formato
(*f-string*): Python pone el valor de `i` y de `j` en lugar de `{i}` y `{j}`.

```python
aleta = medidas[:, 2]
masa = medidas[:, 3]
Xa = np.column_stack([np.ones(n), aleta])       # una columna de unos y la de las aletas


def recta_por(i, j):
    """Los pesos (w0, w1) de la recta que pasa exactamente por los pinguinos i y j."""
    A2 = np.array([[1, aleta[i]], [1, aleta[j]]])
    return np.linalg.solve(A2, np.array([masa[i], masa[j]]))


w_l05 = np.array([-5780, 50])
print("L05:     w =", w_l05, "  error medio:", round(np.abs(Xa @ w_l05 - masa).mean(), 1))
for i, j in [(0, 1), (0, 2), (0, 100)]:
    w2 = recta_por(i, j)
    print(f"({i}, {j}): w =", np.round(w2, 2), "  error medio:",
          round(np.abs(Xa @ w2 - masa).mean(), 1))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
L05:     w = [-5780    50]   error medio: 321.6
(0, 1): w = [1940.   10.]   error medio: 571.6
(0, 2): w = [10214.29   -35.71]   error medio: 1292.6
(0, 100): w = [-4271.59    44.32]   error medio: 496.4
~~~
</details>

La recta por los pingüinos 0 y 1 es la de la página de conceptos, $1940 + 10 \cdot
\text{aleta}$. Cada par da otra recta: con los pingüinos 0 y 2, la pendiente es negativa (más aleta,
menos masa), y el error medio pasa de 1200 g. Ninguna de las tres rectas exactas se acerca al
error de la recta de la L05.
<!-- #endregion -->

La figura muestra los 342 pingüinos, la recta de la L05 y dos de las rectas exactas, con los
pingüinos por los que pasan en negro. `ax.plot(t, ...)` dibuja la recta entre los dos valores de
aleta de `t`, `zorder=3` pone los puntos negros encima de las rectas, y `ax.legend()` pone la
leyenda con el nombre (`label`) de cada recta.

```python
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(aleta, masa, s=10, color="lightgray")
t = np.array([170, 235])
for nombre, ww, color in [("L05", w_l05, "tab:green"),
                          ("por 0 y 1", recta_por(0, 1), "tab:blue"),
                          ("por 0 y 100", recta_por(0, 100), "tab:orange")]:
    ax.plot(t, ww[0] + ww[1] * t, color=color, label=nombre)
ax.scatter(aleta[[0, 1, 100]], masa[[0, 1, 100]], color="black", zorder=3)
ax.set_xlabel("aleta (mm)")
ax.set_ylabel("masa (g)")
ax.legend()
plt.show()
```

**Cómo leer la figura.** La recta azul pasa exactamente por los pingüinos 0 y 1, que están muy
cerca uno del otro, y queda casi horizontal: pasa muy por debajo de los pingüinos más grandes. La
naranja pasa por los pingüinos 0 y 100, más separados: sigue la inclinación de la nube, pero va por
encima de la mayoría. La verde, la de la L05, no pasa exactamente por ninguno, y es la que mejor
sigue la nube.

Con dos variables, aleta y largo del pico, hacen falta tres pesos y tres pingüinos. Completa las
líneas marcadas, quita los `#` y ejecuta: el plano que pasa exactamente por los tres primeros
pingüinos.

```python
# pico = medidas[:, 0]
# X3 = np.column_stack([np.ones(n), aleta, pico])
# w3 = np.linalg.solve(____, ____)      # <- completa: las 3 primeras filas de X3 y de masa
# print("w:", np.round(w3, 2))
# print("predicciones de los 3:", X3[:3] @ w3)
# print("error medio en los 342:", round(np.abs(X3 @ w3 - masa).mean(), 1))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
w: [198900.    650.  -8000.]
predicciones de los 3: [3750. 3800. 3250.]
error medio en los 342: 37567.0
~~~
</details>

Una solución para la línea marcada:

~~~python
w3 = np.linalg.solve(X3[:3], masa[:3])
~~~

El plano acierta exactamente en los tres pingüinos, pero sus pesos son enormes (8000 g menos por
cada milímetro de pico), y en los 342 se equivoca en promedio por más de 37 kg, unas nueve veces la
masa media de un pingüino (4201.8 g, L01). Resolver da los pesos que cumplen **exactamente** las ecuaciones escogidas;
con pocas observaciones, eso depende de cuáles se escojan. En la Unidad V se usan las 342 a la vez.
<!-- #endregion -->

## Paso 5: un pivote muy pequeño

La función `eliminar_2x2` resuelve un sistema de $2 \times 2$ como en la página de conceptos: un
reemplazo y la sustitución hacia atrás, **sin** intercambiar filas. `M.copy()` hace una copia, para
no cambiar la matriz que se le pasa. El sistema `P` tiene el pivote $10^{-20}$ (en Python,
`1e-20`), y su solución exacta está muy cerca de $(1, 1)$. Para cada respuesta se calcula el
residuo $\mathbf{b} - A\mathbf{x}$.

```python
def eliminar_2x2(M):
    """Resuelve el sistema 2 x 2 con matriz aumentada M, sin intercambiar filas."""
    M = M.copy()
    M[1] = M[1] - (M[1, 0] / M[0, 0]) * M[0]     # F2 -> F2 - m F1
    x2 = M[1, 2] / M[1, 1]
    x1 = (M[0, 2] - M[0, 1] * x2) / M[0, 0]
    return np.array([x1, x2])


P = np.array([[1e-20, 1, 1],
              [1, 1, 2]])
A_p, b_p = P[:, :2], P[:, 2]
for nombre, x in [("sin intercambio", eliminar_2x2(P)),
                  ("con intercambio", eliminar_2x2(P[[1, 0]])),
                  ("np.linalg.solve", np.linalg.solve(A_p, b_p))]:
    print(f"{nombre}: x = {x}   residuo b - Ax = {b_p - A_p @ x}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
sin intercambio: x = [0. 1.]   residuo b - Ax = [0. 1.]
con intercambio: x = [1. 1.]   residuo b - Ax = [0. 0.]
np.linalg.solve: x = [1. 1.]   residuo b - Ax = [0. 0.]
~~~
</details>

Sin intercambio, el multiplicador es $10^{20}$, y al redondear se pierden el 1 y el 2 de la
segunda ecuación: sale $x_1 = 0$, y el residuo dice que la segunda ecuación falla por 1. Con el
intercambio, el pivote es 1, y la respuesta es la correcta. `np.linalg.solve` intercambia filas por
su cuenta (pivoteo parcial) y también acierta.
<!-- #endregion -->

## Tu turno

### Ejercicio 1: otra eliminación con NumPy

Resuelve el sistema con operaciones de fila sobre un arreglo, como en el Paso 2, y comprueba la
respuesta con `np.linalg.solve`. Usa `dtype=float`. Sugerencia: después de la columna 1,
intercambia las filas 2 y 3, para que el pivote de la columna 2 sea 1.

$$
\begin{aligned}
x + y + z &= 6 \\
2x - y + z &= 3 \\
x + 2y - z &= 2
\end{aligned}
$$

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[  1.   1.   1.   6.]
 [  0.   1.  -2.  -4.]
 [  0.   0.  -7. -21.]]
solucion: 1.0 2.0 3.0
np.linalg.solve: [1. 2. 3.]
~~~

Una solución:

~~~python
T = np.array([[1, 1, 1, 6],
              [2, -1, 1, 3],
              [1, 2, -1, 2]], dtype=float)
T0 = T.copy()                           # el sistema original, para comprobar
T[1] = T[1] - 2 * T[0]                  # F2 -> F2 - 2 F1
T[2] = T[2] - T[0]                      # F3 -> F3 - F1
T[[1, 2]] = T[[2, 1]]                   # F2 <-> F3
T[2] = T[2] + 3 * T[1]                  # F3 -> F3 + 3 F2
print(T)
z = T[2, 3] / T[2, 2]
y = (T[1, 3] - T[1, 2] * z) / T[1, 1]
x = (T[0, 3] - T[0, 1] * y - T[0, 2] * z) / T[0, 0]
print("solucion:", x, y, z)
print("np.linalg.solve:", np.linalg.solve(T0[:, :3], T0[:, 3]))
~~~

Sin el intercambio, el pivote de la columna 2 sería $-3$, y habría que sumarle a la fila 3 un
tercio de la fila 2: la respuesta es la misma, con decimales en el camino. La comprobación usa
`T0`, la copia del sistema **original**: si una operación de fila estuviera mal, `T` sería otro
sistema, y resolverlo daría la respuesta equivocada otra vez.
</details>
<!-- #endregion -->

### Ejercicio 2: tres días a la vez

En la L05, los pedidos de tres días (lunes, martes y miércoles) daban los ingredientes de cada
día. El martes se usaron $(4, 2.5, 1.5)$ kg de harina, azúcar y mantequilla, y el miércoles
$(7, 3.5, 3)$. ¿Cuántas tandas de cada receta se hicieron cada día? `np.linalg.solve` acepta una
matriz como lado derecho: resuelve un sistema por cada columna. Pon los tres días como columnas de
una matriz y resuélvelos con una sola llamada.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
tandas por dia (filas: lunes, martes, miercoles):
[[3. 1. 2.]
 [1. 2. 0.]
 [2. 2. 1.]]
~~~

Una solución:

~~~python
dias = np.column_stack([[9, 3.5, 4], [4, 2.5, 1.5], [7, 3.5, 3]])
tandas = np.linalg.solve(R.T, dias)
print("tandas por dia (filas: lunes, martes, miercoles):")
print(tandas.T)
~~~

Cada columna de `tandas` resuelve el sistema de un día; `.T` las muestra como filas. Son los
pedidos de la L05: el martes, 1 tanda de pan, 2 de bizcocho y ninguna de galletas. Por columnas,
$R^T$ por las tandas de cada día da sus ingredientes.
</details>
<!-- #endregion -->

### Ejercicio 3: ¿desde qué tamaño falla?

Usa `eliminar_2x2` (sin intercambio) con el sistema del Paso 5, cambiando el pivote $10^{-20}$
por $10^{-k}$ (en Python, `10.0**-k`) para $k = 4, 8, 12, 14, 16, 18$. Para cada uno, muestra $x_1$ y el residuo de la
segunda ecuación. ¿Desde qué tamaño del pivote dejarías de confiar en la respuesta? ¿Qué te lo
dice, si no conocieras la solución exacta?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pivote 1e-4: x1 = 1.000100 residuo = -2.8e-13
pivote 1e-8: x1 = 1.000000 residuo = 5.0e-09
pivote 1e-12: x1 = 0.999978 residuo = 2.2e-05
pivote 1e-14: x1 = 0.999201 residuo = 8.0e-04
pivote 1e-16: x1 = 2.220446 residuo = -1.2e+00
pivote 1e-18: x1 = 0.000000 residuo = 1.0e+00
~~~

Una solución:

~~~python
for k in [4, 8, 12, 14, 16, 18]:
    Pk = np.array([[10.0**-k, 1, 1], [1, 1, 2]])
    x = eliminar_2x2(Pk)
    r = Pk[:, 2] - Pk[:, :2] @ x
    print(f"pivote 1e-{k}:", f"x1 = {x[0]:.6f}", f"residuo = {r[1]:.1e}")
~~~

En la cadena con formato, `:.6f` muestra seis decimales y `:.1e` la notación científica con una
cifra decimal (`8.0e-04` es $8.0 \times 10^{-4}$).

La solución exacta tiene $x_1 = \frac{1}{1 - 10^{-k}}$, muy cerca de 1 (con $10^{-4}$, $1.0001$).
Con pivotes de hasta $10^{-8}$, la respuesta es buena. Con $10^{-12}$ y $10^{-14}$, ya se pierden
cifras ($x_1 = 0.999201$), y con $10^{-16}$ o menos la respuesta no sirve. Sin conocer la solución
exacta, en este sistema lo dice el residuo: crece a la par con el error, y con $10^{-16}$ la
segunda ecuación falla por más de 1. No siempre es así: en la Unidad V aparecen sistemas en los
que un residuo pequeño viene con un error grande. La regla práctica es no usar pivotes pequeños comparados con las otras entradas de su
columna: el pivoteo parcial intercambia filas para evitarlos.
</details>
<!-- #endregion -->

## Resumen

- `np.linalg.solve(A, b)` resuelve $A\mathbf{x} = \mathbf{b}$ cuando $A$ es cuadrada y hay una
  sola solución; con una matriz como `b`, resuelve un sistema por columna.
- Las operaciones de fila sobre un arreglo `M`: `M[i] = c * M[i]` (escalamiento),
  `M[i] = M[i] + c * M[j]` (reemplazo), `M[[i, j]] = M[[j, i]]` (intercambio). La matriz se crea con
  `dtype=float`: un arreglo de enteros trunca sin avisar.
- `sp.Matrix(M).rref()` da la forma escalonada reducida, con fracciones exactas, y las columnas
  pivote, contadas desde 0.
- Una recta o un plano exactos por pocos pingüinos dependen de cuáles se escojan y predicen mal a
  los demás; la Unidad V usa todos a la vez.
- Un pivote muy pequeño puede arruinar la eliminación en punto flotante; el residuo
  $\mathbf{b} - A\mathbf{x}$ lo delata, y el pivoteo parcial lo evita.
- Próxima lección: cuántas soluciones tiene un sistema (ninguna, una o infinitas) y cómo se leen
  en la forma escalonada reducida.
