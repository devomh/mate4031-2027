---
title: "Lab: La inversa y la factorización LU"
unit: "II"
lesson: 8
type: lab
tags: [matriz inversa, matrices elementales, factorización LU, scipy, sympy, numpy, pinguinos, punto flotante]
difficulty: introductory
duration: "110 mins"
---

# Lab: La inversa y la factorización LU

**Meta:** calcular la inversa de la panadería y leer sus columnas, hacer la eliminación con
matrices elementales, guardar la eliminación como $A = LU$ y usarla para muchos días, juzgar una
inversa calculada que no lo es (los pingüinos) y medir por qué conviene resolver en lugar de
invertir. Acompaña a la página de conceptos
[La matriz inversa, las matrices elementales y la factorización LU](l08_concept_inversa_lu.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u02_matrices_sistemas/l08_lab_inversa_lu.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy, SciPy, pandas, SymPy y Matplotlib. La celda
de preparación importa las bibliotecas, fija la semilla y carga los pingüinos de Palmer (licencia
CC0), la misma copia de la Unidad I. Ejecútala cada vez que abras el laboratorio.

```python
# Preparacion: bibliotecas, semilla y datos. Seguro de ejecutar de nuevo.
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sympy as sp
import scipy.linalg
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
profundidad del pico (mm), el largo de la aleta (mm) y la masa (g). `scipy.linalg` es el módulo de
álgebra lineal de SciPy; esta lección usa cuatro de sus funciones.
<!-- #endregion -->

## Paso 1: la inversa de la panadería

La matriz de la panadería tiene una columna por producto (pan, bizcocho, galletas) y una fila por
ingrediente (harina, azúcar, mantequilla), en kilogramos por tanda. `np.linalg.inv` calcula la
inversa en punto flotante. Para comprobarla se multiplica en los dos órdenes. `np.round(..., 12)`
redondea a 12 decimales, para no ver el redondeo de la computadora, y sumar `0.0` convierte un
`-0.` redondeado en `0.`.

```python
A = np.array([[2, 1, 1],
              [0.5, 1, 0.5],
              [0.5, 0.5, 1]])           # columnas: pan, bizcocho, galletas
Ai = np.linalg.inv(A)
print("inversa:")
print(Ai)
print("A @ Ai:")
print(np.round(A @ Ai, 12) + 0.0)
print("Ai @ A:")
print(np.round(Ai @ A, 12) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
inversa:
[[ 0.75 -0.5  -0.5 ]
 [-0.25  1.5  -0.5 ]
 [-0.25 -0.5   1.5 ]]
A @ Ai:
[[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
Ai @ A:
[[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
~~~
</details>

Es la inversa de la página de conceptos. Con fracciones exactas, SymPy da lo mismo, sin redondeo:
`sp.Rational(1, 2)` es $\frac{1}{2}$ y `.inv()` calcula la inversa de una matriz de SymPy.
<!-- #endregion -->

```python
As = sp.Matrix([[2, 1, 1],
                [sp.Rational(1, 2), 1, sp.Rational(1, 2)],
                [sp.Rational(1, 2), sp.Rational(1, 2), 1]])
print(As.inv())
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Matrix([[3/4, -1/2, -1/2], [-1/4, 3/2, -1/2], [-1/4, -1/2, 3/2]])
~~~
</details>

La columna 1, $(\frac{3}{4}, -\frac{1}{4}, -\frac{1}{4})$, dice cómo cambian las tandas por un
kilogramo más de harina, con el mismo azúcar y la misma mantequilla: tres cuartos de tanda más de
pan, un cuarto menos de bizcocho y de galletas.
<!-- #endregion -->

Los ingredientes de tres días, uno por columna de `B`. Con la inversa, las tandas de los tres días
salen de un solo producto. `np.linalg.solve(A, B)`, con una matriz `B`, resuelve un sistema por
cada columna sin calcular la inversa.

```python
B = np.array([[9, 4, 7],
              [3.5, 2.5, 3.5],
              [4, 1.5, 3]])             # columnas: lunes, martes, miercoles
print("con la inversa:")
print(np.round(Ai @ B, 12) + 0.0)
print("con solve:")
print(np.round(np.linalg.solve(A, B), 12) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
con la inversa:
[[3. 1. 2.]
 [1. 2. 2.]
 [2. 0. 1.]]
con solve:
[[3. 1. 2.]
 [1. 2. 2.]
 [2. 0. 1.]]
~~~
</details>

Cada columna son las tandas de un día: $(3, 1, 2)$, $(1, 2, 0)$ y $(2, 2, 1)$, las de la página de
conceptos.
<!-- #endregion -->

El jueves se usaron 4 kg de harina, 2 de azúcar y 2 de mantequilla, y el viernes, lo mismo más un
kilogramo de harina. Completa las líneas marcadas, quita los `#` y ejecuta. ¿En cuánto cambian las
tandas del jueves al viernes, y dónde estaba ese cambio en `Ai`?

```python
# jueves = np.array([4, 2, 2])
# viernes = jueves + np.array([____, ____, ____])   # <- completa: un kg mas de harina
# print("jueves: ", np.round(Ai @ jueves, 12) + 0.0)
# print("viernes:", np.round(Ai @ viernes, 12) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
jueves:  [1. 1. 1.]
viernes: [1.75 0.75 0.75]
~~~
</details>

Una solución para la línea marcada:

~~~python
viernes = jueves + np.array([1, 0, 0])
~~~

El jueves se hizo una tanda de cada producto. El viernes, las tandas cambian en
$(0.75, -0.25, -0.25)$: la primera columna de `Ai`, por la linealidad.
<!-- #endregion -->

## Paso 2: matrices elementales

`np.eye(3)` es la identidad de $3 \times 3$. Cambiando una entrada se obtiene la matriz elemental
de un reemplazo: `E1[1, 0] = -2` pone $-2$ en la fila 2, columna 1 (NumPy cuenta desde 0), y es
$F_2 \to F_2 - 2F_1$. La matriz `T` es la de la página de conceptos.

```python
T = np.array([[2, 1, -1],
              [4, 5, 0],
              [-2, 8, 11]])
E1 = np.eye(3)
E1[1, 0] = -2                           # F2 -> F2 - 2 F1
E2 = np.eye(3)
E2[2, 0] = 1                            # F3 -> F3 + F1
E3 = np.eye(3)
E3[2, 1] = -3                           # F3 -> F3 - 3 F2
print("E1:")
print(E1)
print("E1 @ T:")
print(E1 @ T)
U = E3 @ E2 @ E1 @ T
print("E3 @ E2 @ E1 @ T:")
print(U)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
E1:
[[ 1.  0.  0.]
 [-2.  1.  0.]
 [ 0.  0.  1.]]
E1 @ T:
[[ 2.  1. -1.]
 [ 0.  3.  2.]
 [-2.  8. 11.]]
E3 @ E2 @ E1 @ T:
[[ 2.  1. -1.]
 [ 0.  3.  2.]
 [ 0.  0.  4.]]
~~~
</details>

`E1 @ T` es `T` con la operación $F_2 \to F_2 - 2F_1$, y el producto de las tres es la forma
escalonada $U$ de la página de conceptos. La primera operación, `E1`, queda a la derecha, junto a
`T`. Los números salen con punto (`2.`) porque `np.eye` da números decimales.
<!-- #endregion -->

Las inversas de las tres matrices elementales deshacen las operaciones, y su producto es $L$:

```python
L = np.linalg.inv(E1) @ np.linalg.inv(E2) @ np.linalg.inv(E3)
print("L:")
print(L)
print("L @ U es T:", np.allclose(L @ U, T))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
L:
[[ 1.  0.  0.]
 [ 2.  1.  0.]
 [-1.  3.  1.]]
L @ U es T: True
~~~
</details>

Debajo de la diagonal de $L$ están los multiplicadores $2$, $-1$ y $3$, cada uno en su lugar.
`np.allclose` compara dos arreglos permitiendo diferencias del tamaño del redondeo.
<!-- #endregion -->

## Paso 3: la factorización LU

La función `lu_sin_intercambios` hace la eliminación de la L06 columna por columna y, en vez de
olvidar los multiplicadores, los guarda en `L`. `np.array(A, dtype=float)` hace una copia de
números decimales, para que la eliminación no cambie la matriz original (L06).

```python
def lu_sin_intercambios(A):
    """Eliminacion sin intercambios: L (multiplicadores) y U (forma escalonada), con A = L U."""
    U = np.array(A, dtype=float)
    m = U.shape[0]
    L = np.eye(m)
    for j in range(m):                  # la columna del pivote
        for i in range(j + 1, m):       # cada fila debajo del pivote
            mult = U[i, j] / U[j, j]    # el multiplicador
            U[i] = U[i] - mult * U[j]   # F_i -> F_i - mult F_j
            L[i, j] = mult              # se guarda en L
    return L, U


L, U = lu_sin_intercambios(T)
print("L:")
print(L)
print("U:")
print(U)
print("L @ U es T:", np.allclose(L @ U, T))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
L:
[[ 1.  0.  0.]
 [ 2.  1.  0.]
 [-1.  3.  1.]]
U:
[[ 2.  1. -1.]
 [ 0.  3.  2.]
 [ 0.  0.  4.]]
L @ U es T: True
~~~
</details>

Es la factorización de la página de conceptos. La función divide entre `U[j, j]`: con un pivote
$0$ fallaría, y esa es la matriz que necesita un intercambio.
<!-- #endregion -->

`scipy.linalg.lu` hace la factorización con pivoteo parcial (L06): en cada columna intercambia
filas para usar el pivote de mayor valor absoluto. Devuelve tres matrices, `P`, `L` y `U`, con
$A = PLU$; `P` es la identidad con las filas reordenadas.

```python
P, L2, U2 = scipy.linalg.lu(T)
print("P:")
print(P)
print("L:")
print(np.round(L2, 4) + 0.0)
print("U:")
print(np.round(U2, 4) + 0.0)
print("P @ L @ U es T:", np.allclose(P @ L2 @ U2, T))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
P:
[[0. 0. 1.]
 [1. 0. 0.]
 [0. 1. 0.]]
L:
[[ 1.      0.      0.    ]
 [-0.5     1.      0.    ]
 [ 0.5    -0.1429  1.    ]]
U:
[[ 4.      5.      0.    ]
 [ 0.     10.5    11.    ]
 [ 0.      0.      0.5714]]
P @ L @ U es T: True
~~~
</details>

SciPy intercambió filas: en la columna 1, el pivote de mayor valor absoluto es el $4$ de la fila 2,
así que `P` no es la identidad, y `L` y `U` no son las de `lu_sin_intercambios`. Las dos
factorizaciones son correctas: `P @ L @ U` es `T`. Con pivoteo parcial, los multiplicadores de
SciPy tienen valor absoluto a lo más 1. SciPy escribe la factorización como $A = PLU$.
<!-- #endregion -->

En la panadería no hace falta intercambiar: el $2$ ya es el mayor valor absoluto de la columna 1, y
en la columna 2, después del primer paso, el $0.75$ le gana al $0.25$.

```python
P_b, L_b, U_b = scipy.linalg.lu(A)
print("P:")
print(P_b)
print("L:")
print(np.round(L_b, 4) + 0.0)
print("U:")
print(np.round(U_b, 4) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
P:
[[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
L:
[[1.     0.     0.    ]
 [0.25   1.     0.    ]
 [0.25   0.3333 1.    ]]
U:
[[2.     1.     1.    ]
 [0.     0.75   0.25  ]
 [0.     0.     0.6667]]
~~~
</details>

`P` es la identidad, y `L` guarda los multiplicadores de la panadería: $0.25$, $0.25$ y $\frac{1}{3}$
(mostrado $0.3333$). Con `P` igual a $I$, SciPy da una $A = LU$ sin intercambios, como la de la
página de conceptos: la misma que daría `lu_sin_intercambios(A)`.
<!-- #endregion -->

Para la panadería, la factorización se hace una vez con `scipy.linalg.lu_factor`, que devuelve los
factores empacados en un par, y cada día se resuelve con `scipy.linalg.lu_solve`, que recibe ese
par y el `b` del día. `B[:, 0]` es la columna 0 de `B`, el lunes.

```python
factores = scipy.linalg.lu_factor(A)    # una sola vez
for k, dia in enumerate(["lunes", "martes", "miercoles"]):
    t = scipy.linalg.lu_solve(factores, B[:, k])
    print(dia, np.round(t, 12) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
lunes [3. 1. 2.]
martes [1. 2. 0.]
miercoles [2. 2. 1.]
~~~
</details>

Las mismas tandas que con la inversa, sin calcularla. `enumerate` da cada día con su número, desde
0.
<!-- #endregion -->

Completa la línea marcada, quita los `#` y ejecuta: las tandas del jueves del paso 1, con los
mismos factores.

```python
# jueves = np.array([4, 2, 2])
# t = scipy.linalg.lu_solve(____, jueves)   # <- completa
# print("jueves", np.round(t, 12) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
jueves [1. 1. 1.]
~~~
</details>

Una solución para la línea marcada:

~~~python
t = scipy.linalg.lu_solve(factores, jueves)
~~~

Los factores ya estaban calculados: el jueves solo cuesta las dos sustituciones.
<!-- #endregion -->

## Paso 4: una inversa calculada que no lo es

En la L07, la aleta en milímetros y en centímetros dejaba los pesos sin determinar. Aquí, la
matriz de covarianzas (L05) de tres variables, la aleta en mm, la aleta en cm y la masa. La
columna de la aleta en mm es 10 veces la de la aleta en cm, así que $C(1, -10, 0) = \mathbf{0}$.
Un `DataFrame` de pandas muestra la matriz con los nombres de las variables.

```python
aleta = medidas[:, 2]
masa = medidas[:, 3]
X3 = np.column_stack([aleta, aleta / 10, masa])     # aleta (mm), aleta (cm), masa (g)
C = np.cov(X3, rowvar=False)
nombres = ["aleta_mm", "aleta_cm", "masa"]
print(pd.DataFrame(C, index=nombres, columns=nombres).round(3))
print("C @ (1, -10, 0):", np.round(C @ np.array([1, -10, 0]), 10) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
          aleta_mm  aleta_cm        masa
aleta_mm   197.732    19.773    9824.416
aleta_cm    19.773     1.977     982.442
masa      9824.416   982.442  643131.077
C @ (1, -10, 0): [0. 0. 0.]
~~~
</details>

$(1, -10, 0)$ resuelve $C\mathbf{x} = \mathbf{0}$: por el teorema de la matriz invertible,
condición (d), $C$ no es invertible.
<!-- #endregion -->

Aun así, `np.linalg.inv` no da error:

```python
Ci = np.linalg.inv(C)
print(f"entrada mas grande de Ci: {np.abs(Ci).max():.1e}")
print("C @ Ci:")
print(pd.DataFrame(np.round(C @ Ci, 3) + 0.0, index=nombres, columns=nombres))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
entrada mas grande de Ci: 2.3e+15
C @ Ci:
          aleta_mm  aleta_cm  masa
aleta_mm     0.496       0.0   0.0
aleta_cm    -0.085       1.0   0.0
masa         0.554    -256.0   1.0
~~~
</details>

No hubo ningún error, pero `C @ Ci` no se parece a $I$: en la fila de la masa y la columna de la
aleta en cm hay $-256$ donde $I$ tiene un $0$, y la primera entrada es $0.496$, no $1$. Las entradas
de `Ci`, de tamaño $10^{15}$, eran la primera señal: el redondeo dejó un pivote diminuto donde debía
haber un $0$, y dividir entre él da números enormes.
<!-- #endregion -->

Con fracciones exactas, la duda desaparece. La celda arma la misma matriz de covarianzas con
SymPy: cada aleta en cm es la fracción exacta `sp.Rational(a, 10)`; `zip(aleta, masa)` recorre los
dos arreglos a la vez, un pingüino por vuelta; `sp.ones(n, 1)` es una columna de unos, y `Xc` es la
matriz centrada de la L04. Entre matrices de SymPy, `@` es el producto de matrices, como en NumPy
(L07).

```python
filas = [[int(a), sp.Rational(int(a), 10), int(m)] for a, m in zip(aleta, masa)]
Xs = sp.Matrix(filas)
# Restar a cada columna su media.
Xc = Xs - sp.ones(n, 1) @ (sp.ones(1, n) @ Xs) / n
Cs = Xc.T @ Xc / (n - 1)
print("columnas pivote de C, exacta:", Cs.rref()[1])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
columnas pivote de C, exacta: (0, 2)
~~~
</details>

Dos pivotes en una matriz de $3 \times 3$: no es invertible. La "inversa" de punto flotante era el
resultado de dividir entre un pivote que debía ser $0$.
<!-- #endregion -->

Sin la columna repetida, la matriz de covarianzas de la aleta y la masa es invertible, y su inversa
calculada pasa la prueba:

```python
C2 = np.cov(np.column_stack([aleta, masa]), rowvar=False)
C2i = np.linalg.inv(C2)
print(f"entrada mas grande de C2i: {np.abs(C2i).max():.1e}")
print("C2 @ C2i:")
print(np.round(C2 @ C2i, 10) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
entrada mas grande de C2i: 2.1e-02
C2 @ C2i:
[[1. 0.]
 [0. 1.]]
~~~
</details>

Entradas de tamaño $10^{-2}$ y `C2 @ C2i` igual a $I$: esta sí es una inversa. La de `C` tenía
entradas de $10^{15}$, y su producto con `C` no se parecía a $I$.
<!-- #endregion -->

## Paso 5: resolver en lugar de invertir

La matriz de Hilbert, con entradas $1/(i + j - 1)$, es invertible y famosa por difícil;
`scipy.linalg.hilbert(m)` la construye. Con $\mathbf{b} = H\mathbf{1}$, la solución exacta es
$\mathbf{1}$. La celda resuelve con `solve` y con la inversa, y mide la norma del residuo
$\mathbf{b} - H\mathbf{x}$ (L02, L06) para cada tamaño.

```python
tamanos = list(range(5, 13))
res_solve = []
res_inv = []
for m in tamanos:
    H = scipy.linalg.hilbert(m)
    b = H @ np.ones(m)                  # la solucion exacta es (1, ..., 1)
    x_s = np.linalg.solve(H, b)
    x_i = np.linalg.inv(H) @ b
    res_solve.append(np.linalg.norm(b - H @ x_s))
    res_inv.append(np.linalg.norm(b - H @ x_i))
    print(f"m = {m:2d}   residuo con solve {res_solve[-1]:.1e}",
          f"  con inv {res_inv[-1]:.1e}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
m =  5   residuo con solve 2.7e-16   con inv 1.1e-11
m =  6   residuo con solve 5.2e-16   con inv 2.6e-10
m =  7   residuo con solve 2.5e-16   con inv 3.9e-09
m =  8   residuo con solve 2.7e-16   con inv 3.2e-08
m =  9   residuo con solve 4.7e-16   con inv 8.4e-06
m = 10   residuo con solve 5.7e-16   con inv 4.8e-05
m = 11   residuo con solve 5.9e-16   con inv 1.7e-03
m = 12   residuo con solve 6.4e-16   con inv 1.2e-01
~~~
</details>

Con `solve`, el residuo se queda en el tamaño del redondeo, unos $10^{-16}$, para todos los
tamaños. Con la inversa, crece con el tamaño: de $1.1 \times 10^{-11}$ con $m = 5$ a $0.12$ con
$m = 12$, y el $\mathbf{x}$ calculado ya no reproduce $\mathbf{b}$. Por qué la matriz de Hilbert es tan difícil lo
explica el número de condición, en la Unidad V.
<!-- #endregion -->

La gráfica usa una escala logarítmica en el eje vertical (`ax.set_yscale("log")`): cada potencia
de 10 ocupa el mismo espacio, y así caben en la misma gráfica $10^{-16}$ y $10^{-1}$. En el texto
de la etiqueta, `\u00f1` es la letra ñ (el código se escribe sin acentos).

```python
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(tamanos, res_solve, marker="o", label="np.linalg.solve(H, b)")
ax.plot(tamanos, res_inv, marker="s", label="np.linalg.inv(H) @ b")
ax.set_yscale("log")
ax.set_xlabel("tama\u00f1o de la matriz de Hilbert")
ax.set_ylabel("norma del residuo")
ax.legend()
plt.show()
```

**Cómo leer la figura.** La línea de `solve` se queda abajo, cerca de $10^{-16}$, en todos los
tamaños. La de la inversa sube de $10^{-11}$ a $10^{-1}$: diez potencias de 10 en siete pasos.

El costo, con una matriz de $1000 \times 1000$ y 200 lados derechos: `solve` 200 veces, que
factoriza la matriz cada vez, contra `lu_factor` una vez y `lu_solve` 200 veces.
`time.perf_counter()` lee un reloj, como en la L01; los tiempos cambian de una corrida a otra, así
que la celda solo imprime la comparación.

```python
M = rng.standard_normal((1000, 1000))
muchos_b = rng.standard_normal((1000, 200))

inicio = time.perf_counter()
for k in range(200):
    x1 = np.linalg.solve(M, muchos_b[:, k])         # factoriza M cada vez
medio = time.perf_counter()
factores_M = scipy.linalg.lu_factor(M)              # factoriza M una vez
for k in range(200):
    x2 = scipy.linalg.lu_solve(factores_M, muchos_b[:, k])
fin = time.perf_counter()

print("mismo resultado:", np.allclose(x1, x2))
print("factorizar una vez es al menos 2 veces mas rapido:", (medio - inicio) > 2 * (fin - medio))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
mismo resultado: True
factorizar una vez es al menos 2 veces mas rapido: True
~~~
</details>

Factorizar cuesta unas $\frac{2}{3}n^3$ operaciones; cada par de sustituciones, unas $2n^2$. Con
$n = 1000$, la factorización es la mayor parte del trabajo, y hacerla una vez en lugar de 200 se
nota.
<!-- #endregion -->

## Tu turno

### Ejercicio 1: una inversa con $[A \mid I]$

Para $A = \begin{pmatrix} 2 & 1 & 0 \\ 1 & 1 & 1 \\ 0 & 1 & 3 \end{pmatrix}$, arma $[A \mid I]$ con
SymPy. Guarda la matriz con otro nombre, `A1 = sp.Matrix(...)`, para no perder la panadería.
`A1.row_join(sp.eye(3))` pega la identidad a la derecha; reduce $[A \mid I]$ con `.rref()` y toma
las últimas tres columnas (`F[:, 3:]`). Comprueba que $AA^{-1} = I$. Después, sin resolver de nuevo:
si en $A\mathbf{x} = \mathbf{b}$ la segunda componente de $\mathbf{b}$ sube en 1, ¿cuánto cambia
$\mathbf{x}$?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
inversa: Matrix([[2, -3, 1], [-3, 6, -2], [1, -2, 1]])
A @ inversa == I: True
cambio de x si b2 sube 1: [-3, 6, -2]
~~~

Una solución:

~~~python
A1 = sp.Matrix([[2, 1, 0], [1, 1, 1], [0, 1, 3]])
F, pivotes = A1.row_join(sp.eye(3)).rref()
A1i = F[:, 3:]
print("inversa:", A1i)
print("A @ inversa == I:", A1 @ A1i == sp.eye(3))
print("cambio de x si b2 sube 1:", list(A1i[:, 1]))
~~~

La columna 2 de la inversa, $(-3, 6, -2)$, es el cambio: por la linealidad,
$A^{-1}(\mathbf{b} + \mathbf{e}_2) = A^{-1}\mathbf{b} + A^{-1}\mathbf{e}_2$. `F[:, 3:]` toma
todas las filas y las columnas de la 3 en adelante.
</details>
<!-- #endregion -->

### Ejercicio 2: una factorización LU

Factoriza $A_2 = \begin{pmatrix} 1 & 1 & 1 \\ 2 & 3 & 4 \\ -1 & 1 & 5 \end{pmatrix}$ (guárdala como
`A2`, para no perder la panadería) con `lu_sin_intercambios` y resuelve $A_2\mathbf{x} = (2, 4, -4)$ con $L\mathbf{y} = \mathbf{b}$ y
$U\mathbf{x} = \mathbf{y}$ (puedes usar `np.linalg.solve` para cada sistema triangular). Compara tus
$L$ y $U$ con las de `scipy.linalg.lu`. ¿Por qué no son iguales?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
L:
[[ 1.  0.  0.]
 [ 2.  1.  0.]
 [-1.  2.  1.]]
U:
[[1. 1. 1.]
 [0. 1. 2.]
 [0. 0. 2.]]
y: [ 2.  0. -2.]   x: [ 1.  2. -1.]
L de SciPy:
[[ 1.   0.   0. ]
 [-0.5  1.   0. ]
 [ 0.5 -0.2  1. ]]
U de SciPy:
[[2.  3.  4. ]
 [0.  2.5 7. ]
 [0.  0.  0.4]]
P de SciPy:
[[0. 0. 1.]
 [1. 0. 0.]
 [0. 1. 0.]]
~~~

Una solución:

~~~python
A2 = np.array([[1, 1, 1], [2, 3, 4], [-1, 1, 5]])
L, U = lu_sin_intercambios(A2)
y = np.linalg.solve(L, np.array([2, 4, -4]))
x = np.linalg.solve(U, y)
print("L:")
print(L)
print("U:")
print(U)
print("y:", np.round(y, 12) + 0.0, "  x:", np.round(x, 12) + 0.0)
P, L2, U2 = scipy.linalg.lu(A2)
print("L de SciPy:")
print(np.round(L2, 4) + 0.0)
print("U de SciPy:")
print(np.round(U2, 4) + 0.0)
print("P de SciPy:")
print(P)
~~~

Tus $L$ y $U$ cumplen $LU = A$, y la solución es $\mathbf{x} = (1, 2, -1)$. SciPy intercambió
filas: en la columna 1 escogió el $2$ de la fila 2, de mayor valor absoluto que el $1$. Por eso su
$P$ no es la identidad, y su $L$ y su $U$ son otras: SciPy factoriza la matriz con las filas ya
reordenadas. Las dos factorizaciones son correctas; la de SciPy es la
que se usa en la práctica, porque sus multiplicadores no pasan de 1 en valor absoluto (L06).
</details>
<!-- #endregion -->

### Ejercicio 3: ¿se puede confiar en esta inversa?

Para cada matriz, calcula `np.linalg.inv`, su entrada más grande en valor absoluto y la entrada más
grande de $|AA^{-1} - I|$. Decide si la inversa calculada sirve y, con SymPy cuando los datos son
exactos, si la matriz es invertible.

**(a)** la panadería, `A` del paso 1;

**(b)** $S = \begin{pmatrix} 0.2 & 0.6 & 1 \\ 0.4 & 1.2 & 1 \\ 0.3 & 0.9 & 1 \end{pmatrix}$;

**(c)** la matriz de Hilbert de $12 \times 12$.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
(a) entrada mas grande 1.5e+00   max |Q Qi - I| 1.1e-16
(b) entrada mas grande 2.7e+16   max |Q Qi - I| 2.0e+00
(c) entrada mas grande 3.8e+15   max |Q Qi - I| 7.5e-02
(b) columnas pivote, exacta: (0, 2)
~~~

Una solución:

~~~python
S = np.array([[0.2, 0.6, 1], [0.4, 1.2, 1], [0.3, 0.9, 1]])
casos = {"(a)": A, "(b)": S, "(c)": scipy.linalg.hilbert(12)}
for nombre, Q in casos.items():
    Qi = np.linalg.inv(Q)
    error = np.abs(Q @ Qi - np.eye(len(Q))).max()
    print(nombre, f"entrada mas grande {np.abs(Qi).max():.1e}   max |Q Qi - I| {error:.1e}")
r = sp.Rational
S_exacta = sp.Matrix([[r(2, 10), r(6, 10), 1], [r(4, 10), r(12, 10), 1], [r(3, 10), r(9, 10), 1]])
print("(b) columnas pivote, exacta:", S_exacta.rref()[1])
~~~

**(a)** Sirve: sus entradas son pequeñas y $AA^{-1} - I$ es del tamaño del redondeo. **(b)** No sirve:
$|SS^{-1} - I|$ llega a $2$, y las entradas son de tamaño $10^{16}$. Con fracciones, $S$ tiene dos
pivotes: no es invertible (su columna 2 es 3 veces la columna 1). **(c)** La matriz de Hilbert **sí** es
invertible, pero su inversa calculada falla por $7.5 \times 10^{-2}$: para resolver con ella, se
usa `solve`. Que una matriz sea invertible no basta para que su inversa calculada sirva, y que
`inv` no dé error no prueba que la matriz sea invertible.
</details>
<!-- #endregion -->

## Resumen

- `np.linalg.inv(A)` calcula la inversa; se comprueba con `A @ Ai` y `Ai @ A`. Sus columnas tienen
  sentido: la columna $j$ es el cambio en la solución por cada unidad más en $b_j$.
- `np.eye` y un cambio dan una matriz elemental; `E @ A` hace la operación de fila, y
  $E_3E_2E_1A = U$.
- `lu_sin_intercambios` guarda los multiplicadores en $L$; `scipy.linalg.lu` intercambia filas
  (pivoteo parcial) y devuelve $A = PLU$; `lu_factor` una vez y `lu_solve` por cada $\mathbf{b}$.
- `np.linalg.inv` puede devolver una matriz sin aviso para una matriz que no es invertible; se
  juzga con $AA^{-1} - I$, con el tamaño de sus entradas y, con datos exactos, con SymPy.
- Resolver deja un residuo del tamaño del redondeo; multiplicar por la inversa, no siempre.
- Con esta lección termina la Unidad II. La Unidad III estudia los subespacios, las bases y el rango.
