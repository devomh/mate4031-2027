---
title: "Lab: Los cuatro subespacios fundamentales"
unit: "III"
lesson: 11
type: lab
tags: [espacio columna, espacio fila, espacio nulo, espacio nulo izquierdo, subespacios fundamentales, sympy, pinguinos]
difficulty: introductory
duration: "90 mins"
---

# Lab: Los cuatro subespacios fundamentales

**Meta:** calcular con SymPy una base de cada uno de los cuatro subespacios de una matriz, escribir
las ecuaciones de $\operatorname{Col} A$ con $\operatorname{Nul} A^T$ y usarlas para decidir si un
vector está en él, y leer los cuatro subespacios de dos diseños de los pingüinos: qué predicciones
quedan determinadas y qué vector certifica que la masa no es una predicción. Acompaña a la página de
conceptos
[Los cuatro subespacios fundamentales de una matriz y sus bases](l11_concept_subespacios_fundamentales.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u03_subespacios/l11_lab_subespacios_fundamentales.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy, pandas y SymPy. Nada en él es aleatorio, así
que no hay semilla que fijar. La celda de preparación importa las bibliotecas y carga los pingüinos
de Palmer (licencia CC0), la misma copia de la Unidad I. Ejecútala cada vez que abras el
laboratorio.

```python
# Preparacion: bibliotecas y datos. Seguro de ejecutar de nuevo.
from pathlib import Path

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
n = len(completos)

print("pinguinos:", n)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos: 342
~~~
</details>

Los 342 pingüinos con las cuatro medidas, como en la L09 y la L10. El paso 3 usa la aleta, la masa
y la especie.
<!-- #endregion -->

## Paso 1: los cuatro subespacios con SymPy

Para $A$ de $m \times n$, $\operatorname{Col} A$ y $\operatorname{Nul} A^T$ viven en
$\mathbb{R}^m$; $\operatorname{Fil} A$ y $\operatorname{Nul} A$, en $\mathbb{R}^n$. SymPy da una
base de cada uno: `A.columnspace()` (las columnas pivote de $A$, las originales),
`A.rowspace()`, `A.nullspace()` (los vectores de la forma paramétrica, como en la L09), y
`A.T.nullspace()`, el espacio nulo de la transpuesta. La función `cuatro_subespacios` los imprime
con su dimensión, que es el número de vectores de la base. En el `print`, el `*` delante de la
lista pasa sus vectores uno por uno, separados por espacios.

```python
def cuatro_subespacios(A):
    """Imprime una base y la dimension de cada subespacio fundamental de A."""
    m, n = A.shape                    # A es de m x n
    espacios = [("Col A", m, A.columnspace()),
                ("Fil A", n, A.rowspace()),
                ("Nul A", n, A.nullspace()),
                ("Nul A^T", m, A.T.nullspace())]
    for nombre, donde, base in espacios:
        print(f"{nombre:7s} (R^{donde}), dim {len(base)}:", *[list(v) for v in base])


A = sp.Matrix([[1, 1, 2, -1],
               [1, 0, 1, 0],
               [1, -1, 0, 1]])
cuatro_subespacios(A)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Col A   (R^3), dim 2: [1, 1, 1] [1, 0, -1]
Fil A   (R^4), dim 2: [1, 1, 2, -1] [0, -1, -1, 1]
Nul A   (R^4), dim 2: [-1, -1, 1, 0] [0, 1, 0, 1]
Nul A^T (R^3), dim 1: [1, -2, 1]
~~~
</details>

Es la matriz $A = [\mathbf{v}_1\ \mathbf{v}_2\ \mathbf{v}_3\ \mathbf{v}_4]$ de la L10, cuyo espacio
columna es el plano $H$ de la L09. Los dos vectores de $\operatorname{Nul} A$ son las relaciones
entre las columnas que encontró la L10: $-\mathbf{v}_1 - \mathbf{v}_2 + \mathbf{v}_3 = \mathbf{0}$ y
$\mathbf{v}_2 + \mathbf{v}_4 = \mathbf{0}.$ El de $\operatorname{Nul} A^T$, $(1, -2, 1)$, es una
relación entre las **filas**: la fila 1, menos 2 veces la fila 2, más la fila 3, da la fila cero.
<!-- #endregion -->

La base de $\operatorname{Fil} A$ que da `rowspace()` no es la de la página de conceptos: SymPy
devuelve las filas no nulas de una forma **escalonada** de $A$, no de la reducida $R$. Las dos son
bases del mismo subespacio. Cada vector de SymPy es una combinación de las filas no nulas de $R$, y
son dos vectores independientes en un subespacio de dimensión 2 (L10). `R[0, :]` es la primera fila
de `R` (SymPy, como NumPy, cuenta desde 0; el segundo índice, `:`, toma todas las columnas).

```python
R, pivotes = A.rref()
R1, R2 = R[0, :], R[1, :]
print("filas no nulas de R:", list(R1), list(R2))
print("R1 + R2 =", list(R1 + R2), "   -R2 =", list(-R2))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
filas no nulas de R: [1, 0, 1, 0] [0, 1, 1, -1]
R1 + R2 = [1, 1, 2, -1]    -R2 = [0, -1, -1, 1]
~~~
</details>

$(1, 1, 2, -1) = R_1 + R_2$ y $(0, -1, -1, 1) = -R_2$: las dos filas de SymPy están en
$\operatorname{Gen}\{R_1, R_2\}$. Cualquiera de las dos bases sirve; la de $R$ es la que se lee a
mano sin más cuentas.
<!-- #endregion -->

La ortogonalidad, como productos. Con las bases de $\operatorname{Nul} A$ como columnas de $N$, cada
entrada de $AN$ es una fila de $A$ por un vector de $\operatorname{Nul} A$; con la de
$\operatorname{Nul} A^T$ como columna de $Y$, cada entrada de $A^T Y$ es una columna de $A$ por
$\mathbf{y}$. La última línea hace la primera cuenta en punto flotante, con NumPy.

```python
N = sp.Matrix.hstack(*A.nullspace())
Y = sp.Matrix.hstack(*A.T.nullspace())
print("A N =", (A @ N).tolist())
print("A^T Y =", (A.T @ Y).tolist())
print("y^T A =", (Y.T @ A).tolist())
print("NumPy, A x:", (np.array(A.tolist(), dtype=float) @ np.array([-1, -1, 1, 0])).tolist())
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
A N = [[0, 0], [0, 0], [0, 0]]
A^T Y = [[0], [0], [0], [0]]
y^T A = [[0, 0, 0, 0]]
NumPy, A x: [0.0, 0.0, 0.0]
~~~
</details>

Todo cero: cada fila de $A$ es ortogonal a cada vector de $\operatorname{Nul} A$, y cada columna de
$A$ lo es a $(1, -2, 1)$. $\mathbf{y}^T A = \mathbf{0}^T$ es la misma cuenta leída por filas: la
relación $F_1 - 2F_2 + F_3 = \mathbf{0}$.
<!-- #endregion -->

**Completa:** la matriz $B$ es la trampa de las filas. Su forma reducida tiene las filas 1 y 2 no
nulas, pero las filas 1 y 2 de $B$ **no** son una base de $\operatorname{Fil} B$. Llama a
`cuatro_subespacios` con $B$ y comprueba la relación entre sus dos primeras filas. Quita los `#` y
completa.

```python
# B = sp.Matrix([[1, -1, 2, 0],
#                [-2, 2, -4, 0],
#                [0, 1, 1, 3]])
# cuatro_subespacios(____)
# print("fila 2 + 2 fila 1 =", list(B[1, :] + ____ * B[0, :]))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Col A   (R^3), dim 2: [1, -2, 0] [-1, 2, 1]
Fil A   (R^4), dim 2: [1, -1, 2, 0] [0, 1, 1, 3]
Nul A   (R^4), dim 2: [-3, -1, 1, 0] [-3, -3, 0, 1]
Nul A^T (R^3), dim 1: [2, 1, 0]
fila 2 + 2 fila 1 = [0, 0, 0, 0]
~~~

Una solución:

~~~python
B = sp.Matrix([[1, -1, 2, 0],
               [-2, 2, -4, 0],
               [0, 1, 1, 3]])
cuatro_subespacios(B)
print("fila 2 + 2 fila 1 =", list(B[1, :] + 2 * B[0, :]))
~~~

La fila 2 de $B$ es $-2$ veces la fila 1: las dos son dependientes, y no pueden ser una base. Es lo
que dice $\operatorname{Nul} B^T = \operatorname{Gen}\{(2, 1, 0)\}$:
$2F_1 + F_2 = \mathbf{0}$. `rowspace()` no cae en la trampa: devuelve las filas no nulas de una forma
escalonada de $B$, que aquí son la fila 1 y la fila 3 de $B$, dos vectores independientes (la
función escribe `A` en cada línea: así llama a la matriz que recibe). Para $\operatorname{Fil} B$ se
toman las filas de una forma escalonada; para $\operatorname{Col} B$, las columnas originales.
</details>
<!-- #endregion -->

## Paso 2: las ecuaciones de $\operatorname{Col} A$

¿Para qué $\mathbf{b}$ es consistente $A\mathbf{x} = \mathbf{b}$? Se reduce $[A \mid \mathbf{b}]$
con $\mathbf{b}$ escrito con letras. `sp.symbols("b1 b2 b3")` crea tres símbolos, letras con las que
SymPy calcula como con números. Las operaciones de fila se escriben como en la L06, con el índice
doble de SymPy: `M[1, :] = M[1, :] - M[0, :]` es $F_2 \to F_2 - F_1$. `A.row_join(...)` pega una
columna a la derecha, como en la L08.

```python
b1, b2, b3 = sp.symbols("b1 b2 b3")
M = A.row_join(sp.Matrix([b1, b2, b3]))
M[1, :] = M[1, :] - M[0, :]             # F2 -> F2 - F1
M[2, :] = M[2, :] - M[0, :]             # F3 -> F3 - F1
M[2, :] = M[2, :] - 2 * M[1, :]         # F3 -> F3 - 2 F2
for i in range(3):
    print(list(M[i, :]))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[1, 1, 2, -1, b1]
[0, -1, -1, 1, -b1 + b2]
[0, 0, 0, 0, b1 - 2*b2 + b3]
~~~
</details>

La última fila es $(0\ 0\ 0\ 0 \mid b_1 - 2b_2 + b_3)$. Por el teorema de existencia de la L07, el
sistema es consistente si y solo si $b_1 - 2b_2 + b_3 = 0$: la ecuación del plano $H$ de la L09. Sus
coeficientes, $(1, -2, 1)$, son el vector de $\operatorname{Nul} A^T$ del paso 1.
<!-- #endregion -->

Entonces la prueba de pertenencia es un producto punto: $\mathbf{b} \in \operatorname{Col} A$ si y
solo si $\mathbf{y} \cdot \mathbf{b} = 0$. Con `y` como columna, `y.T @ b` es una matriz de
$1 \times 1$, y `[0]` toma su único número. La celda compara la prueba con la de la L07: la última
columna de $[A \mid \mathbf{b}]$ no debe ser columna pivote (Python cuenta desde 0: es la columna
4).

```python
y = A.T.nullspace()[0]
bsim = sp.Matrix([b1, b2, b3])
print("condicion:", (y.T @ bsim)[0], "= 0")
for b in ([3, 1, -1], [1, 2, 4], [2, 1, 0]):
    bb = sp.Matrix(b)
    consistente = 4 not in A.row_join(bb).rref()[1]
    print(f"b = {b}:  y . b = {(y.T @ bb)[0]},  consistente: {consistente}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
condicion: b1 - 2*b2 + b3 = 0
b = [3, 1, -1]:  y . b = 0,  consistente: True
b = [1, 2, 4]:  y . b = 1,  consistente: False
b = [2, 1, 0]:  y . b = 0,  consistente: True
~~~
</details>

Las dos pruebas coinciden: $(3, 1, -1)$ y $(2, 1, 0)$ están en $\operatorname{Col} A$, y
$(1, 2, 4)$ no, porque $1 - 4 + 4 = 1 \neq 0$.
<!-- #endregion -->

Las filas de $E$ que llevan $A$ a su forma reducida también contienen $\operatorname{Nul} A^T$. Como
en la L08, se reduce ${[A \mid I]}$: la parte derecha es $E$, con $EA = R$. La fila de $E$ que queda
frente a la fila cero de $R$ es una relación entre las filas de $A$.

```python
F = A.row_join(sp.eye(3)).rref()[0]
R, E = F[:, :4], F[:, 4:]
print("R =", R.tolist())
print("E =", E.tolist())
print("E A == R:", E @ A == R, "   fila 3 de E:", list(E[2, :]))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
R = [[1, 0, 1, 0], [0, 1, 1, -1], [0, 0, 0, 0]]
E = [[0, 1, 0], [0, 1, -1], [1, -2, 1]]
E A == R: True    fila 3 de E: [1, -2, 1]
~~~
</details>

`F[:, :4]` toma las columnas 0 a 3 (la parte de $A$) y `F[:, 4:]` las demás (la parte de $I$). La
tercera fila de $E$ es $(1, -2, 1)$: el mismo vector, por tercera vez.
<!-- #endregion -->

**Completa:** la matriz $C$ es de $4 \times 3$ y tiene dos pivotes, así que $\operatorname{Nul} C^T$
tiene dimensión $4 - 2 = 2$ y $\operatorname{Col} C$ tiene **dos** ecuaciones. Escríbelas con
`C.T.nullspace()` y decide si $(1, 2, 1, 3)$ y $(2, 3, 1, 0)$ están en $\operatorname{Col} C$.
Quita los `#` y completa.

```python
# C = sp.Matrix([[1, 0, 1],
#                [1, 1, 2],
#                [0, 1, 1],
#                [1, 2, 3]])
# bsim4 = sp.Matrix(sp.symbols("b1 b2 b3 b4"))
# print("ecuaciones de Col C:", [(z.T @ bsim4)[0] for z in ____.T.nullspace()])
# for b in ([1, 2, 1, 3], [2, 3, 1, 0]):
#     print(b, [(z.T @ sp.Matrix(b))[0] for z in C.T.nullspace()])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
ecuaciones de Col C: [b1 - b2 + b3, b1 - 2*b2 + b4]
[1, 2, 1, 3] [0, 0]
[2, 3, 1, 0] [0, -4]
~~~

Una solución:

~~~python
C = sp.Matrix([[1, 0, 1],
               [1, 1, 2],
               [0, 1, 1],
               [1, 2, 3]])
bsim4 = sp.Matrix(sp.symbols("b1 b2 b3 b4"))
print("ecuaciones de Col C:", [(z.T @ bsim4)[0] for z in C.T.nullspace()])
for b in ([1, 2, 1, 3], [2, 3, 1, 0]):
    print(b, [(z.T @ sp.Matrix(b))[0] for z in C.T.nullspace()])
~~~

Las dos ecuaciones de $\operatorname{Col} C$ son $b_1 - b_2 + b_3 = 0$ y $b_1 - 2b_2 + b_4 = 0$.
$(1, 2, 1, 3)$ cumple las dos: está en $\operatorname{Col} C$ (es la suma de las dos primeras
columnas). $(2, 3, 1, 0)$ cumple la primera y falla la segunda,
$2 - 6 + 0 = -4$; no está en $\operatorname{Col} C$. Una sola ecuación no basta; hay que comprobar
cada una. Cada vector de
$\operatorname{Nul} C^T$ es una relación entre las filas de $C$: la fila 1, menos la fila 2, más la
fila 3, da cero.
</details>
<!-- #endregion -->

## Paso 3: los cuatro subespacios de los pingüinos

El diseño de la L07 y la L10: $X = [\mathbf{1}\ \mathbf{a}_{\text{mm}}\ \mathbf{a}_{\text{cm}}]$, la
aleta en milímetros y en centímetros, en aritmética exacta (`sp.Rational`). $X$ es de $342 \times 3$,
así que `cuatro_subespacios` imprimiría 340 vectores de 342 componentes: la celda imprime solo lo
que se puede leer.

```python
aleta = [int(v) for v in completos["flipper_length_mm"]]
masa = [int(v) for v in completos["body_mass_g"]]
unos = [1] * n
aleta_cm = [sp.Rational(v, 10) for v in aleta]
X = sp.Matrix.hstack(sp.Matrix(unos), sp.Matrix(aleta), sp.Matrix(aleta_cm))

RX, pivotes_X = X.rref()
nul_XT = X.T.nullspace()
print("X:", X.shape, "  columnas pivote:", pivotes_X)
print("filas no nulas de R_X:", [list(RX[i, :]) for i in range(len(pivotes_X))])
print("Nul X:", [list(h) for h in X.nullspace()])
print("dim Col X =", len(X.columnspace()), "  dim Fil X =", len(X.rowspace()),
      "  dim Nul X =", len(X.nullspace()), "  dim Nul X^T =", len(nul_XT))
print("X^T por el primer vector de Nul X^T:", list(X.T @ nul_XT[0]))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
X: (342, 3)   columnas pivote: (0, 1)
filas no nulas de R_X: [[1, 0, 0], [0, 1, 1/10]]
Nul X: [[0, -1/10, 1]]
dim Col X = 2   dim Fil X = 2   dim Nul X = 1   dim Nul X^T = 340
X^T por el primer vector de Nul X^T: [0, 0, 0]
~~~
</details>

Las cuatro dimensiones son 2, 2, 1 y 340:

- $\operatorname{Col} X$, en $\mathbb{R}^{342}$, de dimensión 2: las predicciones posibles, las
  mismas que con la recta de la L09, porque $\mathbf{a}_{\text{cm}}$ no añade nada.
- $\operatorname{Nul} X$, en $\mathbb{R}^3$, de dimensión 1: $(0, -\tfrac{1}{10}, 1)$, el vector de
  la L07. Es el cambio de pesos que ninguna predicción ve.
- $\operatorname{Fil} X$, en $\mathbb{R}^3$, de dimensión 2: las filas $(r_1, r_2, r_3)$ con
  $r_3 = r_2/10$, las que tienen la aleta en centímetros igual a la de milímetros entre 10.
- $\operatorname{Nul} X^T$, en $\mathbb{R}^{342}$, de dimensión $342 - 2 = 340$: las relaciones entre
  las 342 filas. Hay muchas, porque muchos pingüinos comparten la aleta.
<!-- #endregion -->

La L07 encontró tres pesos con las mismas 342 predicciones. ¿Qué predicen para un pingüino nuevo?
Una fila nueva $\mathbf{r}$ está en $\operatorname{Fil} X = \operatorname{Col} X^T$ si
$[X^T \mid \mathbf{r}]$ es consistente: su última columna, la 342 contando desde 0, no es columna
pivote. La predicción es $\mathbf{r} \cdot \mathbf{w}$.

```python
pesos = [sp.Matrix([1940, 10, 0]), sp.Matrix([1940, 9, 10]), sp.Matrix([1940, 0, 100])]
print("mismas predicciones en los 342:", X @ pesos[0] == X @ pesos[1] == X @ pesos[2])
for fila in ([1, 200, 20], [1, 200, 21]):
    r = sp.Matrix(fila)
    en_fil = n not in X.T.row_join(r).rref()[1]
    print(f"fila {fila}: en Fil X {en_fil};  predicciones {[(r.T @ w)[0] for w in pesos]}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
mismas predicciones en los 342: True
fila [1, 200, 20]: en Fil X True;  predicciones [3940, 3940, 3940]
fila [1, 200, 21]: en Fil X False;  predicciones [3940, 3950, 4040]
~~~
</details>

Un pingüino medido como $(1, 200, 20)$ está en $\operatorname{Fil} X$, y los tres pesos le dan
3940 g. Uno escrito como $(1, 200, 21)$, con un error al copiar los centímetros, no está, y cada
peso le da otra cosa: 3940, 3950 o 4040 g. Los datos determinan la predicción de una fila de
$\operatorname{Fil} X$; la de una fila fuera de él depende de qué $\mathbf{w}$ se haya elegido.
<!-- #endregion -->

Por último, un vector de $\operatorname{Nul} X^T$ que certifica que la masa no está en
$\operatorname{Col} X$. La L09 lo argumentó con los pingüinos de aleta de 181 mm: sus filas de $X$
son iguales y sus masas no. `sp.zeros(n, 1)` es una columna de `n` ceros, que se llena por
posición.

```python
filas_181 = [i for i in range(n) if aleta[i] == 181]
print("filas con aleta de 181 mm:", filas_181)
print("sus masas:", [masa[i] for i in filas_181])

y = sp.zeros(n, 1)
y[0], y[57] = 1, -1                     # e_1 - e_58, contando desde 1
Q = sp.Matrix.hstack(sp.Matrix(unos), sp.Matrix(aleta), sp.Matrix([v**2 for v in aleta]))
print("X^T y =", list(X.T @ y), "   [1 a a^2]^T y =", list(Q.T @ y))
print("y . masa =", (y.T @ sp.Matrix(masa))[0])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
filas con aleta de 181 mm: [0, 5, 37, 57, 107, 291, 294]
sus masas: [3750, 3625, 3300, 2850, 3175, 3700, 3600]
X^T y = [0, 0, 0]    [1 a a^2]^T y = [0, 0, 0]
y . masa = 900
~~~
</details>

Siete pingüinos con aleta de 181 mm (las filas cuentan desde 0). El de la fila 0 pesa 3750 g y el
de la fila 57, 2850 g. Con $\mathbf{y} = \mathbf{e}_1 - \mathbf{e}_{58}$ (contando desde 1),
$X^T\mathbf{y} = \mathbf{0}$: la fila 1 de $X$ menos la fila 58 es cero, porque son iguales.
Entonces $\mathbf{y}$ es ortogonal a cada columna de $X$, y a cada predicción $X\mathbf{w}$. Pero
$\mathbf{y} \cdot \mathbf{m} = 3750 - 2850 = 900 \neq 0$: la masa no está en $\operatorname{Col} X$.
El mismo $\mathbf{y}$ sirve para la parábola $[\mathbf{1}\ \mathbf{a}\ \mathbf{a}^2]$. Es el
argumento de la L09, escrito como un vector de $\operatorname{Nul} X^T$.
<!-- #endregion -->

**Completa:** el diseño de las especies, $D = [\mathbf{1}\ \text{Adelie}\ \text{Chinstrap}\
\text{Gentoo}]$, con las indicadoras de la L10. Su espacio nulo tiene el vector
$\mathbf{h} = (-1, 1, 1, 1)$. Con $\mathbf{w} = (0, 3701, 3733, 5076)$, la masa media de cada especie
redondeada, compara $\mathbf{r} \cdot \mathbf{w}$ con $\mathbf{r} \cdot (\mathbf{w} + 1000\mathbf{h})$
para un Adelie, un Gentoo y la fila $(1, 0, 0, 0)$, un pingüino sin especie. Quita los `#` y
completa.

```python
# indicadoras = pd.get_dummies(completos["species"]).astype(int)
# D = sp.Matrix.hstack(sp.Matrix(unos), *[sp.Matrix(indicadoras[k].to_numpy())
#                                         for k in indicadoras.columns])
# print("Nul D:", [list(h) for h in D.nullspace()])
# w = sp.Matrix([0, 3701, 3733, 5076])
# h = sp.Matrix([-1, 1, 1, 1])
# for fila in ([1, 1, 0, 0], [1, 0, 0, 1], [1, 0, 0, 0]):
#     r = sp.Matrix(fila)
#     en_fil = n not in ____.T.row_join(r).rref()[1]
#     print(f"fila {fila}: en Fil D {en_fil};  r.w = {(r.T @ w)[0]},  "
#           f"r.(w + 1000h) = {(r.T @ (w + ____ * h))[0]}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Nul D: [[-1, 1, 1, 1]]
fila [1, 1, 0, 0]: en Fil D True;  r.w = 3701,  r.(w + 1000h) = 3701
fila [1, 0, 0, 1]: en Fil D True;  r.w = 5076,  r.(w + 1000h) = 5076
fila [1, 0, 0, 0]: en Fil D False;  r.w = 0,  r.(w + 1000h) = -1000
~~~

Una solución:

~~~python
indicadoras = pd.get_dummies(completos["species"]).astype(int)
D = sp.Matrix.hstack(sp.Matrix(unos), *[sp.Matrix(indicadoras[k].to_numpy())
                                        for k in indicadoras.columns])
print("Nul D:", [list(h) for h in D.nullspace()])
w = sp.Matrix([0, 3701, 3733, 5076])
h = sp.Matrix([-1, 1, 1, 1])
for fila in ([1, 1, 0, 0], [1, 0, 0, 1], [1, 0, 0, 0]):
    r = sp.Matrix(fila)
    en_fil = n not in D.T.row_join(r).rref()[1]
    print(f"fila {fila}: en Fil D {en_fil};  r.w = {(r.T @ w)[0]},  "
          f"r.(w + 1000h) = {(r.T @ (w + 1000 * h))[0]}")
~~~

$\operatorname{Nul} D = \operatorname{Gen}\{(-1, 1, 1, 1)\}$: cada pingüino es de exactamente una
especie, así que en cada fila de $D$ la primera entrada es la suma de las otras tres. Las filas de
$\operatorname{Fil} D$ cumplen lo mismo, $r_1 = r_2 + r_3 + r_4$. Un Adelie, $(1, 1, 0, 0)$, y un
Gentoo, $(1, 0, 0, 1)$, la cumplen: $\mathbf{w}$ y $\mathbf{w} + 1000\mathbf{h}$ les dan la misma
predicción, 3701 g y 5076 g. La fila $(1, 0, 0, 0)$, un pingüino sin especie, no la cumple: un
$\mathbf{w}$ le da 0 g y el otro $-1000$ g, y ninguna de las dos cifras significa nada. Los datos no
pueden decir cuánto pesa un pingüino que no es de ninguna especie.
</details>
<!-- #endregion -->

## Tu turno

### Ejercicio 1: otra matriz

Halla los cuatro subespacios de
$$
T = \begin{pmatrix} 1 & 2 & 0 & 1 \\ 2 & 4 & 1 & 4 \\ 3 & 6 & 1 & 5 \end{pmatrix}
$$
y comprueba las dos ortogonalidades: $T N = 0$ y $T^T Y = 0$, con las bases de
$\operatorname{Nul} T$ y $\operatorname{Nul} T^T$ como columnas.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Col A   (R^3), dim 2: [1, 2, 3] [0, 1, 1]
Fil A   (R^4), dim 2: [1, 2, 0, 1] [0, 0, 1, 2]
Nul A   (R^4), dim 2: [-2, 1, 0, 0] [-1, 0, -2, 1]
Nul A^T (R^3), dim 1: [-1, -1, 1]
T N = [[0, 0], [0, 0], [0, 0]]    T^T Y = [[0], [0], [0], [0]]
~~~

Una solución:

~~~python
T = sp.Matrix([[1, 2, 0, 1],
               [2, 4, 1, 4],
               [3, 6, 1, 5]])
cuatro_subespacios(T)
NT = sp.Matrix.hstack(*T.nullspace())
YT = sp.Matrix.hstack(*T.T.nullspace())
print("T N =", (T @ NT).tolist(), "   T^T Y =", (T.T @ YT).tolist())
~~~

$\operatorname{Col} T$ y $\operatorname{Nul} T^T$ viven en $\mathbb{R}^3$, de dimensiones 2 y 1;
$\operatorname{Fil} T$ y $\operatorname{Nul} T$, en $\mathbb{R}^4$, de dimensiones 2 y 2. Las
columnas pivote son la 1 y la 3 de $T$. El vector $(-1, -1, 1)$ de $\operatorname{Nul} T^T$ dice
que la fila 3 de $T$ es la suma de las dos primeras. Los dos productos dan cero.
</details>
<!-- #endregion -->

### Ejercicio 2: otro certificado

Los pingüinos de aleta de 181 mm no son los únicos con la misma aleta y masas distintas. Elige otra
longitud de aleta, por ejemplo 200 mm (la solución usa esa), y busca esos pingüinos:
usa la lista `aleta` como el paso 3 lo hizo con 181 mm. Con dos de ellos de masas distintas, construye
$\mathbf{y} = \mathbf{e}_i - \mathbf{e}_j$, comprueba que $X^T\mathbf{y} = \mathbf{0}$ y que
$\mathbf{y} \cdot \mathbf{m} \neq 0$, y di en una oración qué certifica ese $\mathbf{y}$.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
filas con aleta de 200 mm: [52, 136, 300, 301]
sus masas: [4050, 3975, 3400, 3800]
X^T y = [0, 0, 0]    [1 a a^2]^T y = [0, 0, 0]
y . masa = 650
~~~

Una solución:

~~~python
filas_200 = [i for i in range(n) if aleta[i] == 200]
print("filas con aleta de 200 mm:", filas_200)
print("sus masas:", [masa[i] for i in filas_200])
y2 = sp.zeros(n, 1)
y2[52], y2[300] = 1, -1                 # la mas pesada menos la mas liviana
print("X^T y =", list(X.T @ y2), "   [1 a a^2]^T y =", list(Q.T @ y2))
print("y . masa =", (y2.T @ sp.Matrix(masa))[0])
~~~

Cuatro pingüinos tienen aleta de 200 mm, con masas de 3400 a 4050 g. Con
$\mathbf{y} = \mathbf{e}_{53} - \mathbf{e}_{301}$ (contando desde 1; en el código, las filas 52 y 300), $X^T\mathbf{y} = \mathbf{0}$,
porque esas dos filas de $X$ son iguales, y $\mathbf{y} \cdot \mathbf{m} = 4050 - 3400 = 650 \neq 0$.
Ese $\mathbf{y}$ certifica que la masa no está en $\operatorname{Col} X$ ni en el espacio columna
de $[\mathbf{1}\ \mathbf{a}\ \mathbf{a}^2]$: ningún modelo que use solo la aleta da exactamente
las masas de los 342 pingüinos. Cualquier par con la misma aleta y masas distintas sirve de
certificado; $\operatorname{Nul} X^T$ tiene dimensión 340, y caben muchos.
</details>
<!-- #endregion -->

### Ejercicio 3: la aleta centrada

En la L10, el diseño $[\mathbf{1}\ \mathbf{a}\ \mathbf{a}_c]$, con la aleta centrada
$\mathbf{a}_c = \mathbf{a} - \bar{a}\mathbf{1}$, que aquí se llama $X_c$, tiene columnas dependientes:
$\operatorname{Nul} X_c = \operatorname{Gen}\{(\bar{a}, -1, 1)\}$. ¿Qué filas nuevas tienen una
predicción determinada? Prueba con un pingüino de aleta de 200 mm, centrado con la media
$\bar{a}$ de los 342, y con el mismo pingüino centrado con 201 mm. Compara las predicciones de
$\mathbf{w} = (1940, 10, 0)$ y de $\mathbf{w} + 1000\,(\bar{a}, -1, 1)$.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Nul: [68713/342, -1, 1]   media: 68713/342 = 200.92
a_c = -0.915: en Fil True;  predicciones 3940.0 y 3940.0
a_c = -1.0: en Fil False;  predicciones 3940.0 y 3855.2
~~~

Una solución:

~~~python
media = sp.Rational(sum(aleta), n)
Xc = sp.Matrix.hstack(sp.Matrix(unos), sp.Matrix(aleta), sp.Matrix([v - media for v in aleta]))
hc = Xc.nullspace()[0]
w1 = sp.Matrix([1940, 10, 0])
w2 = w1 + 1000 * hc
print("Nul:", list(hc), "  media:", media, "=", round(float(media), 2))
for fila in ([1, 200, 200 - media], [1, 200, 200 - 201]):
    r = sp.Matrix(fila)
    en_fil = n not in Xc.T.row_join(r).rref()[1]
    p1, p2 = (r.T @ w1)[0], (r.T @ w2)[0]
    print(f"a_c = {round(float(fila[2]), 3)}: en Fil {en_fil};  "
          f"predicciones {round(float(p1), 1)} y {round(float(p2), 1)}")
~~~

$\bar{a} = \frac{68713}{342} \approx 200.92$ mm. Las filas de $\operatorname{Fil} X_c$ son las
$(r_1, r_2, r_3)$ con $r_3 = r_2 - \bar{a}\,r_1$: la aleta centrada tiene que ser la aleta menos la
media de los 342. El pingüino de 200 mm centrado así, $a_c = 200 - \bar{a} \approx -0.915$, está en
$\operatorname{Fil}$, y los dos pesos le dan 3940 g. Centrado con 201 mm, $a_c = -1$, no está, y los
dos pesos difieren en $1000\,(\bar{a} - 201) \approx -84.8$ g. Con otro múltiplo de
$(\bar{a}, -1, 1)$, la diferencia sería otra: la predicción no está determinada. Una fila nueva se
centra con la media de los datos con que se ajustó el modelo, no con la suya.
</details>
<!-- #endregion -->

## Resumen

- `columnspace()`, `rowspace()`, `nullspace()` y `A.T.nullspace()` dan una base de cada uno de los
  cuatro subespacios. `rowspace()` devuelve filas de una forma escalonada, no las originales: las
  filas originales en esas posiciones pueden ser dependientes, como en $B$.
- Las ecuaciones de $\operatorname{Col} A$ salen de $\operatorname{Nul} A^T$: reduciendo
  $[A \mid \mathbf{b}]$ con letras, reduciendo $A^T$, o leyendo las filas de $E$ en
  $[A \mid I] \to [R \mid E]$. $\mathbf{b} \in \operatorname{Col} A$ si y solo si
  $\mathbf{y} \cdot \mathbf{b} = 0$ para cada vector $\mathbf{y}$ de esa base.
- En los pingüinos, $\operatorname{Fil} X$ dice qué filas nuevas tienen una predicción determinada
  por los datos, y un vector de $\operatorname{Nul} X^T$ con $\mathbf{y} \cdot \mathbf{m} \neq 0$
  certifica que la masa no es una predicción. En el diseño de las especies, el pingüino sin especie
  queda fuera de $\operatorname{Fil} D$.
- La L12 le da nombre al número de pivotes y relaciona las cuatro dimensiones.
