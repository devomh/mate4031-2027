---
title: "Lab: Diagonalización y potencias de una matriz: $A = PDP^{-1}$ en una base de vectores propios"
unit: "VI"
lesson: 23
type: lab
tags: [diagonalización, matriz diagonalizable, base de vectores propios, potencias de una matriz, SymPy, np.linalg.eig, np.linalg.matrix_power, matriz de correlaciones, pingüinos]
difficulty: intermediate
duration: "60 mins"
---

# Lab: Diagonalización y potencias de una matriz: $A = PDP^{-1}$ en una base de vectores propios

**Meta:** diagonalizar una matriz con SymPy y con `np.linalg.eig`, y decidir con código cuándo se puede; calcular
potencias $A^k\mathbf{x}$ por las coordenadas de $\mathbf{x}$ en una base de vectores propios y compararlas con
`np.linalg.matrix_power`; y escribir los pingüinos en la base de vectores propios de su matriz de correlaciones, donde sus
coordenadas no están correlacionadas. Acompaña a la página de conceptos
[Diagonalización y potencias de una matriz](l23_concept_diagonalizacion_potencias.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u06_valores_propios/l23_lab_diagonalizacion_potencias.ipynb)

## Preparación

Colab ya tiene todo lo que usa este laboratorio: no hay nada que instalar.

Los pingüinos son los de la lección 1, del mismo archivo: las 342 aves con las cuatro medidas completas, estandarizadas
como en la lección 17 ($Z$).

El orden y los signos de las columnas que devuelve `np.linalg.eig`, las últimas cifras de los valores de los pingüinos, la
comparación $P^TP = I$ y los errores de punto flotante del Ejercicio 2 pueden salir distintos en Colab: por eso cada
lectura habla de lo que dio esta corrida, y la celda de los pingüinos ordena los valores propios de mayor a menor. Los
enteros que se desbordan en el Ejercicio 2 dan lo mismo en cualquier máquina.

```python
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp

RUTA = Path("../u01_vectores/data/penguins.csv")
URL = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u01_vectores/data/penguins.csv"
pinguinos = pd.read_csv(RUTA if RUTA.exists() else URL)
VARIABLES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
completos = pinguinos.dropna(subset=VARIABLES).reset_index(drop=True)
X = completos[VARIABLES].to_numpy(dtype=float)
n = len(X)
Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)        # estandarizadas, como en la L17
print("pinguinos completos:", n, "  medidas:", X.shape[1])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos completos: 342   medidas: 4
~~~
</details>
<!-- #endregion -->

## Paso 1: diagonalizar con SymPy y NumPy

La matriz de la lección 22, $A = \begin{pmatrix} 4 & 1 \\ 2 & 3 \end{pmatrix}$, tiene los vectores propios
$\mathbf{v}_1 = (1, 1)$ para $\lambda_1 = 5$ y $\mathbf{v}_2 = (1, -2)$ para $\lambda_2 = 2$. Con ellos como columnas,
$P = \begin{pmatrix} 1 & 1 \\ 1 & -2 \end{pmatrix}$ y $D = \operatorname{diag}(5, 2)$ dan $A = PDP^{-1}$. La celda pide
lo mismo a SymPy, que trabaja con números exactos, y a NumPy, que trabaja en punto flotante, y después decide si las dos
matrices de $3 \times 3$ $B_1$ y $B_2$ son diagonalizables.

`diagonalize` e `is_diagonalizable` llevan siempre `reals_only=True`: sin esa opción SymPy trabaja con números complejos y
llama diagonalizable, por ejemplo, a una rotación, que no tiene ningún vector propio real. `.eigenvects()` devuelve, para
cada valor propio, el valor, su multiplicidad y una base de su espacio propio: `len(base)` es la dimensión de ese espacio.

```python
A = np.array([[4, 1],
              [2, 3]])
P_sp, D_sp = sp.Matrix(A).diagonalize(reals_only=True)    # con matrices reales
print("SymPy:  P =", P_sp.tolist(), "  D =", D_sp.tolist())
print("P D P^(-1) == A:", P_sp * D_sp * P_sp.inv() == sp.Matrix(A))
valores, P = np.linalg.eig(A)
D = np.diag(valores)
print("NumPy:  valores =", valores, "  A P == P D:", np.allclose(A @ P, P @ D))
print("P (columnas de norma 1):")
print(P.round(4))
B1 = sp.Matrix([[1, 0, 1], [1, 2, -1], [-2, 0, 4]])
B2 = sp.Matrix([[1, 0, 1], [1, 2, 1], [-2, 0, 4]])
print("(valor, multiplicidad, dim del espacio propio):")
for nombre, B in [("B1", B1), ("B2", B2)]:
    print(nombre, "diagonalizable:", B.is_diagonalizable(reals_only=True), " ",
          [(valor, mult, len(base)) for valor, mult, base in B.eigenvects()])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
SymPy:  P = [[-1, 1], [2, 1]]   D = [[2, 0], [0, 5]]
P D P^(-1) == A: True
NumPy:  valores = [5. 2.]   A P == P D: True
P (columnas de norma 1):
[[ 0.7071 -0.4472]
 [ 0.7071  0.8944]]
(valor, multiplicidad, dim del espacio propio):
B1 diagonalizable: True   [(2, 2, 2), (3, 1, 1)]
B2 diagonalizable: False   [(2, 2, 1), (3, 1, 1)]
~~~
</details>

Ninguna de las dos respuestas es la nuestra, y las dos son válidas. SymPy puso primero el valor propio 2 y luego el 5, y
su primera columna, $(-1, 2)$, es $-\mathbf{v}_2$; la segunda es $\mathbf{v}_1$. En $D$ los valores van en el mismo orden
que las columnas de $P$, y con eso $PDP^{-1} = A$ se cumple exactamente. NumPy dio, en esta corrida, el 5 primero, y sus
columnas son múltiplos de norma 1 de $\mathbf{v}_1$ y $\mathbf{v}_2$: $(0.7071, 0.7071)$ es $\mathbf{v}_1/\sqrt{2}$, y
$(-0.4472, 0.8944)$ es $-\mathbf{v}_2/\sqrt{5}$. Cualquier múltiplo no nulo de un vector propio sirve de columna, en
cualquier orden, siempre que $D$ siga ese orden; por eso se comprueba $AP = PD$ en lugar de comparar $P$ con una lista.

$B_1$ y $B_2$ tienen los mismos valores propios con las mismas multiplicidades: 2 doble y 3 simple. Lo que las separa es
el espacio propio de 2: en $B_1$ es un plano, así que las dimensiones suman $2 + 1 = 3$ y hay una base de vectores
propios de $\mathbb{R}^3$; en $B_2$ es una recta, las dimensiones suman $1 + 1 = 2$ y no hay tres vectores propios
independientes.
<!-- #endregion -->

**Tu parte.** Para cada número $a$, sea
$F(a) = \begin{pmatrix} 5 & 0 & -2 \\ 2 & 3 & a \\ 1 & 0 & 2 \end{pmatrix}$.

- **(a)** Factoriza su polinomio característico con $a$ simbólico.
- **(b)** Para cada entero $a$ de $-3$ a $3$, decide con `is_diagonalizable(reals_only=True)` si $F(a)$ es diagonalizable.
  Calcula después el rango de $F - 3I$ para el valor de $a$ que lo es y para $a = 0$.
- **(c)** Para ese $a$, diagonaliza con SymPy. Pasa $F$ a NumPy con
  `Fn = np.array(F.subs(a, ____), dtype=float)`, con el $a$ que hallaste en (b) (así se convierte una matriz de SymPy en
  una de NumPy). Con lo que devuelve `np.linalg.eig(Fn)`, comprueba $FP = PD$ y que $P$ es invertible, con
  `np.linalg.matrix_rank`.

```python
# Completa cada linea marcada con ____ y quitale el # para ejecutarla.
a = sp.symbols("a")
lam = sp.symbols("lambda")
F = sp.Matrix([[5, 0, -2], [2, 3, a], [1, 0, 2]])
# (a)
# print("(a) det(F - lambda I) =", sp.factor(____))
# (b)
# for valor_a in range(-3, 4):
#     print("(b) a =", valor_a, "  diagonalizable:", ____)
# print("    rango de F - 3I:  el a de (b):", (F.subs(a, ____) - 3 * sp.eye(3)).rank(),
#       "  a = 0:", ____)
# (c)
# P_F, D_F = ____
# print("(c) SymPy:  P =", P_F.tolist())
# print("           D =", D_F.tolist())
# Fn = np.array(F.subs(a, ____), dtype=float)
# valores_F, P_Fn = np.linalg.eig(Fn)
# print("    NumPy:  valores =", valores_F.round(4) + 0.0, "  F P == P D:",
#       np.allclose(____, ____))
# print("    rango de P:", np.linalg.matrix_rank(____))
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
a = sp.symbols("a")
lam = sp.symbols("lambda")
F = sp.Matrix([[5, 0, -2], [2, 3, a], [1, 0, 2]])
print("(a) det(F - lambda I) =", sp.factor((F - lam * sp.eye(3)).det()))
for valor_a in range(-3, 4):
    print("(b) a =", valor_a, "  diagonalizable:",
          F.subs(a, valor_a).is_diagonalizable(reals_only=True))
print("    rango de F - 3I:  el a de (b):", (F.subs(a, -2) - 3 * sp.eye(3)).rank(),
      "  a = 0:", (F.subs(a, 0) - 3 * sp.eye(3)).rank())
P_F, D_F = F.subs(a, -2).diagonalize(reals_only=True)
print("(c) SymPy:  P =", P_F.tolist())
print("           D =", D_F.tolist())
Fn = np.array(F.subs(a, -2), dtype=float)
valores_F, P_Fn = np.linalg.eig(Fn)
print("    NumPy:  valores =", valores_F.round(4) + 0.0, "  F P == P D:",
      np.allclose(Fn @ P_Fn, P_Fn @ np.diag(valores_F)))
print("    rango de P:", np.linalg.matrix_rank(P_Fn))
~~~

~~~text
(a) det(F - lambda I) = -(lambda - 4)*(lambda - 3)**2
(b) a = -3   diagonalizable: False
(b) a = -2   diagonalizable: True
(b) a = -1   diagonalizable: False
(b) a = 0   diagonalizable: False
(b) a = 1   diagonalizable: False
(b) a = 2   diagonalizable: False
(b) a = 3   diagonalizable: False
    rango de F - 3I:  el a de (b): 1   a = 0: 2
(c) SymPy:  P = [[0, 1, 2], [1, 0, 2], [0, 1, 1]]
           D = [[3, 0, 0], [0, 3, 0], [0, 0, 4]]
    NumPy:  valores = [3. 4. 3.]   F P == P D: True
    rango de P: 3
~~~
</details>

**(a)** $\det(F - \lambda I) = -(\lambda - 3)^2(\lambda - 4)$, el mismo polinomio para todo $a$: $a$ no cambia los valores
propios, 3 doble y 4 simple. El valor propio 4 aporta siempre una recta; la pregunta es el espacio propio de 3.

**(b)** De los siete enteros, solo $a = -2$ da una matriz diagonalizable. El rango lo explica: con $a = -2$,
$F - 3I$ tiene rango 1, así que $\operatorname{Nul}(F - 3I)$ es un plano y las dimensiones suman $2 + 1 = 3$; con
$a = 0$ tiene rango 2, el espacio propio de 3 es una recta y faltan vectores propios. La matriz
$F - 3I = \begin{pmatrix} 2 & 0 & -2 \\ 2 & 0 & a \\ 1 & 0 & -1 \end{pmatrix}$ tiene rango 1 solo cuando su tercera columna
es $-1$ veces la primera, es decir, cuando $a = -2$: también entre los $a$ que no son enteros, $a = -2$ es el único.

**(c)** SymPy da $P = \begin{pmatrix} 0 & 1 & 2 \\ 1 & 0 & 2 \\ 0 & 1 & 1 \end{pmatrix}$ y
$D = \operatorname{diag}(3, 3, 4)$: las dos primeras columnas son una base del plano de 3, la tercera es un vector propio
de 4. NumPy, en esta corrida, puso los valores en el orden 3, 4, 3, con sus columnas en ese mismo orden, y $FP = PD$ se
cumple igual. Pero como el 3 es doble, $FP = PD$ por sí sola no basta: dos columnas del 3 sobre una misma recta también lo
cumplirían, y $P$ no sería invertible. `np.linalg.matrix_rank(P_Fn)` da 3: las dos columnas del 3 son independientes, y
$P$ es invertible.
<!-- #endregion -->

## Paso 2: potencias por coordenadas

Si $A = PDP^{-1}$, entonces $A^k = PD^kP^{-1}$, y $D^k$ solo eleva cada valor propio a la $k$. La celda lo hace de dos
maneras. Con SymPy, en forma cerrada: $A^k$ como función de un entero $k \ge 0$, comprobada en $k = 2$ contra `A @ A`. Con
NumPy, por coordenadas: $\mathbf{c} = P^{-1}\mathbf{x}$ son las coordenadas de $\mathbf{x} = (1, 0)$ en la base de vectores
propios (con `np.linalg.solve`, sin invertir $P$), y $A^k\mathbf{x} = P(D^k\mathbf{c})$; como $D$ es diagonal,
$D^k\mathbf{c}$ es `valores**j * c`, entrada por entrada. El resultado se compara con `np.linalg.matrix_power`.

```python
k = sp.symbols("k", integer=True, nonnegative=True)
P2 = sp.Matrix([[1, 1],
                [1, -2]])                   # v1 y v2 como columnas
A_k = P2 * sp.diag(5**k, 2**k) * P2.inv()
print("A^k fila 1 =", A_k.tolist()[0])
print("A^k fila 2 =", A_k.tolist()[1])
print("k = 2:", A_k.subs(k, 2).tolist(), "  A @ A:", (A @ A).tolist())
x = np.array([1, 0])
c = np.linalg.solve(P, x)                   # coordenadas de x en la base de vectores propios
for j in [1, 5, 10]:
    print("k =", j, "  por coordenadas:", (P @ (valores**j * c)).round(4) + 0.0,
          "  matrix_power:", np.linalg.matrix_power(A, j) @ x)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
A^k fila 1 = [2**k/3 + 2*5**k/3, -2**k/3 + 5**k/3]
A^k fila 2 = [-2*2**k/3 + 2*5**k/3, 2*2**k/3 + 5**k/3]
k = 2: [[18, 7], [14, 11]]   A @ A: [[18, 7], [14, 11]]
k = 1   por coordenadas: [4. 2.]   matrix_power: [4 2]
k = 5   por coordenadas: [2094. 2062.]   matrix_power: [2094 2062]
k = 10   por coordenadas: [6510758. 6509734.]   matrix_power: [6510758 6509734]
~~~
</details>

Cada entrada de $A^k$ es una combinación de $5^k$ y $2^k$: no hace falta multiplicar $A$ por sí misma $k$ veces, y en
$k = 2$ la fórmula da $\begin{pmatrix} 18 & 7 \\ 14 & 11 \end{pmatrix}$, lo mismo que `A @ A`. Por coordenadas, NumPy
coincide con `matrix_power` en $k = 1$, 5 y 10. En $A^k\mathbf{x} = c_1 5^k\mathbf{v}_1 + c_2 2^k\mathbf{v}_2$ el término
de 5 crece más deprisa: en $k = 10$ las dos componentes, 6510758 y 6509734, casi son iguales, y $A^{10}\mathbf{x}$ está
casi sobre la recta de $\mathbf{v}_1 = (1, 1)$, la del valor propio mayor. La $P$ de NumPy tiene columnas de norma 1, así
que sus coordenadas no son las de $\mathbf{v}_1$ y $\mathbf{v}_2$, pero el producto $P(D^k\mathbf{c})$ es el mismo vector.
<!-- #endregion -->

**Tu parte.** $B_1$ es la matriz del Paso 1, una matriz de SymPy: pásala a NumPy con `np.array(B1, dtype=float)`, como $F$
en el Paso 1. Sus vectores propios $(0, 1, 0)$ y $(1, 0, 1)$ para el valor propio 2 y $(1, -1, 2)$ para el 3 dan
$P = \begin{pmatrix} 0 & 1 & 1 \\ 1 & 0 & -1 \\ 0 & 1 & 2 \end{pmatrix}$ y
$D = \begin{pmatrix} 2 & 0 & 0 \\ 0 & 2 & 0 \\ 0 & 0 & 3 \end{pmatrix}$. Sea
$\mathbf{x} = (1, 0, 0)$.

- **(a)** Calcula $\mathbf{c}$ con `np.linalg.solve`, y $B_1^{10}\mathbf{x}$ por coordenadas; compáralo con `matrix_power`.
- **(b)** Escribe $B_1^k\mathbf{x}$ en forma cerrada con SymPy.
- **(c)** Cuando $k$ crece, ¿hacia qué recta gira $B_1^k\mathbf{x}$, y por qué?

```python
# Completa cada linea marcada con ____ y quitale el # para ejecutarla.
B1n = np.array(B1, dtype=float)
P_B = np.array([[0, 1, 1],
                [1, 0, -1],
                [0, 1, 2]], dtype=float)
valores_B = np.array([2, 2, 3], dtype=float)
x_B = np.array([1, 0, 0])
# (a)
# c_B = ____
# print("(a) c =", c_B.round(4) + 0.0)
# print("    k = 10  por coordenadas:", (P_B @ (____ * c_B)).round(4) + 0.0)
# print("            matrix_power:   ", np.linalg.matrix_power(B1n, 10) @ x_B)
# (b)
# P_Bs = sp.Matrix([[0, 1, 1], [1, 0, -1], [0, 1, 2]])
# B1_k = P_Bs * sp.diag(____, ____, ____) * P_Bs.inv()
# print("(b) B1^k x =", (B1_k * sp.Matrix([1, 0, 0])).T.tolist())
# (c)
# potencia = np.linalg.matrix_power(B1n, 30) @ x_B
# print("(c) B1^30 x / su mayor |componente|:", (potencia / np.abs(potencia).max()).round(4) + 0.0)
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
B1n = np.array(B1, dtype=float)
P_B = np.array([[0, 1, 1],
                [1, 0, -1],
                [0, 1, 2]], dtype=float)
valores_B = np.array([2, 2, 3], dtype=float)
x_B = np.array([1, 0, 0])
c_B = np.linalg.solve(P_B, x_B)
print("(a) c =", c_B.round(4) + 0.0)
print("    k = 10  por coordenadas:", (P_B @ (valores_B**10 * c_B)).round(4) + 0.0)
print("            matrix_power:   ", np.linalg.matrix_power(B1n, 10) @ x_B)
P_Bs = sp.Matrix([[0, 1, 1], [1, 0, -1], [0, 1, 2]])
B1_k = P_Bs * sp.diag(2**k, 2**k, 3**k) * P_Bs.inv()
print("(b) B1^k x =", (B1_k * sp.Matrix([1, 0, 0])).T.tolist())
potencia = np.linalg.matrix_power(B1n, 30) @ x_B
print("(c) B1^30 x / su mayor |componente|:", (potencia / np.abs(potencia).max()).round(4) + 0.0)
~~~

~~~text
(a) c = [-1.  2. -1.]
    k = 10  por coordenadas: [ -57001.   58025. -116050.]
            matrix_power:    [ -57001.   58025. -116050.]
(b) B1^k x = [[2*2**k - 3**k, -2**k + 3**k, 2*2**k - 2*3**k]]
(c) B1^30 x / su mayor |componente|: [-0.5  0.5 -1. ]
~~~
</details>

**(a)** $\mathbf{c} = (-1, 2, -1)$: $\mathbf{x} = -(0, 1, 0) + 2(1, 0, 1) - (1, -1, 2)$. Por coordenadas,
$B_1^{10}\mathbf{x} = (-57001, 58025, -116050)$, lo mismo que da `matrix_power`.

**(b)** $B_1^k\mathbf{x} = (2 \cdot 2^k - 3^k,\ -2^k + 3^k,\ 2 \cdot 2^k - 2 \cdot 3^k)$: es
$2^k(2, -1, 2) - 3^k(1, -1, 2)$, donde $(2, -1, 2) = -(0, 1, 0) + 2(1, 0, 1)$ es la parte de $\mathbf{x}$ en el plano del
valor propio 2.

**(c)** Hacia la recta de $(1, -1, 2)$. El valor propio 3 es mayor que 2, y el coeficiente de $(1, -1, 2)$ en
$\mathbf{x}$ es $-1$, no 0: al dividir entre $3^k$, el término de 2 se multiplica por $(2/3)^k$, que tiende a 0. En
$k = 30$, dividido entre su mayor componente, el vector ya es $(-0.5, 0.5, -1)$ a cuatro decimales, un múltiplo de
$(1, -1, 2)$.
<!-- #endregion -->

## Paso 3: los pingüinos

La matriz de correlaciones $R$ de las cuatro medidas estandarizadas es simétrica, y `np.linalg.eig` la diagonaliza. La
celda ordena sus valores propios de mayor a menor, con las columnas de $P$ en el mismo orden, y escribe cada pingüino en
la base de vectores propios: $Y = ZP$, una fila por ave. Después calcula $C_Y$, la matriz de covarianzas de esas
coordenadas, y compara lo que queda fuera de la diagonal en $R$ y en $C_Y$.

```python
R = Z.T @ Z / (n - 1)                                   # la matriz de correlaciones (L22)
print("R, en el orden de VARIABLES:")
print(R.round(4))
valores, P = np.linalg.eig(R)
orden = np.argsort(valores)[::-1]                       # de mayor a menor
valores, P = valores[orden], P[:, orden]
D = np.diag(valores)
print("valores:", valores.round(4))
print("R P == P D:", np.allclose(R @ P, P @ D), "  P^T P == I:", np.allclose(P.T @ P, np.eye(4)))
Y = Z @ P                                               # coordenadas en la base de vectores propios
C_Y = Y.T @ Y / (n - 1)                                 # sus covarianzas (L05)
print("covarianzas de las coordenadas Y:")
print(C_Y.round(4) + 0.0)
fuera_R = np.abs(R - np.diag(np.diag(R))).max()         # lo que queda fuera de la diagonal
fuera_Y = np.abs(C_Y - np.diag(np.diag(C_Y))).max()
print("mayor |valor| fuera de la diagonal:  R", fuera_R.round(4), "  C_Y", fuera_Y.round(4) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
R, en el orden de VARIABLES:
[[ 1.     -0.2351  0.6562  0.5951]
 [-0.2351  1.     -0.5839 -0.4719]
 [ 0.6562 -0.5839  1.      0.8712]
 [ 0.5951 -0.4719  0.8712  1.    ]]
valores: [2.7538 0.7725 0.3652 0.1085]
R P == P D: True   P^T P == I: True
covarianzas de las coordenadas Y:
[[2.7538 0.     0.     0.    ]
 [0.     0.7725 0.     0.    ]
 [0.     0.     0.3652 0.    ]
 [0.     0.     0.     0.1085]]
mayor |valor| fuera de la diagonal:  R 0.8712   C_Y 0.0
~~~
</details>

En $R$, la correlación más fuerte, 0.8712, es la de la aleta con la masa. En la base de vectores propios no queda
ninguna: $C_Y$ es diagonal (a cuatro decimales, 0 fuera de la diagonal) y su diagonal es la de $D$, los valores propios
2.7538, 0.7725, 0.3652 y 0.1085. Las cuatro coordenadas nuevas de cada pingüino no están correlacionadas entre sí, y la
varianza de cada una es su valor propio. En esta corrida, además, $P^TP = I$: las columnas de $P$ son ortonormales, así
que $P^{-1} = P^T$. Por eso, si $\mathbf{z}$ es la fila de un ave en $Z$, escrita como columna, su fila en $Y = ZP$ es
$\mathbf{z}^TP = (P^T\mathbf{z})^T = (P^{-1}\mathbf{z})^T$: sus coordenadas en la base de vectores propios. Y como las
columnas de $Z$ tienen media 0 y cada columna de $Y$ es una combinación de ellas, también las de $Y$, así que $C_Y = Y^TY/(n - 1)$ es su matriz de covarianzas. Por qué
$P^TP = I$ ocurre con toda matriz simétrica se verá más adelante en la Unidad VI.
<!-- #endregion -->

**Tu parte.** Repite el paso solo con los Chinstrap (`completos["species"] == "Chinstrap"`), estandarizados entre ellos:
su $R$ con `np.corrcoef`, sus valores propios de mayor a menor (con `.round(4)`), si $P^TP = I$, su $C_Y$, y el mayor valor
fuera de la diagonal antes y después. ¿Qué dos medidas eran las más correlacionadas?

```python
# Completa cada linea marcada con ____ y quitale el # para ejecutarla.
chinstrap = completos[completos["species"] == "Chinstrap"]
X_ch = chinstrap[VARIABLES].to_numpy(dtype=float)
n_ch = len(X_ch)
Z_ch = (X_ch - X_ch.mean(axis=0)) / X_ch.std(axis=0, ddof=1)
# R_ch = np.corrcoef(____, rowvar=False)
# print("Chinstrap:", n_ch)
# print(R_ch.round(4))
# valores_ch, P_ch = np.linalg.eig(R_ch)
# orden_ch = ____
# valores_ch, P_ch = valores_ch[orden_ch], P_ch[:, orden_ch]
# print("valores:", valores_ch.round(4))
# print("P^T P == I:", np.allclose(____, np.eye(4)))
# Y_ch = ____
# C_ch = Y_ch.T @ Y_ch / (n_ch - 1)
# print(C_ch.round(4) + 0.0)
# fuera_antes = np.abs(R_ch - np.diag(np.diag(R_ch))).max()
# fuera_despues = ____
# print(f"mayor |valor| fuera de la diagonal:  R {fuera_antes:.4f}   C_Y {fuera_despues:.4f}")
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
chinstrap = completos[completos["species"] == "Chinstrap"]
X_ch = chinstrap[VARIABLES].to_numpy(dtype=float)
n_ch = len(X_ch)
Z_ch = (X_ch - X_ch.mean(axis=0)) / X_ch.std(axis=0, ddof=1)
R_ch = np.corrcoef(X_ch, rowvar=False)
print("Chinstrap:", n_ch)
print(R_ch.round(4))
valores_ch, P_ch = np.linalg.eig(R_ch)
orden_ch = np.argsort(valores_ch)[::-1]
valores_ch, P_ch = valores_ch[orden_ch], P_ch[:, orden_ch]
print("valores:", valores_ch.round(4))
print("P^T P == I:", np.allclose(P_ch.T @ P_ch, np.eye(4)))
Y_ch = Z_ch @ P_ch
C_ch = Y_ch.T @ Y_ch / (n_ch - 1)
print(C_ch.round(4) + 0.0)
fuera_antes = np.abs(R_ch - np.diag(np.diag(R_ch))).max()
fuera_despues = np.abs(C_ch - np.diag(np.diag(C_ch))).max()
print(f"mayor |valor| fuera de la diagonal:  R {fuera_antes:.4f}   C_Y {fuera_despues:.4f}")
~~~

~~~text
Chinstrap: 68
[[1.     0.6535 0.4716 0.5136]
 [0.6535 1.     0.5801 0.6045]
 [0.4716 0.5801 1.     0.6416]
 [0.5136 0.6045 0.6416 1.    ]]
valores: [2.7348 0.5862 0.3556 0.3233]
P^T P == I: True
[[2.7348 0.     0.     0.    ]
 [0.     0.5862 0.     0.    ]
 [0.     0.     0.3556 0.    ]
 [0.     0.     0.     0.3233]]
mayor |valor| fuera de la diagonal:  R 0.6535   C_Y 0.0000
~~~
</details>

Son 68 Chinstrap. Sus valores propios, de mayor a menor, son 2.7348, 0.5862, 0.3556 y 0.3233, y en esta corrida
$P^TP = I$ también aquí. La mayor correlación fuera de la diagonal, 0.6535, desaparece en las coordenadas $Y$: $C_Y$ es
diagonal, con los valores propios en la diagonal. Esa correlación es la de `bill_length_mm` con `bill_depth_mm`: entre los
Chinstrap, las dos medidas del pico son las que más van juntas. En los 342 pingüinos, en cambio, la longitud y la
profundidad del pico tenían una correlación negativa, $-0.2351$, y la más fuerte era la de la aleta con la masa.
<!-- #endregion -->

## Tu turno

### Ejercicio 1: cuatro afirmaciones

Comprueba cada afirmación con `is_diagonalizable(reals_only=True)` sobre ejemplos, y da la razón si es cierta o un
contraejemplo si es falsa:

1. "Si $A^2$ es diagonalizable, $A$ también".
2. "Si $A$ es diagonalizable, $A^3$ también".
3. "Si $A$ y $B$ son diagonalizables, $AB$ también".
4. "Si $A$ es diagonalizable, toda matriz con su mismo polinomio característico también".

**Pista:** para un contraejemplo, piensa en una matriz triangular con un valor propio doble.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
(1) N: False   N^2 = [[0, 0], [0, 0]]   N^2: True
(2) A: True   su cubo: True
(2) B1: True   su cubo: True
(3) G1: True   G2: True   G1 G2 = [[1, 1], [0, 1]]   G1 G2: False
(4) mismo polinomio: True   B1: True   B2: False
~~~

Una solución:

~~~python
N = sp.Matrix([[0, 2], [0, 0]])
print("(1) N:", N.is_diagonalizable(reals_only=True), "  N^2 =", (N**2).tolist(),
      "  N^2:", (N**2).is_diagonalizable(reals_only=True))
for nombre, K in [("A", sp.Matrix(A)), ("B1", B1)]:
    print("(2)", nombre + ":", K.is_diagonalizable(reals_only=True), "  su cubo:",
          (K**3).is_diagonalizable(reals_only=True))
G1 = sp.Matrix([[1, 0], [0, -1]])
G2 = sp.Matrix([[1, 1], [0, -1]])
print("(3) G1:", G1.is_diagonalizable(reals_only=True),
      "  G2:", G2.is_diagonalizable(reals_only=True),
      "  G1 G2 =", (G1 * G2).tolist(),
      "  G1 G2:", (G1 * G2).is_diagonalizable(reals_only=True))
print("(4) mismo polinomio:", B1.charpoly(lam) == B2.charpoly(lam),
      "  B1:", B1.is_diagonalizable(reals_only=True), "  B2:", B2.is_diagonalizable(reals_only=True))
~~~

**(1)** Falsa. $N = \begin{pmatrix} 0 & 2 \\ 0 & 0 \end{pmatrix}$ tiene el valor propio 0 doble, y su espacio propio es
una recta: no es diagonalizable. Pero $N^2$ es la matriz cero, que ya es diagonal.

**(2)** Cierta. Si $A = PDP^{-1}$, entonces $A^3 = PDP^{-1}PDP^{-1}PDP^{-1} = PD^3P^{-1}$, y $D^3$ es diagonal: la misma $P$
diagonaliza $A^3$. Los dos ejemplos lo confirman, pero la razón es el cálculo, no los ejemplos.

**(3)** Falsa. $G_1 = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}$ ya es diagonal, y
$G_2 = \begin{pmatrix} 1 & 1 \\ 0 & -1 \end{pmatrix}$ es triangular con dos valores propios distintos, 1 y $-1$, así que
es diagonalizable. Su producto es la cizalla $\begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}$, con el valor propio 1 doble
y un espacio propio que es una recta.

**(4)** Falsa. $B_1$ y $B_2$ tienen el mismo polinomio característico, con 2 doble y 3 simple; $B_1$ es diagonalizable y
$B_2$ no. El polinomio da los valores propios y sus multiplicidades, pero no la dimensión de cada espacio propio.
</details>
<!-- #endregion -->

### Ejercicio 2: A elevada a 30, de cuatro maneras

Alguien afirma: "para $A^{30}$ da igual el camino: NumPy lo calcula bien". Con la $A$ del Paso 1, que es una matriz de
enteros, calcula $A^{30}$:

- **(a)** con `np.linalg.matrix_power(A, 30)`;
- **(b)** lo mismo con `A.astype(float)`;
- **(c)** como $PD^{30}P^{-1}$, con `valores_A, P_A = np.linalg.eig(A)`, `D_A = np.diag(valores_A)` y `np.linalg.inv`;
- **(d)** exacta, con `sp.Matrix(A)**30`; da el mayor error relativo de las entradas de cada camino frente a ella;
- **(e)** compara `np.iinfo(np.int64).max`, el mayor entero que cabe en `int64`, con $5^{27}$ y $5^{28}$: ¿cuál es el mayor
  $k$ para el que (a) es exacto?

Da tu veredicto sobre la afirmación, con `np.linalg.cond(P_A)` en la misma celda.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
(a) entrada (1, 1):  enteros -6307582095447830586   exacta 620881716410676924358
(a) enteros           mayor error relativo 1.0e+00
(b) A.astype(float)   mayor error relativo 2.0e-17
(c) P D^30 P^(-1)     mayor error relativo 2.3e-16
(e) tope int64: 9223372036854775807
    5^27: 7450580596923828125   True
    5^28: 37252902984619140625   False
    k exactos con enteros: de 1 a 27   27 valores
numero de condicion de P_A: 1.4
~~~

Una solución:

~~~python
exacta = sp.Matrix(A)**30
entera = np.linalg.matrix_power(A, 30)
flotante = np.linalg.matrix_power(A.astype(float), 30)
valores_A, P_A = np.linalg.eig(A)
D_A = np.diag(valores_A)
por_eig = P_A @ np.linalg.matrix_power(D_A, 30) @ np.linalg.inv(P_A)

def error_relativo(ruta):
    """El mayor error relativo de las entradas de ruta frente a la A^30 exacta."""
    return max(abs(int(ruta[i, j]) - exacta[i, j]) / exacta[i, j]
               for i in range(2) for j in range(2))

print("(a) entrada (1, 1):  enteros", entera[0, 0], "  exacta", exacta[0, 0])
caminos = [("(a) enteros", entera), ("(b) A.astype(float)", flotante),
           ("(c) P D^30 P^(-1)", por_eig)]
for nombre, ruta in caminos:
    print(f"{nombre:20s}  mayor error relativo {float(error_relativo(ruta)):.1e}")
tope = np.iinfo(np.int64).max
print("(e) tope int64:", tope)
print("    5^27:", 5**27, " ", 5**27 < tope)
print("    5^28:", 5**28, " ", 5**28 < tope)
exactos = [j for j in range(1, 31)
           if np.linalg.matrix_power(A, j).tolist() == (sp.Matrix(A)**j).tolist()]
print("    k exactos con enteros: de", min(exactos), "a", max(exactos), " ", len(exactos), "valores")
print(f"numero de condicion de P_A: {np.linalg.cond(P_A):.1f}")
~~~

`int(ruta[i, j])` convierte cada entrada en un entero de Python, exacto, así que el error se mide sin redondear la
$A^{30}$ exacta.

**(a)** La entrada $(1, 1)$ exacta, 620881716410676924358, tiene 21 cifras; la de `matrix_power` con enteros es
$-6307582095447830586$, negativa. Su error relativo es $1.0 \times 10^{0}$: no queda ninguna cifra correcta. Los enteros
de `int64` llegan hasta $2^{63} - 1 = 9223372036854775807$; pasado ese tope, el resultado se desborda y da la vuelta, sin
ningún aviso.

**(b), (c)** En esta corrida, los dos caminos en punto flotante tienen errores relativos de $2.0 \times 10^{-17}$ y
$2.3 \times 10^{-16}$: conservan casi todas las cifras que guarda un `float`.

**(e)** $5^{27}$ cabe por debajo del tope y $5^{28}$ no. Las entradas de $A^k$ crecen como $5^k$: con enteros,
`matrix_power` es exacto hasta $k = 27$ y deja de serlo en $k = 28$.

**Veredicto.** La afirmación es falsa: el camino importa. Con enteros, NumPy da un resultado que se desborda en silencio
desde $k = 28$. Los dos caminos en punto flotante sí lo calculan bien aquí, y el de $PD^{30}P^{-1}$ porque $P_A$ está
bien condicionada: $\kappa(P_A) = 1.4$. El
[Ejercicio 12 de la página de ejercicios](l23_exercises_diagonalizacion_potencias.qmd) tiene una $P$ de columnas casi
paralelas, en la que el camino por `eig` ya no conserva sus cifras.
</details>
<!-- #endregion -->

## Resumen

- Diagonalizar es elegir una base de vectores propios: sus vectores son las columnas de $P$, sus valores propios forman
  $D$, en el mismo orden, y $AP = PD$. SymPy (`diagonalize(reals_only=True)`) y NumPy (`np.linalg.eig`) dan bases
  distintas, múltiplos de los mismos vectores, y las dos son válidas.
- Una matriz de $n \times n$ es diagonalizable cuando las dimensiones de sus espacios propios suman $n$: $B_1$ y $B_2$
  tienen los mismos valores propios y solo $B_1$ lo es. El polinomio característico no basta para decidirlo.
- $A^k = PD^kP^{-1}$, y $A^k\mathbf{x}$ se calcula con las coordenadas $\mathbf{c}$ de $\mathbf{x}$: cada una se multiplica
  por su valor propio elevado a $k$. Cuando un valor propio tiene valor absoluto mayor que todos los demás y su
  coeficiente no es 0, $A^k\mathbf{x}$ gira hacia su recta.
- Con datos, las coordenadas $Y = ZP$ de los pingüinos en la base de vectores propios de $R$ no están correlacionadas: su
  matriz de covarianzas es $D$.
- Con enteros de 64 bits, una potencia grande se desborda sin aviso; en punto flotante, el camino por $PD^kP^{-1}$ depende
  de lo bien condicionada que esté $P$.
- La próxima lección parte de lo observado aquí, el valor propio mayor que manda en $A^k\mathbf{x}$, para estudiar cadenas
  de Markov.
