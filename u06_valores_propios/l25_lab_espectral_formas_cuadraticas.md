---
title: "Lab: Teorema espectral y formas cuadráticas"
unit: "VI"
lesson: 25
type: lab
tags: [matriz simétrica, teorema espectral, diagonalización ortogonal, forma cuadrática, definida positiva, matriz de covarianzas, eigh, pingüinos]
difficulty: intermediate
duration: "60 mins"
---

# Lab: Teorema espectral y formas cuadráticas

**Meta:** diagonalizar ortogonalmente una matriz simétrica con `np.linalg.eigh`; evaluar formas cuadráticas y
clasificarlas por los signos de sus valores propios con la función `clasificar`; y hallar la dirección de mayor varianza
de los pingüinos estandarizados. Acompaña a la página de conceptos
[Teorema espectral y formas cuadráticas](l25_concept_espectral_formas_cuadraticas.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u06_valores_propios/l25_lab_espectral_formas_cuadraticas.ipynb)

## Preparación

Colab ya tiene todo lo que usa este laboratorio: no hay nada que instalar.

Los datos son los pingüinos de la lección 17: los 342 con las cuatro medidas completas, estandarizados, en la matriz $Z$.
Cada columna de $Z$ es una medida, centrada y dividida entre su desviación estándar.

Las últimas cifras de algunos resultados, las columnas que da `np.linalg.eig` para un valor propio repetido y el signo
calculado de un valor propio que es exactamente 0 pueden salir distintos en Colab. Por eso cada lectura habla de lo que
dio esta corrida.

```python
from pathlib import Path

import numpy as np
import pandas as pd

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

Quedan 342 pingüinos con las cuatro medidas: largo y profundidad del pico, largo de la aleta y masa. En $Z$ cada medida
tiene media 0 y desviación estándar 1, así que las cuatro pesan lo mismo, sean milímetros o gramos.
<!-- #endregion -->

## Paso 1: diagonalización ortogonal con eigh

`np.linalg.eigh` es la función de NumPy para matrices simétricas. Devuelve los valores propios de menor a mayor y una
matriz $Q$ cuyas columnas son vectores propios de norma 1 (según su documentación); en esta corrida, también
perpendiculares entre sí, y las celdas del Paso 1 y del Paso 3 lo comprueban con $Q^TQ = I$. El signo de cada columna no está
fijado: la línea `Q = Q * np.sign(Q[0])` multiplica cada columna por el signo de su primera componente, para que esa
componente quede positiva. Si una primera componente fuera 0, `np.sign` daría 0 y borraría la columna; por eso este
laboratorio usa esa línea solo donde ninguna primera componente es 0: con la $A$ de abajo, con la matriz $G$ del Paso 2
y con los pingüinos.

La celda diagonaliza la matriz $A = \begin{pmatrix} 6 & -2 \\ -2 & 3 \end{pmatrix}$ de la página de conceptos y
comprueba $Q^TQ = I$ y $QDQ^T = A$. Después compara `eigh` con `np.linalg.eig` en una matriz con un valor propio repetido,
$A_3 = \begin{pmatrix} 2 & 1 & 1 \\ 1 & 2 & 1 \\ 1 & 1 & 2 \end{pmatrix}$.

```python
A = np.array([[6.0, -2.0],
              [-2.0, 3.0]])
valores, Q = np.linalg.eigh(A)                 # A es simetrica
Q = Q * np.sign(Q[0])                          # primera componente > 0
D = np.diag(valores)
print("valores (de menor a mayor):", valores)
print("Q (columnas de norma 1):")
print(Q.round(4))
print("Q^T Q == I:", np.allclose(Q.T @ Q, np.eye(2)), "  Q D Q^T == A:", np.allclose(Q @ D @ Q.T, A))
A3 = np.array([[2.0, 1.0, 1.0],
               [1.0, 2.0, 1.0],
               [1.0, 1.0, 2.0]])
valores3, Q3 = np.linalg.eigh(A3)
print("A3 con eigh:", valores3.round(4), "  Q3^T Q3 == I:", np.allclose(Q3.T @ Q3, np.eye(3)))
valores_e, P_e = np.linalg.eig(A3)
print("A3 con eig: ", valores_e.round(4), "  P^T P == I:", np.allclose(P_e.T @ P_e, np.eye(3)))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
valores (de menor a mayor): [2. 7.]
Q (columnas de norma 1):
[[ 0.4472  0.8944]
 [ 0.8944 -0.4472]]
Q^T Q == I: True   Q D Q^T == A: True
A3 con eigh: [1. 1. 4.]   Q3^T Q3 == I: True
A3 con eig:  [1. 4. 1.]   P^T P == I: False
~~~
</details>

Los valores propios de $A$ son 2 y 7, en ese orden. La primera columna de $Q$, $(0.4472, 0.8944)$, es
$(1, 2)/\sqrt{5}$, el vector propio de 2; la segunda, $(0.8944, -0.4472)$, es $(2, -1)/\sqrt{5}$, el de 7. Es la $Q$ de
[la sección 1 de la página de conceptos](l25_concept_espectral_formas_cuadraticas.qmd), que pone primero el valor propio
mayor, con las columnas en el otro orden. Las dos comprobaciones dan `True`: las columnas de $Q$ son ortonormales y
$A = QDQ^T$.

Con $A_3$, `eigh` da 1, 1 y 4, y en esta corrida sus tres columnas son ortonormales: `Q3^T Q3 == I` da `True`. `eig` da
los mismos valores en otro orden, pero en esta corrida sus columnas no lo son: cada una tiene norma 1, y la del valor
propio 4 es perpendicular a las otras dos, pero las dos del valor propio repetido 1 no son perpendiculares entre sí. Para
un valor propio repetido, `eig` devolvió una base cualquiera de su espacio propio; en esta corrida, `eigh` devolvió una
base ortonormal.
<!-- #endregion -->

Ahora tú. La matriz $T = \begin{pmatrix} 0 & 1 & 1 \\ 1 & 0 & 1 \\ 1 & 1 & 0 \end{pmatrix}$ es la matriz de adyacencia de
un triángulo de amigos (lección 5): tres personas, cada una amiga de las otras dos.

- **(a)** Calcula `valores_T, Q_T = np.linalg.eigh(T)` y `D_T = np.diag(valores_T)`. Imprime los valores y comprueba con
  `np.allclose` que $Q_T^TQ_T = I$ y que $Q_TD_TQ_T^T = T$.
- **(b)** Haz la misma comprobación de ortogonalidad con las columnas de `valores_eT, P_T = np.linalg.eig(T)`.
- **(c)** El vector $\mathbf{v} = (1, -1, 0)$ está en el plano $x_1 + x_2 + x_3 = 0$. Calcula `T @ v`. ¿Por qué dos
  matrices $Q$ válidas para $T$ pueden diferir en algo más que el orden y los signos de sus columnas?

```python
# Completa las lineas marcadas con ____ y quitales el #.
T = np.array([[0.0, 1.0, 1.0],
              [1.0, 0.0, 1.0],
              [1.0, 1.0, 0.0]])
v = np.array([1.0, -1.0, 0.0])
# valores_T, Q_T = ____
# D_T = ____
# print("valores de T:", valores_T.round(4))
# print("Q_T^T Q_T == I:", ____, "  Q_T D_T Q_T^T == T:", ____)
# valores_eT, P_T = np.linalg.eig(T)
# print("con eig:", valores_eT.round(4), "  P_T^T P_T == I:", ____)
# print("T v =", ____)
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
valores_T, Q_T = np.linalg.eigh(T)
D_T = np.diag(valores_T)
print("valores de T:", valores_T.round(4))
print("Q_T^T Q_T == I:", np.allclose(Q_T.T @ Q_T, np.eye(3)), "  Q_T D_T Q_T^T == T:", np.allclose(Q_T @ D_T @ Q_T.T, T))
valores_eT, P_T = np.linalg.eig(T)
print("con eig:", valores_eT.round(4), "  P_T^T P_T == I:", np.allclose(P_T.T @ P_T, np.eye(3)))
print("T v =", T @ v)
~~~

~~~text
valores de T: [-1. -1.  2.]
Q_T^T Q_T == I: True   Q_T D_T Q_T^T == T: True
con eig: [-1.  2. -1.]   P_T^T P_T == I: False
T v = [-1.  1.  0.]
~~~
</details>

**(a)** Los valores propios de $T$ son $-1$, $-1$ y $2$, y las dos comprobaciones dan `True`: $T = Q_TD_TQ_T^T$ con
$Q_T$ ortogonal. Ya comprobado, se ve por qué: $T = A_3 - 2I$, así que $T$ tiene los vectores propios de $A_3$, con
valores propios 2 menos: $1 - 2 = -1$ dos veces y $4 - 2 = 2$.

**(b)** En esta corrida, `False`: como con $A_3$, las columnas de `eig` para el valor propio repetido $-1$ no son
perpendiculares.

**(c)** $T\mathbf{v} = (-1, 1, 0) = -\mathbf{v}$: $\mathbf{v}$ es un vector propio de $-1$. No es casualidad: todo
vector no nulo del plano $x_1 + x_2 + x_3 = 0$ es un vector propio de $-1$, porque ese plano es todo el espacio propio de
$-1$. Para las dos columnas de $-1$ sirve entonces cualquier base ortonormal del plano, y hay infinitas: dos $Q$
válidas pueden diferir en un giro dentro del plano, no solo en el orden y los signos. La tercera columna sí queda fija
salvo el signo: $(1, 1, 1)/\sqrt{3}$, la del valor propio 2.
<!-- #endregion -->

## Paso 2: formas cuadráticas y su tipo

La forma cuadrática de una matriz simétrica $A$ es $\mathbf{x}^TA\mathbf{x}$, y en NumPy se escribe `x @ A @ x`.
`np.linalg.eigvalsh` da solo los valores propios de una matriz simétrica, de menor a mayor, sin los vectores.

La función `clasificar` lee el tipo de la matriz en los signos de esos valores. Un valor propio calculado puede salir
como un número diminuto en lugar de 0, así que la función usa una tolerancia: un valor cuenta como 0 cuando su tamaño es
a lo sumo `tol` veces el tamaño del mayor. Devuelve uno de los cinco tipos; para la matriz cero, "semidefinida
positiva". Al final, la celda evalúa la forma de $A$ en 1000 vectores unitarios al azar, las filas de `U`.

```python
def clasificar(matriz, tol=1e-10):
    """El tipo de una matriz simetrica, por los signos de sus valores propios."""
    valores = np.linalg.eigvalsh(matriz)       # de menor a mayor
    cero = tol * np.abs(valores).max()         # hasta aqui, un valor cuenta como 0
    if valores[0] > cero:
        return "definida positiva"
    if valores[-1] < -cero:
        return "definida negativa"
    if valores[0] >= -cero:
        return "semidefinida positiva"
    if valores[-1] <= cero:
        return "semidefinida negativa"
    return "indefinida"

x = np.array([1.0, 1.0])
print("x^T A x en (1, 1):", x @ A @ x)
S = np.array([[4.0, 2.0],
              [2.0, 1.0]])
B = np.array([[1.0, 2.0],
              [2.0, 1.0]])
for nombre, matriz in [("A", A), ("S", S), ("B", B), ("-A", -A)]:
    print(nombre, " valores:", np.linalg.eigvalsh(matriz).round(4) + 0.0, " ", clasificar(matriz))
rng = np.random.default_rng(25)
U = rng.standard_normal((1000, 2))
U = U / np.linalg.norm(U, axis=1, keepdims=True)    # filas de norma 1
formas = np.sum((U @ A) * U, axis=1)                # u^T A u para cada fila u
print("x^T A x en 1000 vectores unitarios: de", formas.min().round(4), "a", formas.max().round(4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
x^T A x en (1, 1): 5.0
A  valores: [2. 7.]   definida positiva
S  valores: [0. 5.]   semidefinida positiva
B  valores: [-1.  3.]   indefinida
-A  valores: [-7. -2.]   definida negativa
x^T A x en 1000 vectores unitarios: de 2.0 a 7.0
~~~
</details>

En $(1, 1)$ la forma $6x_1^2 - 4x_1x_2 + 3x_2^2$ vale $6 - 4 + 3 = 5$. Las cuatro matrices dan cuatro tipos distintos:
$A$ tiene sus dos valores propios positivos, $S$ tiene un 0 y un positivo, $B$ uno de cada signo y $-A$ los dos
negativos. El `+ 0.0` de la impresión convierte un `-0.` redondeado en `0.`; la decisión de `clasificar` no lo usa: usa
su tolerancia.

Las líneas que normalizan `U` y calculan `formas` trabajan con las 1000 filas a la vez. `np.linalg.norm(U, axis=1, keepdims=True)` da
la norma de cada fila como una columna de $1000 \times 1$, y no como un vector de 1000 entradas: así la división divide cada
una de las dos entradas de una fila entre la norma de esa fila. La fila $i$ de `U @ A` es $\mathbf{u}_i^TA$; multiplicada entrada a entrada por
$\mathbf{u}_i$ (`* U`) y sumada a lo largo de la fila (`axis=1`), da $\mathbf{u}_i^TA\mathbf{u}_i$, un número por fila.

En los 1000 vectores unitarios, la forma de $A$ nunca bajó de 2 ni pasó de 7, sus valores propios menor y mayor; en esta
corrida llegó a los dos con cuatro decimales. El valor 2 se alcanza en $\mathbf{q} = (1, 2)/\sqrt{5}$ y el 7 en
$(2, -1)/\sqrt{5}$, las columnas de $Q$ del Paso 1.
<!-- #endregion -->

Ahora tú, con la forma $3x_1^2 + 2x_2^2 + 4x_3^2 + 4x_1x_2 - 4x_1x_3$.

- **(a)** Escribe su matriz simétrica `G`. Imprime `np.linalg.eigvalsh(G).round(4) + 0.0` y `clasificar(G)`, como la
  celda. Cada cuadrado tiene un coeficiente positivo: ¿es la forma definida positiva?
- **(b)** Calcula `valores_G, Q_G = np.linalg.eigh(G)`, aplica la regla de signos de las celdas y toma
  `x = Q_G[:, 0]`. Es un vector no nulo donde la forma vale 0: compruébalo con `x @ G @ x`.
- **(c)** ¿Cuál es el mayor valor de la forma en los vectores unitarios? ¿Y el menor?

```python
# Completa las lineas marcadas con ____ y quitales el #.
# G = np.array([[____, ____, ____],
#               [____, ____, ____],
#               [____, ____, ____]])
# print("valores de G:", np.linalg.eigvalsh(G).round(4) + 0.0, " ", clasificar(G))
# valores_G, Q_G = np.linalg.eigh(G)
# Q_G = ____                                   # la regla de signos de las celdas
# x = Q_G[:, 0]
# print("x =", x.round(4), "  x^T G x es 0:", np.isclose(____, 0))
# print("mayor:", ____, "  menor:", ____)
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
G = np.array([[3.0, 2.0, -2.0],
              [2.0, 2.0, 0.0],
              [-2.0, 0.0, 4.0]])
print("valores de G:", np.linalg.eigvalsh(G).round(4) + 0.0, " ", clasificar(G))
valores_G, Q_G = np.linalg.eigh(G)
Q_G = Q_G * np.sign(Q_G[0])
x = Q_G[:, 0]
print("x =", x.round(4), "  x^T G x es 0:", np.isclose(x @ G @ x, 0))
print("mayor:", valores_G[-1].round(4), "  menor:", valores_G[0].round(4) + 0.0)
~~~

~~~text
valores de G: [0. 3. 6.]   semidefinida positiva
x = [ 0.6667 -0.6667  0.3333]   x^T G x es 0: True
mayor: 6.0   menor: 0.0
~~~
</details>

**(a)** $G = \begin{pmatrix} 3 & 2 & -2 \\ 2 & 2 & 0 \\ -2 & 0 & 4 \end{pmatrix}$: en la diagonal, los coeficientes de los
cuadrados; fuera de ella, la mitad de cada término cruzado, $4x_1x_2$ en $g_{12}$ y $g_{21}$, $-4x_1x_3$ en $g_{13}$ y
$g_{31}$. Sus valores propios son 0, 3 y 6, y `clasificar` dice "semidefinida positiva". La forma no es definida
positiva: los coeficientes positivos de los cuadrados no bastan, porque los términos cruzados pueden compensarlos.

**(b)** $\mathbf{x} = (0.6667, -0.6667, 0.3333)$, es decir, $(2, -2, 1)/3$, y la forma vale 0 en él. Con
$(2, -2, 1)$ se comprueba a mano: $3 \cdot 4 + 2 \cdot 4 + 4 \cdot 1 + 4(2)(-2) - 4(2)(1) = 24 - 16 - 8 = 0$. Una forma
definida positiva solo vale 0 en $\mathbf{0}$; esta vale 0 en un vector no nulo.

**(c)** En los vectores unitarios, la forma llega a lo sumo a 6, el mayor valor propio, y como mínimo a 0, el menor. El
mínimo se alcanza en el $\mathbf{x}$ de (b).
<!-- #endregion -->

## Paso 3: los pingüinos

La matriz de correlaciones de los pingüinos es $R = Z^TZ/(n - 1)$, la matriz de covarianzas de los datos estandarizados
(lección 22). Es simétrica, así que se diagonaliza ortogonalmente (teorema espectral), y la celda usa `eigh`. La celda ordena los valores de mayor a menor
(`valores[::-1]`, con las columnas de `Q` en el mismo orden) y aplica la regla de signos.

Para un vector unitario $\mathbf{u}$, $\mathbf{u}^TR\mathbf{u}$ es la varianza de los datos a lo largo de $\mathbf{u}$:
la varianza de los números $Z\mathbf{u}$. La celda la calcula de las dos maneras para $\mathbf{q}_1$, la prueba con
$\mathbf{u} = \mathbf{g}_1/2$ de la lección 17, y la evalúa en 2000 direcciones al azar.

```python
R = Z.T @ Z / (n - 1)                               # correlaciones (L22)
valores, Q = np.linalg.eigh(R)
valores, Q = valores[::-1], Q[:, ::-1]              # de mayor a menor
Q = Q * np.sign(Q[0])
print("valores:", valores.round(4), "  Q^T Q == I:", np.allclose(Q.T @ Q, np.eye(4)))
q1, q4 = Q[:, 0], Q[:, 3]
print("q1:", q1.round(4))
print("q4:", q4.round(4))
print("varianza de Z q1:", (Z @ q1).var(ddof=1).round(4), "  q1^T R q1:", (q1 @ R @ q1).round(4))
u = np.array([1, -1, 1, 1]) / 2                     # g1 de la L17, de norma 1
print("a lo largo de u = g1/2:", (u @ R @ u).round(4), "  cada medida:", np.diag(R).round(4))
rng = np.random.default_rng(25)
U = rng.standard_normal((2000, 4))
U = U / np.linalg.norm(U, axis=1, keepdims=True)
varianzas = np.sum((U @ R) * U, axis=1)
print("2000 direcciones al azar: de", varianzas.min().round(4), "a", varianzas.max().round(4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
valores: [2.7538 0.7725 0.3652 0.1085]   Q^T Q == I: True
q1: [ 0.4553 -0.4003  0.576   0.5484]
q4: [ 0.1455 -0.168  -0.7838  0.5799]
varianza de Z q1: 2.7538   q1^T R q1: 2.7538
a lo largo de u = g1/2: 2.7067   cada medida: [1. 1. 1. 1.]
2000 direcciones al azar: de 0.1122 a 2.7229
~~~
</details>

Los cuatro valores propios de $R$ son positivos: 2.7538, 0.7725, 0.3652 y 0.1085, y suman 4, la suma de las cuatro
varianzas de la diagonal, que valen 1. $Q^TQ = I$: las cuatro direcciones son perpendiculares. Es lo que la lección 23 vio
en una corrida, $P^TP = I$, y ahora tiene su razón: $R$ es simétrica.

$\mathbf{q}_1 = (0.4553, -0.4003, 0.5760, 0.5484)$ es la dirección de mayor varianza: a lo largo de ella los datos
estandarizados tienen varianza 2.7538, y las dos maneras de calcularla dan lo mismo. Las componentes del largo del pico,
la aleta y la masa son positivas, y la de la profundidad del pico, negativa: en esta dirección, la profundidad del pico
va en contra de las otras tres medidas. $\mathbf{q}_4 = (0.1455, -0.1680, -0.7838, 0.5799)$ es la de menor varianza,
0.1085.

La dirección $\mathbf{g}_1/2$ de la lección 17 da 2.7067: se acerca a 2.7538, pero no llega. A lo largo de cada medida
la varianza es 1. En las 2000 direcciones al azar, la varianza quedó entre 0.1122 y 2.7229: ninguna bajó de 0.1085 ni
pasó de 2.7538.
<!-- #endregion -->

Ahora tú, solo con los 151 pingüinos Adelie, estandarizados entre ellos.

- **(a)** Estandariza `X_a` en `Z_a` y calcula `R_a = np.corrcoef(Z_a.T)`. Con `eigh`, halla `valores_a, Q_a`, de mayor a
  menor y con las primeras componentes positivas, y toma `q1_a = Q_a[:, 0]`.
- **(b)** Calcula la varianza a lo largo de `q1_a` de dos maneras, `(Z_a @ q1_a).var(ddof=1)` y `q1_a @ R_a @ q1_a`, y
  qué parte es de 4, en por ciento.
- **(c)** Compara los signos de `q1_a` con los de la $\mathbf{q}_1$ de todos los pingüinos.

```python
# Completa las lineas marcadas con ____ y quitales el #.
X_a = X[completos["species"] == "Adelie"]
# Z_a = ____                                   # estandarizadas entre los Adelie
# R_a = np.corrcoef(Z_a.T)
# valores_a, Q_a = np.linalg.eigh(R_a)
# valores_a, Q_a = ____                        # de mayor a menor
# Q_a = Q_a * np.sign(Q_a[0])
# q1_a = Q_a[:, 0]
# print("Adelie:", len(X_a), "  valores:", valores_a.round(4))
# print("q1_a:", q1_a.round(4))
# print("q1 de todos:", q1.round(4))
# print("varianza de Z_a q1_a:", ____, "  q1_a^T R_a q1_a:", ____)
# print("parte de 4:", ____, "%")
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
Z_a = (X_a - X_a.mean(axis=0)) / X_a.std(axis=0, ddof=1)
R_a = np.corrcoef(Z_a.T)
valores_a, Q_a = np.linalg.eigh(R_a)
valores_a, Q_a = valores_a[::-1], Q_a[:, ::-1]
Q_a = Q_a * np.sign(Q_a[0])
q1_a = Q_a[:, 0]
print("Adelie:", len(X_a), "  valores:", valores_a.round(4))
print("q1_a:", q1_a.round(4))
print("q1 de todos:", q1.round(4))
print("varianza de Z_a q1_a:", (Z_a @ q1_a).var(ddof=1).round(4), "  q1_a^T R_a q1_a:", (q1_a @ R_a @ q1_a).round(4))
print("parte de 4:", (100 * valores_a[0] / 4).round(1), "%")
~~~

~~~text
Adelie: 151   valores: [2.3262 0.7118 0.6083 0.3537]
q1_a: [0.4894 0.4938 0.4364 0.5711]
q1 de todos: [ 0.4553 -0.4003  0.576   0.5484]
varianza de Z_a q1_a: 2.3262   q1_a^T R_a q1_a: 2.3262
parte de 4: 58.2 %
~~~
</details>

**(a)** Entre los Adelie, los valores propios son 2.3262, 0.7118, 0.6083 y 0.3537, y
$\mathbf{q}_1 = (0.4894, 0.4938, 0.4364, 0.5711)$, con sus cuatro componentes positivas.

**(b)** Las dos maneras dan 2.3262, el mayor valor propio. El total es 4, la suma de las cuatro varianzas estandarizadas,
así que esta dirección lleva el 58.2 % de la varianza de los Adelie.

**(c)** La componente de la profundidad del pico es $-0.4003$ con todos los pingüinos y $0.4938$ con los Adelie. Entre
los Adelie, a lo largo de $\mathbf{q}_1$ las cuatro medidas crecen juntas: un Adelie más grande tiende a tener el pico
más largo y más profundo. Con todos los pingüinos, la profundidad del pico va en contra de las otras tres porque las
especies difieren: los Gentoo tienen las aletas más largas, la masa mayor y el pico menos profundo de las tres especies.
Es la inversión de la lección 4: una relación dentro de cada especie que se invierte al mezclarlas.
<!-- #endregion -->

## Tu turno

### Ejercicio 1: tres afirmaciones

Comprueba cada afirmación con NumPy en ejemplos, y da la razón por la que es verdadera o un contraejemplo.

1. "El producto de dos matrices simétricas es simétrico."
2. "Si $A$ es simétrica, $A^2$ es semidefinida positiva."
3. "`np.linalg.eigh` da los mismos valores propios que `np.linalg.eig` para cualquier matriz cuadrada."

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
# (1) las A y B de las celdas
AB = A @ B
print("A B =")
print(AB)
print("A B simetrica:", np.allclose(AB, AB.T))
# (2) B es indefinida; su cuadrado
B2 = B @ B
print("B^2 =")
print(B2)
print("valores de B^2:", np.linalg.eigvalsh(B2).round(4), "  ", clasificar(B2))
# (3) la matriz de la L22, que no es simetrica
M = np.array([[4.0, 1.0],
              [2.0, 3.0]])
valores_h, Q_h = np.linalg.eigh(M)
valores_g, P_g = np.linalg.eig(M)
print("eigh:", valores_h.round(4), "  eig:", valores_g.round(4))
print("eigh con (4 2; 2 3):", np.linalg.eigvalsh(np.array([[4.0, 2.0], [2.0, 3.0]])).round(4))
~~~

~~~text
A B =
[[ 2. 10.]
 [ 4. -1.]]
A B simetrica: False
B^2 =
[[5. 4.]
 [4. 5.]]
valores de B^2: [1. 9.]    definida positiva
eigh: [1.4384 5.5616]   eig: [5. 2.]
eigh con (4 2; 2 3): [1.4384 5.5616]
~~~
</details>

**(1) Falsa.** Con la $A$ y la $B$ de las celdas, $AB = \begin{pmatrix} 2 & 10 \\ 4 & -1 \end{pmatrix}$, que no es
simétrica. La razón: $(AB)^T = B^TA^T = BA$, y eso es $AB$ solo cuando $A$ y $B$ conmutan.

**(2) Verdadera.** Si $A$ es simétrica, $A^2 = AA = A^TA$, y
$\mathbf{x}^TA^TA\mathbf{x} = (A\mathbf{x}) \cdot (A\mathbf{x}) = \|A\mathbf{x}\|^2 \geq 0$ para todo $\mathbf{x}$.
Visto con valores propios: si $A\mathbf{v} = \lambda\mathbf{v}$, entonces $A^2\mathbf{v} = \lambda^2\mathbf{v}$, y los
valores propios de $A^2$ son los cuadrados de los de $A$. El ejemplo: $B$ es indefinida, con $-1$ y $3$, y
$B^2 = \begin{pmatrix} 5 & 4 \\ 4 & 5 \end{pmatrix}$ tiene 1 y 9. `clasificar` dice "definida positiva", que en este
caso es más: toda matriz definida positiva es también semidefinida positiva.

**(3) Falsa.** Con la matriz $\begin{pmatrix} 4 & 1 \\ 2 & 3 \end{pmatrix}$ de la lección 22, `eig` da 5 y 2, sus
valores propios, y `eigh` da 1.4384 y 5.5616, sin ningún aviso. Son los valores de
$\begin{pmatrix} 4 & 2 \\ 2 & 3 \end{pmatrix}$: `eigh` supone que la matriz es simétrica y lee solo su triángulo
inferior. Con una matriz simétrica, las dos dan los mismos valores, quizá en otro orden.
<!-- #endregion -->

### Ejercicio 2: ¿Definida positiva? Un valor propio calculado

Un compañero afirma: "`eigvalsh` dio un valor propio negativo, así que esta matriz de covarianzas es indefinida". Su
matriz es la de tres columnas: el largo de la aleta en milímetros, el mismo largo en centímetros y la masa en gramos.

```python
F = np.column_stack([X[:, 2], X[:, 2] / 10, X[:, 3]])
C_F = np.cov(F.T)
```

- **(a)** Calcula `np.linalg.eigvalsh(C_F)` e imprímelo tal como sale.
- **(b)** Calcula `clasificar(C_F)` y `clasificar(C_F, tol=0)`.
- **(c)** Calcula `C_F @ np.array([1, -10, 0])`. ¿Qué dice, exactamente?
- **(d)** Compara el tamaño del valor menor, dividido entre el mayor, con el $\varepsilon$ de la lección 21.

¿Cuál es tu veredicto sobre la afirmación?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
# columnas: aleta en mm, aleta en cm, masa en g
F = np.column_stack([X[:, 2], X[:, 2] / 10, X[:, 3]])
C_F = np.cov(F.T)
valores_F = np.linalg.eigvalsh(C_F)
print("valores de C_F:", valores_F)
print("clasificar:", clasificar(C_F), "  con tol=0:", clasificar(C_F, tol=0))
print("C_F (1, -10, 0) es 0 salvo el redondeo:", np.allclose(C_F @ np.array([1, -10, 0]), 0))
rel = np.abs(valores_F[0]) / np.abs(valores_F).max()
eps = np.finfo(float).eps
print("|menor| / mayor:", f"{rel:.0e}", "  epsilon:", f"{eps:.1e}")
~~~

~~~text
valores de C_F: [-6.52399868e-11  4.81200472e+01  6.43282666e+05]
clasificar: semidefinida positiva   con tol=0: indefinida
C_F (1, -10, 0) es 0 salvo el redondeo: True
|menor| / mayor: 1e-16   epsilon: 2.2e-16
~~~
</details>

**(a)** En esta corrida, `eigvalsh` da $-6.52399868 \times 10^{-11}$, $48.1200472$ y $643282.666$: el primero, negativo.

**(b)** Con su tolerancia, `clasificar` dice "semidefinida positiva"; con `tol=0`, en esta corrida, "indefinida". Si
el valor calculado hubiera salido positivo, `tol=0` habría dicho "definida positiva", y también se equivocaría: el
veredicto sería el mismo error en la otra dirección.

**(c)** $C_F(1, -10, 0)$ da ceros, salvo el redondeo. En aritmética exacta, $C_F(1, -10, 0) = \mathbf{0}$: 0 es un valor
propio de $C_F$, con vector propio $(1, -10, 0)$, y la varianza de la combinación $x_{mm} - 10x_{cm}$ es
$(1, -10, 0)^TC_F(1, -10, 0) = 0$. Esa combinación vale 0 en cada pingüino, porque la columna en centímetros es la de
milímetros dividida entre 10: una variable redundante (lección 12), y $C_F$ es singular.

**(d)** El tamaño del valor menor es $10^{-16}$ veces el del mayor, menos que $\varepsilon \approx 2.2 \times 10^{-16}$:
es lo que el redondeo deja de un 0 al lado de un número del tamaño de 643282.

**Veredicto: falsa.** Una matriz de covarianzas es siempre semidefinida positiva, porque
$\mathbf{u}^TC\mathbf{u}$ es una varianza, y esta, además, es singular. El signo de un 0 calculado es redondeo; lo decide
una tolerancia relativa al mayor valor propio, como la de `clasificar`, no el signo que imprime `eigvalsh`.
<!-- #endregion -->

## Resumen

- `np.linalg.eigh` es para matrices simétricas: valores de menor a mayor y columnas de norma 1 (según su documentación),
  de signo no fijado (`Q * np.sign(Q[0])` lo fija cuando ninguna primera componente es 0). En esta corrida sus columnas
  fueron también perpendiculares entre sí, aun con el valor propio repetido de $A_3$, y las celdas de los Pasos 1 y 3
  lo comprobaron con $Q^TQ = I$. Las columnas de `eig` para $A_3$ no fueron perpendiculares.
- Con un valor propio repetido, cualquier base ortonormal de su espacio propio sirve: dos $Q$ válidas pueden diferir en
  más que el orden y los signos.
- La forma $\mathbf{x}^TA\mathbf{x}$ es `x @ A @ x`. Su tipo sale de los signos de los valores propios, leídos con una
  tolerancia relativa al mayor (`clasificar`); en los vectores unitarios queda entre $\lambda_{\min}$ y $\lambda_{\max}$.
- Para los pingüinos, $\mathbf{u}^TR\mathbf{u}$ es la varianza a lo largo de $\mathbf{u}$, y $\mathbf{q}_1$, la
  dirección de mayor varianza. Entre los Adelie las cuatro medidas van juntas; con las tres especies, la profundidad del
  pico va en contra de las demás.
- Una matriz de covarianzas es semidefinida positiva; un valor propio calculado diminuto y negativo es un 0 redondeado.
- La Unidad VII sigue desde aquí: de una dirección de mayor varianza al mejor plano, con la SVD.
