---
title: "Lab: Existencia y unicidad"
unit: "II"
lesson: 7
type: lab
tags: [existencia, unicidad, variables libres, sistemas homogéneos, sympy, numpy, pinguinos, punto flotante]
difficulty: introductory
duration: "60 mins"
---

# Lab: Existencia y unicidad

**Meta:** decidir con SymPy cuántas soluciones tiene un sistema, escribir todas las soluciones de
la panadería con cajas surtidas, calcular las soluciones de un sistema homogéneo, ver por qué
ninguna recta pasa por los 342 pingüinos y qué pasa cuando los pesos no están determinados, y
reconocer lo que la computadora no puede decidir sola. Acompaña a la página de conceptos
[Existencia y unicidad de soluciones; sistemas homogéneos](l07_concept_existencia_unicidad.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u02_matrices_sistemas/l07_lab_existencia_unicidad.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy, pandas, SymPy y Matplotlib. La celda de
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

## Paso 1: ¿ninguna, una o infinitas?

En la L06, `.rref()` daba la forma escalonada reducida y la lista de las columnas pivote, contadas
desde 0. Esa lista basta para clasificar un sistema. Si la matriz aumentada tiene `n` incógnitas,
sus columnas son `0, ..., n - 1`, y la del lado derecho es la `n`. La función `clasificar` aplica
el teorema de la página de conceptos: si la última columna es columna pivote, no hay solución; si
no, hay una sola cuando cada incógnita tiene su pivote, e infinitas cuando falta alguno.
`M.shape[1]` es el número de columnas, y `n in pivotes` vale `True` si `n` está en la lista.

```python
def clasificar(M):
    """Cuantas soluciones tiene el sistema de matriz aumentada M: ninguna, una o infinitas."""
    F, pivotes = M.rref()
    n = M.shape[1] - 1                  # incognitas: todas las columnas menos la ultima
    if n in pivotes:                    # la ultima columna es columna pivote
        return "ninguna"
    if len(pivotes) == n:               # cada incognita tiene su pivote
        return "una"
    return "infinitas"


tres = [("x + y = 2, x - y = 0  ", sp.Matrix([[1, 1, 2], [1, -1, 0]])),
        ("x + y = 2, x + y = 3  ", sp.Matrix([[1, 1, 2], [1, 1, 3]])),
        ("x + y = 2, 2x + 2y = 4", sp.Matrix([[1, 1, 2], [2, 2, 4]]))]
for nombre, M in tres:
    print(nombre, "->", clasificar(M), "  pivotes:", M.rref()[1])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
x + y = 2, x - y = 0   -> una   pivotes: (0, 1)
x + y = 2, x + y = 3   -> ninguna   pivotes: (0, 2)
x + y = 2, 2x + 2y = 4 -> infinitas   pivotes: (0,)
~~~
</details>

Son los tres sistemas de la figura de la página de conceptos. En el segundo, la columna 2 (la del
lado derecho) es columna pivote: la forma reducida tiene la fila $(0, 0 \mid 1)$, que dice $0 =
1$. En el tercero, la única columna pivote es la 0: la de $y$ no tiene pivote, y $y$ es libre.
<!-- #endregion -->

## Paso 2: la panadería con cajas surtidas

La matriz aumentada de la página de conceptos: una columna por producto (pan, bizcocho, galletas
y la caja surtida) y una fila por ingrediente (harina, azúcar y mantequilla), con las filas del
azúcar y de la mantequilla ya multiplicadas por 2, como en la L06, para no tener decimales.

```python
Mc = sp.Matrix([[2, 1, 1, 3, 9],
                [1, 2, 1, 3, 7],
                [1, 1, 2, 2, 8]])
F, pivotes = Mc.rref()
print(F)
print("columnas pivote:", pivotes, "->", clasificar(Mc))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Matrix([[1, 0, 0, 1, 3], [0, 1, 0, 1, 1], [0, 0, 1, 0, 2]])
columnas pivote: (0, 1, 2) -> infinitas
~~~
</details>

La columna 3, la de las cajas, no tiene pivote: $t_4$ es libre. Las filas dicen $t_1 + t_4 = 3$,
$t_2 + t_4 = 1$ y $t_3 = 2$, así que las soluciones son
$\mathbf{t} = (3, 1, 2, 0) + t_4(-1, -1, 0, 1)$.
<!-- #endregion -->

Cada valor de $t_4$ da una solución. La celda las prueba con los kilos reales de la L05: `A` tiene
una columna por producto, y la de la caja es la suma de las recetas del pan y del bizcocho.

```python
R = np.array([[2, 0.5, 0.5],
              [1, 1, 0.5],
              [1, 0.5, 1]])             # recetas por ingredientes, en kg (L05)
caja = R[0] + R[1]                      # una tanda de pan y una de bizcocho
A = np.column_stack([R.T, caja])        # ingredientes por productos
p = np.array([3, 1, 2, 0])
v = np.array([-1, -1, 0, 1])
for t4 in range(4):
    t = p + t4 * v
    print("t4 =", t4, "  tandas:", t, "  ingredientes:", A @ t)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
t4 = 0   tandas: [3 1 2 0]   ingredientes: [9.  3.5 4. ]
t4 = 1   tandas: [2 0 2 1]   ingredientes: [9.  3.5 4. ]
t4 = 2   tandas: [ 1 -1  2  2]   ingredientes: [9.  3.5 4. ]
t4 = 3   tandas: [ 0 -2  2  3]   ingredientes: [9.  3.5 4. ]
~~~
</details>

Las cuatro dan los ingredientes del lunes: para el álgebra, todas son soluciones. Pero una tanda
negativa no se puede hornear. Solo $t_4 = 0$ y $t_4 = 1$ dan tandas que no son negativas, así que
el lunes se hicieron 3 de pan, 1 de bizcocho y 2 de galletas, **o** 2 de pan, 2 de galletas y una
caja. Los ingredientes no permiten saber cuál.
<!-- #endregion -->

El martes se usaron 4 kg de harina, 2.5 de azúcar y 1.5 de mantequilla. Completa las líneas
marcadas, quita los `#` y ejecuta: la matriz aumentada del martes, con las filas del azúcar y de la
mantequilla multiplicadas por 2, y su forma reducida.

```python
# martes = sp.Matrix([[2, 1, 1, 3, 4],
#                     [1, 2, 1, 3, ____],     # <- completa: el azucar, por 2
#                     [1, 1, 2, 2, ____]])    # <- completa: la mantequilla, por 2
# print(martes.rref())
# print(clasificar(martes))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
(Matrix([
[1, 0, 0, 1, 1],
[0, 1, 0, 1, 2],
[0, 0, 1, 0, 0]]), (0, 1, 2))
infinitas
~~~
</details>

Una solución para las líneas marcadas:

~~~python
martes = sp.Matrix([[2, 1, 1, 3, 4],
                    [1, 2, 1, 3, 5],
                    [1, 1, 2, 2, 3]])
~~~

Las soluciones son $(1 - t_4, 2 - t_4, 0, t_4)$. Sin tandas negativas, $t_4$ es 0 o 1: el martes
se hicieron 1 de pan y 2 de bizcocho, o 1 de bizcocho y una caja. En los dos casos, ninguna de
galletas: eso sí lo dicen los ingredientes.
<!-- #endregion -->

## Paso 3: sistemas homogéneos

El sistema homogéneo de la panadería, $C\mathbf{t} = \mathbf{0}$, pregunta qué cambios en la
producción no cambian los ingredientes. `C.nullspace()` da una lista de vectores, uno por cada
variable libre, y sus combinaciones son todas las soluciones del sistema homogéneo. `.T` muestra
un vector de SymPy como una fila; `@` multiplica matrices de SymPy, como en NumPy.

```python
C = Mc[:, :4]                           # los coeficientes: todo menos la ultima columna
h = C.nullspace()
print("vectores:", len(h))
print("h:", h[0].T)
print("C h:", (C @ h[0]).T)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
vectores: 1
h: Matrix([[-1, -1, 0, 1]])
C h: Matrix([[0, 0, 0]])
~~~
</details>

Es el vector $\mathbf{v}$ del Paso 2: una caja más, una tanda de pan y una de bizcocho menos. Las
soluciones del lunes son $(3, 1, 2, 0)$ más los múltiplos de $\mathbf{h}$, como dice el teorema de
la estructura.
<!-- #endregion -->

En la L06, la matriz `K` tenía dos columnas sin pivote. Tomada como la matriz de coeficientes de un
sistema homogéneo con cuatro incógnitas, sus soluciones necesitan dos vectores. Completa las líneas
marcadas, quita los `#` y ejecuta.

```python
# K = sp.Matrix([[1, 2, 1, 1], [2, 4, 0, 6], [3, 6, 1, 7]])
# hK = ____                             # <- completa: los vectores de K x = 0
# for vector in hK:
#     print("vector:", vector.T, "  K vector:", (K @ vector).T)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
vector: Matrix([[-2, 1, 0, 0]])   K vector: Matrix([[0, 0, 0]])
vector: Matrix([[-3, 0, 2, 1]])   K vector: Matrix([[0, 0, 0]])
~~~
</details>

Una solución para la línea marcada:

~~~python
hK = K.nullspace()
~~~

Las soluciones de $K\mathbf{x} = \mathbf{0}$ son $s(-2, 1, 0, 0) + t(-3, 0, 2, 1)$: una variable
libre por cada columna sin pivote, $x_2$ y $x_4$, y cada vector tiene un 1 en la posición de su
variable libre y un 0 en la de la otra.
<!-- #endregion -->

## Paso 4: los pingüinos

En la L06, una recta pasaba exactamente por dos pingüinos. ¿Y por todos? Primero, los pingüinos
con aleta de 181 mm. `aleta == 181` es un arreglo de `True` y `False`, una máscara como en la L02,
y `.sum()` cuenta los `True`.

```python
aleta = medidas[:, 2]
masa = medidas[:, 3]
misma = aleta == 181
print("pinguinos con aleta de 181 mm:", misma.sum())
print("sus masas:", masa[misma])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos con aleta de 181 mm: 7
sus masas: [3750. 3625. 3300. 2850. 3175. 3700. 3600.]
~~~
</details>

Siete pingüinos tienen la misma aleta y masas distintas. Una recta
$\text{masa} = w_0 + w_1 \cdot \text{aleta}$ da una sola masa para cada aleta: no puede pasar por
dos de ellos.
<!-- #endregion -->

Los pingüinos 0 y 5 dan las ecuaciones $w_0 + 181w_1 = 3750$ y $w_0 + 181w_1 = 3625$. Después,
el sistema con los 342 pingüinos: una fila $(1, \text{aleta}, \text{masa})$ por pingüino. Las
medidas son números enteros; `.astype(int)` los guarda como enteros, para que SymPy haga las
cuentas exactas, sin redondear.

```python
P2 = sp.Matrix([[1, 181, 3750], [1, 181, 3625]])
print("pinguinos 0 y 5:", P2.rref()[0], "->", clasificar(P2))

todos = sp.Matrix(np.column_stack([np.ones(n), aleta, masa]).astype(int))
print("los 342:", todos.shape, "  pivotes:", todos.rref()[1], "->", clasificar(todos))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos 0 y 5: Matrix([[1, 181, 0], [0, 0, 1]]) -> ninguna
los 342: (342, 3)   pivotes: (0, 1, 2) -> ninguna
~~~
</details>

Con los pingüinos 0 y 5, la forma reducida tiene la fila $(0, 0 \mid 1)$: el reemplazo
$F_2 \to F_2 - F_1$ da $0 = -125$, y al escalar queda $0 = 1$. Con los 342, la columna de la masa
también es columna pivote: ninguna recta pasa por todos. En la Unidad V se busca la recta que más
se acerca.
<!-- #endregion -->

Los pingüinos 0, 1 y 2 tienen aletas distintas, 181, 186 y 195 mm. ¿Pasa una recta por los tres?
Completa la línea marcada, quita los `#` y ejecuta.

```python
# P3 = sp.Matrix(np.column_stack([np.ones(3), aleta[:3], masa[:3]]).astype(int))
# print("pinguinos 0, 1 y 2:", ____)    # <- completa: clasifica el sistema P3
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos 0, 1 y 2: ninguna
~~~

Con `clasificar(P3)`. Tres ecuaciones y dos incógnitas: aunque las aletas sean distintas, los tres
puntos no están en una recta. La recta de la L06 pasa por los pingüinos 0 y 1 y predice
$1940 + 10 \cdot 195 = 3890$ g para el pingüino 2, que pesa 3250 g.
</details>
<!-- #endregion -->

Ahora el problema contrario. Si el modelo usa la aleta dos veces, en milímetros y en centímetros,
hay tres pesos, $w_0 + w_1 \cdot \text{aleta}_{\text{mm}} + w_2 \cdot \text{aleta}_{\text{cm}}$. Por
los pingüinos 0 y 1, con $181$ mm $= 18.1$ cm y $186$ mm $= 18.6$ cm, el sistema tiene dos
ecuaciones y tres incógnitas. `sp.Rational(181, 10)` es la fracción exacta $\frac{181}{10}$.

```python
Pr = sp.Matrix([[1, 181, sp.Rational(181, 10), 3750],
                [1, 186, sp.Rational(186, 10), 3800]])
print(Pr.rref())
print(clasificar(Pr))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
(Matrix([
[1, 0,    0, 1940],
[0, 1, 1/10,   10]]), (0, 1))
infinitas
~~~
</details>

$w_2$ es libre: $w_0 = 1940$ y $w_1 = 10 - \frac{w_2}{10}$, así que
$\mathbf{w} = (1940, 10, 0) + w_2(0, -0.1, 1)$. Con $w_2 = 0$ es la recta de la L06.
<!-- #endregion -->

Tres de esos pesos, en los 342 pingüinos:

```python
Xr = np.column_stack([np.ones(n), aleta, aleta / 10])
for w2 in [0, 10, 100]:
    w = np.array([1940, 10, 0]) + w2 * np.array([0, -0.1, 1])
    pred = Xr @ w
    print("w =", np.round(w, 1), "  primeras predicciones:", np.round(pred[:3], 1),
          "  error medio:", round(np.abs(pred - masa).mean(), 1))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
w = [1940.   10.    0.]   primeras predicciones: [3750. 3800. 3890.]   error medio: 571.6
w = [1940.    9.   10.]   primeras predicciones: [3750. 3800. 3890.]   error medio: 571.6
w = [1940.    0.  100.]   primeras predicciones: [3750. 3800. 3890.]   error medio: 571.6
~~~
</details>

Los pesos cambian y las predicciones no, en ninguno de los 342 pingüinos: el error medio es el de
la recta de la L06. La razón es el sistema homogéneo: $(0, -0.1, 1)$ cumple
$X_r(0, -0.1, 1) = -0.1 \cdot \text{aleta}_{\text{mm}} + \text{aleta}_{\text{cm}} = \mathbf{0}$,
así que sumarlo a $\mathbf{w}$ no cambia $X_r\mathbf{w}$. Los datos determinan las predicciones,
pero no los pesos. En la Unidad III esto tiene nombre.
<!-- #endregion -->

La figura muestra los 342 pingüinos, los siete de aleta 181 mm en naranja, y la recta de la L06,
que pasa por el pingüino 0. `misma` selecciona los pingüinos naranjas; `zorder=3` los pone encima.

```python
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(aleta, masa, s=10, color="lightgray")
ax.scatter(aleta[misma], masa[misma], s=18, color="tab:orange", zorder=3,
           label="aleta de 181 mm")
t = np.array([170, 235])
ax.plot(t, 1940 + 10 * t, color="tab:blue", label="recta de la L06")
ax.set_xlabel("aleta (mm)")
ax.set_ylabel("masa (g)")
ax.legend()
plt.show()
```

**Cómo leer la figura.** Los siete puntos naranjas están en una columna vertical, sobre la aleta
de 181 mm, con masas de 2850 a 3750 g. La recta azul pasa por uno solo de ellos, el de 3750 g: una
recta corta esa columna en un solo punto. Lo mismo pasa con otras aletas repetidas, por eso el
sistema de los 342 no tiene solución.

## Paso 5: lo que la computadora no decide sola

`np.linalg.solve` supone que el sistema es cuadrado y tiene una sola solución, y elimina en punto
flotante. Si encuentra un pivote exactamente 0, da un error. `try` intenta ejecutar el bloque; si ocurre un error del tipo `np.linalg.LinAlgError`,
Python ejecuta el bloque de `except`, y `error` es el mensaje.

```python
S = np.array([[1, 1], [2, 2]])
for b in [np.array([2, 4]), np.array([2, 5])]:
    try:
        print("b =", b, "->", np.linalg.solve(S, b))
    except np.linalg.LinAlgError as error:
        print("b =", b, "-> error:", error)

print("con SymPy:", clasificar(sp.Matrix([[1, 1, 2], [2, 2, 4]])),
      "y", clasificar(sp.Matrix([[1, 1, 2], [2, 2, 5]])))

try:
    np.linalg.solve(A, np.array([9, 3.5, 4]))
except np.linalg.LinAlgError as error:
    print("panaderia con cajas -> error:", error)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
b = [2 4] -> error: Singular matrix
b = [2 5] -> error: Singular matrix
con SymPy: infinitas y ninguna
panaderia con cajas -> error: Last 2 dimensions of the array must be square
~~~
</details>

El mensaje es el mismo, `Singular matrix` (matriz singular), para un sistema con infinitas
soluciones y para uno sin solución: no dice cuál de los dos casos es. La forma escalonada reducida
sí lo dice. Con la panadería, `solve` ni siquiera lo intenta: la matriz `A` es de $3 \times 4$, no
cuadrada.
<!-- #endregion -->

Sin error tampoco hay garantía. En $2x + 3y = 1$, $0.6x + 0.9y = 0.3$, la segunda ecuación es la
primera por $0.3$: hay infinitas soluciones. Con $0.31$ en lugar de $0.3$, ninguna.

```python
F = np.array([[2, 3], [0.6, 0.9]])
for b in [np.array([1, 0.3]), np.array([1, 0.31])]:
    x = np.linalg.solve(F, b)
    print("b =", b, "-> x =", x, "  F x =", np.round(F @ x, 2))

G = np.array([[2, 3, 1], [0.6, 0.9, 0.3]])
G[1] = G[1] - 0.3 * G[0]
print("fila 2 tras F2 - 0.3 F1:", G[1])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
b = [1.  0.3] -> x = [0.5 0. ]   F x = [1.  0.3]
b = [1.   0.31] -> x = [-1.35107989e+14  9.00719925e+13]   F x = [1.  0.3]
fila 2 tras F2 - 0.3 F1: [0.00000000e+00 1.11022302e-16 0.00000000e+00]
~~~
</details>

Ninguna de las dos llamadas da error. La eliminación deja $1.1 \times 10^{-16}$ donde debía haber un
$0$, y `solve` lo toma por un pivote. Con $0.3$ devuelve $(0.5, 0)$, una de las infinitas
soluciones, como si fuera la única. Con $0.31$ devuelve un vector de tamaño $10^{14}$, y
$F\mathbf{x}$, redondeado, es $(1, 0.3)$ y no $(1, 0.31)$: el residuo de la L06, de tamaño $0.01$,
delata que no es solución. Que
`solve` devuelva un vector no prueba que haya una sola solución.
<!-- #endregion -->

Un problema más sutil: el redondeo. El sistema $x + y = 0.7$, $0.1x + 0.1y = 0.07$ tiene infinitas
soluciones, porque la segunda ecuación es la primera por $0.1$. En punto flotante, $0.1$ y $0.07$
no se guardan exactos, y el reemplazo $F_2 \to F_2 - 0.1F_1$ deja otra cosa. En el `print`,
`{D[1, 2]:.1e}` escribe el número en notación científica con un decimal.

```python
D = np.array([[1, 1, 0.7], [0.1, 0.1, 0.07]])
D[1] = D[1] - 0.1 * D[0]
print("fila 2:", D[1])
print(f"la ultima entrada es {D[1, 2]:.1e}")

De = sp.Matrix([[1, 1, sp.Rational(7, 10)],
                [sp.Rational(1, 10), sp.Rational(1, 10), sp.Rational(7, 100)]])
print("exacto:", De.rref()[0], "->", clasificar(De))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
fila 2: [0.00000000e+00 0.00000000e+00 1.38777878e-17]
la ultima entrada es 1.4e-17
exacto: Matrix([[1, 1, 7/10], [0, 0, 0]]) -> infinitas
~~~
</details>

En punto flotante, la fila 2 dice $0 = 1.4 \times 10^{-17}$: parece una contradicción. Pero
$10^{-17}$ es del tamaño del redondeo (unas 16 cifras), comparado con los números del sistema, que
son de tamaño $0.1$: es un cero redondeado. Con fracciones exactas, la fila es $(0, 0 \mid 0)$ y
hay infinitas soluciones. Cuando los datos son exactos, se decide con aritmética exacta; cuando
son medidas, decidir si un número es cero es un juicio, y en las Unidades V y VII vuelve.
<!-- #endregion -->

## Tu turno

### Ejercicio 1: clasificar

Con `clasificar` y `.rref()`, decide cuántas soluciones tiene cada sistema y, si hay infinitas,
cuáles variables son libres.

$$
\text{(a)}\ \begin{aligned} x + 2y + z &= 1 \\ 2x + 4y + 3z &= 4 \\ x + 2y + 2z &= 3 \end{aligned}
\qquad
\text{(b)}\ \begin{aligned} x - y &= 1 \\ 2x + y &= 5 \\ x + 2y &= 4 \\ 3x - y &= 5 \end{aligned}
\qquad
\text{(c)}\ \begin{aligned} x - y &= 1 \\ 2x + y &= 5 \\ x + 2y &= 3 \end{aligned}
$$

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
(a) infinitas pivotes: (0, 2)
(b) una pivotes: (0, 1)
(c) ninguna pivotes: (0, 1, 2)
~~~

Una solución:

~~~python
sistemas = {"(a)": sp.Matrix([[1, 2, 1, 1], [2, 4, 3, 4], [1, 2, 2, 3]]),
            "(b)": sp.Matrix([[1, -1, 1], [2, 1, 5], [1, 2, 4], [3, -1, 5]]),
            "(c)": sp.Matrix([[1, -1, 1], [2, 1, 5], [1, 2, 3]])}
for nombre, M in sistemas.items():
    print(nombre, clasificar(M), "pivotes:", M.rref()[1])
~~~

En (a), la columna de $y$ no tiene pivote: $y$ es libre. En (b) hay cuatro ecuaciones y dos
incógnitas, y aun así una sola solución, $(2, 1)$: las cuatro rectas pasan por ese punto. En (c),
la tercera ecuación cambió de $4$ a $3$, y la recta ya no pasa por $(2, 1)$: no hay solución. Con
más ecuaciones que incógnitas puede haber una solución o ninguna; lo decide el lado derecho.
`.items()` recorre las parejas (nombre, matriz) del diccionario.
</details>
<!-- #endregion -->

### Ejercicio 2: un sistema homogéneo con dos variables libres

Encuentra todas las soluciones de $x_1 - x_2 + 2x_3 = 0$, $2x_1 - 2x_2 + 5x_3 + x_4 = 0$ dos veces:
con `nullspace()`, y a mano, a partir de la forma escalonada reducida (escribe cada variable básica
en términos de las libres). Comprueba que los dos resultados describen las mismas soluciones.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Matrix([[1, -1, 0, -2], [0, 0, 1, 1]]) (0, 2)
nullspace: Matrix([[1, 1, 0, 0]]) Matrix([[2, 0, -1, 1]])
~~~

Una solución:

~~~python
H = sp.Matrix([[1, -1, 2, 0], [2, -2, 5, 1]])
print(H.rref()[0], H.rref()[1])
print("nullspace:", *[vector.T for vector in H.nullspace()])
~~~

La forma reducida dice $x_1 - x_2 - 2x_4 = 0$ y $x_3 + x_4 = 0$, con $x_2$ y $x_4$ libres. A mano:
$x_1 = x_2 + 2x_4$ y $x_3 = -x_4$, así que
$\mathbf{x} = x_2(1, 1, 0, 0) + x_4(2, 0, -1, 1)$: los mismos dos vectores que da `nullspace()`. El
`*` delante de la lista pasa sus elementos a `print` uno por uno.
</details>
<!-- #endregion -->

### Ejercicio 3: ¿cero o contradicción?

Para cada sistema, haz el reemplazo que hace cero la primera entrada de la fila 2, con NumPy, y
muestra la fila 2 nueva. Después clasifica el sistema con fracciones exactas. ¿En cuáles el
resultado en punto flotante engaña, y cómo lo reconocerías sin SymPy?

$$
\text{(a)}\ \begin{aligned} x + 3y &= 0.9 \\ 0.7x + 2.1y &= 0.63 \end{aligned}
\qquad
\text{(b)}\ \begin{aligned} x + y &= 1.1 \\ 0.1x + 0.1y &= 0.11 \end{aligned}
\qquad
\text{(c)}\ \begin{aligned} x + 2y &= 0.7 \\ 0.3x + 0.6y &= 0.2101 \end{aligned}
$$

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
(a) fila 2: (0.0e+00, 4.4e-16 | 0.0e+00)   exacto: infinitas
(b) fila 2: (0.0e+00, 0.0e+00 | -1.4e-17)   exacto: infinitas
(c) fila 2: (0.0e+00, 0.0e+00 | 1.0e-04)   exacto: ninguna
~~~

Una solución:

~~~python
r = sp.Rational
casos = {"(a)": (np.array([[1, 3, 0.9], [0.7, 2.1, 0.63]]),
                 sp.Matrix([[1, 3, r(9, 10)], [r(7, 10), r(21, 10), r(63, 100)]])),
         "(b)": (np.array([[1, 1, 1.1], [0.1, 0.1, 0.11]]),
                 sp.Matrix([[1, 1, r(11, 10)], [r(1, 10), r(1, 10), r(11, 100)]])),
         "(c)": (np.array([[1, 2, 0.7], [0.3, 0.6, 0.2101]]),
                 sp.Matrix([[1, 2, r(7, 10)], [r(3, 10), r(3, 5), r(2101, 10000)]]))}
for nombre, (M, exacta) in casos.items():
    M[1] = M[1] - M[1, 0] * M[0]        # el pivote de la fila 1 es 1
    print(nombre, f"fila 2: ({M[1, 0]:.1e}, {M[1, 1]:.1e} | {M[1, 2]:.1e})",
          "  exacto:", clasificar(exacta))
~~~

En (a), la segunda ecuación es la primera por $0.7$, y en punto flotante sale un "pivote" de
$4.4 \times 10^{-16}$ en la columna de $y$: con él, la computadora daría una sola solución, cuando
hay infinitas. En (b), la fila dice $0 = -1.4 \times 10^{-17}$, un cero redondeado. En (c), dice
$0 = 0.0001$: $10^{-4}$ es mucho más grande que el redondeo, y es una contradicción de verdad
($0.3 \cdot 0.7 = 0.21$, no $0.2101$). Sin SymPy, la pista es el tamaño: un número de $10^{-16}$ o
$10^{-17}$, frente a números de tamaño $1$, es del tamaño del redondeo. `r = sp.Rational` le da
un nombre corto a la función, para escribir menos.
</details>
<!-- #endregion -->

## Resumen

- `clasificar(M)` lee las columnas pivote de `M.rref()`: si la última columna es pivote, ninguna
  solución; si todas las de incógnita lo son, una; si no, infinitas.
- `C.nullspace()` da un vector por cada variable libre del sistema homogéneo; las soluciones de
  $A\mathbf{x} = \mathbf{b}$ son una solución particular más sus combinaciones.
- Siete pingüinos con la misma aleta y masas distintas bastan para que ninguna recta pase por los
  342. Con la aleta repetida en centímetros, los pesos no quedan determinados, aunque las
  predicciones sí.
- `np.linalg.solve` da `Singular matrix` para ninguna e infinitas soluciones, y con un pivote falso
  devuelve un vector sin aviso; el residuo y la forma reducida con fracciones (`sp.Rational`)
  deciden.
- Próxima lección: la inversa de una matriz cuadrada, cuándo existe y por qué conviene resolver
  en lugar de invertir.
