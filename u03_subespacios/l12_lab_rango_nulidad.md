---
title: "Lab: Rango, nulidad y variables redundantes"
unit: "III"
lesson: 12
type: lab
tags: [rango, nulidad, teorema de rango y nulidad, multicolinealidad, variables redundantes, sympy, pinguinos]
difficulty: introductory
duration: "90 mins"
---

# Lab: Rango, nulidad y variables redundantes

**Meta:** calcular con SymPy el rango y la nulidad de una matriz y comprobar el teorema de rango y
nulidad para $A$ y para $A^T$; contar las redundancias de una tabla de predictores de los pingüinos
con ocho columnas, decidir qué columnas se pueden quitar sin cambiar las predicciones, y ver qué
pasa en punto flotante y al redondear una columna. Acompaña a la página de conceptos
[Rango, el teorema de rango y nulidad y las variables redundantes](l12_concept_rango_nulidad.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u03_subespacios/l12_lab_rango_nulidad.ipynb)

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

Los 342 pingüinos con las cuatro medidas, como en la L09, la L10 y la L11. El paso 2 usa la
especie, el pico y la masa.
<!-- #endregion -->

## Paso 1: rango y nulidad con SymPy

`A.rank()` da el rango de $A$, su número de pivotes. La nulidad, $\dim \operatorname{Nul} A$, es el
número de vectores de la base que da `A.nullspace()`. La función `dimensiones` imprime el rango y
las cuatro dimensiones, cada una contada con la base que la L11 aprendió a calcular, y comprueba las
dos sumas del teorema de rango y nulidad: $\operatorname{rango} A + \dim \operatorname{Nul} A = n$ y
$\operatorname{rango} A + \dim \operatorname{Nul} A^T = m$.

```python
def dimensiones(nombre, A):
    """Imprime el rango y las cuatro dimensiones de A, y comprueba las dos sumas."""
    m, n = A.shape                    # A es de m x n
    r = A.rank()
    nulidad = len(A.nullspace())
    nulidad_T = len(A.T.nullspace())
    print(f"{nombre} ({m} x {n}): rango {r};  dim Col {len(A.columnspace())}, "
          f"dim Fil {len(A.rowspace())}, dim Nul {nulidad}, dim Nul A^T {nulidad_T}")
    print(f"   rango + dim Nul = {r + nulidad} = n: {r + nulidad == n};  "
          f"rango + dim Nul A^T = {r + nulidad_T} = m: {r + nulidad_T == m}")
    return r, nulidad


A = sp.Matrix([[1, 1, 2, -1],
               [1, 0, 1, 0],
               [1, -1, 0, 1]])
M9 = sp.Matrix([[1, 2, 3],
                [4, 5, 6],
                [7, 8, 9]])
C = sp.Matrix([[2, 1, 0],
               [1, 1, 1],
               [0, 1, 3]])
for nombre, matriz in [("A", A), ("A^T", A.T), ("M9", M9), ("C", C), ("cero", sp.zeros(2, 3))]:
    dimensiones(nombre, matriz)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
A (3 x 4): rango 2;  dim Col 2, dim Fil 2, dim Nul 2, dim Nul A^T 1
   rango + dim Nul = 4 = n: True;  rango + dim Nul A^T = 3 = m: True
A^T (4 x 3): rango 2;  dim Col 2, dim Fil 2, dim Nul 1, dim Nul A^T 2
   rango + dim Nul = 3 = n: True;  rango + dim Nul A^T = 4 = m: True
M9 (3 x 3): rango 2;  dim Col 2, dim Fil 2, dim Nul 1, dim Nul A^T 1
   rango + dim Nul = 3 = n: True;  rango + dim Nul A^T = 3 = m: True
C (3 x 3): rango 3;  dim Col 3, dim Fil 3, dim Nul 0, dim Nul A^T 0
   rango + dim Nul = 3 = n: True;  rango + dim Nul A^T = 3 = m: True
cero (2 x 3): rango 0;  dim Col 0, dim Fil 0, dim Nul 3, dim Nul A^T 2
   rango + dim Nul = 3 = n: True;  rango + dim Nul A^T = 2 = m: True
~~~
</details>

Las cuatro dimensiones salen de cuatro bases distintas, y aun así las dos sumas se cumplen en las
cinco matrices (la función escribe `A` en cada línea: así llama a la matriz que recibe).

- $A$, la matriz de la L11: rango 2, que es a la vez $\dim \operatorname{Col} A$ y
  $\dim \operatorname{Fil} A$. Por columnas, $2 + 2 = 4$; por filas, $2 + 1 = 3$.
- $A^T$ tiene el mismo rango, 2, y cambia los papeles: su espacio nulo tiene dimensión 1, la de
  $\operatorname{Nul} A^T$, y el de su transpuesta, dimensión 2, la de $\operatorname{Nul} A$.
- $M_9$, la matriz $1, \ldots, 9$ de la L08, es de $3 \times 3$ y tiene rango 2: no es invertible.
- $C$ tiene rango 3 y nulidad 0: es invertible.
- La matriz cero de $2 \times 3$ tiene rango 0: todo $\mathbb{R}^3$ es su espacio nulo.
<!-- #endregion -->

Una matriz con un parámetro: $A(t)$ tiene una $t$ en tres entradas. `sp.symbols("t")` crea la letra
(L11), y `At.subs(t, 1)` devuelve la matriz con $t$ sustituida por $1$, sin cambiar `At`.

```python
t = sp.symbols("t")
At = sp.Matrix([[1, 1, t],
                [1, t, 1],
                [t, 1, 1]])
for valor in [1, -2, 0]:
    Av = At.subs(t, valor)
    print(f"t = {valor}: rango {Av.rank()},  base de Nul:", [list(v) for v in Av.nullspace()])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
t = 1: rango 1,  base de Nul: [[-1, 1, 0], [-1, 0, 1]]
t = -2: rango 2,  base de Nul: [[1, 1, 1]]
t = 0: rango 3,  base de Nul: []
~~~
</details>

Con $t = 1$, las tres filas son iguales: rango 1 y dos variables libres. Con $t = -2$, rango 2 y
$\operatorname{Nul} A(-2) = \operatorname{Gen}\{(1, 1, 1)\}$: cada fila suma 0. Con $t = 0$, rango
3, y la lista vacía es la base de $\operatorname{Nul} A(0) = \{\mathbf{0}\}$. En los tres casos, el
rango más la nulidad da 3.
<!-- #endregion -->

**Completa:** el rango de un producto. Calcula el rango de cada factor y el del producto para
$P_1P_2$ y para $S_1S_2$. Quita los `#` y completa.

```python
# P1 = sp.Matrix([[1, 0], [0, 1], [1, 1]])
# P2 = sp.Matrix([[1, 2, 0], [0, 1, 1]])
# S1 = sp.Matrix([[1, 0], [0, 0]])
# S2 = sp.Matrix([[0, 0], [0, 1]])
# for nombre, F, G in [("P1 P2", P1, P2), ("S1 S2", S1, S2)]:
#     print(f"{nombre}: rangos de los factores {F.rank()} y {G.rank()};  "
#           f"rango del producto {____}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
P1 P2: rangos de los factores 2 y 2;  rango del producto 2
S1 S2: rangos de los factores 1 y 1;  rango del producto 0
~~~

Una solución:

~~~python
P1 = sp.Matrix([[1, 0], [0, 1], [1, 1]])
P2 = sp.Matrix([[1, 2, 0], [0, 1, 1]])
S1 = sp.Matrix([[1, 0], [0, 0]])
S2 = sp.Matrix([[0, 0], [0, 1]])
for nombre, F, G in [("P1 P2", P1, P2), ("S1 S2", S1, S2)]:
    print(f"{nombre}: rangos de los factores {F.rank()} y {G.rank()};  "
          f"rango del producto {(F @ G).rank()}")
~~~

$P_1P_2$ tiene rango 2, el mismo que cada factor. $S_1S_2$ es la matriz cero: rango 0, menos que el
rango 1 de cada factor. El rango de un producto nunca pasa del rango de uno de sus factores, y puede
quedar por debajo de los dos; la página de conceptos da la idea en la parte para leer después, y el
ejercicio 9 de la página de ejercicios lo demuestra.
</details>
<!-- #endregion -->

## Paso 2: las ocho columnas de los pingüinos

Para predecir la longitud de la aleta, alguien arma una tabla de predictores con ocho columnas: el
$\mathbf{1}$, las tres indicadoras de especie (L10), el largo y la profundidad del pico, y la masa dos
veces, en gramos y en kilogramos. Las entradas son exactas: el pico con `sp.Rational(str(v))` (L10)
y la masa en kilogramos como la fracción `sp.Rational(g, 1000)`. Nada se ajusta aquí: la pregunta
es cuántas columnas distintas hay y qué pesos quedan determinados.

```python
indicadoras = pd.get_dummies(completos["species"]).astype(int)
unos = [1] * n
pico_largo = [sp.Rational(str(v)) for v in completos["bill_length_mm"]]
pico_prof = [sp.Rational(str(v)) for v in completos["bill_depth_mm"]]
masa_g = [int(v) for v in completos["body_mass_g"]]
masa_kg = [sp.Rational(g, 1000) for g in masa_g]

NOMBRES = ["1", "Adelie", "Chinstrap", "Gentoo",
           "pico_largo", "pico_prof", "masa_g", "masa_kg"]
columnas = ([unos] + [list(indicadoras[k]) for k in ["Adelie", "Chinstrap", "Gentoo"]]
            + [pico_largo, pico_prof, masa_g, masa_kg])
X = sp.Matrix.hstack(*[sp.Matrix(c) for c in columnas])

r = X.rank()
relaciones = X.nullspace()
print("X:", X.shape, "  rango", r, "  nulidad", len(relaciones))
for h in relaciones:
    print("relacion:", {NOMBRES[j]: h[j] for j in range(8) if h[j] != 0})
print("dim Nul X^T = 342 - rango =", n - r)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
X: (342, 8)   rango 6   nulidad 2
relacion: {'1': -1, 'Adelie': 1, 'Chinstrap': 1, 'Gentoo': 1}
relacion: {'masa_g': -1/1000, 'masa_kg': 1}
dim Nul X^T = 342 - rango = 336
~~~
</details>

Ocho columnas y rango 6: solo seis columnas son realmente distintas, y el conjunto de las
predicciones, $\operatorname{Col} X$, tiene dimensión 6. La nulidad, 2, cuenta las redundancias, una
por cada vector de la base de $\operatorname{Nul} X$:

- $-\mathbf{1} + \text{Adelie} + \text{Chinstrap} + \text{Gentoo} = \mathbf{0}$, la relación de la
  L10: cada pingüino es de exactamente una especie.
- $-\tfrac{1}{1000}$ `masa_g` $+$ `masa_kg` $= \mathbf{0}$: la masa en kilogramos es la masa en
  gramos entre 1000. Es la redundancia nueva.

El teorema aplicado a $X^T$ da $\dim \operatorname{Nul} X^T = 342 - 6 = 336$: las relaciones entre
las 342 filas.
<!-- #endregion -->

La función `quitar` arma la tabla sin las columnas de una lista y cuenta de nuevo. Quitar columnas
nunca agranda el espacio columna. Si el rango sigue siendo 6, el espacio columna de la tabla nueva
es un subespacio de dimensión 6 dentro de $\operatorname{Col} X$, que también tiene dimensión 6, así
que son iguales (L10): ninguna predicción se pierde.

```python
def quitar(fuera):
    """Rango y nulidad de X sin las columnas de la lista fuera."""
    quedan = [sp.Matrix(c) for nombre, c in zip(NOMBRES, columnas) if nombre not in fuera]
    Xq = sp.Matrix.hstack(*quedan)
    rq = Xq.rank()
    print(f"sin {fuera}: {len(quedan)} columnas, rango {rq}, nulidad {len(Xq.nullspace())}")
    return rq


quitar(["Gentoo", "masa_kg"])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
sin ['Gentoo', 'masa_kg']: 6 columnas, rango 6, nulidad 0
~~~
</details>

Sin Gentoo ni `masa_kg` quedan seis columnas de rango 6. La nulidad es 0, así que los pesos quedan
determinados (L10), y el rango no bajó, así que ninguna predicción se pierde. Se quitó una columna
de cada relación, y cada una es combinación de las que quedan:
$\text{Gentoo} = \mathbf{1} - \text{Adelie} - \text{Chinstrap}$, y `masa_kg` es `masa_g` entre 1000.
<!-- #endregion -->

**Completa:** dos propuestas más. Una quita Adelie y Chinstrap; otra, el $\mathbf{1}$ y la masa en
gramos. Quita los `#` y completa.

```python
# quitar(["Adelie", ____])
# quitar([____, "masa_g"])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
sin ['Adelie', 'Chinstrap']: 6 columnas, rango 5, nulidad 1
sin ['1', 'masa_g']: 6 columnas, rango 6, nulidad 0
~~~

Una solución:

~~~python
quitar(["Adelie", "Chinstrap"])
quitar(["1", "masa_g"])
~~~

Quitar Adelie y Chinstrap deja rango 5. Las dos están en la misma relación: una vez quitada Adelie,
Chinstrap ya no es combinación de las que quedan. Se pierde una dimensión de predicciones, y la
redundancia de la masa sigue ahí (nulidad 1). Quitar el $\mathbf{1}$ y `masa_g` sí sirve: seis
columnas de rango 6. Cuántas columnas quitar lo dice la nulidad; cuáles, las relaciones: cada una tiene que
ser combinación de las que quedan (aquí, una de cada relación, porque las dos relaciones no
comparten columnas).
</details>
<!-- #endregion -->

**Completa:** ¿bastan las correlaciones para encontrar las redundancias? `F` es la tabla sin el
$\mathbf{1}$, en punto flotante: `np.array(X.tolist(), dtype=float)`, como en la L11, sin su primera
columna. `np.corrcoef(F, rowvar=False)` da la matriz de correlaciones de sus columnas:
`rowvar=False` dice, como en `np.cov` (L05), que las variables son las columnas. Quita los `#` y
completa.

```python
# F = np.array(X.tolist(), dtype=float)[:, 1:]
# Rcor = np.corrcoef(F, rowvar=____)
# print(pd.DataFrame(Rcor, index=NOMBRES[1:], columns=NOMBRES[1:]).round(3))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
            Adelie  Chinstrap  Gentoo  pico_largo  pico_prof  masa_g  masa_kg
Adelie       1.000     -0.443  -0.666      -0.837      0.539  -0.556   -0.556
Chinstrap   -0.443      1.000  -0.373       0.449      0.321  -0.292   -0.292
Gentoo      -0.666     -0.373   1.000       0.493     -0.824   0.818    0.818
pico_largo  -0.837      0.449   0.493       1.000     -0.235   0.595    0.595
pico_prof    0.539      0.321  -0.824      -0.235      1.000  -0.472   -0.472
masa_g      -0.556     -0.292   0.818       0.595     -0.472   1.000    1.000
masa_kg     -0.556     -0.292   0.818       0.595     -0.472   1.000    1.000
~~~

Una solución:

~~~python
F = np.array(X.tolist(), dtype=float)[:, 1:]
Rcor = np.corrcoef(F, rowvar=False)
print(pd.DataFrame(Rcor, index=NOMBRES[1:], columns=NOMBRES[1:]).round(3))
~~~

Fuera de la diagonal, una sola pareja tiene $r = 1$: `masa_g` y `masa_kg` (L04: un cambio de
unidades no cambia la correlación). Las tres parejas de especies tienen $r = -0.443$, $-0.666$ y
$-0.373$, y la correlación más grande en valor absoluto después de la de las masas es $-0.837$, la
de Adelie con `pico_largo`. La matriz de correlaciones ve una redundancia; el rango ve dos. La
relación de las especies une cuatro columnas, y cada correlación mira solo dos.
</details>
<!-- #endregion -->

## Paso 3: punto flotante y redondeo

Para leer después. SymPy calcula el rango exacto. NumPy trabaja en punto flotante, donde un cero
calculado puede salir como un número diminuto: `np.linalg.matrix_rank` decide con una tolerancia qué
cuenta como cero (la Unidad VII explica cuál).

```python
Xf = np.array(X.tolist(), dtype=float)
print("rango exacto (SymPy):", r, "   np.linalg.matrix_rank:", np.linalg.matrix_rank(Xf))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
rango exacto (SymPy): 6    np.linalg.matrix_rank: 6
~~~
</details>

Aquí coinciden: con su tolerancia, NumPy también encuentra las dos redundancias.
<!-- #endregion -->

Una tabla real rara vez trae la masa en kilogramos exacta: la redondea. `np.round(masa / 1000, 1)`
la redondea a 0.1 kg. La celda arma la tabla con esa columna en lugar de la exacta y cuenta de nuevo.

```python
masa = np.array(masa_g)
masa_kg_red = np.round(masa / 1000, 1)
print("primeras cinco masas (g): ", masa[:5].tolist())
print("redondeadas a 0.1 kg (kg):", masa_kg_red[:5].tolist())

X_red = sp.Matrix.hstack(*[sp.Matrix(c) for c in columnas[:7]],
                         sp.Matrix([sp.Rational(str(v)) for v in masa_kg_red]))
print("rango exacto:", X_red.rank(), "  relaciones:", [list(h) for h in X_red.nullspace()])
rango_np = np.linalg.matrix_rank(np.array(X_red.tolist(), dtype=float))
r_red = round(np.corrcoef(masa, masa_kg_red)[0, 1], 4)
dif_max = np.abs(1000 * masa_kg_red - masa).max()
print("np.linalg.matrix_rank:", rango_np)
print("r(masa_g, masa_kg redondeada):", r_red)
print("diferencia mas grande, en g:", dif_max)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
primeras cinco masas (g):  [3750, 3800, 3250, 3450, 3650]
redondeadas a 0.1 kg (kg): [3.8, 3.8, 3.2, 3.4, 3.6]
rango exacto: 7   relaciones: [[-1, 1, 1, 1, 0, 0, 0, 0]]
np.linalg.matrix_rank: 7
r(masa_g, masa_kg redondeada): 0.9992
diferencia mas grande, en g: 50.0
~~~
</details>

`np.round` lleva cada mitad al número par más cercano: 3.75 kg queda en 3.8, pero 3.25 queda en 3.2
y 3.65 en 3.6. Con la masa redondeada, el rango exacto sube a 7, y NumPy también da 7: la única
relación que queda es la de las especies. La redundancia exacta de la masa desapareció, pero la
columna redondeada nunca se aleja más de 50 g de la masa, y su correlación con `masa_g` es 0.9992.
La columna casi es combinación de las demás, y el rango no lo ve: cuánto es "casi" es una pregunta
de la Unidad V.
<!-- #endregion -->

Por último, la matriz de covarianzas (L05) de las siete columnas de `F`, de $7 \times 7$. Su rango es
el de la tabla centrada (la página de conceptos lo demuestra en la parte para leer después).

```python
F = Xf[:, 1:]                     # sin la columna 1
Cov = np.cov(F, rowvar=False)
print("covarianzas:", Cov.shape, "  np.linalg.matrix_rank:", np.linalg.matrix_rank(Cov))
Ci = np.linalg.inv(Cov)
print(f"entrada mas grande de Ci: {np.abs(Ci).max():.0e}")
print(f"entrada mas grande de |Cov @ Ci - I|: {np.abs(Cov @ Ci - np.eye(7)).max():.0f}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
covarianzas: (7, 7)   np.linalg.matrix_rank: 5
entrada mas grande de Ci: 3e+15
entrada mas grande de |Cov @ Ci - I|: 149
~~~
</details>

Rango 5, no 7: las siete columnas centradas tienen dos relaciones, las especies (centradas, Adelie,
Chinstrap y Gentoo suman el vector cero) y la masa. La matriz no es invertible. Aun así,
`np.linalg.inv` no da error, como en la L08: devuelve una matriz con entradas del orden de
$10^{15}$, y `Cov @ Ci` está lejos de $I$. Esos dos números son restos del redondeo, y en otra
computadora pueden ser otros; la comprobación $C C^{-1} \approx I$ de la L08 es la que delata el
problema.
<!-- #endregion -->

## Tu turno

### Ejercicio 1: otra matriz

Calcula el rango y las cuatro dimensiones de
$$
T = \begin{pmatrix} 1 & -1 & 2 & 0 & 3 \\ 2 & -2 & 5 & 1 & 7 \\ 0 & 0 & 1 & 1 & 1 \\ 3 & -3 & 7 & 1 & 10 \end{pmatrix}
$$
y de $T^T$ con `dimensiones`, y di qué dimensión de $T$ es cada dimensión de $T^T$.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
T (4 x 5): rango 2;  dim Col 2, dim Fil 2, dim Nul 3, dim Nul A^T 2
   rango + dim Nul = 5 = n: True;  rango + dim Nul A^T = 4 = m: True
T^T (5 x 4): rango 2;  dim Col 2, dim Fil 2, dim Nul 2, dim Nul A^T 3
   rango + dim Nul = 4 = n: True;  rango + dim Nul A^T = 5 = m: True
~~~

Una solución:

~~~python
T = sp.Matrix([[1, -1, 2, 0, 3],
               [2, -2, 5, 1, 7],
               [0, 0, 1, 1, 1],
               [3, -3, 7, 1, 10]])
dimensiones("T", T)
dimensiones("T^T", T.T)
~~~

$T$, de $4 \times 5$, tiene rango 2: su forma reducida tiene pivotes en las columnas 1 y 3 y dos
filas de ceros. Entonces $\dim \operatorname{Col} T = \dim \operatorname{Fil} T = 2$,
$\dim \operatorname{Nul} T = 5 - 2 = 3$ y $\dim \operatorname{Nul} T^T = 4 - 2 = 2$. $T^T$ tiene el
mismo rango; su espacio nulo es $\operatorname{Nul} T^T$ (dimensión 2), y el de su transpuesta es
$\operatorname{Nul} T$ (dimensión 3). La trampa: $\dim \operatorname{Nul} T^T$ es $m - r = 2$, no
$n - r = 3$.
</details>
<!-- #endregion -->

### Ejercicio 2: una tabla de alimentos

La tabla da, por porción, los gramos de proteína, de carbohidratos y de grasa de seis alimentos, y
sus calorías (kcal). Los números son inventados y redondeados. Arma la matriz de $6 \times 4$,
calcula su rango y su nulidad, y lee el vector de la base de $\operatorname{Nul}$ como una regla:
¿cómo se calculan las kcal? Después redondea las kcal a múltiplos de 5, como en una etiqueta
(`np.round(kcal / 5) * 5`), y cuenta de nuevo. ¿Desapareció la redundancia?

```python
alimentos = pd.DataFrame([[3, 28, 0, 124], [9, 22, 1, 133], [27, 0, 4, 144],
                          [2, 9, 15, 179], [1, 31, 0, 128], [25, 1, 33, 401]],
                         index=["arroz", "habichuelas", "pollo", "aguacate", "platano", "queso"],
                         columns=["proteina", "carbohidratos", "grasa", "kcal"])
print(alimentos)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
             proteina  carbohidratos  grasa  kcal
arroz               3             28      0   124
habichuelas         9             22      1   133
pollo              27              0      4   144
aguacate            2              9     15   179
platano             1             31      0   128
queso              25              1     33   401
~~~
</details>
<!-- #endregion -->

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
alimentos (6 x 4): rango 3;  dim Col 3, dim Fil 3, dim Nul 1, dim Nul A^T 3
   rango + dim Nul = 4 = n: True;  rango + dim Nul A^T = 6 = m: True
base de Nul: [[-4, -4, -9, 1]]
kcal redondeadas: [125, 135, 145, 180, 130, 400]
rango: 4   base de Nul: []
~~~

Una solución:

~~~python
TA = sp.Matrix(alimentos.to_numpy())
dimensiones("alimentos", TA)
print("base de Nul:", [list(h) for h in TA.nullspace()])

kcal = alimentos["kcal"].to_numpy()
kcal_5 = np.round(kcal / 5) * 5
TA5 = sp.Matrix.hstack(TA[:, :3], sp.Matrix([int(v) for v in kcal_5]))
print("kcal redondeadas:", [int(v) for v in kcal_5])
print("rango:", TA5.rank(), "  base de Nul:", [list(h) for h in TA5.nullspace()])
~~~

Rango 3 y nulidad 1. El vector $(-4, -4, -9, 1)$ dice que
$-4p - 4c - 9g + \text{kcal} = 0$, es decir, $\text{kcal} = 4p + 4c + 9g$, con $p$, $c$ y $g$ los
gramos de proteína, carbohidratos y grasa: 4 kcal por gramo de proteína o de carbohidratos y 9 por
gramo de grasa, los factores de Atwater. Nadie le dio la regla a SymPy; el espacio nulo la encontró.
Con las kcal redondeadas a 5, el rango sube a 4 y la nulidad baja a 0. La redundancia exacta
desapareció, pero cada kcal redondeada está a lo más a 2 kcal de $4p + 4c + 9g$: la columna sigue
casi redundante, como la masa redondeada del paso 3.
</details>
<!-- #endregion -->

### Ejercicio 3: una columna derivada

Agrega a la tabla $X$ del paso 2 una columna calculada con otras, la que quieras. Antes de ejecutar,
predice el rango y la nulidad de la tabla de nueve columnas, y explica tu predicción. La solución
prueba dos: la diferencia `pico_largo - pico_prof` y el producto `pico_largo * pico_prof`.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
X con la diferencia: rango 6, nulidad 3
X con el producto: rango 7, nulidad 2
~~~

Una solución:

~~~python
diferencia = [a - b for a, b in zip(pico_largo, pico_prof)]
producto = [a * b for a, b in zip(pico_largo, pico_prof)]
for nombre, nueva in [("la diferencia", diferencia), ("el producto", producto)]:
    X9 = sp.Matrix.hstack(X, sp.Matrix(nueva))
    r9 = X9.rank()
    print(f"X con {nombre}: rango {r9}, nulidad {9 - r9}")
~~~

La diferencia es una combinación lineal de dos columnas de $X$: el rango sigue en 6 y la nulidad
sube a 3, con una relación nueva: el largo del pico, menos la profundidad, menos la diferencia, da el
vector cero. El producto no es combinación lineal de las columnas de $X$: el rango sube a 7 y la
nulidad sigue en 2. Solo una relación lineal con las demás columnas deja el rango igual; que una
columna se calcule con otras no basta.
</details>
<!-- #endregion -->

## Resumen

- `A.rank()` da el rango, el número de pivotes; `len(A.nullspace())`, la nulidad. El rango más la
  nulidad es el número de columnas, y el rango más $\dim \operatorname{Nul} A^T$, el de filas.
- En una tabla de datos, el rango cuenta las columnas realmente distintas y la nulidad las
  redundancias; cada vector de una base de $\operatorname{Nul} X$ dice cuál. Para que los pesos
  queden determinados sin perder predicciones, se quitan $\dim \operatorname{Nul} X$ columnas, cada
  una combinación de las que quedan (en los pingüinos, una de cada relación: las dos relaciones no
  comparten columnas).
- La matriz de correlaciones ve una redundancia entre dos columnas, pero no la de las especies, que
  une cuatro; el rango exacto ve las dos.
- `np.linalg.matrix_rank` decide con una tolerancia. Redondear una columna derivada devuelve el
  rango completo aunque la columna siga casi redundante, y `np.linalg.inv` no siempre avisa cuando
  una matriz no es invertible: hay que comprobar $C C^{-1} \approx I$.
- La L12 cierra la Unidad III. La Unidad IV lee una matriz como una transformación lineal.
