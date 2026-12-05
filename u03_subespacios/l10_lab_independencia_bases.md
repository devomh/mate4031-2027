---
title: "Lab: Independencia, bases y coordenadas"
unit: "III"
lesson: 10
type: lab
tags: [independencia lineal, base, dimensión, coordenadas, interpolación, sympy, numpy, pandas, pinguinos, censo]
difficulty: introductory
duration: "90 mins"
---

# Lab: Independencia, bases y coordenadas

**Meta:** escribir una función que decide si unos vectores son independientes y da una relación de
dependencia, reducir un conjunto generador a una base, calcular coordenadas, decidir qué modelos de
los pingüinos tienen pesos determinados, y describir el censo de Puerto Rico con polinomios en
tres bases. Acompaña a la página de conceptos
[Independencia lineal, bases, dimensión y coordenadas](l10_concept_independencia_bases.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u03_subespacios/l10_lab_independencia_bases.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy, pandas, SymPy y Matplotlib. Nada en él es
aleatorio, así que no hay semilla que fijar. La celda de preparación importa las bibliotecas y
carga los pingüinos de Palmer (licencia CC0), la misma copia de la Unidad I. Ejecútala cada vez
que abras el laboratorio.

```python
# Preparacion: bibliotecas y datos. Seguro de ejecutar de nuevo.
from pathlib import Path

import matplotlib.pyplot as plt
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

Los 342 pingüinos con las cuatro medidas, como en la L09. El paso 3 usa la aleta, el pico y la
especie.
<!-- #endregion -->

## Paso 1: ¿son independientes?

Unos vectores de $\mathbb{R}^m$ son independientes si cada columna de
$[\mathbf{v}_1 \ \cdots \ \mathbf{v}_k]$ es columna pivote. La función `independientes` lo decide
con SymPy, en aritmética exacta: `M.rref()[1]` da las columnas pivote (L07), y si faltan algunas,
`M.nullspace()` da una relación de dependencia por cada variable libre (L09). La función devuelve
dos cosas a la vez, separadas por una coma: el veredicto y una relación (o `None` si no hay).

```python
def independientes(vectores):
    """(True, None) si los vectores son independientes; si no, (False, una relacion)."""
    M = sp.Matrix.hstack(*[sp.Matrix(v) for v in vectores])
    pivotes = M.rref()[1]
    if len(pivotes) == len(vectores):     # cada columna es columna pivote
        return True, None
    relacion = M.nullspace()[0]           # los coeficientes c_1, ..., c_k
    return False, list(relacion)


print("(1,0,1), (0,1,1), (1,1,2):  ", independientes([[1, 0, 1], [0, 1, 1], [1, 1, 2]]))
print("v1, v2, e3:                 ", independientes([[1, 1, 1], [1, 0, -1], [0, 0, 1]]))
print("v1, v2, e3, (2,3,5):        ", independientes([[1, 1, 1], [1, 0, -1], [0, 0, 1], [2, 3, 5]]))
print("(1,2,3) y el vector cero:   ", independientes([[1, 2, 3], [0, 0, 0]]))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
(1,0,1), (0,1,1), (1,1,2):   (False, [-1, -1, 1])
v1, v2, e3:                  (True, None)
v1, v2, e3, (2,3,5):         (False, [-3, 1, -1, 1])
(1,2,3) y el vector cero:    (False, [0, 1])
~~~
</details>

Son los casos de la página de conceptos. El primero es la trampa: ningún vector es múltiplo de
otro, y aun así son dependientes, con $-\mathbf{v}_1 - \mathbf{v}_2 + \mathbf{v}_3 = \mathbf{0}$.
Los cuatro vectores de $\mathbb{R}^3$ son dependientes sin remedio, y en el conjunto con
$\mathbf{0}$ la relación pone el coeficiente en $\mathbf{0}$: $0(1, 2, 3) + 1 \cdot \mathbf{0} =
\mathbf{0}$.
<!-- #endregion -->

Una relación se comprueba multiplicando: $[\mathbf{v}_1 \ \mathbf{v}_2 \ \mathbf{v}_3]\,\mathbf{c}$
debe dar $\mathbf{0}$.

```python
V = sp.Matrix([[1, 0, 1],
               [0, 1, 1],
               [1, 1, 2]]).T          # .T: los vectores como columnas
c = sp.Matrix([-1, -1, 1])
print("V c =", list(V @ c))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
V c = [0, 0, 0]
~~~
</details>

La matriz se escribió con un vector por fila, como se leen; `.T` la transpone para que cada vector
sea una columna.
<!-- #endregion -->

**Completa:** los polinomios $1 + t$, $t - t^2$ y $1 + t^2$ son independientes si y solo si lo son
sus vectores de coeficientes $(a_0, a_1, a_2)$. Escribe los tres vectores y llama a
`independientes`. Quita los `#` y completa.

```python
# p1 = [1, 1, 0]      # 1 + t
# p2 = ____           # t - t^2
# p3 = ____           # 1 + t^2
# print("1 + t, t - t^2, 1 + t^2:", independientes([p1, p2, p3]))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
1 + t, t - t^2, 1 + t^2: (False, [-1, 1, 1])
~~~

Una solución:

~~~python
p1 = [1, 1, 0]      # 1 + t
p2 = [0, 1, -1]     # t - t^2
p3 = [1, 0, 1]      # 1 + t^2
print("1 + t, t - t^2, 1 + t^2:", independientes([p1, p2, p3]))
~~~

La relación es $-(1 + t) + (t - t^2) + (1 + t^2) = 0$, es decir, $1 + t^2 = (1 + t) - (t - t^2)$:
la de la página de conceptos.
</details>
<!-- #endregion -->

## Paso 2: de un conjunto generador a una base, y coordenadas

Las columnas pivote de $[\mathbf{v}_1 \ \cdots \ \mathbf{v}_k]$, tomadas de los vectores
**originales**, son una base del espacio generado. Con los cuatro generadores del plano $H$ de la
L09:

```python
generadores = [[1, 1, 1], [1, 0, -1], [2, 1, 0], [-1, 0, 1]]
M = sp.Matrix.hstack(*[sp.Matrix(v) for v in generadores])
R, pivotes = M.rref()
base_H = [generadores[j] for j in pivotes]
print("forma reducida:", R.tolist())
print("columnas pivote:", pivotes)
print("base de H:", base_H, "  dim H =", len(base_H))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
forma reducida: [[1, 0, 1, 0], [0, 1, 1, -1], [0, 0, 0, 0]]
columnas pivote: (0, 1)
base de H: [[1, 1, 1], [1, 0, -1]]   dim H = 2
~~~
</details>

Python cuenta desde 0: las columnas pivote `(0, 1)` son la primera y la segunda. La base es
$\{\mathbf{v}_1, \mathbf{v}_2\}$, tomada de la lista original, no de `R`. Las columnas 3 y 4 de la
forma reducida dicen cómo dependen los otros dos: $(2, 1, 0) = \mathbf{v}_1 + \mathbf{v}_2$ y
$(-1, 0, 1) = -\mathbf{v}_2$.
<!-- #endregion -->

Para una base de $\mathbb{R}^n$, la matriz $P_{\mathcal{B}} = [\mathbf{b}_1 \ \cdots \
\mathbf{b}_n]$ es cuadrada e invertible, y las coordenadas son la solución de
$P_{\mathcal{B}}\,\mathbf{c} = \mathbf{x}$. `P.solve(x)` (SymPy) la da en fracciones exactas. De
vuelta, $\mathbf{x} = P_{\mathcal{B}}\,[\mathbf{x}]_{\mathcal{B}}$ es un producto.

```python
P = sp.Matrix([[2, 1],
               [1, 2]])               # columnas: b1 = (2, 1) y b2 = (1, 2)
x = sp.Matrix([4, 5])
c = P.solve(x)
print("[x]_B =", list(c), "  de vuelta, P c =", list(P @ c))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[x]_B = [1, 2]   de vuelta, P c = [4, 5]
~~~
</details>

$(4, 5) = 1(2, 1) + 2(1, 2)$: el vector de la figura de la página de conceptos.
<!-- #endregion -->

En una base del plano $H$, la matriz es de $3 \times 2$: no es cuadrada, y `solve` no sirve. Se
reduce la matriz aumentada $[\mathbf{b}_1 \ \mathbf{b}_2 \mid \mathbf{x}]$, como en la L09. Con una
base, los $k$ primeros números de la última columna de la forma reducida son las coordenadas.
`R[:k, k]` toma las filas de la 0 a la $k - 1$ de la columna `k`.

```python
def coordenadas(base, x):
    """Las coordenadas de x en una base (lista de vectores), o None si x no esta en Gen(base)."""
    M = sp.Matrix.hstack(*[sp.Matrix(v) for v in base], sp.Matrix(x))
    R, pivotes = M.rref()
    k = len(base)
    if k in pivotes:                  # la ultima columna es columna pivote: inconsistente
        return None
    return list(R[:k, k])


B1 = [[1, 1, 1], [1, 0, -1]]
B2 = [[2, 1, 0], [-1, 0, 1]]
print("b = (3, 1, -1) en B1:", coordenadas(B1, [3, 1, -1]))
print("b = (3, 1, -1) en B2:", coordenadas(B2, [3, 1, -1]))
print("(1, 2, 4) en B1:     ", coordenadas(B1, [1, 2, 4]))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
b = (3, 1, -1) en B1: [1, 2]
b = (3, 1, -1) en B2: [1, -1]
(1, 2, 4) en B1:      None
~~~
</details>

Un vector, dos listas de coordenadas, de dos números cada una porque $\dim H = 2$. $(1, 2, 4)$ no
está en $H$ ($1 - 4 + 4 = 1 \neq 0$): no tiene coordenadas en una base de $H$.
<!-- #endregion -->

**Completa:** con la base $\mathcal{B} = \{(1, 1), (1, -1)\}$ de $\mathbb{R}^2$, halla
$[\mathbf{x}]_{\mathcal{B}}$ para $\mathbf{x} = (5, 1)$ y comprueba, multiplicando, que vuelves a
$\mathbf{x}$. Quita los `#` y completa.

```python
# Q = sp.Matrix([[1, 1],
#                [____, ____]])      # columnas: (1, 1) y (1, -1)
# cx = Q.solve(sp.Matrix([5, 1]))
# print("[x]_B =", list(cx), "  Q c =", list(____))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[x]_B = [3, 2]   Q c = [5, 1]
~~~

Una solución:

~~~python
Q = sp.Matrix([[1, 1],
               [1, -1]])      # columnas: (1, 1) y (1, -1)
cx = Q.solve(sp.Matrix([5, 1]))
print("[x]_B =", list(cx), "  Q c =", list(Q @ cx))
~~~

$(5, 1) = 3(1, 1) + 2(1, -1)$. Las coordenadas en esta base son la semisuma y la semidiferencia de
las componentes.
</details>
<!-- #endregion -->

## Paso 3: ¿qué pesos determinan los datos?

Los pesos $\mathbf{w}$ de las predicciones $X\mathbf{w}$ quedan determinados si y solo si las
columnas de $X$ son independientes. La función `diseno` reduce $X$ en aritmética exacta y muestra
sus columnas pivote y sus relaciones de dependencia (en el `print`, `{nombre:26s}` rellena el
nombre con espacios hasta 26 caracteres, para que las columnas queden alineadas). Las columnas se
construyen con enteros y
fracciones (`sp.Rational`), para que SymPy no redondee nada (L07):

- $\mathbf{a}$, la aleta en mm, y $\mathbf{a}_{\text{cm}}$, la misma en cm: `sp.Rational(v, 10)`;
- $\mathbf{a}^2$, la aleta al cuadrado, entrada por entrada;
- $\mathbf{a}_c = \mathbf{a} - \bar{a}\mathbf{1}$, la aleta centrada (L04), con la media exacta;
- el largo del pico, con sus decimales convertidos en fracciones: `sp.Rational(str(v))` lee
  `39.1` como $\frac{391}{10}$.

```python
def diseno(nombre, columnas):
    """Columnas pivote y relaciones de dependencia de X = [columnas], en aritmetica exacta."""
    X = sp.Matrix.hstack(*[sp.Matrix(col) for col in columnas])
    pivotes = X.rref()[1]
    relaciones = [list(h) for h in X.nullspace()]
    print(f"{nombre:26s} pivotes {pivotes}  relaciones {relaciones}")


aleta = completos["flipper_length_mm"].astype(int).to_numpy()
unos = np.ones(n, dtype=int)
aleta_cm = [sp.Rational(int(v), 10) for v in aleta]
media = sp.Rational(int(aleta.sum()), n)
aleta_c = [int(v) - media for v in aleta]
pico = [sp.Rational(str(v)) for v in completos["bill_length_mm"]]

diseno("[1, a, a_cm]", [unos, aleta, aleta_cm])
diseno("[1, a, a^2]", [unos, aleta, aleta**2])
diseno("[1, a, a_c]", [unos, aleta, aleta_c])
diseno("[1, a, pico]", [unos, aleta, pico])
print("media de la aleta:", media, "=", round(float(media), 1))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[1, a, a_cm]               pivotes (0, 1)  relaciones [[0, -1/10, 1]]
[1, a, a^2]                pivotes (0, 1, 2)  relaciones []
[1, a, a_c]                pivotes (0, 1)  relaciones [[68713/342, -1, 1]]
[1, a, pico]               pivotes (0, 1, 2)  relaciones []
media de la aleta: 68713/342 = 200.9
~~~
</details>

- **La aleta en mm y en cm:** dependientes, con la relación
  $-\frac{1}{10}\mathbf{a} + \mathbf{a}_{\text{cm}} = \mathbf{0}$. Es el vector $(0, -0.1, 1)$ de la
  L07: los pesos de ese modelo no quedan determinados.
- **La parábola** y **la aleta con el pico:** tres pivotes. Columnas independientes, pesos
  determinados.
- **La aleta y la aleta centrada:** dependientes, con
  $\bar{a}\mathbf{1} - \mathbf{a} + \mathbf{a}_c = \mathbf{0}$, que es la definición de la L04 leída
  como relación.
<!-- #endregion -->

La especie entra en un modelo como **variables indicadoras**: una columna por especie, con 1 en los
pingüinos de esa especie y 0 en los demás. `pd.get_dummies(serie)` las construye; con
`drop_first=True` omite la primera categoría en orden alfabético. `.astype(int)` las convierte de
verdadero o falso en 1 o 0.

```python
especie = completos["species"]
indicadoras = pd.get_dummies(especie).astype(int)
sin_primera = pd.get_dummies(especie, drop_first=True).astype(int)
print("columnas:", list(indicadoras.columns), "  con drop_first:", list(sin_primera.columns))
print("pinguinos por especie:", {k: int(v) for k, v in indicadoras.sum().items()})

columnas_todas = [unos] + [indicadoras[k].to_numpy() for k in indicadoras.columns]
columnas_menos = [unos] + [sin_primera[k].to_numpy() for k in sin_primera.columns]
diseno("[1, Adelie, Chinstrap, Gentoo]", columnas_todas)
diseno("[1, Chinstrap, Gentoo]", columnas_menos)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
columnas: ['Adelie', 'Chinstrap', 'Gentoo']   con drop_first: ['Chinstrap', 'Gentoo']
pinguinos por especie: {'Adelie': 151, 'Chinstrap': 68, 'Gentoo': 123}
[1, Adelie, Chinstrap, Gentoo] pivotes (0, 1, 2)  relaciones [[-1, 1, 1, 1]]
[1, Chinstrap, Gentoo]     pivotes (0, 1, 2)  relaciones []
~~~
</details>

Con las tres indicadoras y el $\mathbf{1}$, la relación es
$-\mathbf{1} + \text{Adelie} + \text{Chinstrap} + \text{Gentoo} = \mathbf{0}$: cada pingüino es de
exactamente una especie. Sin la de Adelie, tres pivotes: los pesos quedan determinados, y miden la
diferencia de cada especie con Adelie.
<!-- #endregion -->

Por último, ¿cuánto se parecen las columnas independientes? El coseno de la L03 mide el ángulo
entre dos columnas.

```python
def coseno(u, v):
    return u @ v / (np.linalg.norm(u) * np.linalg.norm(v))


af = aleta.astype(float)
ac = af - af.mean()
print(f"cos(a, a^2)     = {coseno(af, af**2):.4f}")
print(f"cos(1, a)       = {coseno(np.ones(n), af):.4f}")
print(f"cos(a_c, a_c^2) = {coseno(ac, ac**2):.3f}")
print("aleta: de", af.min(), "a", af.max(), "mm")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
cos(a, a^2)     = 0.9975
cos(1, a)       = 0.9976
cos(a_c, a_c^2) = 0.243
aleta: de 172.0 a 231.0 mm
~~~
</details>

$\mathbf{a}$ y $\mathbf{a}^2$ forman un ángulo de unos $4^\circ$: casi paralelas, porque todas las
aletas están entre 172 y 231 mm. Aun así, $[\mathbf{1}\ \mathbf{a}\ \mathbf{a}^2]$ tiene tres
pivotes. Un coseno cercano a 1 no hace dependientes a las columnas; centradas, el coseno baja a
0.243. Lo que cuesta tener columnas casi paralelas lo mide la Unidad V.
<!-- #endregion -->

**Completa:** ¿quedan determinados los pesos del modelo
$w_0 + w_1 \cdot \text{aleta} + w_2 \cdot \text{aleta}_c + w_3 \cdot \text{pico}$? Usa `diseno` con
las cuatro columnas. Quita los `#` y completa.

```python
# diseno("[1, a, a_c, pico]", [unos, aleta, ____, ____])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[1, a, a_c, pico]          pivotes (0, 1, 3)  relaciones [[68713/342, -1, 1, 0]]
~~~

Una solución:

~~~python
diseno("[1, a, a_c, pico]", [unos, aleta, aleta_c, pico])
~~~

No: la columna de la aleta centrada no es columna pivote, y la relación es la de antes, con
coeficiente 0 para el pico. Añadir el pico no arregla la dependencia: hay que quitar $\mathbf{a}$ o
$\mathbf{a}_c$.
</details>
<!-- #endregion -->

## Paso 4: el censo de Puerto Rico en tres bases

Los censos de la Oficina del Censo de los Estados Unidos (dominio público) dan la población de Puerto
Rico en 1990, 2000, 2010 y 2020. Con $s = (\text{año} - 2000)/10$, las décadas desde 2000, la
parábola por los tres primeros censos sale de un sistema con filas $(1, s_i, s_i^2)$, la matriz de
Vandermonde. `np.column_stack` pone arreglos uno al lado del otro, como columnas.

```python
anios = np.array([1990, 2000, 2010, 2020])
poblacion = np.array([3522037, 3808610, 3725789, 3285874])
s = (anios - 2000) / 10

V = np.column_stack([np.ones(3), s[:3], s[:3] ** 2])
coef = np.linalg.solve(V, poblacion[:3])
print("s:", s.tolist())
print("coordenadas en {1, s, s^2}:", np.round(coef, 6).tolist())
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
s: [-1.0, 0.0, 1.0, 2.0]
coordenadas en {1, s, s^2}: [3808610.0, 101876.0, -184697.0]
~~~
</details>

La parábola es $3\,808\,610 + 101\,876\,s - 184\,697\,s^2$: su valor en $s = 0$ es la población de
2000, y el coeficiente negativo de $s^2$ dice que la curva se dobla hacia abajo.
<!-- #endregion -->

Los años 1990, 2000 y 2010 son los nodos $-1$, $0$ y $1$, los de la página de conceptos. En la base
de Lagrange de esos nodos, las coordenadas de la parábola son los tres censos. La función
`lagrange` evalúa $L_i$ con su fórmula de producto: multiplica $\frac{t - t_j}{t_i - t_j}$ para cada
nodo $t_j$ distinto de $t_i$. Las dos formas de la parábola deben dar los mismos valores.

```python
def lagrange(nodos, i, t):
    """El polinomio de Lagrange L_i de los nodos, evaluado en t."""
    valor = 1.0
    for j, tj in enumerate(nodos):
        if j != i:
            valor = valor * (t - tj) / (nodos[i] - tj)
    return valor


nodos = s[:3]
for t in [-1, -0.5, 0, 0.5, 1, 2]:
    canonica = coef[0] + coef[1] * t + coef[2] * t**2
    en_lagrange = sum(poblacion[i] * lagrange(nodos, i, t) for i in range(3))
    print(f"s = {t:4}: canonica {canonica:12.1f}   Lagrange {en_lagrange:12.1f}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
s =   -1: canonica    3522037.0   Lagrange    3522037.0
s = -0.5: canonica    3711497.8   Lagrange    3711497.8
s =    0: canonica    3808610.0   Lagrange    3808610.0
s =  0.5: canonica    3813373.8   Lagrange    3813373.8
s =    1: canonica    3725789.0   Lagrange    3725789.0
s =    2: canonica    3273574.0   Lagrange    3273574.0
~~~
</details>

El mismo polinomio, con coordenadas $(3\,808\,610,\ 101\,876,\ -184\,697)$ en la base canónica y
$(3\,522\,037,\ 3\,808\,610,\ 3\,725\,789)$ en la de Lagrange. En los nodos, la base de Lagrange
devuelve los censos sin resolver ningún sistema.
<!-- #endregion -->

La figura muestra la parábola y los cuatro censos. `np.linspace(a, b, k)` da `k` números
igualmente espaciados de `a` a `b`: los puntos donde se evalúa la curva para dibujarla. En el eje
horizontal se vuelve a los años: $\text{año} = 2000 + 10s$. En las etiquetas, como en la L08, las
letras con acento se escriben con su código (`\u00e1` es la á, `\u00f1` la ñ, `\u00f3` la ó): el
código se escribe sin acentos.

```python
t = np.linspace(-1.2, 2.2, 200)
curva = coef[0] + coef[1] * t + coef[2] * t**2

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(2000 + 10 * t, curva / 1e6, color="tab:blue", label="par\u00e1bola por 1990, 2000 y 2010")
ax.scatter(anios[:3], poblacion[:3] / 1e6, color="tab:blue", zorder=3)
ax.scatter(anios[3], poblacion[3] / 1e6, color="tab:orange", zorder=3, label="censo de 2020")
ax.set_xlabel("a\u00f1o")
ax.set_ylabel("poblaci\u00f3n (millones)")
ax.legend()
plt.show()
```

**Cómo leer la figura.** La parábola pasa exactamente por los tres censos azules: por tres puntos
con abscisas distintas pasa exactamente un polinomio de $\mathbb{P}_2$. El punto naranja, el censo
de 2020, parece estar sobre la curva, pero la parábola no se construyó con él: a esta escala, en
millones, una diferencia de miles de personas no se ve. La celda siguiente la mide.

¿Cuánto se separa? Y, como control, la parábola por los **tres últimos** censos, comparada con el
de 1990:

```python
en_2020 = coef[0] + coef[1] * 2 + coef[2] * 4
V2 = np.column_stack([np.ones(3), s[1:], s[1:] ** 2])
coef2 = np.linalg.solve(V2, poblacion[1:])
en_1990 = coef2[0] - coef2[1] + coef2[2]
print(f"parabola 1990-2010 en 2020: {en_2020:.0f}   censo: {poblacion[3]}   "
      f"diferencia: {poblacion[3] - en_2020:.0f}")
print(f"parabola 2000-2020 en 1990: {en_1990:.0f}   censo: {poblacion[0]}   "
      f"diferencia: {poblacion[0] - en_1990:.0f}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
parabola 1990-2010 en 2020: 3273574   censo: 3285874   diferencia: 12300
parabola 2000-2020 en 1990: 3534337   censo: 3522037   diferencia: -12300
~~~
</details>

Las dos parábolas fallan por la misma cantidad, $12\,300$, en direcciones opuestas. Es una sola
comparación, no una predicción: con cuatro censos no se puede decir cómo seguirá la población. El
polinomio que pasa por los cuatro es el tema de **Tu turno**.
<!-- #endregion -->

## Tu turno

### Ejercicio 1: ¿independientes?

**(a)** ¿Son linealmente independientes $\mathbf{u}_1 = (1, 2, 0, 1)$, $\mathbf{u}_2 = (0, 1, 1, 1)$ y
$\mathbf{u}_3 = (1, 4, 2, 3)$? Si no, escribe $\mathbf{u}_3$ como combinación de los otros dos.

**(b)** ¿Y $\mathbf{u}_1$, $\mathbf{u}_2$ y $\mathbf{u}_4 = (2, 0, 1, 1)$? ¿Forman una base de
$\mathbb{R}^4$?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
u1, u2, u3: (False, [-1, -2, 1])
u1, u2, u4: (True, None)
~~~

Una solución:

~~~python
u1, u2, u3, u4 = [1, 2, 0, 1], [0, 1, 1, 1], [1, 4, 2, 3], [2, 0, 1, 1]
print("u1, u2, u3:", independientes([u1, u2, u3]))
print("u1, u2, u4:", independientes([u1, u2, u4]))
~~~

**(a)** Dependientes: $-\mathbf{u}_1 - 2\mathbf{u}_2 + \mathbf{u}_3 = \mathbf{0}$, así que
$\mathbf{u}_3 = \mathbf{u}_1 + 2\mathbf{u}_2$. **(b)** Independientes, pero son tres vectores de
$\mathbb{R}^4$, de dimensión 4: no lo generan, y no son una base de $\mathbb{R}^4$. Sí son una base
de su espacio generado, de dimensión 3.
</details>
<!-- #endregion -->

### Ejercicio 2: coordenadas de un polinomio

Los polinomios $1 + t$, $1 - t$ y $t^2$ forman una base de $\mathbb{P}_2$. Halla las coordenadas de
$p(t) = 3 + t - 2t^2$ en ella con `coordenadas`, usando los vectores de coeficientes.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[p] en {1 + t, 1 - t, t^2}: [2, 1, -2]
~~~

Una solución:

~~~python
base_P = [[1, 1, 0], [1, -1, 0], [0, 0, 1]]     # 1 + t, 1 - t, t^2
print("[p] en {1 + t, 1 - t, t^2}:", coordenadas(base_P, [3, 1, -2]))
~~~

$3 + t - 2t^2 = 2(1 + t) + 1(1 - t) - 2t^2$. `coordenadas` sirve igual que en $\mathbb{R}^3$: los
polinomios entran como sus vectores de coeficientes.
</details>
<!-- #endregion -->

### Ejercicio 3: el censo, en tres bases

Por los cuatro censos pasa exactamente un polinomio de $\mathbb{P}_3$. Halla sus coordenadas en la
base $\{1, s, s^2, s^3\}$ y en la base $\{1, \text{año}, \text{año}^2, \text{año}^3\}$, con
`sp.Matrix(...).solve` para que sean exactas. ¿Cuáles de esas coordenadas puedes interpretar? ¿Qué
coordenadas tiene en la base de Lagrange de los cuatro años?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
en {1, s, s^2, s^3}: [3808610, 99826, -184697, 2050]
en {1, anio, anio^2, anio^3}: [-23804036590, 159989313/5, -1414697/100, 41/20]
como decimales: [-23804036590.0, 31997862.6, -14146.97, 2.05]
~~~

Una solución:

~~~python
s_exacto = [sp.Rational(int(a) - 2000, 10) for a in anios]
Vs = sp.Matrix([[1, x, x**2, x**3] for x in s_exacto])
Va = sp.Matrix([[1, int(a), int(a)**2, int(a)**3] for a in anios])
y = sp.Matrix([int(p) for p in poblacion])
print("en {1, s, s^2, s^3}:", list(Vs.solve(y)))
c_anio = Va.solve(y)
print("en {1, anio, anio^2, anio^3}:", list(c_anio))
print("como decimales:", [float(v) for v in c_anio])
~~~

En la base de $s$, $3\,808\,610$ es la población de 2000, y los demás coeficientes describen la
curva alrededor de 2000. En la base de los años, el primer coeficiente, $-23\,804\,036\,590$, es el
valor del polinomio en el año 0: no dice nada de Puerto Rico. Es el mismo polinomio con
coordenadas legibles en una base e ilegibles en la otra. En la base de Lagrange de los cuatro
años, sus coordenadas son los cuatro censos. El término cúbico, $2050s^3$, es lo que separaba a las
parábolas del paso 4: la cúbica menos la parábola por 1990-2010 vale 0 en $s = -1, 0, 1$ y empieza con
$2050s^3$, así que es $2050(s + 1)s(s - 1)$, y en $s = 2$ vale $2050 \cdot 3 \cdot 2 \cdot 1 = 12\,300$.
</details>
<!-- #endregion -->

## Resumen

- `independientes` decide con `rref()[1]` si cada columna es columna pivote, y si no, da una
  relación de dependencia con `nullspace()`. Ninguno múltiplo de otro no basta con tres vectores o
  más.
- Las columnas pivote, tomadas de los vectores originales, son una base del espacio generado. Las
  coordenadas se hallan con `P.solve(x)` en una base de $\mathbb{R}^n$, y reduciendo
  $[\mathbf{b}_1 \cdots \mathbf{b}_k \mid \mathbf{x}]$ en una base de un subespacio.
- Con los pingüinos, los pesos quedan determinados exactamente cuando las columnas del diseño son
  independientes: la aleta en mm y en cm, la aleta y la centrada, y las tres indicadoras con el
  $\mathbf{1}$ no lo son. Un coseno de 0.9975 no es dependencia.
- Un mismo polinomio tiene coordenadas distintas en bases distintas; en la base de Lagrange son sus
  valores en los nodos.
- La L11 usa estas ideas para dar bases de los subespacios de una matriz: el espacio columna, el
  espacio nulo y dos más.
