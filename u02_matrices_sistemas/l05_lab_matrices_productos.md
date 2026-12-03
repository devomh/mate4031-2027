---
title: "Lab: Matrices y sus productos"
unit: "II"
lesson: 5
type: lab
tags: [matrices, producto matriz-vector, producto de matrices, numpy, networkx, pinguinos]
difficulty: introductory
duration: "60 mins"
---

# Lab: Matrices y sus productos

**Meta:** calcular el producto matriz-vector por filas y por columnas, usarlo para predecir la
masa de los pingüinos, multiplicar matrices con NumPy, y contar los amigos y los amigos en común
de los miembros de un club con la matriz de adyacencia. Acompaña a la página de conceptos
[Matrices: el producto matriz-vector y el producto de matrices](l05_concept_matrices_productos.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u02_matrices_sistemas/l05_lab_matrices_productos.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy, pandas, Matplotlib y NetworkX. La celda de
preparación importa las bibliotecas, fija la semilla y carga los datos: los pingüinos de Palmer
(licencia CC0), la misma copia de la Unidad I, y el club de karate de Zachary, que viene con
NetworkX. Ejecútala cada vez que abras el laboratorio.

```python
# Preparacion: bibliotecas, semilla y datos. Seguro de ejecutar de nuevo.
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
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

# El club de karate (Zachary, 1977): 34 miembros y sus amistades.
G = nx.karate_club_graph()

print("pinguinos:", medidas.shape)
print("club de karate:", G.number_of_nodes(), "miembros,", G.number_of_edges(), "amistades")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos: (342, 4)
club de karate: 34 miembros, 78 amistades
~~~
</details>

`medidas` es la matriz de datos de la Unidad I: 342 pingüinos por 4 variables, el largo y la
profundidad del pico (mm), el largo de la aleta (mm) y la masa (g). `G` es la red del club: los
miembros se numeran de 0 a 33.
<!-- #endregion -->

## Paso 1: el producto matriz-vector, por filas y por columnas

La tabla de notas de la página de conceptos: una fila por estudiante, con la nota del salón y la
del hogar, y los pesos del examen, 70-30. En NumPy, `X @ w` es el producto matriz-vector, el mismo
operador `@` que en la L02 daba el producto punto de dos vectores. Las otras dos líneas calculan lo
mismo a mano: por filas, el producto punto de cada fila `X[i]` con `w`; por columnas, `w[0]` veces la
primera columna más `w[1]` veces la segunda.

```python
X = np.array([[80, 90], [60, 100], [90, 70]])   # una fila por estudiante: salon, hogar
w = np.array([0.7, 0.3])                        # los pesos del examen

print("X @ w:       ", X @ w)
por_filas = np.array([X[i] @ w for i in range(3)])
por_columnas = w[0] * X[:, 0] + w[1] * X[:, 1]
print("por filas:   ", por_filas)
print("por columnas:", por_columnas)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
X @ w:        [83. 72. 84.]
por filas:    [83. 72. 84.]
por columnas: [83. 72. 84.]
~~~
</details>

Las tres líneas dan las notas $83$, $72$ y $84$: las dos lecturas del producto son el mismo
cálculo, ordenado de otra manera.
<!-- #endregion -->

Un error frecuente es escribir `X * w`. En NumPy, `*` multiplica entrada por entrada: por
*broadcasting*, como `X - X[0]` en la L02, multiplica cada fila de `X` por `w`, componente a
componente, y no suma nada.

```python
print(X * w)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[56. 27.]
 [42. 30.]
 [63. 21.]]
~~~
</details>

Es una tabla de $3 \times 2$ con los productos $x_{ij}\,w_j$. Sumando cada fila sale la nota
($56 + 27 = 83$); cada columna es un término de la lectura por columnas. `X @ w` hace las dos
cosas: multiplica y suma.
<!-- #endregion -->

## Paso 2: una predicción para cada pingüino

La recta de la página de conceptos predice la masa con la aleta: $-5780 + 50 \cdot \text{aleta}$.
`np.column_stack` arma una matriz con las columnas que recibe, una al lado de otra: aquí, una columna
de unos y la columna de las aletas. Con $\mathbf{w} = (-5780, 50)$, `Xa @ w_masa` da las 342
predicciones a la vez.

```python
aleta = medidas[:, 2]
masa = medidas[:, 3]
Xa = np.column_stack([np.ones(n), aleta])       # una columna de unos y la de las aletas
w_masa = np.array([-5780, 50])
pred = Xa @ w_masa

print("forma de Xa:", Xa.shape)
print("primeras filas de Xa:")
print(Xa[:3])
print("predicciones:", pred[:3])
print("masas:       ", masa[:3])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
forma de Xa: (342, 2)
primeras filas de Xa:
[[  1. 181.]
 [  1. 186.]
 [  1. 195.]]
predicciones: [3270. 3520. 3970.]
masas:        [3750. 3800. 3250.]
~~~
</details>

Cada fila de `Xa` es $(1, \text{aleta})$, y su producto punto con $\mathbf{w}$ es
$-5780 + 50 \cdot \text{aleta}$: la primera, $-5780 + 50 \cdot 181 = 3270$. Las predicciones no
son exactas; el tercer pingüino pesa 720 g menos de lo predicho.
<!-- #endregion -->

Por columnas, `Xa @ w_masa` es $-5780$ veces la columna de unos más $50$ veces la de las aletas.
Completa la línea marcada, quita los `#` y ejecuta: compara las dos lecturas y calcula cuánto se
aleja, en promedio, la predicción de la masa medida.

```python
# por_cols = ____                       # <- completa: -5780 por los unos mas 50 por la aleta
# print("igual por columnas:", np.allclose(pred, por_cols))
# print("error medio (g):", round(np.abs(pred - masa).mean(), 1))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
igual por columnas: True
error medio (g): 321.6
~~~
</details>

Una solución para la línea marcada:

~~~python
por_cols = w_masa[0] * np.ones(n) + w_masa[1] * aleta
~~~

El vector de las predicciones es una combinación lineal de dos columnas, la de unos y la de las
aletas. En promedio, la predicción se aleja 321.6 g de la masa medida. Con otros pesos saldría otra
combinación de las mismas columnas, y otro error: en la Unidad V verás cuáles pesos dan el menor.
<!-- #endregion -->

## Paso 3: el producto de matrices y sus formas

Los dos esquemas de la página de conceptos, 70-30 y 50-50, son las columnas de `W`. El producto
`X @ W` tiene una columna por esquema. `X.shape` da la forma: el producto existe cuando las
columnas del primer factor son tantas como las filas del segundo.

```python
W = np.array([[0.7, 0.5], [0.3, 0.5]])          # dos esquemas, uno por columna
print(X @ W)
print("formas:", X.shape, W.shape, "->", (X @ W).shape)
print("W @ X existe:", W.shape[1] == X.shape[0])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[83. 85.]
 [72. 80.]
 [84. 80.]]
formas: (3, 2) (2, 2) -> (3, 2)
W @ X existe: False
~~~
</details>

La primera columna son las notas del Paso 1; la segunda, las del esquema 50-50. `W @ X` no existe:
`W` tiene 2 columnas y `X` tiene 3 filas. Si lo intentas, NumPy da un error que termina en "size 3
is different from 2".
<!-- #endregion -->

En la página de conceptos, $AB \neq BA$ para dos matrices de $2 \times 2$, y
$(XW)^T = W^T X^T$. `X.T` es la transpuesta de `X`. Aquí las dos matrices de la página se llaman
`P` y `Q`, porque en el Paso 4 `A` será la matriz del club. Completa las líneas marcadas, quita los
`#` y ejecuta.

```python
P = np.array([[1, 1], [0, 1]])                  # la A de la pagina de conceptos
Q = np.array([[1, 0], [1, 1]])                  # la B de la pagina de conceptos
# print(____)                           # <- completa: P por Q
# print(____)                           # <- completa: Q por P
# print("(X @ W).T igual a W.T @ X.T:", np.allclose((X @ W).T, ____))  # <- completa
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[2 1]
 [1 1]]
[[1 1]
 [1 2]]
(X @ W).T igual a W.T @ X.T: True
~~~
</details>

Una solución:

~~~python
print(P @ Q)
print(Q @ P)
print("(X @ W).T igual a W.T @ X.T:", np.allclose((X @ W).T, W.T @ X.T))
~~~

`P @ Q` y `Q @ P` son distintas: el orden importa. La transpuesta de un producto invierte el
orden. (`X.T @ W.T` ni siquiera existe: sería $(2 \times 3)(2 \times 2)$.)
<!-- #endregion -->

## Paso 4: el club de karate

`nx.to_numpy_array` convierte la red en su matriz de adyacencia. Hay una trampa: en NetworkX 3.7,
las amistades del club de karate traen un **peso** (en cuántos contextos interactuaban los dos
miembros), y la función los usa si no se le dice otra cosa. Con `weight=None`, cada amistad vale
uno. Después, `A @ np.ones(34)` suma cada fila: el número de amigos de cada miembro.

```python
A_pesos = nx.to_numpy_array(G)
A = nx.to_numpy_array(G, weight=None)           # 1 si son amigos, 0 si no
print("fila 0, con pesos:", A_pesos[0].sum(), " sin pesos:", A[0].sum())

grados = A @ np.ones(34)
print("grados de 0 y 33:", grados[0], grados[33])
print("igual que NetworkX:", np.array_equal(grados, [G.degree(i) for i in range(34)]))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
fila 0, con pesos: 42.0  sin pesos: 16.0
grados de 0 y 33: 16.0 17.0
igual que NetworkX: True
~~~
</details>

Con los pesos, la fila del instructor suma 42, que no es su número de amigos. Sin pesos, 16: el
instructor (0) tiene 16 amigos y el administrador (33), 17. `G.degree(i)`, el grado según NetworkX,
da lo mismo que $A\mathbf{1}$.
<!-- #endregion -->

$A^2 = AA$ cuenta los amigos en común. `np.diag` saca la diagonal de una matriz. `G[0]` son los
amigos del miembro 0, `set` los convierte en un conjunto y `&` deja los que están en los dos
conjuntos.

```python
A2 = A @ A
print("la diagonal son los grados:", np.array_equal(np.diag(A2), grados))
print("0 y 33 son amigos:", A[0, 33], "  amigos en comun:", A2[0, 33])
print("los amigos en comun:", sorted(set(G[0]) & set(G[33])))
print("32 y 33, amigos en comun:", A2[32, 33])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
la diagonal son los grados: True
0 y 33 son amigos: 0.0   amigos en comun: 4.0
los amigos en comun: [8, 13, 19, 31]
32 y 33, amigos en comun: 10.0
~~~
</details>

El instructor y el administrador no son amigos, pero tienen 4 amigos en común, los mismos que
encuentra la intersección de los dos conjuntos. En la diagonal de $A^2$ están los grados.
<!-- #endregion -->

La figura marca a los dos líderes y a sus amigos en común. `nx.spring_layout` calcula una posición
para cada nodo, acercando a los que son amigos; empieza al azar, y `seed` fija ese azar para que la
figura salga igual cada vez. `nx.draw` dibuja la red en esas posiciones.

```python
comunes = sorted(set(G[0]) & set(G[33]))
colores = ["lightgray"] * 34
colores[0], colores[33] = "tab:blue", "tab:orange"
for i in comunes:
    colores[i] = "tab:green"

fig, ax = plt.subplots(figsize=(7, 5.5))
nx.draw(G, pos=nx.spring_layout(G, seed=4031), ax=ax, node_color=colores,
        with_labels=True, node_size=300, font_size=8, edge_color="#cccccc")
plt.show()
```

**Cómo leer la figura.** El instructor (0, azul) y el administrador (33, naranja) no tienen una
línea entre ellos. Los cuatro nodos verdes están unidos a los dos: son los caminos de longitud 2
de 0 a 33 que cuenta $(A^2)_{0,33} = 4$.

## Tu turno

### Ejercicio 1: el vector media como producto

En la página de conceptos, el vector media de una matriz de datos es $X^T\mathbf{1}/n$. Calcúlalo
para `medidas` con `@` y compáralo con `medidas.mean(axis=0)`, redondeando a dos decimales.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
vector media: [  43.92   17.15  200.92 4201.75]
mean(axis=0): [  43.92   17.15  200.92 4201.75]
~~~

Una solución:

~~~python
print("vector media:", np.round(medidas.T @ np.ones(n) / n, 2))
print("mean(axis=0):", np.round(medidas.mean(axis=0), 2))
~~~

Son las medias de la L04. `medidas.T` es $4 \times 342$, y cada componente de
`medidas.T @ np.ones(n)` es la suma de una variable.
</details>
<!-- #endregion -->

### Ejercicio 2: la matriz de covarianzas

Centra `medidas` como en la L04, calcula $X_c^T X_c / (n - 1)$ y compárala con
`np.cov(medidas, rowvar=False)`. (`rowvar=False` le dice a `np.cov` que las variables están en las
columnas.) ¿Qué entrada es la covarianza de la aleta y la masa de la L04? ¿Qué hay en la diagonal?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
forma: (4, 4)
igual a np.cov: True
aleta y masa: 9824.42
varianzas: [29.81, 3.9, 197.73, 643131.08]
~~~

Una solución:

~~~python
Mc = medidas - medidas.mean(axis=0)
C = Mc.T @ Mc / (n - 1)
print("forma:", C.shape)
print("igual a np.cov:", np.allclose(C, np.cov(medidas, rowvar=False)))
print("aleta y masa:", round(C[2, 3], 2))
print("varianzas:", [round(v, 2) for v in np.diag(C)])
~~~

La entrada `C[2, 3]`, la fila de la aleta y la columna de la masa, es $9824.42$, la covarianza de
la L04. (En la notación de la página de conceptos, que cuenta desde 1, es la entrada $(3, 4)$;
NumPy cuenta desde 0.) Cada entrada $(j, k)$ es el producto punto de dos columnas centradas, entre $n - 1$, y en
la diagonal están las varianzas, la covarianza de cada variable consigo misma.
</details>
<!-- #endregion -->

### Ejercicio 3: ¿de qué lado están tus amigos?

Después del conflicto, cada miembro del club se fue con el instructor ("Mr. Hi") o con el
administrador ("Officer"); NetworkX lo guarda en `G.nodes[i]["club"]`. Sea $\mathbf{c}$ el vector
con un 1 en cada miembro del lado de Mr. Hi y 0 en los demás. ¿Qué producto da, para cada miembro,
cuántos amigos tiene en el lado de Mr. Hi: $A\mathbf{c}$ o $A^2\mathbf{c}$? Los dos son vectores de
34 componentes, así que la forma no decide. Calcúlalo, y busca a los miembros que tienen más amigos
en el otro lado que en el suyo.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
0: 15.0 de 16.0    33: 3.0 de 17.0
miembro 8 Mr. Hi   en Mr. Hi: 2.0  en Officer: 3.0
17 con Mr. Hi, 17 con Officer
A @ A @ c, miembro 0: 54.0
~~~

Una solución:

~~~python
club = [G.nodes[i]["club"] for i in range(34)]
c = np.array([1.0 if club[i] == "Mr. Hi" else 0.0 for i in range(34)])
en_hi = A @ c
en_officer = A @ (1 - c)
print("0:", en_hi[0], "de", grados[0], "   33:", en_hi[33], "de", grados[33])
for i in range(34):
    if c[i] == 1 and en_officer[i] > en_hi[i]:
        print("miembro", i, club[i], "  en Mr. Hi:", en_hi[i], " en Officer:", en_officer[i])
    if c[i] == 0 and en_hi[i] > en_officer[i]:
        print("miembro", i, club[i], "  en Mr. Hi:", en_hi[i], " en Officer:", en_officer[i])
print(club.count("Mr. Hi"), "con Mr. Hi,", club.count("Officer"), "con Officer")
print("A @ A @ c, miembro 0:", (A @ A @ c)[0])
~~~

Es $A\mathbf{c}$. Por columnas, $A\mathbf{c}$ suma las columnas de los miembros del lado de Mr.
Hi, y la componente $i$ cuenta los amigos de $i$ entre ellos. $A^2\mathbf{c}$ tiene la misma
forma, pero suma las columnas de $A^2$: cuenta los caminos de longitud 2 que terminan en el lado de
Mr. Hi, amigos de amigos contados con repetición. Para el instructor da 54, aunque tiene solo 16
amigos: no puede ser su número de amigos. Con $\mathbf{1} - \mathbf{c}$ se cuentan los del otro lado. El instructor
tiene 15 de sus 16 amigos en su lado; el administrador, solo 3 de 17 en el lado del instructor.
Solo el miembro 8 tiene más amigos en el otro lado (3) que en el suyo (2): es el único cuya
elección no siguió a la mayoría de sus amigos.
</details>
<!-- #endregion -->

## Resumen

- `X @ w` es el producto matriz-vector: por filas, el producto punto de cada fila con `w`; por
  columnas, `w[0] * X[:, 0] + w[1] * X[:, 1] + ...`. `X * w` multiplica entrada por entrada y no
  suma.
- Con una columna de unos, `Xa @ w_masa` predice la masa de los 342 pingüinos a la vez: una
  combinación de la columna de unos y la de las aletas.
- `X @ W` multiplica matrices: existe si las columnas de `X` son tantas como las filas de `W`, y
  tiene la forma `(filas de X, columnas de W)`. `A @ B` y `B @ A` son, en general, distintas, y
  `(A @ B).T` es `B.T @ A.T`.
- La matriz de adyacencia se carga con `nx.to_numpy_array(G, weight=None)`; `A @ np.ones(34)` da
  los grados y `A @ A` los amigos en común.
- `medidas.T @ np.ones(n) / n` es el vector media, y `Mc.T @ Mc / (n - 1)` la matriz de
  covarianzas.
- Próxima lección: los sistemas de ecuaciones $A\mathbf{x} = \mathbf{b}$, donde $\mathbf{x}$ es lo
  que no se conoce.
