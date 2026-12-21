---
title: "Lab: Componentes principales con la SVD: los pingüinos y una síntesis"
unit: "VII"
lesson: 29
type: lab
tags: [análisis de componentes principales, PCA, SVD, varianza explicada, pingüinos, scikit-learn, numpy]
difficulty: intermediate
duration: "60 mins"
---

# Lab: Componentes principales con la SVD: los pingüinos y una síntesis

**Meta:** calcular un análisis de componentes principales (PCA) con la SVD de la tabla centrada, primero en una tabla
pequeña que se puede seguir a mano y luego en los 342 pingüinos; reconstruir con la SVD el PCA que CDAT 4001 hizo con
scikit-learn y explicar cada diferencia; y juzgar dos afirmaciones: que no hace falta centrar, y que la recta de
$\mathbf{v}_1$ es la de mínimos cuadrados. Acompaña a la página de conceptos
[Componentes principales con la SVD: los pingüinos y una síntesis](l29_concept_pca_svd.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u07_svd/l29_lab_pca_svd.ipynb)

## Preparación

Colab ya tiene todo lo que usa este laboratorio, scikit-learn incluido: no hay nada que instalar.

La celda carga la tabla de pingüinos de la lección 1 (su procedencia está junto al archivo, en `u01_vectores/data/`) y
se queda con los pingüinos que tienen las cuatro medidas: el largo y la profundidad del pico (mm), el largo de la aleta
(mm) y la masa (g). `X` es esa tabla, una fila por pingüino; `Z` es la tabla estandarizada $Z$ de la lección 17, con la
desviación estándar de `ddof=1`; y `especie` guarda la especie de cada pingüino, que sirve solo para leer los
resultados. También importa `PCA` y `StandardScaler` de scikit-learn, que usa el Paso 3.

Los números de los pingüinos salen de la SVD que calcula LAPACK y del PCA de scikit-learn 1.6.1 (la versión del curso y
la de Colab); las celdas imprimen 4 decimales, y cada lectura habla de lo que dio esta corrida.

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

RUTA = Path("../u01_vectores/data/penguins.csv")
URL = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u01_vectores/data/penguins.csv"
pinguinos = pd.read_csv(RUTA if RUTA.exists() else URL)
VARIABLES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
completos = pinguinos.dropna(subset=VARIABLES).reset_index(drop=True)
X = completos[VARIABLES].to_numpy(dtype=float)
n = len(X)
Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)        # estandarizadas (L17)
especie = completos["species"]
print("pinguinos completos:", n, "  medidas:", X.shape[1])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos completos: 342   medidas: 4
~~~
</details>

Quedan $n = 342$ pingüinos con sus cuatro medidas, y $Z$ es una matriz de $342 \times 4$. Cada columna de $Z$ tiene
media 0 y desviación estándar 1: $Z$ ya está centrada, y su PCA es directamente la SVD de $Z$.
<!-- #endregion -->

## Paso 1: el PCA del ejemplo

Antes de los pingüinos, una tabla que se puede seguir a mano: $T$, cinco observaciones (las filas) de dos variables. La
celda la centra con su media, $T_c = T - \mathbf{1}\bar{\mathbf{x}}^T$, y calcula la SVD $T_c = U\Sigma V^T$. Luego
aplica la regla de signos del curso: la primera componente de cada $\mathbf{v}_i$ positiva. `signo` vale 1 o -1 para
cada fila de `Vt`, y la misma columna de `U` cambia de signo con ella, para que $T_c = U\Sigma V^T$ siga valiendo. En el código,
`signo[:, None]` hace de `signo` una columna, así que `Vt * signo[:, None]` multiplica la fila $i$ de `Vt` por
`signo[i]`, mientras que `U * signo` multiplica la columna $i$ de `U` por `signo[i]`. La regla supone que ninguna
$\mathbf{v}_i$ tiene primera componente 0 (`np.sign(0)` es 0, y borraría la fila); ni aquí ni en los pingüinos pasa. Las
componentes principales son $Y = T_cV$, una columna por dirección: como las filas de `Vt` son las $\mathbf{v}_i$, la
celda escribe `Y = Tc @ Vt.T`.

```python
T = np.array([[7.0, 1.0], [9.0, 2.0], [9.0, 7.0], [11.0, 8.0], [14.0, 7.0]])
media = T.mean(axis=0)
Tc = T - media                                     # la tabla centrada
U, s, Vt = np.linalg.svd(Tc, full_matrices=False)
signo = np.sign(Vt[:, 0])                          # regla del curso: la primera
U, Vt = U * signo, Vt * signo[:, None]             # componente de cada v positiva
Y = Tc @ Vt.T                                      # las componentes principales
print("media:", media, "  s**2:", (s ** 2).round(4))
print("direcciones v1, v2 (filas):")
print(Vt.round(4))
print("varianzas:", (s ** 2 / (len(T) - 1)).round(4),
      "  proporciones:", (s ** 2 / np.sum(s ** 2)).round(4))
print("Y:")
print(Y.round(4) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
media: [10.  5.]   s**2: [60. 10.]
direcciones v1, v2 (filas):
[[ 0.6  0.8]
 [ 0.8 -0.6]]
varianzas: [15.   2.5]   proporciones: [0.8571 0.1429]
Y:
[[-5.  0.]
 [-3.  1.]
 [ 1. -2.]
 [ 3. -1.]
 [ 4.  2.]]
~~~
</details>

La media de $T$ es $(10, 5)$, y $\sigma_1^2 = 60$, $\sigma_2^2 = 10$. Las direcciones principales son las filas de
`Vt`: $\mathbf{v}_1 = (3, 4)/5$ y $\mathbf{v}_2 = (4, -3)/5$. A lo largo de ellas, las varianzas son
$\lambda_i = \sigma_i^2/(n - 1)$ con $n = 5$: 15 y 5/2. Las proporciones de varianza explicada son
$\sigma_i^2/\|T_c\|_F^2$, con $\|T_c\|_F^2 = 60 + 10 = 70$: $6/7$ (85.7%) y $1/7$ (14.3%), que la salida redondea a
0.8571 y 0.1429. La primera columna de $Y$, $\mathbf{y}_1 = (-5, -3, 1, 3, 4)$, da la posición de cada observación a lo
largo de la recta de $\mathbf{v}_1$ que pasa por la media; la segunda, $\mathbf{y}_2 = (0, 1, -2, -1, 2)$, su posición
en la dirección perpendicular. Cada columna de $Y$ suma 0, porque las columnas de $T_c$ suman 0.
<!-- #endregion -->

Ahora tú. Completa la celda y quita los comentarios:

- **(a)** Calcula la matriz de covarianzas $C = T_c^TT_c/(n - 1)$, `C = Tc.T @ Tc / (len(T) - 1)`, y sus valores y
  vectores propios con `valores, Q = np.linalg.eigh(C)`, como en la lección 25. ¿Son las mismas varianzas y las mismas
  direcciones que las de la SVD? ¿En qué orden salen, y con qué signos?
- **(b)** Llega una observación nueva, $\mathbf{x}_0 = (12, 9)$: `x0 = np.array([12.0, 9.0])`. Céntrala con `media`, la
  media de la tabla (no con la suya propia), y calcula sus componentes, `y0 = (x0 - media) @ Vt.T`; su reconstrucción
  con $k = 1$, $\tilde{\mathbf{x}}_0$, la media más su primera componente por $\mathbf{v}_1$, `media + y0[0] * Vt[0]`;
  y su distancia a la recta de $\mathbf{v}_1$ que pasa por la media.
- **(c)** Calcula `Y.T @ Y`. ¿Por qué es diagonal, y qué hay en su diagonal?

```python
# Completa cada linea marcada y quitale el comentario.
# C = ____                                 # la matriz de covarianzas (L25)
# valores, Q = np.linalg.eigh(C)
# print("C:")
# print(C)
# print("valores:", valores.round(4))
# print("Q (una direccion por columna):")
# print(Q.round(4))
# x0 = np.array([12.0, 9.0])
# y0 = ____                                # centrada con la media de la tabla
# x0_rec = ____                            # reconstruida con k = 1
# print("y0:", y0.round(4), "  reconstruida:", x0_rec.round(4),
#       "  distancia:", ____)
# print("Y.T @ Y:")
# print((____).round(4) + 0.0)
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
C = Tc.T @ Tc / (len(T) - 1)
valores, Q = np.linalg.eigh(C)
print("C:")
print(C)
print("valores:", valores.round(4))
print("Q (una direccion por columna):")
print(Q.round(4))
x0 = np.array([12.0, 9.0])
y0 = (x0 - media) @ Vt.T
x0_rec = media + y0[0] * Vt[0]
print("y0:", y0.round(4), "  reconstruida:", x0_rec.round(4),
      "  distancia:", np.linalg.norm(x0 - x0_rec).round(4))
print("Y.T @ Y:")
print((Y.T @ Y).round(4) + 0.0)
~~~

~~~text
C:
[[ 7.   6. ]
 [ 6.  10.5]]
valores: [ 2.5 15. ]
Q (una direccion por columna):
[[-0.8  0.6]
 [ 0.6  0.8]]
y0: [ 4.4 -0.8]   reconstruida: [12.64  8.52]   distancia: 0.8
Y.T @ Y:
[[60.  0.]
 [ 0. 10.]]
~~~
</details>

**(a)** $C$ tiene filas $(7, 6)$ y $(6, 21/2)$. Sus valores propios son 2.5 y 15, las mismas varianzas que dio la SVD,
pero `eigh` los da en orden creciente: las columnas de `Q` vienen en el orden inverso al de las filas de `Vt`. La
columna de 15 es $(0.6, 0.8) = \mathbf{v}_1$, y la de 2.5 es $(-0.8, 0.6) = -\mathbf{v}_2$: `eigh` no sigue la regla de
signos del curso, y los signos son los que salen. Son las mismas rectas; para leerlas como el curso hay que invertir el
orden y aplicar la regla de signos.

**(b)** Centrada con la media de la tabla, $\mathbf{x}_0 - \bar{\mathbf{x}} = (2, 4)$, y sus componentes son
$(2, 4)\cdot(3, 4)/5 = 22/5$ y $(2, 4)\cdot(4, -3)/5 = -4/5$. Con $k = 1$,
$\tilde{\mathbf{x}}_0 = (10, 5) + \tfrac{22}{5}\cdot\tfrac{1}{5}(3, 4) = (12.64, 8.52)$. Lo que la reconstrucción deja
fuera es $-\tfrac{4}{5}\mathbf{v}_2$, y $\mathbf{v}_2$ es unitario: la distancia de $\mathbf{x}_0$ a la recta es el
valor absoluto de su segunda componente, $4/5 = 0.8$.

**(c)** $Y = T_cV = U\Sigma$, así que $Y^TY = \Sigma^TU^TU\Sigma = \Sigma^T\Sigma$: las columnas de $Y$ son ortogonales,
y en la diagonal están $\sigma_1^2 = 60$ y $\sigma_2^2 = 10$, los `s**2` de la celda. Dividida entre $n - 1 = 4$,
$Y^TY$ es la matriz de covarianzas de las componentes: varianzas 15 y 5/2, y covarianza 0. Las componentes no están
correlacionadas.
<!-- #endregion -->

## Paso 2: los pingüinos

Ahora los 342 pingüinos. $Z$ ya está centrada, así que su PCA es la SVD de $Z$ misma: `Uz`, `sz` y `Vtz`, con la regla
de signos del curso. `lam` son las varianzas $\lambda_i = \sigma_i^2/(n - 1)$ y `prop` las proporciones
$\sigma_i^2/\|Z\|_F^2$. La celda imprime también las proporciones acumuladas y las dos primeras direcciones, con el
nombre de cada medida.

```python
Uz, sz, Vtz = np.linalg.svd(Z, full_matrices=False)
signo = np.sign(Vtz[:, 0])
Uz, Vtz = Uz * signo, Vtz * signo[:, None]
lam = sz ** 2 / (n - 1)
prop = sz ** 2 / np.sum(sz ** 2)
print("s:", sz.round(4))
print("varianzas:", lam.round(4), "  suman:", lam.sum().round(4))
print("proporciones:", prop.round(4))
print("acumuladas: ", np.cumsum(prop).round(4))
print(pd.DataFrame(Vtz[:2].T, index=VARIABLES, columns=["v1", "v2"]).round(3))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
s: [30.6436 16.2305 11.16    6.0824]
varianzas: [2.7538 0.7725 0.3652 0.1085]   suman: 4.0
proporciones: [0.6884 0.1931 0.0913 0.0271]
acumuladas:  [0.6884 0.8816 0.9729 1.    ]
                      v1     v2
bill_length_mm     0.455  0.597
bill_depth_mm     -0.400  0.798
flipper_length_mm  0.576  0.002
body_mass_g        0.548  0.084
~~~
</details>

Las varianzas 2.7538, 0.7725, 0.3652 y 0.1085 son los valores propios de la matriz de correlaciones que hallaron las
lecciones 22 y 25, ahora sin formar $C$. Suman 4.0: cada una de las cuatro medidas estandarizadas tiene varianza 1, y la
varianza total, la traza de $C$, es 4. Las proporciones son 68.8%, 19.3%, 9.1% y 2.7%; las acumuladas dicen que el plano
de $\mathbf{v}_1$, $\mathbf{v}_2$ reúne el 88.2% de la varianza total. En $\mathbf{v}_1$, el largo del pico, la aleta y la
masa entran con signo positivo y la profundidad del pico con signo negativo; en $\mathbf{v}_2$ pesan sobre todo las dos
medidas del pico, 0.597 y 0.798.
<!-- #endregion -->

La siguiente celda calcula las componentes principales $Y = ZV$, `Yz`, una columna por dirección, y comprueba lo que
promete la SVD: sus varianzas son las $\lambda_i$ y no están correlacionadas. Luego compara el plano de $\mathbf{v}_1$,
$\mathbf{v}_2$ con el plano que eligió la lección 18, el de $\mathbf{g}_1 = (1, -1, 1, 1)/2$ y
$\mathbf{g}_2 = (1, 1, 0, 0)/\sqrt{2}$, las columnas de `G`: el porcentaje de la varianza total que conserva cada uno.
Al final, la media de $\mathbf{y}_1$ y $\mathbf{y}_2$ en cada especie.

```python
Yz = Z @ Vtz.T                                     # una columna por componente
print("varianzas de las componentes:", Yz.var(axis=0, ddof=1).round(4))
print("covarianza de y1 y y2:", np.cov(Yz[:, 0], Yz[:, 1])[0, 1].round(4) + 0.0)
G = np.array([[1, -1, 1, 1], [1, 1, 0, 0]]).T / np.array([2, np.sqrt(2)])
plano_g = 100 * (Z @ G).var(axis=0, ddof=1).sum() / 4    # g1, g2 de la L18
print("plano de v1, v2:", (100 * np.cumsum(prop)[1]).round(1), "%",
      "  plano de g1, g2 (L18):", plano_g.round(1), "%")
medias = pd.DataFrame(Yz[:, :2], columns=["y1", "y2"]).groupby(especie).mean()
print(medias.round(2))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
varianzas de las componentes: [2.7538 0.7725 0.3652 0.1085]
covarianza de y1 y y2: 0.0
plano de v1, v2: 88.2 %   plano de g1, g2 (L18): 86.8 %
             y1    y2
species              
Adelie    -1.46 -0.13
Chinstrap -0.38  1.00
Gentoo     2.00 -0.39
~~~
</details>

Las varianzas de las componentes son las de `lam`, y la covarianza de $\mathbf{y}_1$ y $\mathbf{y}_2$ es 0.0 a cuatro
decimales. El plano de $\mathbf{v}_1$, $\mathbf{v}_2$ conserva el 88.2% de la varianza total, más que el 86.8% del plano
de $\mathbf{g}_1$, $\mathbf{g}_2$ de la lección 18: por el teorema de Eckart-Young (lección 28), ningún plano que pase
por la media conserva más que el de $\mathbf{v}_1$, $\mathbf{v}_2$. En $\mathbf{y}_1$, las medias de las especies van de
-1.46 (Adelie) a 2.00 (Gentoo); en $\mathbf{y}_2$, la de los Chinstrap, 1.00, es la que más se aparta de 0.
<!-- #endregion -->

Ahora tú. Completa la celda y quita los comentarios:

- **(a)** ¿Cuántas componentes hacen falta, como mínimo, para conservar al menos el 90% de la varianza? Usa la expresión
  de la lección 28, `np.argmax(np.cumsum(prop) >= 0.90) + 1`, e imprime también su proporción acumulada.
- **(b)** Dibuja los pingüinos en el plano de $\mathbf{v}_1$, $\mathbf{v}_2$: `fig, ax = plt.subplots()` y un ciclo sobre
  las tres especies con `m = (especie == nombre).to_numpy()` y
  `ax.scatter(Yz[m, 0], Yz[m, 1], s=10, color=..., label=nombre)`, los Adelie en azul (`"tab:blue"`), los Chinstrap en
  naranja (`"tab:orange"`) y los Gentoo en verde (`"tab:green"`). Pon en cada eje el nombre de su componente con su
  proporción en por ciento, un título, `ax.legend()` y `ax.set_aspect("equal")`, para que una unidad mida lo mismo en
  los dos ejes.
- **(c)** ¿Qué pingüino queda más lejos del plano de $\mathbf{v}_1$, $\mathbf{v}_2$? Su distancia al plano es
  `np.sqrt(Yz[:, 2] ** 2 + Yz[:, 3] ** 2)`, porque lo que el plano deja fuera son las componentes 3 y 4. Con
  `.argmax()`, imprime su fila, su distancia, su especie, el largo de su pico y el de su aleta.

```python
# Completa cada linea marcada y quitale el comentario.
# k90 = ____
# print("componentes para el 90%:", k90, "  acumulada:", ____)
# fig, ax = plt.subplots()
# for nombre, color in [("Adelie", "tab:blue"), ("Chinstrap", "tab:orange"),
#                       ("Gentoo", "tab:green")]:
#     m = ____
#     ax.scatter(____, s=10, color=color, label=nombre)
# ax.set_xlabel(____)
# ax.set_ylabel(____)
# ax.set_title(____)
# ax.legend()
# ax.set_aspect("equal")
# plt.show()
# dist = ____
# i = dist.argmax()
# print("fila:", i, "  distancia al plano de v1, v2:", dist[i].round(4))
# print("especie:", ____, "  pico:", ____, "mm   aleta:", ____, "mm")
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
k90 = np.argmax(np.cumsum(prop) >= 0.90) + 1
print("componentes para el 90%:", k90,
      "  acumulada:", np.cumsum(prop)[k90 - 1].round(4))
fig, ax = plt.subplots()
for nombre, color in [("Adelie", "tab:blue"), ("Chinstrap", "tab:orange"),
                      ("Gentoo", "tab:green")]:
    m = (especie == nombre).to_numpy()
    ax.scatter(Yz[m, 0], Yz[m, 1], s=10, color=color, label=nombre)
ax.set_xlabel(f"y1 ({100 * prop[0]:.1f}% de la varianza)")
ax.set_ylabel(f"y2 ({100 * prop[1]:.1f}% de la varianza)")
ax.set_title("Los pinguinos en el plano de v1 y v2")
ax.legend()
ax.set_aspect("equal")
plt.show()
dist = np.sqrt(Yz[:, 2] ** 2 + Yz[:, 3] ** 2)
i = dist.argmax()
print("fila:", i, "  distancia al plano de v1, v2:", dist[i].round(4))
print("especie:", especie[i], "  pico:", X[i, 0], "mm   aleta:", X[i, 2], "mm")
d_g = np.linalg.norm(Z - Z @ G @ G.T, axis=1)      # distancias al plano de la L18
print("plano de g1, g2 (L18):", d_g.argmax(), d_g.max().round(4))
~~~

~~~text
componentes para el 90%: 3   acumulada: 0.9729
fila: 291   distancia al plano de v1, v2: 2.4685
especie: Chinstrap   pico: 58.0 mm   aleta: 181.0 mm
plano de g1, g2 (L18): 291 2.2176
~~~
</details>

**(a)** Hacen falta 3 componentes, con el 97.3% de la varianza: con dos, la acumulada es 0.8816, el 88.2%, que no
alcanza el 90%.

**(b)** En la figura que dibuja tu celda, el eje horizontal es $\mathbf{y}_1$ (68.8% de la varianza) y el vertical $\mathbf{y}_2$ (19.3%).
Los Gentoo quedan a la derecha, con $\mathbf{y}_1$ media 2.00, y los Adelie a la izquierda, con -1.46; los Chinstrap, con
$\mathbf{y}_1$ media -0.38, quedan por encima de las otras dos especies, con $\mathbf{y}_2$ media 1.00.

**(c)** El más lejano es el pingüino de la fila 291 (contando desde 0), un Chinstrap con un pico de 58 mm y una aleta de
181 mm, a distancia 2.4685 del plano. Es el mismo que la lección 18 halló más lejos de su plano de $\mathbf{g}_1$,
$\mathbf{g}_2$, de los 342 pingüinos y no solo de los Chinstrap: las dos últimas líneas de la solución, con la `G` de la
celda de componentes, lo encuentran, a distancia 2.2176 de ese plano. Este pingüino está más lejos del mejor plano que del
de la lección 18. No hay contradicción: el mejor plano es el que deja la menor suma de los cuadrados de las distancias de
los 342 pingüinos, no el que queda más cerca de cada uno.
<!-- #endregion -->

## Paso 3: el PCA de CDAT 4001, reconstruido

En CDAT 4001 hiciste un PCA de estos pingüinos con scikit-learn. La celda le da a `PCA().fit` la misma $Z$ y compara lo
que devuelve con la SVD: `explained_variance_ratio_` son las proporciones, `explained_variance_` las varianzas y
`components_` las direcciones, una por fila; `pca.transform(Z)` da las componentes.

```python
pca = PCA().fit(Z)
print("explained_variance_ratio_:", pca.explained_variance_ratio_.round(4))
print("explained_variance_:      ", pca.explained_variance_.round(4))
print("components_ (una direccion por fila):")
print(pca.components_.round(3))
print("transform igual a Yz:", np.allclose(pca.transform(Z), Yz),
      "  salvo signos:", np.allclose(np.abs(pca.transform(Z)), np.abs(Yz)))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
explained_variance_ratio_: [0.6884 0.1931 0.0913 0.0271]
explained_variance_:       [2.7538 0.7725 0.3652 0.1085]
components_ (una direccion por fila):
[[ 0.455 -0.4    0.576  0.548]
 [ 0.597  0.798  0.002  0.084]
 [ 0.644 -0.418 -0.232 -0.597]
 [-0.146  0.168  0.784 -0.58 ]]
transform igual a Yz: False   salvo signos: True
~~~
</details>

Las proporciones y las varianzas de scikit-learn son `prop` y `lam`, y las dos primeras filas de `components_` son las
$\mathbf{v}_1$ y $\mathbf{v}_2$ del Paso 2. Las componentes de `pca.transform(Z)` no son las de `Yz`, pero sus valores
absolutos sí: cada columna de una es la misma columna de la otra o su opuesta. Las diferencias están en los signos.
<!-- #endregion -->

Ahora tú. Completa la celda y quita los comentarios:

- **(a)** Para cada fila `i`, compara `pca.components_[i]` con `Vtz[i]` con `np.allclose`. ¿Qué filas difieren, en qué,
  y es el mismo PCA?
- **(b)** En CDAT 4001 la tabla se estandarizó con `StandardScaler`, no como en la lección 17. Repite esa cuenta:
  `Zs = StandardScaler().fit_transform(X)` y `pca2 = PCA().fit(Zs)`. Imprime `pca2.explained_variance_` y su suma,
  compara `pca2.explained_variance_ratio_` con `prop`, e imprime `(Zs / Z)[0]`.
- **(c)** Con `m = (especie == "Gentoo").to_numpy()`, calcula la media de la primera componente de los Gentoo en las dos
  cuentas, `pca2.transform(Zs)[m, 0].mean()` y `Yz[m, 0].mean()`, con `.round(4)`, y su razón. ¿Por qué difieren?

```python
# Completa cada linea marcada y quitale el comentario.
# for i in range(4):
#     print("fila", i, "igual a la de Vtz:", ____)
# print("fila 3:", pca.components_[3].round(3), "  v4:", Vtz[3].round(3))
# Zs = ____
# pca2 = ____
# print("explained_variance_:", ____, "  suma:", ____)
# print("explained_variance_ratio_:", pca2.explained_variance_ratio_.round(4),
#       "  igual a prop:", ____)
# print("Zs / Z, fila 0:", ____)
# m = (especie == "Gentoo").to_numpy()
# g_sk = ____
# g_z = ____
# print("Gentoo, media de y1:", g_sk.round(4), "contra", g_z.round(4),
#       "  razon:", ____)
# print("raiz de n/(n - 1):", np.sqrt(n / (n - 1)).round(4))
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
for i in range(4):
    print("fila", i, "igual a la de Vtz:", np.allclose(pca.components_[i], Vtz[i]))
print("fila 3:", pca.components_[3].round(3), "  v4:", Vtz[3].round(3))
Zs = StandardScaler().fit_transform(X)
pca2 = PCA().fit(Zs)
print("explained_variance_:", pca2.explained_variance_.round(4),
      "  suma:", pca2.explained_variance_.sum().round(4))
print("explained_variance_ratio_:", pca2.explained_variance_ratio_.round(4),
      "  igual a prop:", np.allclose(pca2.explained_variance_ratio_, prop))
print("Zs / Z, fila 0:", (Zs / Z)[0].round(4))
m = (especie == "Gentoo").to_numpy()
g_sk = pca2.transform(Zs)[m, 0].mean()
g_z = Yz[m, 0].mean()
print("Gentoo, media de y1:", g_sk.round(4), "contra", g_z.round(4),
      "  razon:", (g_sk / g_z).round(4))
print("raiz de n/(n - 1):", np.sqrt(n / (n - 1)).round(4))
~~~

~~~text
fila 0 igual a la de Vtz: True
fila 1 igual a la de Vtz: True
fila 2 igual a la de Vtz: True
fila 3 igual a la de Vtz: False
fila 3: [-0.146  0.168  0.784 -0.58 ]   v4: [ 0.146 -0.168 -0.784  0.58 ]
explained_variance_: [2.7618 0.7748 0.3663 0.1088]   suma: 4.0117
explained_variance_ratio_: [0.6884 0.1931 0.0913 0.0271]   igual a prop: True
Zs / Z, fila 0: [1.0015 1.0015 1.0015 1.0015]
Gentoo, media de y1: 2.0058 contra 2.0028   razon: 1.0015
raiz de n/(n - 1): 1.0015
~~~
</details>

**(a)** Solo difiere la fila `i = 3` (la cuarta): es la opuesta de $\mathbf{v}_4$,
$(-0.146, 0.168, 0.784, -0.58)$ contra $(0.146, -0.168, -0.784, 0.58)$. scikit-learn sigue otra regla de signos: en esta
salida, cada fila de `components_` tiene positiva su entrada de mayor valor absoluto (0.784 en la fila 3), mientras que
el curso pone positiva la primera. Una dirección y su opuesta generan la misma recta, y la componente cambia de signo con
ella: es el mismo PCA.

**(b)** Las varianzas de `pca2` suman 4.0117 y no 4, y cada una es un poco mayor que la de `lam`; las proporciones son
iguales a `prop`. La razón está en `Zs / Z`, 1.0015 en cada entrada: `StandardScaler` divide entre la desviación
estándar calculada con $n$, no con $n - 1$, así que $Z_s = \sqrt{n/(n - 1)}\,Z$, con $\sqrt{342/341} \approx 1.0015$.
Las varianzas quedan multiplicadas por $342/341$, y $4 \cdot 342/341 \approx 4.0117$. En las proporciones ese factor se
cancela.

**(c)** La media es 2.0058 con `StandardScaler` y 2.0028 con $Z$, y su razón es 1.0015, el mismo $\sqrt{342/341}$:
como $Z_s$ es $Z$ por ese número, cada componente de `pca2` es la de `pca` multiplicada por él, y el $n$ de
`StandardScaler` está en todas. Con dos decimales, CDAT 4001 imprimió 2.01 y la celda de componentes del Paso 2
imprime 2.00: las dos medias quedan a uno y otro lado de 2.005, y con cuatro decimales se ve el factor.
<!-- #endregion -->

## Tu turno

### Ejercicio 1: ¿Hace falta centrar?

Alguien afirma: "Basta dividir cada medida por su desviación estándar: la SVD de esa tabla, sin centrar, da las mismas
direcciones principales".

Ponlo a prueba con las cuatro medidas de los pingüinos:

- **(a)** Divide sin centrar, `W = X / X.std(axis=0, ddof=1)`. Calcula la SVD de `W`, su primera dirección con la regla
  de signos del curso, y la parte de $\sigma_1^2$ en $\|W\|_F^2$.
- **(b)** Calcula el coseno de esa dirección con la fila media de `W`, `W.mean(axis=0)`, y su ángulo con `Vtz[0]` en
  grados, con `np.degrees(np.arccos(...))` como en la lección 3.
- **(c)** Compara la componente de la profundidad del pico en las dos direcciones. ¿Es cierta la afirmación?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
W = X / X.std(axis=0, ddof=1)                      # sin centrar
Uw, sw, Vtw = np.linalg.svd(W, full_matrices=False)
w1 = Vtw[0] * np.sign(Vtw[0, 0])                   # regla del curso
fila_media = W.mean(axis=0)
print("primera direccion de W:", w1.round(3))
print("parte de sigma1**2 en ||W||_F**2:", (sw[0] ** 2 / np.sum(sw ** 2)).round(4))
print("coseno con la fila media:",
      (w1 @ fila_media / np.linalg.norm(fila_media)).round(4))
print("angulo con v1:", np.degrees(np.arccos(w1 @ Vtz[0])).round(1), "grados")
print("profundidad del pico: en w1", w1[1].round(3), "  en v1", Vtz[0, 1].round(3))
~~~

~~~text
primera direccion de W: [0.418 0.448 0.741 0.273]
parte de sigma1**2 en ||W||_F**2: 0.9928
coseno con la fila media: 1.0
angulo con v1: 54.0 grados
profundidad del pico: en w1 0.448   en v1 -0.4
~~~
</details>

La afirmación es falsa. Sin centrar, la primera dirección de $W$ es $(0.418, 0.448, 0.741, 0.273)$, y su coseno con la
fila media de $W$ es 1.0 a cuatro decimales: a esa precisión, es la dirección de la media. Forma 54.0 grados con
$\mathbf{v}_1$, y le da a la profundidad del pico el signo contrario: 0.448 contra -0.4. Su parte de $\|W\|_F^2$, el
99.3%, no mide cómo se dispersan los pingüinos: mide lo lejos que está la nube del origen, porque casi todo
$\|W\|_F^2$ es $n$ veces el cuadrado de la norma de la fila media. Para las direcciones principales hay que centrar.
<!-- #endregion -->

### Ejercicio 2: ¿La recta de $\mathbf{v}_1$ es la de regresión?

Alguien afirma: "Para la aleta y la masa estandarizadas, la recta de $\mathbf{v}_1$ es la recta de mínimos cuadrados de
la masa sobre la aleta".

Ponlo a prueba con `a = Z[:, 2]` (la aleta) y `b = Z[:, 3]` (la masa):

- **(a)** Calcula la pendiente de mínimos cuadrados de la masa sobre la aleta, `a @ b / (a @ a)`, como en la lección 20
  (sin término independiente: las dos columnas están centradas), y la pendiente de la recta de $\mathbf{v}_1$, con la
  SVD de `Z[:, 2:]`.
- **(b)** Para cada recta, con su pendiente `m`, calcula la suma de los cuadrados de las distancias verticales,
  `np.sum((b - m * a) ** 2)`, y la de las distancias perpendiculares: esa suma dividida entre `1 + m ** 2`. La recta
  de pendiente $m$ tiene dirección $(1, m)/\sqrt{1 + m^2}$ y vector unitario normal $(-m, 1)/\sqrt{1 + m^2}$, así que
  la distancia perpendicular de un punto $(a_j, b_j)$ es $|b_j - ma_j|/\sqrt{1 + m^2}$, la vertical entre
  $\sqrt{1 + m^2}$, como en la [sección 3 de la página de conceptos](l29_concept_pca_svd.qmd#c3-recta).
- **(c)** ¿Es cierta la afirmación?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
a, b = Z[:, 2], Z[:, 3]                            # aleta y masa
m_mc = a @ b / (a @ a)                             # minimos cuadrados (L20)
_, _, Vt2 = np.linalg.svd(Z[:, 2:], full_matrices=False)
v1 = Vt2[0] * np.sign(Vt2[0, 0])
m_v = v1[1] / v1[0]
print("pendientes: minimos cuadrados", m_mc.round(4), "  v1", m_v.round(4))
for nombre, m in [("minimos cuadrados", m_mc), ("recta de v1", m_v)]:
    vert = np.sum((b - m * a) ** 2)
    perp = vert / (1 + m ** 2)
    print(f"{nombre:17s}  vertical {vert:.2f}   perpendicular {perp:.2f}")
~~~

~~~text
pendientes: minimos cuadrados 0.8712   v1 1.0
minimos cuadrados  vertical 82.18   perpendicular 46.72
recta de v1        vertical 87.84   perpendicular 43.92
~~~
</details>

La afirmación es falsa: las pendientes son 0.8712 y 1.0. Cada recta es la mejor en su propia medida: en distancias
verticales, la de mínimos cuadrados deja 82.18 contra 87.84; en distancias perpendiculares, la de $\mathbf{v}_1$ deja
43.92 contra 46.72. Con dos medidas estandarizadas, la pendiente de mínimos cuadrados es la correlación $r$, aquí 0.8712,
y la de $\mathbf{v}_1$ es 1, como dice la [sección 3 de la página de conceptos](l29_concept_pca_svd.qmd#c3-recta) para
$0 < r < 1$.
<!-- #endregion -->

## Resumen

- El PCA de una tabla $X$ es la SVD de la tabla centrada, $X_c = X - \mathbf{1}\bar{\mathbf{x}}^T = U\Sigma V^T$: las
  filas de `Vt` son las direcciones principales $\mathbf{v}_i$, con la primera componente positiva; las varianzas son
  $\lambda_i = \sigma_i^2/(n - 1)$, las proporciones $\sigma_i^2/\|X_c\|_F^2$, y las componentes principales,
  $Y = X_cV = U\Sigma$, salen, en el Paso 1, de `Tc @ Vt.T`.
- `np.linalg.eigh` de $C$ da las mismas varianzas y direcciones, pero en orden creciente y con los signos que salen.
- Una observación nueva se centra con la media de la tabla. Su reconstrucción con $k$ componentes es la media más sus
  $k$ primeras componentes por las $\mathbf{v}_i$, y su distancia al subespacio de
  $\mathbf{v}_1, \ldots, \mathbf{v}_k$ trasladado a la media sale de las componentes que quedan fuera.
- En los 342 pingüinos estandarizados, dos componentes conservan el 88.2% de la varianza y tres, el 97.3%. El plano de
  $\mathbf{v}_1$, $\mathbf{v}_2$ conserva más que el de la lección 18, aunque un pingüino puede quedar más lejos de él.
- scikit-learn da el mismo PCA, con otra regla de signos. Con `StandardScaler`, que divide entre $n$, sus varianzas
  quedan multiplicadas por $342/341$ y sus componentes por $\sqrt{342/341}$; las proporciones no cambian.
- Sin centrar, la primera dirección apunta hacia la media, no hacia donde más se dispersan los datos. Y la recta de
  $\mathbf{v}_1$ no es la de mínimos cuadrados: una minimiza las distancias perpendiculares y la otra las verticales.
- Esta es la última lección del curso. Los cursos que siguen en el programa usan el PCA y los mínimos cuadrados, y los
  dos salen de una sola descomposición, $A = U\Sigma V^T$.
