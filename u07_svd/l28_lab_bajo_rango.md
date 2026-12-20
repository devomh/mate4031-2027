---
title: "Lab: Aproximación de bajo rango: Eckart-Young, una foto y recomendaciones"
unit: "VII"
lesson: 28
type: lab
tags: [aproximación de bajo rango, SVD truncada, norma de Frobenius, Eckart-Young, imágenes, MovieLens, numpy]
difficulty: intermediate
duration: "60 mins"
---

# Lab: Aproximación de bajo rango: Eckart-Young, una foto y recomendaciones

**Meta:** calcular con NumPy la SVD truncada $A_k$ y sus dos errores; aproximar una foto en gris con pocos términos y
elegir $k$ para un error relativo pedido; ver qué hace la SVD truncada con una tabla de calificaciones en la que 0 quiere
decir "sin calificar"; y juzgar afirmaciones sobre el teorema de Eckart-Young con los datos. Acompaña a la página de
conceptos [Aproximación de bajo rango: Eckart-Young, una foto y recomendaciones](l28_concept_bajo_rango.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u07_svd/l28_lab_bajo_rango.ipynb)

## Preparación

Colab ya tiene todo lo que usa este laboratorio: no hay nada que instalar.

La celda carga dos conjuntos de datos. El primero es la foto `china.jpg`, que viene con scikit-learn, así que no hay nada
que descargar. Foto: danielbuechele (Flickr), licencia [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/),
incluida en scikit-learn. La foto trae tres canales de color; `gris`, el promedio de los tres, es la matriz $F$ de la
foto en gris. El segundo es la tabla de calificaciones de MovieLens de la lección 3 (GroupLens, ml-latest-small; Harper
y Konstan, 2015): una fila por usuario, una columna por película y 0 donde el usuario no calificó la película. Es la
matriz $R$, y `vista` marca sus celdas calificadas.

Los números de la foto salen de cómo Pillow decodifica el JPEG (la versión 11.3.0, aquí y en Colab) y de la SVD que
calcula LAPACK; las celdas imprimen 4 decimales, y cada lectura habla de lo que dio esta corrida.

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_sample_image

foto = load_sample_image("china.jpg")      # foto de danielbuechele, CC BY 2.0
gris = foto.mean(axis=2)                   # gris: el promedio de los tres canales
RUTA = Path("../u01_vectores/data/movielens_top20.csv")
URL = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u01_vectores/data/movielens_top20.csv"
calificaciones = pd.read_csv(RUTA if RUTA.exists() else URL, index_col=0)
R = calificaciones.to_numpy(dtype=float)  # 0 = sin calificar
vista = R > 0
print("foto:", foto.shape, foto.dtype, "  gris:", gris.shape,
      "  de", gris.min(), "a", gris.max())
print("calificaciones:", R.shape, "  calificadas:", vista.sum(), "de", R.size)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
foto: (427, 640, 3) uint8   gris: (427, 640)   de 0.0 a 255.0
calificaciones: (413, 20)   calificadas: 4348 de 8260
~~~
</details>

La foto es un arreglo de $427 \times 640 \times 3$ enteros de 0 a 255 (`uint8`), un número por píxel y por canal. En
gris, $F$ es una matriz de $427 \times 640$ cuyas entradas van de 0.0 (negro) a 255.0 (blanco). La tabla $R$ tiene 413
usuarios y 20 películas: 4348 de sus 8260 celdas tienen una calificación, el 52.6%; las demás tienen un 0 que quiere decir
"sin calificar".
<!-- #endregion -->

## Paso 1: la SVD truncada de A

Antes de la foto, la matriz $A$ de $4 \times 3$ de
[la sección 1 de la página de conceptos](l28_concept_bajo_rango.qmd#c1-capas), con valores singulares 24, 6 y 3. Con
`full_matrices=False`, `np.linalg.svd` devuelve `U` de $4 \times 3$, `s` con los tres valores singulares y `Vt` de
$3 \times 3$. La función `aprox` arma $A_k = U_k\Sigma_kV_k^T$: `U[:, :k] * s[:k]` multiplica la columna $i$ de $U_k$ por
$\sigma_i$ (*broadcasting*: `s[:k]` se aplica a cada fila de `U[:, :k]`), y `@ Vt[:k]` multiplica el resultado por
$V_k^T$. Para $k = 1$ y $k = 2$, la celda imprime $3A_k$ y mide el error de tres maneras: $\|A - A_k\|_F$ con
`np.linalg.norm`, $\sqrt{\sigma_{k+1}^2 + \cdots + \sigma_r^2}$ con los valores singulares, y $\sigma_1(A - A_k)$, el
mayor estiramiento de $A - A_k$.

```python
A = np.array([[-4.0, 0.0, 2.0],
              [4.0, 8.0, 2.0],
              [4.0, 10.0, 12.0],
              [6.0, 10.0, 11.0]])
U, s, Vt = np.linalg.svd(A, full_matrices=False)
print("s:", s.round(4), "  norma de Frobenius:", np.linalg.norm(A).round(4))

def aprox(U, s, Vt, k):
    """La SVD truncada: la suma de los k primeros terminos."""
    return U[:, :k] * s[:k] @ Vt[:k]

for k in [1, 2]:
    Ak = aprox(U, s, Vt, k)
    print("k =", k, "  3 A_k:")
    print((3 * Ak).round(4) + 0.0)
    print("  error:", np.linalg.norm(A - Ak).round(4),
          "  con los s:", np.sqrt(np.sum(s[k:] ** 2)).round(4),
          "  mayor estiramiento:",
          np.linalg.svd(A - Ak, compute_uv=False)[0].round(4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
s: [24.  6.  3.]   norma de Frobenius: 24.9199
k = 1   3 A_k:
[[ 0.  0.  0.]
 [ 8. 16. 16.]
 [16. 32. 32.]
 [16. 32. 32.]]
  error: 6.7082   con los s: 6.7082   mayor estiramiento: 6.0
k = 2   3 A_k:
[[-8. -4.  8.]
 [16. 20.  8.]
 [12. 30. 36.]
 [16. 32. 32.]]
  error: 3.0   con los s: 3.0   mayor estiramiento: 3.0
~~~
</details>

$3A_1$ y $3A_2$ son las matrices de enteros que la sección 1 calculó a mano. La norma de Frobenius de $A$, 24.9199, es
$\sqrt{24^2 + 6^2 + 3^2} = \sqrt{621}$. Para $k = 1$, el error en norma de Frobenius es
$\sqrt{6^2 + 3^2} = \sqrt{45} \approx 6.7082$, el mismo que dan los valores singulares, y el mayor estiramiento de
$A - A_1$ es $\sigma_2 = 6$: las dos medidas del error dan números distintos. Para $k = 2$ queda fuera un solo valor
singular, $\sigma_3 = 3$, y las dos medidas dan 3.
<!-- #endregion -->

Ahora tú. Completa la celda y quita los comentarios:

- **(a)** Comprueba que $A_2 = U_2U_2^TA$ con `np.allclose`.
- **(b)** Calcula el rango de $A_k$ para $k = 1, 2, 3$ con `np.linalg.matrix_rank`.
- **(c)** Calcula la SVD de $A^T$ como `U2, s2, Vt2 = np.linalg.svd(A.T, full_matrices=False)`: imprime `s2` y comprueba
  que $(A^T)_2 = (A_2)^T$.

¿Por qué los rangos de (b) son esos?

```python
# Completa cada linea marcada y quitale el comentario.
# print("(a) U2 U2^T A = A_2:",
#       np.allclose(____ @ A, aprox(U, s, Vt, 2)))
# for k in [1, 2, 3]:
#     print("(b) k =", k, "  rango de A_k:",
#           np.linalg.matrix_rank(____))
# U2, s2, Vt2 = ____
# print("(c) s de A^T:", s2.round(4), "  (A^T)_2 = (A_2)^T:",
#       np.allclose(aprox(U2, s2, Vt2, 2), ____))
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
print("(a) U2 U2^T A = A_2:",
      np.allclose(U[:, :2] @ U[:, :2].T @ A, aprox(U, s, Vt, 2)))
for k in [1, 2, 3]:
    print("(b) k =", k, "  rango de A_k:",
          np.linalg.matrix_rank(aprox(U, s, Vt, k)))
U2, s2, Vt2 = np.linalg.svd(A.T, full_matrices=False)
print("(c) s de A^T:", s2.round(4), "  (A^T)_2 = (A_2)^T:",
      np.allclose(aprox(U2, s2, Vt2, 2), aprox(U, s, Vt, 2).T))
~~~

~~~text
(a) U2 U2^T A = A_2: True
(b) k = 1   rango de A_k: 1
(b) k = 2   rango de A_k: 2
(b) k = 3   rango de A_k: 3
(c) s de A^T: [24.  6.  3.]   (A^T)_2 = (A_2)^T: True
~~~
</details>

**(a)** `True`: cada columna de $A_2$ es la proyección de la columna de $A$ sobre $\operatorname{Gen}\{\mathbf{u}_1,
\mathbf{u}_2\}$, y $U_2U_2^T$ es la matriz de esa proyección.

**(b)** 1, 2 y 3. El rango de $A_k$ es $\min(k, r)$, y aquí $r = 3$: $\sigma_k > 0$ para cada uno de los tres $k$, así
que cada término agrega una dimensión al espacio columna.

**(c)** $A^T$ es de $3 \times 4$, así que tiene cuatro valores singulares, uno por columna (lección 26): 24, 6, 3 y 0.
`s2` trae los $\min(3, 4) = 3$ primeros, los mismos tres de $A$, y `np.allclose` da `True`. Si $A = U\Sigma V^T$, entonces $A^T = V\Sigma U^T$:
la SVD de $A^T$ intercambia los papeles de los $\mathbf{u}_i$ y los $\mathbf{v}_i$, así que sus $k$ primeros términos
son los de $A_k$ transpuestos.
<!-- #endregion -->

## Paso 2: la foto en gris

La foto en gris $F$ es de $427 \times 640$, así que su rango no pasa de 427: de sus valores singulares solo los
$\min(427, 640) = 427$ primeros pueden ser positivos, y son los que devuelve `np.linalg.svd` con `full_matrices=False`;
los demás son 0. La celda calcula su SVD y, para $k$ = 1, 5, 20 y 50, tres números de $F_k$: el error relativo $\|F - F_k\|_F / \|F\|_F$; la fracción de
$\|F\|_F^2$ que conserva $F_k$, $(\sigma_1^2 + \cdots + \sigma_k^2)/\|F\|_F^2$; y los números que guarda $F_k$,
$k(m + n + 1)$, como parte de los $mn = 273280$ de la foto.

```python
Ug, sg, Vtg = np.linalg.svd(gris, full_matrices=False)
m, n = gris.shape
norma = np.linalg.norm(gris)
print("valores singulares:", len(sg), "  s1, s2:", sg[:2].round(1),
      "  el menor:", sg[-1].round(4))
for k in [1, 5, 20, 50]:
    error = np.linalg.norm(gris - aprox(Ug, sg, Vtg, k)) / norma
    fraccion = np.sum(sg[:k] ** 2) / norma ** 2
    numeros = k * (m + n + 1) / (m * n)
    print(f"k = {k:2d}   error relativo {error:.4f}   "
          f"fraccion de ||F||^2 {fraccion:.4f}   numeros {numeros:.1%}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
valores singulares: 427   s1, s2: [83442.2 15393.3]   el menor: 3.0537
k =  1   error relativo 0.2917   fraccion de ||F||^2 0.9149   numeros 0.4%
k =  5   error relativo 0.1841   fraccion de ||F||^2 0.9661   numeros 2.0%
k = 20   error relativo 0.1364   fraccion de ||F||^2 0.9814   numeros 7.8%
k = 50   error relativo 0.1028   fraccion de ||F||^2 0.9894   numeros 19.5%
~~~
</details>

El primer valor singular, 83442.2, es más de cinco veces el segundo, 15393.3, y el menor de los 427, 3.0537, no es 0:
$F$ tiene rango 427. Un solo término ya conserva 0.9149 de $\|F\|_F^2$, pero su error relativo es 0.2917. Los dos números están
ligados: como $\|F - F_k\|_F^2 = \sigma_{k+1}^2 + \cdots + \sigma_{427}^2$, el cuadrado del error relativo es lo que le
falta a la fracción para llegar a 1. Por eso una fracción cercana a 1 deja un error relativo mucho mayor que lo que le
falta: a 0.9894 le falta 0.0106, y el error relativo de $F_{50}$ es 0.1028. Con $k = 50$, $F_{50}$ guarda el 19.5% de los
números de la foto.
<!-- #endregion -->

El teorema de Eckart-Young dice que, entre todas las matrices de rango a lo más $k$, ninguna está más cerca de $F$ en
norma de Frobenius que $F_k$. La celda pone $F_{20}$ junto a otras dos matrices de rango 20, cada una la proyección de
las columnas de $F$ sobre un subespacio de $\mathbb{R}^{427}$ de dimensión 20: el generado por 20 direcciones al azar
(las columnas ortonormales de `Qa`, de la factorización QR de una matriz normal aleatoria), y el generado por 20
columnas de la propia foto, igualmente espaciadas (`Qc`). Con columnas ortonormales en $Q$, `Q @ (Q.T @ gris)` proyecta
cada columna de $F$ sobre $\operatorname{Col} Q$.

```python
k = 20
F20 = aprox(Ug, sg, Vtg, k)
rng = np.random.default_rng(28)
Qa, _ = np.linalg.qr(rng.standard_normal((m, k)))   # 20 direcciones al azar
cols = np.linspace(0, n - 1, k).astype(int)         # 20 columnas de la foto
Qc, _ = np.linalg.qr(gris[:, cols])
for nombre, B in [("F_20", F20), ("al azar", Qa @ (Qa.T @ gris)),
                  ("20 columnas", Qc @ (Qc.T @ gris))]:
    print(f"{nombre:11s}  rango {np.linalg.matrix_rank(B)}   error relativo",
          (np.linalg.norm(gris - B) / norma).round(4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
F_20         rango 20   error relativo 0.1364
al azar      rango 20   error relativo 0.9849
20 columnas  rango 20   error relativo 0.1738
~~~
</details>

Las tres matrices tienen rango 20, y ninguna de las otras dos le gana a $F_{20}$, como asegura el teorema. Las 20
direcciones al azar casi no capturan nada de la foto: su error relativo, 0.9849, está cerca de 1, el de la matriz cero.
Las 20 columnas de la propia foto quedan mucho mejor, 0.1738, pero por encima de 0.1364.
<!-- #endregion -->

Ahora tú. Completa la celda y quita los comentarios:

- **(a)** Busca el menor $k$ con error relativo a lo más 0.1, usando solo `sg`: el error relativo de $F_k$ es
  $\sqrt{\sigma_{k+1}^2 + \cdots + \sigma_{427}^2}\,/\,\|F\|_F$, que es `np.sqrt(np.sum(sg[k:] ** 2)) / norma`, así que
  no hace falta armar $F_k$. Calcula con un `for` los errores de todos los $k$, de 1 a 427, en un arreglo `errores`;
  `np.argmax(errores <= 0.1)` da la posición del primer error que cumple, y $k$ es esa posición más 1. Imprime $k$ y
  su error, y el error con $k - 1$.
- **(b)** Dibuja ese $F_k$ junto a la foto: `fig, ejes = plt.subplots(1, 2)`, cada imagen con `imshow(..., cmap="gray",
  vmin=0, vmax=255)`, sin marcas en los ejes pero con su marco, para que las zonas blancas no se confundan con la página
  (`set_xticks([])` y `set_yticks([])`). Título de la foto: `"foto: danielbuechele, CC BY 2.0"`; el de $F_k$ dice su $k$.
- **(c)** Imprime los números que guarda $F_k$ como parte de los $mn$ de la foto.

```python
# Completa cada linea marcada y quitale el comentario.
# errores = np.array([____ for k in range(1, len(sg) + 1)])
# k = np.argmax(____) + 1                           # el primer k que cumple
# print(f"k = {k}   error relativo {errores[k - 1]:.4f}")
# print(f"k = {k - 1}   error relativo {errores[k - 2]:.4f}")
# print(f"numeros: {____:.1%}")
# fig, ejes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
# ejes[0].imshow(gris, cmap="gray", vmin=0, vmax=255)
# ejes[0].set_title("foto: danielbuechele, CC BY 2.0")
# ejes[1].imshow(____, cmap="gray", vmin=0, vmax=255)
# ejes[1].set_title(f"aproximacion de rango {k}")
# for eje in ejes:
#     eje.set_xticks([])
#     eje.set_yticks([])
# plt.show()
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
errores = np.array([np.sqrt(np.sum(sg[k:] ** 2)) / norma
                    for k in range(1, len(sg) + 1)])
k = np.argmax(errores <= 0.1) + 1                 # el primer k que cumple
print(f"k = {k}   error relativo {errores[k - 1]:.4f}")
print(f"k = {k - 1}   error relativo {errores[k - 2]:.4f}")
print(f"numeros: {k * (m + n + 1) / (m * n):.1%}")
fig, ejes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
ejes[0].imshow(gris, cmap="gray", vmin=0, vmax=255)
ejes[0].set_title("foto: danielbuechele, CC BY 2.0")
ejes[1].imshow(aprox(Ug, sg, Vtg, k), cmap="gray", vmin=0, vmax=255)
ejes[1].set_title(f"aproximacion de rango {k}")
for eje in ejes:
    eje.set_xticks([])
    eje.set_yticks([])
plt.show()
~~~

~~~text
k = 54   error relativo 0.0998
k = 53   error relativo 0.1005
numeros: 21.1%
~~~
</details>

$k = 54$ es el menor: su error relativo, 0.0998, queda por debajo de 0.1, y con $k = 53$ el error, 0.1005, queda justo
por encima. $F_{54}$ guarda $54 \cdot (427 + 640 + 1) = 57672$ números, el 21.1% de los 273280 de la foto. En tu figura,
las dos imágenes usan la misma escala de grises, de 0 a 255, así que lo que distinga una de otra es $F - F_{54}$ y no la
escala.
<!-- #endregion -->

## Paso 3: las calificaciones con ceros

En la tabla $R$, un 0 quiere decir "sin calificar", pero la SVD truncada no lo sabe: $R_k$ aproxima la tabla tal como
está escrita, con sus ceros. La celda calcula los valores singulares de $R$, la fracción de $\|R\|_F^2$ que conservan
$R_1$ y $R_2$, la media de las calificaciones y, para varios $k$, la media de $R_k$ en las celdas calificadas y en las
vacías.

```python
Ur, sr, Vtr = np.linalg.svd(R, full_matrices=False)
print("s:", sr[:3].round(2), "...", sr[-1].round(2), "  fraccion, k = 1, 2:",
      (np.cumsum(sr[:2] ** 2) / np.sum(sr ** 2)).round(4))
print("media de las calificadas:", R[vista].mean().round(3))
for k in [1, 2, 5, 10, 20]:
    Rk = aprox(Ur, sr, Vtr, k)
    print(f"k = {k:2d}   media de R_k: calificadas {Rk[vista].mean():.3f}"
          f"   vacias {Rk[~vista].mean().round(3) + 0.0:.3f}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
s: [216.46  73.37  63.87] ... 20.58   fraccion, k = 1, 2: [0.6134 0.6838]
media de las calificadas: 4.092
k =  1   media de R_k: calificadas 2.581   vacias 1.698
k =  2   media de R_k: calificadas 2.866   vacias 1.378
k =  5   media de R_k: calificadas 3.281   vacias 0.916
k = 10   media de R_k: calificadas 3.663   vacias 0.480
k = 20   media de R_k: calificadas 4.092   vacias 0.000
~~~
</details>

El primer valor singular, 216.46, domina: $R_1$ conserva 0.6134 de $\|R\|_F^2$ y $R_2$, 0.6838. Al crecer $k$, $R_k$ se
acerca a $R$: en las celdas calificadas su media sube de 2.581 hacia 4.092, la media de las calificaciones, y en las
vacías baja de 1.698 hasta 0.000. Con $k = 20 = \min(413, 20)$ están todos los términos, y $R_{20}$ es la propia $R$.
Lo que $R_k$ pone en una celda vacía no es una calificación predicha: es la aproximación del 0 escrito ahí, y en
promedio, en esta tabla y en estos $k$, se acerca a ese 0.
<!-- #endregion -->

Ahora tú. La primera fila de la tabla es la del usuario con `userId` 1 (`calificaciones.index[0]`), que dejó cuatro
películas sin calificar. Completa la celda y quita los comentarios:

- **(a)** Imprime sus títulos, `calificaciones.columns[~vista[0]]`.
- **(b)** Imprime lo que les dan $R_2$, $R_5$ y $R_{10}$, `aprox(Ur, sr, Vtr, k)[0][~vista[0]]`, con dos decimales.
- **(c)** Imprime la calificación media de cada una de esas películas: las medias de todas son
  `R.sum(axis=0) / vista.sum(axis=0)`.
- **(d)** ¿Alguno de los valores de (b) llega a la media de su película? ¿Qué película baja más de $R_2$ a $R_{10}$, y
  cuánto?

```python
# Completa cada linea marcada y quitale el comentario.
# print("sin calificar:")
# for titulo in ____:
#     print("  ", titulo)
# for k in [2, 5, 10]:
#     print(f"R_{k}:", ____.round(2))
# medias = ____
# print("medias:", medias[~vista[0]].round(2))
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
print("sin calificar:")
for titulo in calificaciones.columns[~vista[0]]:
    print("  ", titulo)
for k in [2, 5, 10]:
    print(f"R_{k}:", aprox(Ur, sr, Vtr, k)[0][~vista[0]].round(2))
medias = R.sum(axis=0) / vista.sum(axis=0)
print("medias:", medias[~vista[0]].round(2))
caida = aprox(Ur, sr, Vtr, 2)[0][~vista[0]] - aprox(Ur, sr, Vtr, 10)[0][~vista[0]]
print("caida de R_2 a R_10:", caida.round(2))
~~~

~~~text
sin calificar:
   Shawshank Redemption, The (1994)
   Terminator 2: Judgment Day (1991)
   Apollo 13 (1995)
   Lord of the Rings: The Fellowship of the Ring, The (2001)
R_2: [3.84 3.08 1.5  3.83]
R_5: [3.3  3.38 1.35 3.04]
R_10: [0.35 2.91 1.23 2.34]
medias: [4.42 3.96 3.81 4.15]
caida de R_2 a R_10: [3.49 0.17 0.27 1.49]
~~~
</details>

**(d)** Ninguno: cada uno de los doce valores queda por debajo de la media de su película. Las cuatro bajan de $R_2$ a
$R_{10}$, en 3.49, 0.17, 0.27 y 1.49, aunque no siempre de un paso al siguiente: *Terminator 2* sube de 3.08 con $R_2$ a
3.38 con $R_5$ antes de bajar a 2.91. La que más baja es *Shawshank Redemption, The*, en 3.49, de 3.84 a 0.35, aunque
es la de media más alta de las cuatro, 4.42; la siguiente es *Lord of the Rings: The Fellowship of the Ring, The*, en
1.49. En esta tabla, $R_{10}$ acerca las celdas vacías del primer usuario al 0 escrito en ellas, no a lo que ese usuario
pensaría de las películas.
<!-- #endregion -->

## Tu turno

### Ejercicio 1: ¿Recomendar con la SVD de la tabla con ceros?

Alguien afirma: "Por Eckart-Young, la SVD truncada de rango 2 es la mejor aproximación de la tabla; por eso es la mejor
manera de predecir las calificaciones que faltan."

Para ponerlo a prueba, la celda siguiente esconde 500 calificaciones elegidas al azar: `fo` y `co` son sus filas y
columnas, `reales` sus valores, y `E` es la tabla con un 0 en su lugar. Luego toma $E_2$, la SVD truncada de rango 2 de
`E`, y mide su *error típico* en esas 500 celdas: la raíz de la media de los cuadrados de las diferencias entre lo que
da $E_2$ y la calificación escondida, como el *residuo típico* de la lección 20.

```python
rng = np.random.default_rng(28)
filas, columnas = np.nonzero(vista)
elegidas = rng.choice(len(filas), size=500, replace=False)
fo, co = filas[elegidas], columnas[elegidas]       # 500 calificaciones
reales = R[fo, co]
E = R.copy()
E[fo, co] = 0                                      # la tabla sin ellas
Ue, se, Ve = np.linalg.svd(E, full_matrices=False)
pred = aprox(Ue, se, Ve, 2)[fo, co]
print("escondidas:", len(reales), "  media:", reales.mean().round(3))
print("rango 2 con ceros, error tipico:",
      (np.linalg.norm(pred - reales) / np.sqrt(len(reales))).round(4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
escondidas: 500   media: 4.135
rango 2 con ceros, error tipico: 2.3408
~~~
</details>

Las 500 calificaciones escondidas tienen media 4.135, y $E_2$, calculada con ceros en su lugar, se equivoca en ellas con
un error típico de 2.3408 estrellas.
<!-- #endregion -->

Compara $E_2$ con dos maneras más sencillas de llenar esas celdas, con `E` y no con `R`:

- **(a)** La calificación media de cada película en `E`, contando solo las celdas calificadas:
  `media = E.sum(axis=0) / (E > 0).sum(axis=0)`. Su error típico en las 500 celdas usa `media[co]`.
- **(b)** La tabla con cada celda vacía llena con la media de su película, `np.where(E > 0, E, media)`; su SVD truncada
  de rango 2 y la de rango 5, y el error típico de cada una en las 500 celdas.
- **(c)** ¿Es cierta la afirmación? ¿Qué dice el teorema de Eckart-Young, y de qué tabla habla?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
media = E.sum(axis=0) / (E > 0).sum(axis=0)
print("medias de las peliculas, error tipico:",
      (np.linalg.norm(media[co] - reales) / np.sqrt(len(reales))).round(4))
llena = np.where(E > 0, E, media)
Ul, sl, Vtl = np.linalg.svd(llena, full_matrices=False)
for k in [2, 5]:
    pred_k = aprox(Ul, sl, Vtl, k)[fo, co]
    print(f"llena con las medias, rango {k}, error tipico:",
          (np.linalg.norm(pred_k - reales) / np.sqrt(len(reales))).round(4))
~~~

~~~text
medias de las peliculas, error tipico: 0.8722
llena con las medias, rango 2, error tipico: 0.8075
llena con las medias, rango 5, error tipico: 0.8451
~~~
</details>

**(c)** Falsa. El teorema habla de la tabla tal como está escrita, ceros incluidos: entre las matrices de rango a lo
más 2, $E_2$ es la más cercana a `E`, con un 0 en cada celda vacía. No dice nada de las calificaciones que esos ceros
esconden. Aquí, el error típico de $E_2$, 2.3408, es más del doble del de las medias de las películas, 0.8722. Con las
celdas vacías llenas con esas medias, el rango 2 da 0.8075, el mejor de los cuatro, y el rango 5 da 0.8451, peor que el
rango 2: más términos no fueron mejores.
<!-- #endregion -->

### Ejercicio 2: tres afirmaciones sobre la foto

Comprueba cada afirmación con NumPy, usando `gris`, `aprox`, `F20` y `Qc` de los pasos anteriores, y da la razón.

- **(1)** "Si se duplica $k$, el error relativo se reduce a la mitad." Calcula el error relativo de $F_k$ para
  $k$ = 10, 20, 50 y 100.
- **(2)** "$F_{20}$ es una foto en gris: sus entradas quedan entre 0 y 255." Imprime `F20.min().round(1)` y
  `F20.max().round(1)`.
- **(3)** "Como $F_{20}$ es la más cercana de rango 20, cada columna de $F_{20}$ es la más cercana posible a esa columna
  de la foto." Con `B = Qc @ (Qc.T @ gris)`, la proyección sobre las 20 columnas del Paso 2, imprime con `.round(2)` el
  largo de la columna 0 de la foto, su error con `F20` y su error con `B`. Luego cuenta en cuántas columnas `B` queda más
  cerca que `F20`: `np.linalg.norm(gris - B, axis=0)` da el error de cada columna.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
for k in [10, 20, 50, 100]:
    error = np.linalg.norm(gris - aprox(Ug, sg, Vtg, k)) / norma
    print(f"k = {k:3d}   error relativo {error:.4f}")
print("F_20: de", F20.min().round(1), "a", F20.max().round(1))
B = Qc @ (Qc.T @ gris)
print("columna 0: largo", np.linalg.norm(gris[:, 0]).round(2),
      "  error con F_20", np.linalg.norm(gris[:, 0] - F20[:, 0]).round(2),
      "  con B", np.linalg.norm(gris[:, 0] - B[:, 0]).round(2))
mas_cerca = np.linalg.norm(gris - B, axis=0) < np.linalg.norm(gris - F20, axis=0)
print("columnas mas cerca con B:", mas_cerca.sum(), "de", n)
~~~

~~~text
k =  10   error relativo 0.1602
k =  20   error relativo 0.1364
k =  50   error relativo 0.1028
k = 100   error relativo 0.0736
F_20: de -28.6 a 299.9
columna 0: largo 2976.65   error con F_20 500.57   con B 0.0
columnas mas cerca con B: 42 de 640
~~~
</details>

Las tres son falsas.

**(1)** El error baja mucho más despacio. De $k = 10$ a $k = 20$ pasa de 0.1602 a 0.1364, no a la mitad, 0.0801; y de
$k = 50$ a $k = 100$, de 0.1028 a 0.0736, no a 0.0514. Cada término nuevo quita un $\sigma_i^2$ más pequeño que los
anteriores, y en esta foto los valores singulares que siguen a los primeros bajan despacio.

**(2)** Las entradas de $F_{20}$ van de -28.6 a 299.9. $F_{20}$ es una suma de términos $\sigma_i\mathbf{u}_i\mathbf{v}_i^T$
con entradas de los dos signos, y nada la obliga a quedar entre 0 y 255; con `vmin=0` y `vmax=255`, `imshow` pinta esas
entradas como negro o blanco.

**(3)** El teorema acota la suma de los errores al cuadrado de todas las columnas, no el de cada una. La columna 0 es
una de las 20 columnas que generan `Qc`, así que su proyección es ella misma: con `B` su error es 0, contra 500.57 con
$F_{20}$, para una columna de largo 2976.65. En 42 de las 640 columnas `B` queda más cerca que $F_{20}$, pero su error
relativo es mayor, 0.1738 contra 0.1364
([la sección 3 de la página de conceptos](l28_concept_bajo_rango.qmd#c3-control)).
<!-- #endregion -->

## Resumen

- La SVD truncada $A_k = \sigma_1\mathbf{u}_1\mathbf{v}_1^T + \cdots + \sigma_k\mathbf{u}_k\mathbf{v}_k^T = U_k\Sigma_kV_k^T$
  se arma con `U[:, :k] * s[:k] @ Vt[:k]`, a partir de `np.linalg.svd(A, full_matrices=False)`, y es igual a
  $U_kU_k^TA$.
- Sus dos errores salen de los valores singulares: $\|A - A_k\|_F = \sqrt{\sigma_{k+1}^2 + \cdots + \sigma_r^2}$ y
  $\sigma_1(A - A_k) = \sigma_{k+1}$. El error relativo divide el primero entre $\|A\|_F$, que da `np.linalg.norm(A)`.
- En la foto, el menor $k$ con error relativo a lo más 0.1 fue 54, con el 21.1% de los números. Una fracción de
  $\|F\|_F^2$ cercana a 1 deja un error relativo mayor: este es la raíz cuadrada de lo que le falta.
- El teorema de Eckart-Young compara $A_k$ con toda matriz de rango a lo más $k$, y mide la distancia a toda la matriz:
  otras matrices de rango 20 quedaron más lejos de la foto, aunque una de ellas quedó más cerca en 42 columnas.
- En una tabla con ceros que quieren decir "sin calificar", $R_k$ aproxima esos ceros. Para predecir lo que falta, el
  teorema responde otra pregunta: aquí, las medias de las películas se equivocaron menos que $E_2$.
- Lo que sigue: la lección 29, PCA, que aplica la SVD a datos centrados.
