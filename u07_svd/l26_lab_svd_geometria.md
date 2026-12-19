---
title: "Lab: La descomposición en valores singulares: girar, estirar, girar"
unit: "VII"
lesson: 26
type: lab
tags: [descomposición en valores singulares, valores singulares, vectores singulares, número de condición, geometría, punto flotante, pingüinos, casas de Ames, numpy]
difficulty: intermediate
duration: "60 mins"
---

# Lab: La descomposición en valores singulares: girar, estirar, girar

**Meta:** calcular la descomposición en valores singulares (SVD, por sus siglas en inglés) con `np.linalg.svd` y
comprobarla; leer en ella los semiejes de la elipse en que una matriz convierte la circunferencia unitaria; recuperar
con la SVD de los pingüinos estandarizados los valores propios de la lección 25; y ver por qué los valores singulares no
se calculan a través de $A^TA$. Acompaña a la página de conceptos
[La descomposición en valores singulares: girar, estirar, girar](l26_concept_svd_geometria.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u07_svd/l26_lab_svd_geometria.ipynb)

## Preparación

Colab ya tiene todo lo que usa este laboratorio: no hay nada que instalar.

La celda carga dos conjuntos de datos que ya conoces. Los pingüinos de la lección 17: los 342 con las cuatro medidas
completas, estandarizados, en la matriz $Z$. Y los años de construcción de las 2001 casas de Ames, en `anio`, con los que
la lección 21 armó sus polinomios. También copia la función `plot_transform` de la lección 13, que dibuja lo que una
matriz de $2 \times 2$ hace con el cuadrado y la circunferencia unitarios.

Los signos que da NumPy, el orden en que `eig` devuelve los valores propios, las últimas cifras y lo que `eigvalsh` da
para los valores propios más pequeños de $X^TX$ pueden salir distintos en Colab. Por eso cada lectura habla de lo que
dio esta corrida.

```python
from pathlib import Path

import matplotlib.pyplot as plt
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
RUTA_A = Path("../u05_ortogonalidad/data/ames.csv")
URL_A = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u05_ortogonalidad/data/ames.csv"
casas = pd.read_csv(RUTA_A if RUTA_A.exists() else URL_A)
anio = casas["year_built"].to_numpy(dtype=float)        # anio de construccion (L21)
print("pinguinos completos:", n, "  medidas:", X.shape[1], "  casas:", len(anio))

def plot_transform(A, puntos=None, ax=None, titulo=None):
    """Dibuja el cuadrado y la circunferencia unitarios (gris) y sus imagenes por A (color),
    con las flechas A e1 y A e2; si se da una nube (una observacion por fila), tambien la
    nube (gris) y su imagen puntos @ A.T (morada). Devuelve el eje."""
    A = np.array(A, dtype=float)
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    t = np.linspace(0, 2 * np.pi, 200)
    circulo = np.column_stack([np.cos(t), np.sin(t)])      # una fila por punto
    cuadrado = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])   # las cuatro esquinas
    if puntos is not None:
        ax.scatter(puntos[:, 0], puntos[:, 1], s=8, color="lightgray")
        imagen = puntos @ A.T
        ax.scatter(imagen[:, 0], imagen[:, 1], s=8, color="tab:purple", alpha=0.6)
    ax.fill(cuadrado[:, 0], cuadrado[:, 1], color="lightgray", alpha=0.5)
    ax.plot(circulo[:, 0], circulo[:, 1], color="gray", lw=1)
    esquinas = cuadrado @ A.T
    ax.fill(esquinas[:, 0], esquinas[:, 1], color="tab:orange", alpha=0.35)
    elipse = circulo @ A.T
    ax.plot(elipse[:, 0], elipse[:, 1], color="tab:orange", lw=2)
    ax.arrow(0, 0, A[0, 0], A[1, 0], color="tab:blue", width=0.03,
             length_includes_head=True)                      # A e1, la columna 1
    ax.arrow(0, 0, A[0, 1], A[1, 1], color="tab:red", width=0.03,
             length_includes_head=True)                      # A e2, la columna 2
    ax.set_aspect("equal")
    if titulo is not None:
        ax.set_title(titulo)
    return ax
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos completos: 342   medidas: 4   casas: 2001
~~~
</details>

Quedan 342 pingüinos con las cuatro medidas y 2001 casas con su año de construcción. En $Z$ cada medida tiene media 0 y
desviación estándar 1, así que las cuatro pesan lo mismo, sean milímetros o gramos.
<!-- #endregion -->

## Paso 1: la SVD con np.linalg.svd

`np.linalg.svd(A)` devuelve tres arreglos. `U` es la matriz $U$. `s` trae los $\min(m, n)$ primeros valores singulares,
de mayor a menor, en un vector, no la matriz $\Sigma$. Y `Vt` es $V^T$, no $V$: sus filas son los $\mathbf{v}_i$. Con `U @ np.diag(s) @ Vt`
se reconstruye una matriz cuadrada.

La celda descompone la matriz $A = \begin{pmatrix} 3 & 0 \\ 4 & 5 \end{pmatrix}$ de la página de conceptos y compara los
cuadrados de sus valores singulares con los valores propios de $A^TA$. Después descompone la matriz rectangular
$B = \begin{pmatrix} 1 & 1 \\ 0 & 1 \\ 1 & 0 \end{pmatrix}$, de $3 \times 2$, de dos maneras.

```python
A = np.array([[3.0, 0.0],
              [4.0, 5.0]])
U, s, Vt = np.linalg.svd(A)                     # Vt es V^T: sus filas son los v_i
print("s:", s.round(4), "  s**2:", (s**2).round(4))
print("U:")
print(U.round(4))
print("Vt:")
print(Vt.round(4))
print("det(Vt):", np.linalg.det(Vt).round(4))
print("U diag(s) Vt == A:", np.allclose(U @ np.diag(s) @ Vt, A))
print("valores propios de A^T A:", np.linalg.eigvalsh(A.T @ A)[::-1].round(4))
B = np.array([[1.0, 1.0],
              [0.0, 1.0],
              [1.0, 0.0]])
U_B, s_B, Vt_B = np.linalg.svd(B)
Sigma_B = np.zeros((3, 2))
Sigma_B[:2, :2] = np.diag(s_B)                  # Sigma de 3 x 2
print("B: s", s_B.round(4), "  U", U_B.shape, "  Vt", Vt_B.shape,
      "  U Sigma Vt == B:", np.allclose(U_B @ Sigma_B @ Vt_B, B))
print("Vt_B leida como V, U_B Sigma_B Vt_B^T:")
print((U_B @ Sigma_B @ Vt_B.T).round(4) + 0.0)
U_r, s_r, Vt_r = np.linalg.svd(B, full_matrices=False)
print("con full_matrices=False: U", U_r.shape,
      "  U diag(s) Vt == B:", np.allclose(U_r @ np.diag(s_r) @ Vt_r, B))
print("B^T u3:", (B.T @ U_B[:, 2]).round(4) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
s: [6.7082 2.2361]   s**2: [45.  5.]
U:
[[-0.3162 -0.9487]
 [-0.9487  0.3162]]
Vt:
[[-0.7071 -0.7071]
 [-0.7071  0.7071]]
det(Vt): -1.0
U diag(s) Vt == A: True
valores propios de A^T A: [45.  5.]
B: s [1.7321 1.    ]   U (3, 3)   Vt (2, 2)   U Sigma Vt == B: True
Vt_B leida como V, U_B Sigma_B Vt_B^T:
[[ 1. -1.]
 [ 1.  0.]
 [ 0. -1.]]
con full_matrices=False: U (3, 2)   U diag(s) Vt == B: True
B^T u3: [0. 0.]
~~~
</details>

**Los valores singulares.** `s` es $(6.7082, 2.2361)$: $\sigma_1 = 3\sqrt{5} \approx 6.71$ y $\sigma_2 = \sqrt{5} \approx
2.24$, los de la página de conceptos. Sus cuadrados, 45 y 5, son los valores propios de $A^TA$, que la línea
`valores propios de A^T A` imprime de mayor a menor.

**Los signos.** Las columnas de `U` son los $\mathbf{u}_i$ y las filas de `Vt` son los $\mathbf{v}_i$, pero NumPy no
fija su signo. La página de conceptos tiene $\mathbf{v}_1 = (1, 1)/\sqrt{2}$ y $\mathbf{u}_1 = (1, 3)/\sqrt{10}$; en esta
corrida NumPy dio los dos con el signo cambiado, $(-0.7071, -0.7071)$ y $(-0.3162, -0.9487)$, y dio $\mathbf{v}_2$ y
$\mathbf{u}_2$ con el mismo signo que la página. Cambiar a la vez el signo de $\mathbf{v}_i$ y el de $\mathbf{u}_i$ no
cambia nada: si $A\mathbf{v}_i = \sigma_i\mathbf{u}_i$, también $A(-\mathbf{v}_i) = \sigma_i(-\mathbf{u}_i)$. Por eso
una comparación con un resultado a mano usa `np.abs` o un producto, nunca las entradas con su signo.

**El determinante de `Vt`** es $-1$ en esta corrida: la $V^T$ de NumPy es una reflexión, no un giro. La $V$ de la página
de conceptos es un giro de 45 grados, porque allí $\mathbf{v}_2$ se eligió para que $\det V = 1$. Las dos sirven:
`U diag(s) Vt == A` da `True`.

**La matriz rectangular $B$.** `U_B` es de $3 \times 3$ y `Vt_B` de $2 \times 2$, pero `s_B` trae solo dos números,
1.7321 y 1, y NumPy no devuelve $\Sigma$. Para $B$ hay que armarla de $3 \times 2$: los valores singulares en la
diagonal y una tercera fila de ceros. Eso hacen `Sigma_B = np.zeros((3, 2))` y la línea que la sigue, y entonces
$U\Sigma V^T = B$.

**`Vt_B` no es $V$.** Si se lee `Vt_B` como si fuera $V$ y se escribe `U_B @ Sigma_B @ Vt_B.T`, el producto impreso no
es $B$: su primera fila es $(1, -1)$ y la de $B$ es $(1, 1)$. Es uno de los errores comunes de
[la página de conceptos](l26_concept_svd_geometria.qmd).

**`full_matrices=False`.** Con esta opción NumPy devuelve solo las dos primeras columnas de $U$, y entonces basta
`np.diag(s_r)`: `U_r` de $3 \times 2$, una $\Sigma$ de $2 \times 2$, y el producto vuelve a ser $B$. La columna que queda
fuera es la que completa $U$: la última línea comprueba que $B^T\mathbf{u}_3 = \mathbf{0}$, es decir, que
$\mathbf{u}_3$ está en $\operatorname{Nul} B^T$, como en la construcción de la página de conceptos.
<!-- #endregion -->

Ahora tú. La matriz $M = \begin{pmatrix} -2 & 2 \\ 1 & 2 \end{pmatrix}$ tiene determinante negativo.

- **(a)** Calcula `U_M, s_M, Vt_M = np.linalg.svd(M)` y comprueba con `np.allclose` que `U_M @ np.diag(s_M) @ Vt_M` es
  `M`.
- **(b)** Imprime `s_M**2` junto a los valores propios de $M^TM$, `np.linalg.eigvalsh(M.T @ M)`, de mayor a menor.
- **(c)** Calcula `np.linalg.det(M)`, `np.linalg.det(U_M)` y `np.linalg.det(Vt_M)`. ¿Cuál de las dos, $U$ o $V^T$, es
  una reflexión? ¿Por qué tiene que serlo una de ellas?

```python
# Completa las lineas marcadas con ____ y quitales el #.
M = np.array([[-2.0, 2.0],
              [1.0, 2.0]])
# U_M, s_M, Vt_M = ____
# print("s_M:", s_M.round(4), "  U diag(s) Vt == M:", ____)
# print("s_M**2:", (s_M**2).round(4), "  valores propios de M^T M:", ____)
# print("det(M):", np.linalg.det(M).round(4), "  det(U_M):", ____, "  det(Vt_M):", ____)
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
U_M, s_M, Vt_M = np.linalg.svd(M)
print("s_M:", s_M.round(4), "  U diag(s) Vt == M:", np.allclose(U_M @ np.diag(s_M) @ Vt_M, M))
print("s_M**2:", (s_M**2).round(4), "  valores propios de M^T M:",
      np.linalg.eigvalsh(M.T @ M)[::-1].round(4))
print("det(M):", np.linalg.det(M).round(4), "  det(U_M):", np.linalg.det(U_M).round(4),
      "  det(Vt_M):", np.linalg.det(Vt_M).round(4))
~~~

~~~text
s_M: [3. 2.]   U diag(s) Vt == M: True
s_M**2: [9. 4.]   valores propios de M^T M: [9. 4.]
det(M): -6.0   det(U_M): -1.0   det(Vt_M): 1.0
~~~
</details>

**(a)** Los valores singulares de $M$ son 3 y 2, y la comprobación da `True`.

**(b)** Sus cuadrados, 9 y 4, son los valores propios de $M^TM$, de mayor a menor.

**(c)** $\det M = -6$. En esta corrida $\det U = -1$ y $\det V^T = 1$: la reflexión es $U$. Por la regla del producto de
la lección 15, $\det M = \det U \cdot \det \Sigma \cdot \det V^T = \det U \cdot \sigma_1\sigma_2 \cdot \det V^T$. Como
$U$ y $V^T$ son ortogonales, sus determinantes valen 1 o $-1$, y $\sigma_1\sigma_2 = 6$ es positivo; como $\det M$ es
negativo, el producto $\det U \cdot \det V^T$ es $-1$, y uno de los dos determinantes es $-1$. Cuál de los dos depende de
los signos que elija NumPy: en otra corrida podría ser $V^T$. De paso, $|\det M| = 6 = \sigma_1\sigma_2$.
<!-- #endregion -->

## Paso 2: los ejes de la elipse

La matriz $N = \begin{pmatrix} 4 & 1 \\ 2 & 3 \end{pmatrix}$ de la lección 22 ya apareció en la figura 1 de la lección
25, a la derecha: convierte la circunferencia unitaria en una elipse. La SVD dice dónde están sus ejes: los semiejes son
$\sigma_1\mathbf{u}_1$ y $\sigma_2\mathbf{u}_2$.

La celda calcula la SVD de $N$ y el ángulo de la recta de $\mathbf{u}_1$, la del eje mayor. `np.arctan2(y, x)` da el
ángulo de $(x, y)$ en radianes, `np.degrees` lo pasa a grados y `% 180` lo deja en $[0, 180)$, así que un vector y su
opuesto dan el mismo número: el de su recta. Después compara con los valores propios de $N$ y las rectas de sus vectores
propios, compara $\kappa(N)$ con el cociente de los valores propios, y dibuja $N$ con `plot_transform`, más las flechas
$\sigma_1\mathbf{u}_1$ (verde) y $\sigma_2\mathbf{u}_2$ (morada).

```python
N = np.array([[4.0, 1.0],
              [2.0, 3.0]])                      # la matriz de la L22
U_N, s_N, Vt_N = np.linalg.svd(N)
recta_u1 = np.degrees(np.arctan2(U_N[1, 0], U_N[0, 0])) % 180   # en [0, 180)
print("s:", s_N.round(4), "  recta de u1:", recta_u1.round(2), "grados")
valores_N, P_N = np.linalg.eig(N)
rectas = np.degrees(np.arctan2(P_N[1], P_N[0])) % 180
print("valores propios:", valores_N.round(4), "  sus rectas:", rectas.round(2), "grados")
print("s1 / s2:", (s_N[0] / s_N[1]).round(4), "  cond:", np.linalg.cond(N).round(4),
      "  5 / 2:", 5 / 2)
ax = plot_transform(N, titulo="N: los semiejes son s1 u1 y s2 u2")
for i, color in [(0, "tab:green"), (1, "tab:purple")]:
    ax.arrow(0, 0, s_N[i] * U_N[0, i], s_N[i] * U_N[1, i], color=color, width=0.05,
             length_includes_head=True)
plt.show()
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
s: [5.1167 1.9544]   recta de u1: 39.85 grados
valores propios: [5. 2.]   sus rectas: [ 45.   116.57] grados
s1 / s2: 2.618   cond: 2.618   5 / 2: 2.5
~~~
</details>

**Los semiejes.** Los valores singulares de $N$ son 5.1167 y 1.9544: el semieje mayor de la elipse mide 5.1167 y el
menor, 1.9544. El eje mayor está sobre la recta de 39.85 grados, y el menor sobre la perpendicular, a 129.85 grados.

**Los valores propios no son los ejes.** Los valores propios de $N$ son 5 y 2, y las rectas de sus vectores propios están
a 45 y a 116.57 grados: ninguna de las dos es un eje de la elipse. Tampoco los valores propios son los semiejes: 5 no es
5.1167, ni 2 es 1.9544.

**El número de condición.** `s1 / s2` y `np.linalg.cond(N)` dan lo mismo, 2.618: $\kappa(N) = \sigma_1/\sigma_2 =
(3 + \sqrt{5})/2$. El cociente de los valores propios, $5/2 = 2.5$, no es $\kappa(N)$.

**La figura.** La elipse naranja es la imagen de la circunferencia gris. La flecha verde, $\sigma_1\mathbf{u}_1$, llega
al punto de la elipse más lejano del origen, y la morada, $\sigma_2\mathbf{u}_2$, al más cercano, en la dirección
perpendicular. En esta corrida NumPy dio $\mathbf{u}_1$ y $\mathbf{u}_2$ con primera componente negativa, así que las dos
flechas apuntan hacia la izquierda; con el otro signo apuntarían al extremo opuesto de los mismos ejes. Las flechas azul y
roja son $N\mathbf{e}_1 = (4, 2)$ y $N\mathbf{e}_2 = (1, 3)$, las columnas de $N$: tampoco son los semiejes.
<!-- #endregion -->

Ahora tú, con la cizalla $C = \begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}$ de la lección 23.

- **(a)** Calcula `U_C, s_C, Vt_C = np.linalg.svd(C)` y el ángulo `recta_C` de la recta de $\mathbf{u}_1$, como la celda
  de arriba calcula `recta_u1`.
- **(b)** A mano, como en la lección 23: ¿cuál es el único valor propio de $C$, y cuál la recta de sus vectores propios?
  Compáralos con lo que da `np.linalg.eig(C)` en las líneas ya escritas.
- **(c)** Dibuja `plot_transform(C)` con las flechas $s_1\mathbf{u}_1$ y $s_2\mathbf{u}_2$, como la celda de arriba.
- **(d)** Compara `np.linalg.cond(C)` con el cociente de los valores propios. ¿Qué describe el estiramiento de $C$: sus
  valores propios o sus valores singulares?

```python
# Completa las lineas marcadas con ____ y quitales el #.
C = np.array([[1.0, 1.0],
              [0.0, 1.0]])                      # la cizalla de la L23
# U_C, s_C, Vt_C = ____
# recta_C = ____
# print("s:", s_C.round(4), "  recta de u1:", recta_C.round(2), "grados")
# valores_C, P_C = np.linalg.eig(C)
# rectas_C = np.degrees(np.arctan2(P_C[1], P_C[0])) % 180
# print("valores propios:", valores_C.round(4), "  sus rectas:", rectas_C.round(2), "grados")
# print("columnas de P_C, redondeadas:")
# print(P_C.round(4) + 0.0)
# print("cond:", ____, "  cociente de valores propios:", valores_C.max() / valores_C.min())
# ax = plot_transform(C, titulo="C: los semiejes son s1 u1 y s2 u2")
# for i, color in [(0, "tab:green"), (1, "tab:purple")]:
#     ax.arrow(0, 0, ____, ____, color=color, width=0.05, length_includes_head=True)
# plt.show()
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
U_C, s_C, Vt_C = np.linalg.svd(C)
recta_C = np.degrees(np.arctan2(U_C[1, 0], U_C[0, 0])) % 180
print("s:", s_C.round(4), "  recta de u1:", recta_C.round(2), "grados")
valores_C, P_C = np.linalg.eig(C)
rectas_C = np.degrees(np.arctan2(P_C[1], P_C[0])) % 180
print("valores propios:", valores_C.round(4), "  sus rectas:", rectas_C.round(2), "grados")
print("columnas de P_C, redondeadas:")
print(P_C.round(4) + 0.0)
print("cond:", np.linalg.cond(C).round(4), "  cociente de valores propios:",
      valores_C.max() / valores_C.min())
ax = plot_transform(C, titulo="C: los semiejes son s1 u1 y s2 u2")
for i, color in [(0, "tab:green"), (1, "tab:purple")]:
    ax.arrow(0, 0, s_C[i] * U_C[0, i], s_C[i] * U_C[1, i], color=color, width=0.05,
             length_includes_head=True)
plt.show()
~~~

~~~text
s: [1.618 0.618]   recta de u1: 31.72 grados
valores propios: [1. 1.]   sus rectas: [0. 0.] grados
columnas de P_C, redondeadas:
[[ 1. -1.]
 [ 0.  0.]]
cond: 2.618   cociente de valores propios: 1.0
~~~
</details>

**(a)** Los valores singulares de $C$ son 1.6180 y 0.6180, exactamente $(1 + \sqrt{5})/2$ y $(\sqrt{5} - 1)/2$: las
raíces de los valores propios $(3 \pm \sqrt{5})/2$ de $C^TC = \begin{pmatrix} 1 & 1 \\ 1 & 2 \end{pmatrix}$. El eje
mayor de la elipse está sobre la recta de 31.72 grados.

**(b)** $\det(C - \lambda I) = (1 - \lambda)^2$, así que el único valor propio es 1, y $(C - I)\mathbf{x} = \mathbf{0}$
pide $x_2 = 0$: los vectores propios forman la recta de $\mathbf{e}_1$, a 0 grados. `eig` da 1 dos veces y dos
columnas, $(1, 0)$ y $(-1, 2.2 \times 10^{-16})$ en esta corrida, que redondeadas son $(1, 0)$ y $(-1, 0)$: las dos están
en esa misma recta, y los dos ángulos salen 0. En otra corrida el segundo podría imprimirse como 180.0: un ángulo apenas
por debajo de 180 grados, que es la misma recta.

**(c)** En la figura que dibuja tu celda, la elipse naranja es la imagen de la circunferencia unitaria. Su semieje mayor,
la flecha verde de largo 1.6180, está sobre la recta de 31.72 grados, y el menor, la flecha morada de largo 0.6180, en la
dirección perpendicular. La recta de vectores propios, el eje horizontal, no es ninguno de los dos ejes.

**(d)** `cond` da 2.618, $(3 + \sqrt{5})/2$; el cociente de los valores propios es 1. Lo que describe el estiramiento
son los valores singulares: con un único valor propio, 1, la cizalla estira un vector unitario, $\mathbf{v}_1$, a largo
1.6180, más de una vez y media, y encoge otro, $\mathbf{v}_2$, a 0.6180. Que $\kappa(C)$ sea el mismo $\kappa(N)$ que
acaba de imprimir la celda, $(3 + \sqrt{5})/2$ en los dos casos, es una coincidencia.
<!-- #endregion -->

## Paso 3: los pingüinos

En la lección 25, la matriz de correlaciones $R = Z^TZ/(n - 1)$ de los pingüinos estandarizados se diagonalizó con
`eigh`. La SVD de $Z$ da lo mismo sin formar $R$: como $Z^TZ = (n - 1)R$, los valores propios de $R$ son los
$\sigma_i^2/(n - 1)$, y sus vectores propios son los $\mathbf{v}_i$. La celda lo comprueba. Con `full_matrices=False`,
`U_Z` es de $342 \times 4$ y no de $342 \times 342$.

```python
U_Z, s_Z, Vt_Z = np.linalg.svd(Z, full_matrices=False)     # U de 342 x 4
print("U:", U_Z.shape, "  s:", s_Z.round(4))
print("s**2 / (n - 1):", (s_Z**2 / (n - 1)).round(4))
R = Z.T @ Z / (n - 1)                                       # correlaciones (L22)
valores, Q = np.linalg.eigh(R)
valores, Q = valores[::-1], Q[:, ::-1]                      # de mayor a menor (L25)
print("valores propios de R:", valores.round(4))
print("filas de Vt = columnas de Q, salvo signos:", np.allclose(np.abs(Vt_Z @ Q), np.eye(4)))
print("kappa(Z) = s1 / s4:", (s_Z[0] / s_Z[-1]).round(4), "  cond:", np.linalg.cond(Z).round(4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
U: (342, 4)   s: [30.6436 16.2305 11.16    6.0824]
s**2 / (n - 1): [2.7538 0.7725 0.3652 0.1085]
valores propios de R: [2.7538 0.7725 0.3652 0.1085]
filas de Vt = columnas de Q, salvo signos: True
kappa(Z) = s1 / s4: 5.0381   cond: 5.0381
~~~
</details>

Los valores singulares de $Z$ son 30.6436, 16.2305, 11.1600 y 6.0824. Sus cuadrados divididos entre $n - 1 = 341$ dan
2.7538, 0.7725, 0.3652 y 0.1085: los valores propios de $R$ de la lección 25, que `eigh` vuelve a calcular en la línea
siguiente. La comparación de `Vt_Z` con $Q$ da `True`: la entrada $(i, j)$ de `Vt_Z @ Q` es el producto punto
$\mathbf{v}_i \cdot \mathbf{q}_j$, y en valor absoluto el producto es la identidad, así que cada $\mathbf{v}_i$ es
$\pm\mathbf{q}_i$. Se compara así, con un producto, porque ni `svd` ni `eigh` fijan el signo de cada vector. Y $\kappa(Z) = \sigma_1/\sigma_4 = 5.0381$, lo mismo que da `np.linalg.cond(Z)`.

Lo que dicen `U_Z` y `U_Z * s_Z` de cada pingüino queda para la lección 29.
<!-- #endregion -->

Ahora tú.

- **(a)** Calcula `np.linalg.cond(R)` e imprímelo junto a `(s_Z[0] / s_Z[-1])**2`. ¿Por qué son iguales?
- **(b)** Toma `v4 = Vt_Z[3]`, la última fila de `Vt_Z`. Calcula `np.linalg.norm(Z @ v4)**2 / (n - 1)` e imprime
  `v4.round(4)`. ¿Qué medidas opone $\mathbf{v}_4$, y cuál de las direcciones de la lección 25 es?

```python
# Completa las lineas marcadas con ____ y quitales el #.
# print("cond(R):", ____, "  (s1 / s4)**2:", ((s_Z[0] / s_Z[-1])**2).round(4))
# v4 = ____
# print("varianza a lo largo de v4:", ____)
# print("v4:", v4.round(4))
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
print("cond(R):", np.linalg.cond(R).round(4), "  (s1 / s4)**2:", ((s_Z[0] / s_Z[-1])**2).round(4))
v4 = Vt_Z[3]
print("varianza a lo largo de v4:", (np.linalg.norm(Z @ v4)**2 / (n - 1)).round(4))
print("v4:", v4.round(4))
~~~

~~~text
cond(R): 25.3821   (s1 / s4)**2: 25.3821
varianza a lo largo de v4: 0.1085
v4: [ 0.1455 -0.168  -0.7838  0.5799]
~~~
</details>

**(a)** Los dos dan 25.3821, el cuadrado de $\kappa(Z) = 5.0381$. Los valores propios de $R = Z^TZ/(n - 1)$ son los
$\sigma_i^2/(n - 1)$, todos positivos, y $R$ es simétrica, así que sus valores singulares son esos mismos valores
propios. Entonces $\kappa(R) = \dfrac{\sigma_1^2/(n - 1)}{\sigma_4^2/(n - 1)} = \left(\dfrac{\sigma_1}{\sigma_4}\right)^2$:
el $n - 1$ se cancela. Es $\kappa(A^TA) = \kappa(A)^2$ con $A = Z$, salvo el factor $1/(n - 1)$, que no cambia $\kappa$.

**(b)** La varianza a lo largo de $\mathbf{v}_4$ es 0.1085, $\sigma_4^2/(n - 1)$: el menor valor propio de $R$. En esta
corrida $\mathbf{v}_4 = (0.1455, -0.1680, -0.7838, 0.5799)$: sus componentes miden, en valor absoluto, $(0.1455,
0.1680, 0.7838, 0.5799)$. Las dos grandes son las de la aleta, $-0.7838$,
y la masa, $0.5799$, con signos opuestos: $\mathbf{v}_4$ opone el largo de la aleta a la masa, y las dos medidas del pico
pesan poco. Es el $\mathbf{q}_4$ de la lección 25, la dirección de menor varianza: en general, salvo el signo; en esta
corrida, con el mismo signo que el que imprimió la lección 25, $(0.1455, -0.1680, -0.7838, 0.5799)$.
<!-- #endregion -->

## Paso 4: no por $A^TA$

Los valores singulares son las raíces de los valores propios de $A^TA$. Pero en punto flotante no conviene calcularlos así:
formar $A^TA$ eleva al cuadrado el número de condición, $\kappa(A^TA) = \kappa(A)^2$, y los valores singulares pequeños
se pueden perder. La celda lo muestra con dos matrices de la lección 21:
$A_\delta = \begin{pmatrix} 1 & 1 \\ \delta & 0 \\ 0 & \delta \end{pmatrix}$ con $\delta = 10^{-8}$, y la cúbica del año,
$X = [\,\mathbf{1}\ \text{año}\ \text{año}^2\ \text{año}^3\,]$. Con `compute_uv=False`, `svd` devuelve solo los valores
singulares.

```python
d = 1e-8
A_d = np.array([[1, 1], [d, 0], [0, d]])                    # la A_delta de la L21
print("A_delta: s =", np.linalg.svd(A_d, compute_uv=False))
print("  valores propios de A^T A:", np.linalg.eigvalsh(A_d.T @ A_d))
X3 = np.column_stack([np.ones(len(anio)), anio, anio**2, anio**3])   # la cubica de la L21
U3, s3, Vt3 = np.linalg.svd(X3, full_matrices=False)
print("s**2 de svd:     ", s3**2)
print("eigvalsh(X^T X): ", np.linalg.eigvalsh(X3.T @ X3)[::-1])
print("||X v4||^2 con el v4 de svd:", np.linalg.norm(X3 @ Vt3[3])**2)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
A_delta: s = [1.41421356e+00 1.00000000e-08]
  valores propios de A^T A: [0. 2.]
s**2 de svd:      [1.16468929e+23 6.66294337e+12 4.72439975e+02 3.59558736e-08]
eigvalsh(X^T X):  [1.16468929e+23 6.66294337e+12 1.18955453e+06 1.11372538e-03]
||X v4||^2 con el v4 de svd: 3.595589617569413e-08
~~~
</details>

**$A_\delta$.** A mano, sus valores singulares son $\sqrt{2 + \delta^2}$ y $\delta$, y los valores propios de
$A_\delta^TA_\delta$ son $2 + \delta^2$ y $\delta^2$. `svd` da $1.41421356$ y $10^{-8}$: el segundo es $\delta$. Al
formar $A_\delta^TA_\delta$, en cambio, cada entrada de la diagonal, $1 + \delta^2 = 1 + 10^{-16}$, se guarda como 1,
porque el número de punto flotante más cercano a $1 + 10^{-16}$ es 1 (lección 21). La matriz guardada es
$\begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}$, singular, y `eigvalsh` da 0 en esta corrida: su raíz es 0, no $\delta$.
El segundo valor singular se perdió al formar $A^TA$, antes de calcular ningún valor propio.

**La cúbica.** Los dos valores mayores coinciden: $1.16 \times 10^{23}$ y $6.66 \times 10^{12}$. Los dos menores no:
`svd` da $4.72 \times 10^{2}$ y $3.60 \times 10^{-8}$, y la ruta por $X^TX$ da $1.19 \times 10^{6}$ y
$1.11 \times 10^{-3}$. La última línea decide cuál es el correcto. El menor valor propio de $X^TX$ es el menor valor de
$\mathbf{x}^TX^TX\mathbf{x} = \|X\mathbf{x}\|^2$ en los vectores unitarios (lección 25), y el $\mathbf{v}_4$ de `svd`,
unitario, da $\|X\mathbf{v}_4\|^2 = 3.60 \times 10^{-8}$. Así que ese menor valor propio no puede pasar de
$3.60 \times 10^{-8}$, y el $1.11 \times 10^{-3}$ de `eigvalsh` es más de diez mil veces demasiado grande. La causa: el
cociente del primer y el último número de `s**2 de svd` es $\kappa(X)^2$, y pasa de $10^{30}$, muy por encima de
$1/\varepsilon \approx 4.5 \times 10^{15}$.
<!-- #endregion -->

## Tu turno

### Ejercicio 1: ¿Da igual pasar por $A^TA$?

Una afirmación: "los valores singulares son las raíces de los valores propios de $A^TA$, así que, para cualquier matriz
`A`, da igual calcularlos con `np.sqrt(np.linalg.eigvalsh(A.T @ A))` que con `np.linalg.svd(A)`".

Pruébala con las dos parábolas de la lección 21: `X2` $= [\,\mathbf{1}\ \text{año}\ \text{año}^2\,]$ y `X2c`, la misma
con año $- 1970$ en lugar de año. Arma las dos a partir de `anio`. Para cada una, calcula $\kappa$ con los valores
singulares de `svd`, y el menor valor singular de las dos maneras. ¿Es cierta la afirmación? Da la razón.

```python
# TODO: arma X2 y X2c; para cada una, kappa y el menor valor singular de las dos maneras
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
X2 = np.column_stack([np.ones(len(anio)), anio, anio**2])
X2c = np.column_stack([np.ones(len(anio)), anio - 1970, (anio - 1970)**2])
for nombre, X_p in [("parabola", X2), ("desplazada", X2c)]:
    s_p = np.linalg.svd(X_p, compute_uv=False)                # de mayor a menor
    ruta = np.sqrt(np.linalg.eigvalsh(X_p.T @ X_p))           # de menor a mayor
    print(nombre, "  kappa:", f"{s_p[0] / s_p[-1]:.1e}", "  menor (svd):", s_p[-1].round(4),
          "  menor (A^T A):", ruta[0].round(4))
~~~

~~~text
parabola   kappa: 1.5e+10   menor (svd): 0.0112   menor (A^T A): 0.0109
desplazada   kappa: 1.9e+03   menor (svd): 33.5313   menor (A^T A): 33.5313
~~~
</details>

**La parábola: falsa.** $\kappa(X_2) = 1.5 \times 10^{10}$, así que $\kappa^2$ es del orden de $10^{20}$ y pasa de
$1/\varepsilon \approx 4.5 \times 10^{15}$: con $X_2^TX_2$ guardada en punto flotante, nada garantiza el menor valor
singular. En esta corrida la ruta da 0.0109 donde `svd` da 0.0112: difieren en más del 2 %. Lo que sobrevive
depende de la matriz y de la corrida.

**La desplazada: cierta en esta corrida.** Restar 1970, como en la lección 21, baja $\kappa$ a $1.9 \times 10^{3}$;
$\kappa^2$ es del orden de $10^{6}$, muy por debajo de $1/\varepsilon$, y las dos maneras dan 33.5313.

**El veredicto.** La afirmación es cierta en aritmética exacta, pero no para cualquier matriz en punto flotante: la ruta
por $A^TA$ es segura mientras $\kappa(A)^2$ quede muy por debajo de $1/\varepsilon$, y pasado ese límite los valores
singulares pequeños pueden perderse.
<!-- #endregion -->

### Ejercicio 2: tres afirmaciones

Comprueba cada afirmación con NumPy y da la razón o un contraejemplo.

1. "Los valores singulares de una matriz cuadrada son los valores absolutos de sus valores propios."
2. "$A$ y $A^T$ tienen los mismos valores singulares."
3. "$\kappa(A^2) = \kappa(A)^2$."

```python
# TODO: una comprobacion para cada afirmacion
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
valores_A, P_A = np.linalg.eig(A)
print("(1) valores propios de A:", valores_A.round(4), "  s:", s.round(4))
print("(2) s de B:", s_B.round(4), "  s de B^T:", np.linalg.svd(B.T, compute_uv=False).round(4))
print("    valores propios de B B^T:", np.linalg.eigvalsh(B @ B.T)[::-1].round(4) + 0.0)
print("(3) cond(A @ A):", np.linalg.cond(A @ A).round(4),
      "  cond(A)**2:", (np.linalg.cond(A)**2).round(4))
~~~

~~~text
(1) valores propios de A: [5. 3.]   s: [6.7082 2.2361]
(2) s de B: [1.7321 1.    ]   s de B^T: [1.7321 1.    ]
    valores propios de B B^T: [3. 1. 0.]
(3) cond(A @ A): 7.5566   cond(A)**2: 9.0
~~~
</details>

**(1) Falsa.** La $A$ del Paso 1 es triangular, así que sus valores propios son los de su diagonal, 3 y 5 (`eig` los dio
en el orden 5, 3 en esta corrida). Sus valores singulares son 6.7082 y 2.2361, como en
[la sección 1 de la página de conceptos](l26_concept_svd_geometria.qmd). Para una matriz simétrica la afirmación sí es
cierta: allí $\sigma_i = |\lambda_i|$.

**(2) Falsa en general.** $B$ es de $3 \times 2$ y tiene dos valores singulares, 1.7321 y 1. Para $B^T$ NumPy da los
mismos dos, pero $B^T$ es de $2 \times 3$: tiene tres columnas, así que, por la definición, tiene tres valores
singulares, las raíces de los valores propios de $(B^T)^TB^T = BB^T$, que son 3, 1 y 0. Los valores singulares de $B^T$
son $\sqrt{3}$, 1 y 0: NumPy da solo $\min(m, n) = 2$ de ellos y esconde ese 0. Los positivos siempre coinciden
(inciso (a) del [Ejercicio 9 de la página de ejercicios](l26_exercises_svd_geometria.qmd)), así que para una matriz
cuadrada la afirmación es cierta.

**(3) Falsa.** Con la $A$ del Paso 1, $\kappa(A^2) = 7.5566$ y $\kappa(A)^2 = 9$. Para una matriz simétrica sí vale: sus
valores singulares son los $|\lambda_i|$, los de $A^2$ son los $\lambda_i^2$, y el cociente del mayor y el menor queda
al cuadrado.
<!-- #endregion -->

## Resumen

- `U, s, Vt = np.linalg.svd(A)` da $U$, los valores singulares de mayor a menor en un vector, y $V^T$: sus filas son los
  $\mathbf{v}_i$. Una matriz cuadrada se reconstruye con `U @ np.diag(s) @ Vt`; una rectangular, con $\Sigma$ armada con
  ceros, o con `full_matrices=False`.
- NumPy no fija los signos: puede cambiar a la vez los de $\mathbf{u}_i$ y $\mathbf{v}_i$, y $U$ o $V^T$ pueden salir
  reflexiones. Una comparación con un resultado a mano usa `np.abs` o un producto.
- Los semiejes de la elipse en que $A$ convierte la circunferencia unitaria son $\sigma_1\mathbf{u}_1$ y
  $\sigma_2\mathbf{u}_2$, y $\kappa(A)$ es `s[0] / s[-1]`. Para $N$ y para la cizalla $C$, los valores propios no dieron
  ni los ejes ni $\kappa$.
- Para los pingüinos, los $\sigma_i^2/(n - 1)$ de $Z$ son los valores propios de $R$, las filas de `Vt_Z` son sus
  vectores propios salvo signos, y $\kappa(R) = \kappa(Z)^2$.
- En punto flotante, los valores singulares no se calculan por $A^TA$: formarla eleva $\kappa$ al cuadrado, y con
  $A_\delta$ y la cúbica del año los menores se perdieron.
- Lo que sigue: el rango numérico y la seudoinversa (la lección 27), la aproximación de bajo rango (la lección 28) y PCA
  (la lección 29).
