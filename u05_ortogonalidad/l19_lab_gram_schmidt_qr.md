---
title: "Lab: El proceso de Gram-Schmidt y la factorización QR"
unit: "V"
lesson: 19
type: lab
tags: [proceso de Gram-Schmidt, base ortogonal, factorización QR, proyección sobre un subespacio, parte nueva de una columna, multicolinealidad, rango, numpy, pandas, pinguinos]
difficulty: intermediate
duration: "90 mins"
---

# Lab: El proceso de Gram-Schmidt y la factorización QR

**Meta:** escribir el proceso de Gram-Schmidt en una función y usarlo para proyectar sobre un subespacio del que
no tienes una base ortogonal; escribir el mismo trabajo como $A = QR$, compararlo con `np.linalg.qr` y resolver
sistemas con él; y leer la $R$ de la tabla de los pingüinos: qué añade cada medida a las que van antes.
Acompaña a la página de conceptos
[El proceso de Gram-Schmidt y la factorización QR](l19_concept_gram_schmidt_qr.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u05_ortogonalidad/l19_lab_gram_schmidt_qr.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy y pandas. La celda carga los pingüinos
de Palmer (Gorman, Williams y Fraser, 2014; licencia CC0), la misma copia de la Unidad I, y se queda con los
que tienen las cuatro medidas. Ejecútala cada vez que abras el laboratorio.

```python
from pathlib import Path

import numpy as np
import pandas as pd

RUTA = Path("../u01_vectores/data/penguins.csv")
URL = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u01_vectores/data/penguins.csv"
pinguinos = pd.read_csv(RUTA if RUTA.exists() else URL)
VARIABLES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
completos = pinguinos.dropna(subset=VARIABLES).reset_index(drop=True)
largo, profundidad, aleta, masa = completos[VARIABLES].to_numpy().T   # cuatro vectores de R^342
n = len(completos)
uno = np.ones(n)
S = pd.get_dummies(completos["species"]).astype(float).to_numpy()     # Adelie, Chinstrap, Gentoo
print("pinguinos:", n, "  S:", S.shape)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos: 342   S: (342, 3)
~~~
</details>

Cada medida es un vector de $\mathbb{R}^{342}$, con una componente por pingüino: el largo del pico
$\mathbf{l}$ (`largo`) y su profundidad $\mathbf{p}$ (`profundidad`), en milímetros; la aleta $\mathbf{a}$
(`aleta`), en milímetros; y la masa $\mathbf{m}$ (`masa`), en gramos. `uno` es el vector $\mathbf{1}$, todo
unos. Las tres columnas de $S$ son las indicadoras de especie de la L16: un $1$ en las filas de su especie y
un $0$ en las demás, en el orden Adelie, Chinstrap, Gentoo.

La celda que sigue trae tres funciones de la L18. Las dos primeras piden una $U$ de columnas ortogonales: hoy esa
$U$ la construyes tú.
<!-- #endregion -->

```python
def coordenadas(U, x):
    """x . u_i / u_i . u_i para cada columna u_i de U. Solo si son ortogonales."""
    return (U.T @ x) / np.diag(U.T @ U)

def proyectar(U, x):
    """La proyeccion de x sobre Col U. Solo si las columnas de U son ortogonales."""
    return U @ coordenadas(U, x)

def distancia_tipica(x, w):
    return np.linalg.norm(x - w) / np.sqrt(len(x))
```

## Paso 1: el proceso, en una función

Los vectores son los de la página de conceptos: $\mathbf{v}_1 = (1, 1, 1, 1)$, $\mathbf{v}_2 = (1, 5, 5, 1)$ y
$\mathbf{v}_3 = (5, 2, -3, 0)$, las columnas de $A$. La función toma las columnas en orden. A cada una le resta
sus proyecciones sobre los $\mathbf{u}$ que ya tiene, y guarda lo que queda.

Antes de ejecutarla, busca la fórmula: proyectar y restar están en una sola línea, la que empieza con `u =`.

```python
def gram_schmidt(V, tol=1e-9):
    """Base ortogonal de Col V. Quita la columna que es combinacion de las anteriores."""
    us = []
    for v in V.T:                                           # las columnas de V, en orden
        u = v - sum((v @ ui) / (ui @ ui) * ui for ui in us)
        if np.linalg.norm(u) > tol * np.linalg.norm(v):     # si no, u es 0 salvo redondeo
            us.append(u)
    return np.column_stack(us)

A = np.array([[1, 1, 5],
              [1, 5, 2],
              [1, 5, -3],
              [1, 1, 0]])                                   # v1, v2, v3 por columnas
U = gram_schmidt(A)
print(U)
print(U.T @ U)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[ 1.  -2.   2.5]
 [ 1.   2.   2.5]
 [ 1.   2.  -2.5]
 [ 1.  -2.  -2.5]]
[[ 4.  0.  0.]
 [ 0. 16.  0.]
 [ 0.  0. 25.]]
~~~
</details>

Las columnas son $\mathbf{u}_1 = (1, 1, 1, 1)$, $\mathbf{u}_2 = (-2, 2, 2, -2)$ y
$\mathbf{u}_3 = \left(\frac{5}{2}, \frac{5}{2}, -\frac{5}{2}, -\frac{5}{2}\right)$. Fuera de la diagonal, $U^TU$ tiene
ceros: son ortogonales de dos en dos. En la diagonal están las longitudes al cuadrado, $4$, $16$ y $25$.

Dos detalles del código:

- Con la primera columna, `us` está vacía y la suma vale $0$: no hay nada que restar, y $\mathbf{u}_1 = \mathbf{v}_1$.
- Cuando $\mathbf{v}_k$ es combinación lineal de las anteriores, la cuenta exacta da $\mathbf{u}_k = \mathbf{0}$. La
  computadora redondea, y puede dejar un vector diminuto en lugar de $\mathbf{0}$. Por eso la función no pregunta si
  `u` es cero, sino si es muy corto comparado con `v`: eso es `tol`, la tolerancia.
<!-- #endregion -->

**Ahora tú.** La matriz $V$ tiene cuatro columnas en $\mathbb{R}^5$: $\mathbf{v}_1 = (1, 1, 0, 0, 1)$,
$\mathbf{v}_2 = (3, 1, 1, 0, 2)$, $\mathbf{v}_3 = (4, 2, 1, 0, 3)$ y $\mathbf{v}_4 = (0, 3, -3, 1, 0)$. Queremos la
proyección de $\mathbf{x} = (3, 1, 1, -4, 2)$ sobre $\operatorname{Col} V$.

1. Ejecuta `gram_schmidt`. ¿Cuántas columnas devuelve? ¿Cuál de las de $V$ quitó, y por qué?
2. Imprime $U^TU$: ¿puedes usar `proyectar`?
3. Proyecta $\mathbf{x}$, comprueba $V^T(\mathbf{x} - \mathbf{w})$ y da la distancia de $\mathbf{x}$ a $\operatorname{Col} V$.

Quita el `#` de cada línea y completa los espacios. `np.round(..., 10) + 0.0` limpia el redondeo y
escribe `0.` en lugar de `-0.`.

```python
V = np.array([[1, 3, 4, 0],
              [1, 1, 2, 3],
              [0, 1, 1, -3],
              [0, 0, 0, 1],
              [1, 2, 3, 0]])            # v1, v2, v3, v4 por columnas
x5 = np.array([3, 1, 1, -4, 2])

# U5 = ____
# print(np.round(U5, 10) + 0.0)
# print("con 2, 3 y 4 columnas:", [gram_schmidt(V[:, :k]).shape[1] for k in (2, 3, 4)])
# print(np.round(____, 10) + 0.0)       # U^T U
# w5 = ____
# print("w =", np.round(w5, 10) + 0.0)
# print("V^T (x - w) =", np.round(____, 10) + 0.0)
# print("distancia:", round(____, 4))
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
[[ 1.  1.  1.]
 [ 1. -1.  0.]
 [ 0.  1. -1.]
 [ 0.  0.  1.]
 [ 1.  0. -1.]]
con 2, 3 y 4 columnas: [2, 2, 3]
[[3. 0. 0.]
 [0. 3. 0.]
 [0. 0. 4.]]
w = [ 2.  1.  2. -1.  3.]
V^T (x - w) = [0. 0. 0. 0.]
distancia: 3.4641
~~~

Una solución:

~~~python
U5 = gram_schmidt(V)
print(np.round(U5, 10) + 0.0)
print("con 2, 3 y 4 columnas:", [gram_schmidt(V[:, :k]).shape[1] for k in (2, 3, 4)])
print(np.round(U5.T @ U5, 10) + 0.0)       # U^T U
w5 = proyectar(U5, x5)
print("w =", np.round(w5, 10) + 0.0)
print("V^T (x - w) =", np.round(V.T @ (x5 - w5), 10) + 0.0)
print("distancia:", round(np.linalg.norm(x5 - w5), 4))
~~~

Vuelven tres columnas: $(1, 1, 0, 0, 1)$, $(1, -1, 1, 0, 0)$ y $(1, 0, -1, 1, -1)$. Con las primeras dos columnas de $V$
salen dos vectores, y con las primeras tres también: la que quitó es $\mathbf{v}_3$. Es
$\mathbf{v}_1 + \mathbf{v}_2$, así que está en el subespacio que generan las dos anteriores y
$\mathbf{u}_3 = \mathbf{0}$. Las columnas que volvieron son, entonces, $\mathbf{u}_1$, $\mathbf{u}_2$ y $\mathbf{u}_4$.

$U^TU$ es diagonal, y `proyectar` sirve. La proyección es $\mathbf{w} = (2, 1, 2, -1, 3)$. Hay cuatro ceros en
$V^T(\mathbf{x} - \mathbf{w})$, uno por cada columna de $V$, también por la que se quitó: lo que queda de $\mathbf{x}$ es
ortogonal a todo $\operatorname{Col} V$. La distancia es $\sqrt{12} \approx 3.4641$.
</details>
<!-- #endregion -->

## Paso 2: A = QR

Las columnas de $Q$ son los $\mathbf{u}_k$ divididos entre sus longitudes. Como $Q^TQ = I$, de $A = QR$ sale
$R = Q^TA$, y eso devuelve `qr_gs`. Después la comparamos con la función de NumPy, `np.linalg.qr`, que usa
otro método.

```python
def qr_gs(A):
    """A = QR por Gram-Schmidt. Solo si las columnas de A son independientes."""
    U = gram_schmidt(A)
    Q = U / np.linalg.norm(U, axis=0)
    return Q, Q.T @ A

Q, R = qr_gs(A)
print(2 * Q)
print(np.round(R, 10) + 0.0)
print("Q R = A:", np.allclose(Q @ R, A))
Q_np, R_np = np.linalg.qr(A)
print("diagonal de R, en NumPy:", np.round(np.diag(R_np), 10))
signos = np.sign(np.diag(R_np))
print("iguales, salvo signos:", np.allclose(Q_np * signos, Q), np.allclose(np.diag(signos) @ R_np, R))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[ 1. -1.  1.]
 [ 1.  1.  1.]
 [ 1.  1. -1.]
 [ 1. -1. -1.]]
[[ 2.  6.  2.]
 [ 0.  4. -3.]
 [ 0.  0.  5.]]
Q R = A: True
diagonal de R, en NumPy: [-2. -4.  5.]
iguales, salvo signos: True True
~~~
</details>

Las dos primeras matrices son $2Q$ y $R$:

$$Q = \frac{1}{2}\begin{pmatrix} 1 & -1 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & -1 \\ 1 & -1 & -1 \end{pmatrix}, \qquad
R = \begin{pmatrix} 2 & 6 & 2 \\ 0 & 4 & -3 \\ 0 & 0 & 5 \end{pmatrix}.$$

En la diagonal de $R$ están las longitudes de $\mathbf{u}_1$, $\mathbf{u}_2$ y $\mathbf{u}_3$: $2$, $4$ y $5$, las raíces de la
diagonal de $U^TU$ en el Paso 1.

La diagonal de NumPy tiene dos signos negativos, y las dos factorizaciones dan $A$. Si cambias el signo de la columna $k$
de $Q$ y también el de la fila $k$ de $R$, el producto $QR$ no cambia. La última línea lo comprueba al multiplicar por
`signos` las columnas de una y las filas de la otra. "La factorización $QR$" es la de diagonal positiva. De aquí en
adelante usamos `np.linalg.qr` cuando los signos no importan.

Ahora un sistema, $A\mathbf{x} = \mathbf{b}$, con $\mathbf{b} = (-2, 5, 10, 3)$. Si $QR\mathbf{x} = \mathbf{b}$, al multiplicar por $Q^T$
queda $R\mathbf{x} = Q^T\mathbf{b}$, que es triangular. La última línea comprueba si $A\mathbf{x}$ da $\mathbf{b}$.
<!-- #endregion -->

```python
b = np.array([-2, 5, 10, 3])
x = np.linalg.solve(R, Q.T @ b)
print("Q^T b =", np.round(Q.T @ b, 10))
print("x =", np.round(x, 10))
print("A x =", np.round(A @ x, 10))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
Q^T b = [ 8.  7. -5.]
x = [ 2.  1. -1.]
A x = [-2.  5. 10.  3.]
~~~
</details>

A mano se resuelve de abajo arriba: $5x_3 = -5$ da $x_3 = -1$; $4x_2 - 3x_3 = 7$ da $x_2 = 1$; y
$2x_1 + 6x_2 + 2x_3 = 8$ da $x_1 = 2$.

La comprobación de $A\mathbf{x}$ hace falta. $R\mathbf{x} = Q^T\mathbf{b}$ tiene solución aunque $\mathbf{b}$ no esté en
$\operatorname{Col} A$, y entonces $A\mathbf{x}$ no es $\mathbf{b}$, sino su proyección sobre $\operatorname{Col} A$. Aquí
$A\mathbf{x} = \mathbf{b}$: el sistema tiene solución, y es $\mathbf{x} = (2, 1, -1)$.
<!-- #endregion -->

**Ahora tú,** con

$$A_2 = \begin{pmatrix} 1 & 3 & 6 \\ 2 & -4 & 5 \\ 0 & 4 & -8 \\ 2 & -2 & 1 \end{pmatrix}, \qquad
\mathbf{b} = (0, -3, 12, 3).$$

**(a)** Halla $Q$ y $R$ con `qr_gs` y comprueba $Q^TQ = I$. La primera línea imprime $3Q$, que no tiene fracciones.

**(b)** ¿Qué signos tiene la diagonal de la $R$ de NumPy? ¿Qué columnas de su $Q$ son distintas de las tuyas?

**(c)** Resuelve $A_2\mathbf{x} = \mathbf{b}$ con la factorización, y comprueba la solución.

```python
A2 = np.array([[1, 3, 6],
               [2, -4, 5],
               [0, 4, -8],
               [2, -2, 1]])
b2 = np.array([0, -3, 12, 3])

# Q2, R2 = ____
# print(np.round(3 * Q2, 10) + 0.0)
# print(np.round(R2, 10) + 0.0)
# print("Q^T Q = I:", np.allclose(____, np.eye(3)))
# print("signos, en NumPy:", np.sign(np.diag(____)))
# x2 = np.linalg.solve(____, ____)
# print("x =", np.round(x2, 10) + 0.0)
# print("A x =", np.round(____, 10) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
[[ 1.  2.  2.]
 [ 2. -1.  0.]
 [ 0.  2. -2.]
 [ 2.  0. -1.]]
[[ 3. -3.  6.]
 [ 0.  6. -3.]
 [ 0.  0.  9.]]
Q^T Q = I: True
signos, en NumPy: [-1.  1.  1.]
x = [ 3.  1. -1.]
A x = [ 0. -3. 12.  3.]
~~~

Una solución:

~~~python
Q2, R2 = qr_gs(A2)
print(np.round(3 * Q2, 10) + 0.0)
print(np.round(R2, 10) + 0.0)
print("Q^T Q = I:", np.allclose(Q2.T @ Q2, np.eye(3)))
print("signos, en NumPy:", np.sign(np.diag(np.linalg.qr(A2)[1])))
x2 = np.linalg.solve(R2, Q2.T @ b2)
print("x =", np.round(x2, 10) + 0.0)
print("A x =", np.round(A2 @ x2, 10) + 0.0)
~~~

**(a)** Salen

$$Q = \frac{1}{3}\begin{pmatrix} 1 & 2 & 2 \\ 2 & -1 & 0 \\ 0 & 2 & -2 \\ 2 & 0 & -1 \end{pmatrix}, \qquad
R = \begin{pmatrix} 3 & -3 & 6 \\ 0 & 6 & -3 \\ 0 & 0 & 9 \end{pmatrix}.$$

**(b)** Los signos son $-$, $+$, $+$. Solo la primera columna de la $Q$ de NumPy es distinta: es la opuesta de la tuya. En
su $R$, la primera fila también tiene los signos opuestos.

**(c)** La solución es $\mathbf{x} = (3, 1, -1)$, y el producto $A_2\mathbf{x}$ da $\mathbf{b}$.
</details>
<!-- #endregion -->

## Paso 3: lo que añade cada medida

Ahora las columnas son datos: $X = [\,\mathbf{1}\ \mathbf{a}\ \mathbf{l}\ \mathbf{p}\,]$, los unos, la aleta, el largo del pico y
su profundidad, en ese orden. La celda divide $R$ entre $\sqrt{n}$, para que los números queden en las unidades de las
medidas. La segunda celda imprime las medias de las columnas: búscalas en $R$.

```python
X = np.column_stack([uno, aleta, largo, profundidad])
Q_x, R_x = qr_gs(X)
print(np.round(R_x / np.sqrt(n), 2) + 0.0)
print("desviaciones, entre n:", X[:, 1:].std(axis=0).round(2))
```

```python
print("medias:", X.mean(axis=0).round(2))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[  1.   200.92  43.92  17.15]
 [  0.    14.04   3.58  -1.15]
 [  0.     0.     4.11   0.39]
 [  0.     0.     0.     1.55]]
desviaciones, entre n: [14.04  5.45  1.97]
~~~

~~~text
medias: [  1.   200.92  43.92  17.15]
~~~
</details>

Lee la matriz por partes:

- **La primera fila** son las medias: $200.92$, $43.92$ y $17.15$ mm. Lo que $\mathbf{1}$ da de una columna es su media.
- **La entrada $(2, 2)$**, $14.04$ mm, es la desviación estándar de la aleta, dividiendo entre $n$. Antes de la aleta solo va
  $\mathbf{1}$, y lo que queda de ella es la aleta centrada.
- **El resto de la diagonal**, $4.11$ y $1.55$ mm, es lo que queda del largo después de $\mathbf{1}$ y la aleta, y de la
  profundidad después de $\mathbf{1}$, la aleta y el largo. Son distancias típicas de cada columna a lo que generan las anteriores.

Las desviaciones del largo y de la profundidad son $5.45$ y $1.97$ mm, mayores que $4.11$ y $1.55$: parte de lo que varían ya
la daban las columnas anteriores. Para decir cuánto, comparamos los cuadrados. La **parte nueva** de una columna, que no sea
constante, después de $\mathbf{1}$ y otras es

$$\frac{r_{kk}^2}{\|\text{la columna centrada}\|^2}, \qquad \text{en por ciento.}$$

Para el largo, $4.11^2 / 5.45^2 \approx 0.569$: un $56.9\%$. En el código, `R[1:, 1:]` es $R$ sin su primera fila ni su primera
columna. Sin la fila de las medias, los cuadrados de cada columna de $R$ suman la longitud al cuadrado de la columna
centrada. Como la función usa cuadrados, los signos de NumPy no importan. La calculamos en dos órdenes.
<!-- #endregion -->

```python
def parte_nueva(columnas):
    """Por ciento de cada columna, centrada, que no dan 1 y las anteriores, si estas son independientes."""
    R = np.linalg.qr(np.column_stack([uno] + columnas))[1]
    return 100 * np.diag(R)[1:]**2 / (R[1:, 1:]**2).sum(axis=0)

print("aleta, largo, profundidad:", parte_nueva([aleta, largo, profundidad]).round(1))
print("largo, aleta, profundidad:", parte_nueva([largo, aleta, profundidad]).round(1))
print("r de aleta y largo:", np.corrcoef(aleta, largo)[0, 1].round(4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
aleta, largo, profundidad: [100.   56.9  62.1]
largo, aleta, profundidad: [100.   56.9  62.1]
r de aleta y largo: 0.6562
~~~
</details>

Los por cientos salen en el orden de la lista, y las dos listas no empiezan igual. Lee primero **por lugar**: las dos filas
son idénticas. Después lee **por medida**:

| Medida | Parte nueva con la aleta primero | Parte nueva con el largo primero |
|---|---|---|
| aleta | $100\%$ | $56.9\%$ |
| largo | $56.9\%$ | $100\%$ |
| profundidad | $62.1\%$ | $62.1\%$ |

La aleta no es "toda nueva" ni el largo "nuevo a medias": el número depende de lo que va antes. Por eso
una parte nueva se da diciendo después de qué columnas.

- La que va primero, después de $\mathbf{1}$, tiene $100\%$.
- La segunda tiene $1 - r^2$, con $r$ la correlación entre las dos: $1 - 0.6562^2 \approx 0.569$. La correlación es la misma
  en los dos sentidos, y por eso se repite el $56.9\%$.
- La profundidad va tercera en las dos listas. Antes de ella están las mismas columnas, aunque en otro orden, y su parte
  nueva no cambia.
<!-- #endregion -->

**Ahora tú,** con la profundidad primero, después el largo y al final la aleta.

**(a)** Calcula las tres partes nuevas.

**(b)** Di con palabras lo que significa el número de la aleta. Cuando iba primero tenía $100\%$.

**(c)** Sin calcular: ¿cuál es la parte nueva de la aleta en el orden largo, profundidad, aleta? ¿Por qué? Después
compruébalo.

```python
# print("profundidad, largo, aleta:", ____)
# print("largo, profundidad, aleta:", ____)
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
profundidad, largo, aleta: [100.   94.5  37.4]
largo, profundidad, aleta: [100.   94.5  37.4]
~~~

Una solución:

~~~python
print("profundidad, largo, aleta:", parte_nueva([profundidad, largo, aleta]).round(1))
print("largo, profundidad, aleta:", parte_nueva([largo, profundidad, aleta]).round(1))
~~~

**(a)** Las partes nuevas son $100\%$, $94.5\%$ y $37.4\%$.

**(b)** De lo que la aleta varía alrededor de su media, $\mathbf{1}$ y las dos medidas del pico dan todo menos un $37.4\%$. Los
datos de la aleta son los mismos que cuando tenía $100\%$. Cambió lo que va antes: entonces solo iba $\mathbf{1}$.

**(c)** El mismo, $37.4\%$. Lo que queda de la aleta depende del subespacio que generan las columnas anteriores, y
$\mathbf{1}, \mathbf{l}, \mathbf{p}$ generan el mismo en cualquier orden
([Ejercicio 10 de la página de ejercicios](l19_exercises_gram_schmidt_qr.qmd)).
</details>
<!-- #endregion -->

## Paso 4: repetida, casi repetida, al azar

¿Qué parte nueva tiene una columna que repite otra? Ponemos tres columnas, una a la vez, después de $\mathbf{1}$ y la masa
en gramos: la masa en kilogramos, la misma redondeada a una décima, y números al azar. Al lado va el rango de las tres
columnas juntas, que dice si la última es o no combinación de las otras dos.

```python
kg = masa / 1000
kg_red = np.round(kg, 1)                                    # redondeada a 0.1 kg (L12)
azar = np.random.default_rng(4031).standard_normal(n)       # numeros al azar
for nombre, columna in [("kg", kg), ("kg redondeada", kg_red), ("azar", azar)]:
    rango = np.linalg.matrix_rank(np.column_stack([uno, masa, columna]))
    print(f"{nombre:14} rango: {rango}   parte nueva: {parte_nueva([masa, columna])[1]:.2f}%")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
kg             rango: 2   parte nueva: 0.00%
kg redondeada  rango: 3   parte nueva: 0.16%
azar           rango: 3   parte nueva: 99.83%
~~~
</details>

- **Los kilogramos exactos** son la masa en gramos por $\frac{1}{1000}$: una combinación de las anteriores. El rango es $2$ y la
  parte nueva, $0$.
- **Los redondeados** ya no son combinación de las otras dos columnas, y el rango sube a $3$, el mismo que
  con la columna al azar. La parte nueva sí las distingue: aquí es un $0.16\%$.
- **La columna al azar** es casi toda nueva, y se hizo sin mirar a los pingüinos. Una parte nueva grande dice que las
  columnas anteriores no dan esa columna; no dice que sirva para algo.

¿Cuánto es ese $0.16\%$, en gramos? Medimos la distancia típica de la columna redondeada a lo que generan $\mathbf{1}$ y los
gramos. `proyectar` pide columnas ortogonales, y las da `gram_schmidt`.
<!-- #endregion -->

```python
U_g = gram_schmidt(np.column_stack([uno, masa]))
d_red = distancia_tipica(kg_red, proyectar(U_g, kg_red))    # en kg
print("distancia tipica:", round(1000 * d_red, 1), "g")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
distancia tipica: 32.2 g
~~~
</details>

Redondear a $0.1$ kg mueve cada masa $50$ g a lo más. Los $32.2$ g que quedan vienen de ahí: lo nuevo de
esta columna es el error de redondeo, no otra información de los pingüinos.
<!-- #endregion -->

**Ahora tú,** con las indicadoras de especie: `S[:, 0]` es Adelie, `S[:, 1]` es Chinstrap y `S[:, 2]` es Gentoo.

**(a)** Calcula la parte nueva de la indicadora de Gentoo después de $\mathbf{1}$, Adelie y Chinstrap. ¿Qué relación entre las
columnas lo dice sin calcular?

**(b)** Calcula la parte nueva de la aleta después de $\mathbf{1}$, Adelie y Chinstrap. Gentoo no entra: `parte_nueva` pide que
las columnas anteriores sean independientes. Di con palabras lo que significa el número.

**(c)** ¿Cambiaría el número de la aleta con Gentoo en el lugar de Chinstrap? Decide primero y comprueba después.

```python
# print(f"Gentoo: {parte_nueva(____)[2]:.2f}%")
# print(f"aleta, con Adelie y Chinstrap: {parte_nueva(____)[2]:.1f}%")
# print(f"aleta, con Adelie y Gentoo: {parte_nueva(____)[2]:.1f}%")
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
Gentoo: 0.00%
aleta, con Adelie y Chinstrap: 22.2%
aleta, con Adelie y Gentoo: 22.2%
~~~

Una solución:

~~~python
print(f"Gentoo: {parte_nueva([S[:, 0], S[:, 1], S[:, 2]])[2]:.2f}%")
print(f"aleta, con Adelie y Chinstrap: {parte_nueva([S[:, 0], S[:, 1], aleta])[2]:.1f}%")
print(f"aleta, con Adelie y Gentoo: {parte_nueva([S[:, 0], S[:, 2], aleta])[2]:.1f}%")
~~~

**(a)** Es $0$. Cada pingüino es de una sola especie, así que las tres indicadoras suman $\mathbf{1}$. La de Gentoo es
$\mathbf{1}$ menos las otras dos: una combinación de las columnas anteriores.

**(b)** Un $22.2\%$. De lo que la aleta varía alrededor de su media, eso es lo que la especie no da. El resto, un
$77.8\%$, lo dan las medias de las tres especies.

**(c)** No. Con $\mathbf{1}$ y dos de las indicadoras, la tercera sale por resta. Las columnas anteriores generan el mismo
subespacio, $\operatorname{Col} S$, y lo que queda de la aleta es lo mismo.
</details>
<!-- #endregion -->

## Tu turno

### Ejercicio 1: ¿cuál medida sobra?

De la aleta, el largo y la profundidad solo pueden quedarse dos. ¿Cuál quitas?

**(a)** Calcula la parte nueva de cada medida cuando va al final, después de $\mathbf{1}$ y las otras dos. ¿Cuál quitarías por
ese número?

**(b)** El vector que nos interesa es la masa $\mathbf{m}$. Calcula su distancia típica a lo que generan $\mathbf{1}$ y las tres
medidas. Repítelo sin cada una de ellas, por turno.

**(c)** ¿Eligen lo mismo (a) y (b)? ¿Cuál de los dos números contesta "qué dos medidas conservo para quedar cerca de la
masa"? ¿Qué pregunta contesta el otro?

**Pista:** para (b), una base ortogonal con `gram_schmidt` y después `proyectar`. Si `quedan` es una lista con dos medidas,
`[uno] + quedan` es la lista de las tres columnas.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
con las tres: 391.1 g
aleta        parte nueva: 37.4%   la masa, sin ella: 582.5 g
largo        parte nueva: 53.6%   la masa, sin ella: 391.5 g
profundidad  parte nueva: 62.1%   la masa, sin ella: 392.3 g
~~~

Una solución:

~~~python
def distancia_masa(columnas):
    U_c = gram_schmidt(np.column_stack([uno] + columnas))
    return distancia_tipica(masa, proyectar(U_c, masa))

print(f"con las tres: {distancia_masa([aleta, largo, profundidad]):.1f} g")
for nombre, sale, quedan in [("aleta", aleta, [largo, profundidad]),
                             ("largo", largo, [aleta, profundidad]),
                             ("profundidad", profundidad, [aleta, largo])]:
    nueva = parte_nueva(quedan + [sale])[2]
    print(f"{nombre:12} parte nueva: {nueva:.1f}%   la masa, sin ella: {distancia_masa(quedan):.1f} g")
~~~

**(a)** La aleta tiene la menor, $37.4\%$, frente a $53.6\%$ del largo y $62.1\%$ de la profundidad. Por ese número saldría la
aleta.

**(b)** Con las tres, la masa queda a $391.1$ g. Sin la aleta, a $582.5$ g. Sin el largo, a $391.5$ g, y sin la profundidad,
a $392.3$ g.

**(c)** No. Sin la aleta la masa queda mucho más lejos, y es la que (a) quitaría. La pregunta sobre la masa la contesta (b):
sale el largo, aunque por poco: sin la profundidad la distancia es casi la misma, $392.3$ g. El número de (a) contesta otra
pregunta: cuál de las tres medidas dan mejor las otras dos. En esa cuenta la masa no aparece.
</details>
<!-- #endregion -->

### Ejercicio 2: una factorización, tres sistemas

¿Hay un polinomio $x_1 + x_2t + x_3t^2$ que tome los valores $\mathbf{b}$ en $t = 0, 1, 2, 3, 4$? Contéstalo para tres vectores:
$(2, 2, 4, 8, 14)$, $(3, 5, 7, 9, 11)$ y $(1, 2, 2, 6, 9)$.

**(a)** Escribe la matriz $A$, de columnas $1$, $t$ y $t^2$ evaluadas en los cinco puntos, y calcula una sola factorización $QR$.

**(b)** Resuelve $R\mathbf{x} = Q^T\mathbf{b}$ para los tres a la vez: pon los tres $\mathbf{b}$ como columnas de una matriz $B$.

**(c)** Compara $A\mathbf{x}$ con cada $\mathbf{b}$. ¿Cuáles tienen polinomio? Para el que no, ¿qué es $A\mathbf{x}$, y a qué distancia
está de $\mathbf{b}$?

**Pista:** `np.linalg.solve` acepta una matriz a la derecha y resuelve un sistema por columna. Llama `A3`, `Q3`, `R3` y `X3` a
las matrices, para no borrar las de antes.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
soluciones, por columnas:
[[ 2.      3.      1.1429]
 [-1.      2.     -0.2857]
 [ 1.      0.      0.5714]]
A x, por columnas:
[[ 2.      3.      1.1429]
 [ 2.      5.      1.4286]
 [ 4.      7.      2.8571]
 [ 8.      9.      5.4286]
 [14.     11.      9.1429]]
distancias: [0.     0.     1.1952]
~~~

Una solución:

~~~python
t = np.arange(5)
A3 = np.column_stack([np.ones(5), t, t**2])
Q3, R3 = np.linalg.qr(A3)
B = np.column_stack([[2, 2, 4, 8, 14], [3, 5, 7, 9, 11], [1, 2, 2, 6, 9]])
X3 = np.linalg.solve(R3, Q3.T @ B)
print("soluciones, por columnas:")
print(X3.round(4) + 0.0)
print("A x, por columnas:")
print((A3 @ X3).round(4) + 0.0)
print("distancias:", np.linalg.norm(B - A3 @ X3, axis=0).round(4))
~~~

**(a)** y **(b)** La factorización depende solo de $A$, y sirve para los tres $\mathbf{b}$. Las soluciones de
$R\mathbf{x} = Q^T\mathbf{b}$ son $(2, -1, 1)$, $(3, 2, 0)$ y, redondeada, $(1.1429, -0.2857, 0.5714)$.

**(c)** Los dos primeros tienen polinomio, porque $A\mathbf{x} = \mathbf{b}$: son $2 - t + t^2$ y $3 + 2t$, este de grado $1$. El
tercero no está en $\operatorname{Col} A$, y ningún polinomio de grado a lo más $2$ toma esos cinco valores. En su caso $A\mathbf{x}$ es
la proyección de $\mathbf{b}$ sobre $\operatorname{Col} A$, $(1.1429, 1.4286, 2.8571, 5.4286, 9.1429)$, a distancia $1.1952$.

Ese tercer $\mathbf{x}$ no resuelve el sistema, pero también sirve: la próxima lección dice para qué.
</details>
<!-- #endregion -->

### Ejercicio 3: una Q impecable

Sea $A_4 = [\,\mathbf{1}\ S\,]$, los unos y las tres indicadoras de especie. `np.linalg.qr(A4)` devuelve $Q_4$ y $R_4$. Alguien
afirma: "$Q_4^TQ_4 = I$ y $Q_4R_4 = A_4$, así que las cuatro columnas de $Q_4$ son una base ortonormal de
$\operatorname{Col} A_4$, y $Q_4Q_4^T$ proyecta sobre ese subespacio".

**(a)** Comprueba las dos igualdades.

**(b)** Calcula el rango de $A_4$ y la diagonal de $R_4$, redondeada a 4 decimales. ¿Qué dicen?

**(c)** Calcula la distancia de la cuarta columna de $Q_4$ a $\operatorname{Col} S$, que es el mismo subespacio que
$\operatorname{Col} A_4$. ¿Es cierta la afirmación?

**(d)** Repárala: construye con `gram_schmidt` una base ortonormal de $\operatorname{Col} A_4$.

**Pista:** las columnas de $S$ ya son ortogonales, así que `proyectar(S, q)` sirve en (c).

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
Q^T Q = I: True   Q R = A: True
rango: 3   diagonal de R: [-18.4932  -9.1832   6.6174   0.    ]
distancia de la cuarta columna a Col S: 1.0000
columnas que devuelve gram_schmidt: 3
Q^T Q = I: True   Q Q^T A = A: True
~~~

Una solución:

~~~python
A4 = np.column_stack([uno, S])
Q4, R4 = np.linalg.qr(A4)
print("Q^T Q = I:", np.allclose(Q4.T @ Q4, np.eye(4)), "  Q R = A:", np.allclose(Q4 @ R4, A4))
print("rango:", np.linalg.matrix_rank(A4), "  diagonal de R:", np.diag(R4).round(4) + 0.0)
q = Q4[:, 3]
print(f"distancia de la cuarta columna a Col S: {np.linalg.norm(q - proyectar(S, q)):.4f}")
U_4 = gram_schmidt(A4)
Q_b = U_4 / np.linalg.norm(U_4, axis=0)
print("columnas que devuelve gram_schmidt:", U_4.shape[1])
print("Q^T Q = I:", np.allclose(Q_b.T @ Q_b, np.eye(3)), "  Q Q^T A = A:", np.allclose(Q_b @ Q_b.T @ A4, A4))
~~~

**(a)** Las dos igualdades se cumplen.

**(b)** El rango es $3$, con cuatro columnas, y la última entrada de la diagonal es $0$: la columna de Gentoo no añade nada a
las anteriores. Es lo que viste en el Paso 4, porque las tres indicadoras suman $\mathbf{1}$.

**(c)** La distancia es $1.0000$, toda la longitud de esa columna: la cuarta columna de $Q_4$ es ortogonal al subespacio, y no
está en él. La afirmación es falsa. $\operatorname{Col} A_4$ tiene dimensión $3$, y cuatro vectores no pueden ser una base suya. Además,
$Q_4Q_4^T$ proyecta sobre un subespacio más grande, de dimensión $4$.

Las igualdades de (a) no bastan: también hay que ver que las columnas de $A$ sean independientes, o que la diagonal de $R$ no
tenga ceros.

**(d)** Vuelven tres columnas. Divididas entre sus longitudes, son una base ortonormal de $\operatorname{Col} A_4$. La última
comprobación, $QQ^TA_4 = A_4$, dice que las cuatro columnas de $A_4$ están en lo que generan.
</details>
<!-- #endregion -->

## Resumen

- `gram_schmidt(V)` construye una base ortogonal de $\operatorname{Col} V$: a cada columna le resta sus proyecciones sobre los
  $\mathbf{u}$ anteriores. Si no queda nada, la columna era combinación lineal de las anteriores, y la quita. Con esa base,
  `proyectar` sirve para cualquier $\operatorname{Col} V$ que no sea $\{\mathbf{0}\}$.
- $A = QR$ es el mismo trabajo, escrito como un producto. `np.linalg.qr` puede dar otros signos en las columnas de $Q$ y
  las filas de $R$; el producto es el mismo.
- $R\mathbf{x} = Q^T\mathbf{b}$ resuelve $A\mathbf{x} = \mathbf{b}$ cuando hay solución. Comprueba $A\mathbf{x}$: si no da $\mathbf{b}$, es su
  proyección sobre $\operatorname{Col} A$.
- En la $R$ de una tabla que empieza con $\mathbf{1}$, dividida entre $\sqrt{n}$ y con diagonal positiva, la primera fila son las
  medias, y la diagonal, después del primer $1$, es lo que queda de cada medida después de las anteriores.
- La parte nueva de una columna depende de las que van antes. No dice si la columna sirve para acercarse a otro
  vector: eso se mide con la distancia a ese vector.
- Antes de confiar en una $Q$, mira la diagonal de $R$: un $0$ avisa que sobra una columna.
- La próxima lección toma el caso que aquí quedó abierto: un $\mathbf{b}$ que no está en $\operatorname{Col} A$, y para qué sirve el
  $\mathbf{x}$ de $R\mathbf{x} = Q^T\mathbf{b}$.
