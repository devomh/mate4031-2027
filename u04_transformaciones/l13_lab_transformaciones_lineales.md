---
title: "Lab: Transformaciones lineales, su matriz estándar, núcleo e imagen"
unit: "IV"
lesson: 13
type: lab
tags: [transformación lineal, matriz estándar, rotación, reflexión, escalamiento, cizalla, proyección, núcleo, imagen, numpy, sympy, matplotlib, pinguinos]
difficulty: introductory
duration: "90 mins"
---

# Lab: Transformaciones lineales, su matriz estándar, núcleo e imagen

**Meta:** dibujar lo que una matriz de $2 \times 2$ le hace al cuadrado y a la circunferencia
unitarios; construir la matriz estándar de una transformación escrita como función de Python y
buscar contraejemplos de linealidad; calcular con SymPy el núcleo y la imagen y decidir si una
transformación es uno a uno o sobre; y transformar la nube de los pingüinos para ver qué se conserva
y qué se pierde. Acompaña a la página de conceptos
[Transformaciones lineales, su matriz estándar, núcleo e imagen](l13_concept_transformaciones_lineales.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u04_transformaciones/l13_lab_transformaciones_lineales.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy, pandas, SymPy y Matplotlib. La celda también
carga los pingüinos de Palmer (licencia CC0), la misma copia de la Unidad I. Ejecútala cada vez que
abras el laboratorio.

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
aleta = completos["flipper_length_mm"].to_numpy()
masa = completos["body_mass_g"].to_numpy()
n = len(completos)

print("pinguinos:", n)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos: 342
~~~
</details>

Los 342 pingüinos con las cuatro medidas, como en la Unidad III. El paso 3 usa la aleta y el paso 4,
la aleta y la masa.
<!-- #endregion -->

## Paso 1: lo que una matriz le hace al plano

La función `plot_transform(A, puntos=None, ax=None, titulo=None)` dibuja en gris el cuadrado
unitario (de esquinas $(0, 0)$, $(1, 0)$, $(1, 1)$ y $(0, 1)$) y la circunferencia unitaria, y en
anaranjado sus imágenes por $A$. Las dos flechas son $A\mathbf{e}_1$ (azul) y $A\mathbf{e}_2$
(roja), es decir, las dos columnas de $A$. Si se le da una nube de puntos, una observación por fila,
dibuja también la nube (gris) y su imagen (morada). Lo nuevo, línea por línea:

- `np.linspace(0, 2 * np.pi, 200)` da 200 ángulos de $0$ a $2\pi$, y `np.cos`, `np.sin` los
  convierten en puntos $(\cos t, \operatorname{sen} t)$ de la circunferencia unitaria.
- Cada punto es una **fila**, así que la imagen de todos los puntos a la vez es `puntos @ A.T`:
  la fila $\mathbf{z}^T$ pasa a $(A\mathbf{z})^T = \mathbf{z}^T A^T$.
- `ax.fill(x, y)` rellena el polígono de esas esquinas; `ax.arrow(0, 0, dx, dy)` dibuja una
  flecha desde el origen; `ax.set_aspect("equal")` usa la misma escala en los dos ejes, para que
  una circunferencia se vea redonda; `ax.set_title` le pone título al dibujo.

```python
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

El catálogo de la página de conceptos, con entradas exactas donde se puede. `rotacion(grados)` arma
la matriz de rotación $\begin{pmatrix} \cos\theta & -\operatorname{sen}\theta \\ \operatorname{sen}\theta & \cos\theta \end{pmatrix}$;
`np.radians` pasa de grados a radianes, que es lo que esperan `np.cos` y `np.sin`. La proyección
sobre la recta de la dirección unitaria $\mathbf{w} = (3/5, 4/5)$ tiene matriz
$\mathbf{w}\mathbf{w}^T$, que `np.outer(w, w)` calcula: la entrada $(i, j)$ es $w_i w_j$.
`np.diag` con una lista arma la matriz diagonal; con una matriz, como en la L05, saca su diagonal.
La celda aplica cada matriz a $\mathbf{p} = (2, 1)$, cuya norma al cuadrado es 5.

```python
def rotacion(grados):
    t = np.radians(grados)
    return np.array([[np.cos(t), -np.sin(t)],
                     [np.sin(t), np.cos(t)]])


w = np.array([3, 4]) / 5                     # una direccion unitaria
catalogo = {
    "rotacion (3/5, 4/5)": np.array([[3, -4], [4, 3]]) / 5,
    "rotacion 90": rotacion(90),
    "reflexion eje x": np.array([[1, 0], [0, -1]]),
    "reflexion eje y": np.array([[-1, 0], [0, 1]]),
    "reflexion y = x": np.array([[0, 1], [1, 0]]),
    "escala diag(2, 1/2)": np.diag([2, 0.5]),
    "cizalla (1 1; 0 1)": np.array([[1, 1], [0, 1]]),
    "proyeccion sobre w": np.outer(w, w),
}
p = np.array([2, 1])
for nombre, A in catalogo.items():
    Ap = A @ p
    print(f"{nombre:22s} A(2, 1) = {np.round(Ap, 4)}   norma^2: 5 -> {np.round(Ap @ Ap, 4)}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
rotacion (3/5, 4/5)    A(2, 1) = [0.4 2.2]   norma^2: 5 -> 5.0
rotacion 90            A(2, 1) = [-1.  2.]   norma^2: 5 -> 5.0
reflexion eje x        A(2, 1) = [ 2 -1]   norma^2: 5 -> 5
reflexion eje y        A(2, 1) = [-2  1]   norma^2: 5 -> 5
reflexion y = x        A(2, 1) = [1 2]   norma^2: 5 -> 5
escala diag(2, 1/2)    A(2, 1) = [4.  0.5]   norma^2: 5 -> 16.25
cizalla (1 1; 0 1)     A(2, 1) = [3 1]   norma^2: 5 -> 10
proyeccion sobre w     A(2, 1) = [1.2 1.6]   norma^2: 5 -> 4.0
~~~
</details>

Las dos rotaciones y las tres reflexiones conservan la norma al cuadrado, 5. La escala la lleva a
$65/4 = 16.25$ y la cizalla a 10. La proyección da $(\mathbf{w} \cdot \mathbf{p})\,\mathbf{w} = 2\mathbf{w}
= (6/5, 8/5)$, más corto. La rotación con $\cos\theta = 3/5$ y $\operatorname{sen}\theta = 4/5$ lleva
$(2, 1)$ a $(2/5, 11/5)$.
<!-- #endregion -->

Ahora los ocho dibujos. `plt.subplots(2, 4)` da una cuadrícula de ocho ejes; `ejes.flat` los
recorre en orden, y `zip` los empareja con las matrices del catálogo. `ax.set_xlim` y `ax.set_ylim`
fijan el rango de cada eje: con el mismo rango en los ocho, los dibujos tienen la misma escala y se
pueden comparar. `layout="constrained"` acomoda los dibujos para que los títulos y los números de los
ejes no se encimen.

```python
fig, ejes = plt.subplots(2, 4, figsize=(12, 6.5), layout="constrained")
for ax, (nombre, A) in zip(ejes.flat, catalogo.items()):
    plot_transform(A, ax=ax, titulo=nombre)
    ax.set_xlim(-2.2, 2.2)      # el mismo rango en los ocho dibujos
    ax.set_ylim(-2.2, 2.2)
plt.show()
```

<!-- #region -->
Cada dibujo se lee en su matriz:

- **Rotaciones:** las flechas siguen siendo perpendiculares y de largo 1; el cuadrado gira entero y
  la circunferencia queda sobre sí misma. En la rotación por $90^\circ$, $\mathbf{e}_1$ va a
  $\mathbf{e}_2$ y $\mathbf{e}_2$ va a $-\mathbf{e}_1$: las columnas $(0, 1)$ y $(-1, 0)$.
- **Reflexiones:** el cuadrado aparece del otro lado del eje o de la recta $y = x$; la
  circunferencia, otra vez, queda sobre sí misma.
- **Escala $\operatorname{diag}(2, 1/2)$:** el cuadrado se vuelve un rectángulo de $2 \times 1/2$ y
  la circunferencia, una elipse de semiejes 2 y $1/2$.
- **Cizalla:** $\mathbf{e}_1$ no se mueve y $\mathbf{e}_2$ va a $(1, 1)$; el cuadrado se inclina
  hasta el paralelogramo de esquinas $(0, 0)$, $(1, 0)$, $(2, 1)$, $(1, 1)$, y la circunferencia se
  vuelve una elipse inclinada.
- **Proyección:** las dos flechas, $(9/25, 12/25)$ y $(12/25, 16/25)$, caen sobre la recta de
  $\mathbf{w}$; el cuadrado y la circunferencia se aplastan en un segmento de esa recta.
<!-- #endregion -->

**Completa:** la rotación que deshace la de $\cos\theta = 3/5$, $\operatorname{sen}\theta = 4/5$. El
ángulo es $\theta = \arccos(3/5)$ en grados (`np.degrees(np.arccos(...))`, como en la L03).
Comprueba que la rotación por $-\theta$ es la inversa de esa matriz (L08) y que coincide con su
transpuesta. Quita los `#` y completa.

```python
# R35 = catalogo["rotacion (3/5, 4/5)"]
# theta = np.degrees(np.arccos(3 / 5))
# print("theta:", round(theta, 2), "grados")
# print("rotacion(-theta) es la inversa:", np.allclose(rotacion(____), np.linalg.inv(R35)))
# print("y es la transpuesta:", np.allclose(rotacion(-theta), ____))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
theta: 53.13 grados
rotacion(-theta) es la inversa: True
y es la transpuesta: True
~~~

Una solución:

~~~python
R35 = catalogo["rotacion (3/5, 4/5)"]
theta = np.degrees(np.arccos(3 / 5))
print("theta:", round(theta, 2), "grados")
print("rotacion(-theta) es la inversa:", np.allclose(rotacion(-theta), np.linalg.inv(R35)))
print("y es la transpuesta:", np.allclose(rotacion(-theta), R35.T))
~~~

Girar $53.13^\circ$ hacia el otro lado devuelve cada vector a su lugar, así que esa rotación es la
inversa. Que la inversa sea la transpuesta es una propiedad de las rotaciones que la Unidad V
estudia (las matrices ortogonales). Con el ángulo redondeado, `rotacion(-53.13)`, `np.allclose`
también da `True`: la diferencia, del orden de $10^{-6}$, cabe en su tolerancia.
</details>
<!-- #endregion -->

## Paso 2: la matriz estándar de una función

Una transformación de $\mathbb{R}^n$ en $\mathbb{R}^m$ se puede escribir como una función de Python
que recibe un arreglo y devuelve otro. Si es lineal, su matriz estándar tiene por columnas
$T(\mathbf{e}_1), \ldots, T(\mathbf{e}_n)$. Las filas de `np.eye(n)` son justamente
$\mathbf{e}_1, \ldots, \mathbf{e}_n$, así que `[T(e) for e in np.eye(n)]` es la lista de las
imágenes, y `np.column_stack` las pone como columnas. El ejemplo es la transformación de la página
de conceptos, $T(x_1, x_2, x_3) = (x_1 + 2x_2 - x_3,\ 2x_1 + 4x_2 + x_3)$.

```python
def matriz_estandar(T, n):
    """La matriz cuyas columnas son T(e1), ..., T(en)."""
    return np.column_stack([T(e) for e in np.eye(n)])


def T(x):
    return np.array([x[0] + 2 * x[1] - x[2], 2 * x[0] + 4 * x[1] + x[2]])


A = matriz_estandar(T, 3)
print(A)
x = np.array([1, -1, 2])
print("T(x) =", T(x), "  A @ x =", A @ x)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[ 1.  2. -1.]
 [ 2.  4.  1.]]
T(x) = [-3  0]   A @ x = [-3.  0.]
~~~
</details>

$A$ es de $2 \times 3$: tres columnas porque el dominio es $\mathbb{R}^3$, dos filas porque el
codominio es $\mathbb{R}^2$. La fórmula y el producto dan la misma imagen de $(1, -1, 2)$,
$(-3, 0)$ (con punto en `A @ x` porque `np.eye` da números decimales).

`matriz_estandar` arma una matriz con **cualquier** función, sea lineal o no: si $T$ no es lineal,
la matriz que devuelve no reproduce $T$. Antes hay que saber si $T$ es lineal. `prueba_lineal`
busca un contraejemplo como lo hizo `buscar_contraejemplo` en la L09: escoge al azar vectores
enteros $\mathbf{u}$, $\mathbf{v}$ y un escalar $c$, y compara $T(\mathbf{u} + \mathbf{v})$ con
$T(\mathbf{u}) + T(\mathbf{v})$ y $T(c\mathbf{u})$ con $cT(\mathbf{u})$ (con `np.allclose`, por el
redondeo). Cada llamada arma su propio generador con la semilla `semilla`, así que prueba siempre los
mismos pares, en el mismo orden. Las otras tres funciones son una traslación, $\mathbf{x} + (1, 0)$; el cuadrado de la
primera componente, $(x_1^2, x_2)$; y estandarizar un vector de $\mathbb{R}^5$ (L04).
<!-- #endregion -->

```python
def prueba_lineal(T, n, pruebas=100, semilla=0):
    """Busca un par u, v o un escalar c en que T falle; no puede probar que T es lineal."""
    rng = np.random.default_rng(semilla)
    for _ in range(pruebas):
        u = rng.integers(-5, 6, size=n)
        v = rng.integers(-5, 6, size=n)
        c = int(rng.integers(2, 6))
        if not np.allclose(T(u + v), T(u) + T(v)):
            return f"falla la suma: u = {u.tolist()}, v = {v.tolist()}"
        if not np.allclose(T(c * u), c * T(u)):
            return f"falla el multiplo: c = {c}, u = {u.tolist()}"
    return f"ningun contraejemplo en {pruebas} pruebas"


def traslacion(x):
    return x + np.array([1, 0])


def cuadrado_x1(x):
    return np.array([x[0] ** 2, x[1]])


def estandarizar(x):
    return (x - x.mean()) / x.std(ddof=1)


print("T:          ", prueba_lineal(T, 3))
print("traslacion: ", prueba_lineal(traslacion, 2))
print("cuadrado:   ", prueba_lineal(cuadrado_x1, 2))
print("estandarizar:", prueba_lineal(estandarizar, 5))
cero = np.array([0, 0])
print("T(0) de la traslacion:", traslacion(cero), "  del cuadrado:", cuadrado_x1(cero))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
T:           ningun contraejemplo en 100 pruebas
traslacion:  falla la suma: u = [4, 2], v = [0, -3]
cuadrado:    falla el multiplo: c = 3, u = [4, 2]
estandarizar: falla la suma: u = [4, 2, 0, -3, -2], v = [-5, -5, -5, -4, 3]
T(0) de la traslacion: [1 0]   del cuadrado: [0 0]
~~~
</details>

- Las tres fallan en el primer par que se prueba. La traslación y la estandarización fallan la suma.
  El cuadrado pasa la suma, porque ahí $v_1 = 0$ y $(4 + 0)^2 = 4^2 + 0^2$, y falla el múltiplo:
  $(3 \cdot 4)^2 = 144$ y $3 \cdot 4^2 = 48$. Cada contraejemplo **prueba** que la función no es
  lineal: basta uno.
- Para $T$ no aparece ninguno en 100 pruebas, y eso **no prueba** que $T$ sea lineal: solo dice que
  ninguna de esas 100 pruebas falló. La prueba es la de la página de conceptos ($T(\mathbf{x}) =
  A\mathbf{x}$ y la linealidad del producto, L05).
- El cuadrado manda $\mathbf{0}$ a $\mathbf{0}$ y aun así no es lineal: $T(\mathbf{0}) = \mathbf{0}$
  no basta. La traslación ni siquiera cumple eso.
<!-- #endregion -->

**Completa:** centrar un vector de $\mathbb{R}^5$, $\mathbf{x} \mapsto \mathbf{x} - \bar{x}\,\mathbf{1}$
(L04), es lineal. Halla su matriz con `matriz_estandar` y compárala con
$I - \frac{1}{5}\mathbf{1}\mathbf{1}^T$, que en NumPy es `np.eye(5) - np.ones((5, 5)) / 5`.
Quita los `#` y completa.

```python
# def centrar(x):
#     return x - x.mean()
#
#
# C5 = matriz_estandar(____, 5)
# print(np.round(C5, 2))
# print("igual a I - 1 1^T / 5:", np.allclose(C5, ____))
# print("prueba:", prueba_lineal(centrar, 5))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[ 0.8 -0.2 -0.2 -0.2 -0.2]
 [-0.2  0.8 -0.2 -0.2 -0.2]
 [-0.2 -0.2  0.8 -0.2 -0.2]
 [-0.2 -0.2 -0.2  0.8 -0.2]
 [-0.2 -0.2 -0.2 -0.2  0.8]]
igual a I - 1 1^T / 5: True
prueba: ningun contraejemplo en 100 pruebas
~~~

Una solución:

~~~python
def centrar(x):
    return x - x.mean()


C5 = matriz_estandar(centrar, 5)
print(np.round(C5, 2))
print("igual a I - 1 1^T / 5:", np.allclose(C5, np.eye(5) - np.ones((5, 5)) / 5))
print("prueba:", prueba_lineal(centrar, 5))
~~~

Centrar $\mathbf{e}_1$ da $(1 - 1/5, -1/5, -1/5, -1/5, -1/5) = (0.8, -0.2, -0.2, -0.2, -0.2)$, la
primera columna. Centrar resta una media, y aun así es lineal: la media de $\mathbf{u} + \mathbf{v}$
es la suma de las medias, y la de $c\mathbf{u}$ es $c$ veces la de $\mathbf{u}$. Estandarizar, en
cambio, también divide entre la desviación estándar, que no se comporta así. (Con otra `semilla`,
`prueba_lineal` prueba otros vectores; el veredicto no cambia.)
</details>
<!-- #endregion -->

## Paso 3: núcleo e imagen con SymPy

Para $T(\mathbf{x}) = A\mathbf{x}$, el núcleo es $\operatorname{Nul} A$ y la imagen es
$\operatorname{Col} A$, así que las herramientas de la L11 y la L12 los calculan. `nucleo_imagen`
imprime el rango, una base del núcleo (`A.nullspace()`), las columnas pivote que forman una base de
la imagen (`A.rref()[1]` da sus índices, contados desde 0; la función les suma 1) y las dos
decisiones: $T$ es uno a uno si el rango es $n$, y sobre $\mathbb{R}^m$ si el rango es $m$. La
función escribe `A` en cada línea: así llama a la matriz que recibe.

Las cinco matrices: la $A$ de $2 \times 3$ del paso 2; la proyección $P$ sobre la recta de
$\mathbf{w} = (3/5, 4/5)$; $E$, la de $(x_1, x_2) \mapsto (x_1, x_2, x_1 + x_2)$; la rotación $R$ con
$\cos\theta = 3/5$; y $C = I - \frac{1}{3}\mathbf{1}\mathbf{1}^T$, la que centra en $\mathbb{R}^3$.

```python
def nucleo_imagen(nombre, A):
    """Rango, una base del nucleo y una de la imagen de x -> Ax; uno a uno y sobre por el rango."""
    m, n = A.shape
    r = A.rank()
    nucleo = [list(v) for v in A.nullspace()]
    pivotes = [j + 1 for j in A.rref()[1]]
    print(f"{nombre} ({m} x {n}): rango {r}")
    print(f"   Nuc T: dim {len(nucleo)}, base {nucleo}")
    print(f"   Im T:  dim {r}, base: las columnas {pivotes} de A")
    print(f"   dim Nuc + dim Im = {len(nucleo) + r} = n;  uno a uno: {r == n};  sobre R^{m}: {r == m}")


A = sp.Matrix([[1, 2, -1],
               [2, 4, 1]])
P = sp.Matrix([[9, 12],
               [12, 16]]) / 25
E = sp.Matrix([[1, 0],
               [0, 1],
               [1, 1]])
R = sp.Matrix([[3, -4],
               [4, 3]]) / 5
C = sp.eye(3) - sp.ones(3, 3) / 3
for nombre, matriz in [("A", A), ("P", P), ("E", E), ("R", R), ("C", C)]:
    nucleo_imagen(nombre, matriz)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
A (2 x 3): rango 2
   Nuc T: dim 1, base [[-2, 1, 0]]
   Im T:  dim 2, base: las columnas [1, 3] de A
   dim Nuc + dim Im = 3 = n;  uno a uno: False;  sobre R^2: True
P (2 x 2): rango 1
   Nuc T: dim 1, base [[-4/3, 1]]
   Im T:  dim 1, base: las columnas [1] de A
   dim Nuc + dim Im = 2 = n;  uno a uno: False;  sobre R^2: False
E (3 x 2): rango 2
   Nuc T: dim 0, base []
   Im T:  dim 2, base: las columnas [1, 2] de A
   dim Nuc + dim Im = 2 = n;  uno a uno: True;  sobre R^3: False
R (2 x 2): rango 2
   Nuc T: dim 0, base []
   Im T:  dim 2, base: las columnas [1, 2] de A
   dim Nuc + dim Im = 2 = n;  uno a uno: True;  sobre R^2: True
C (3 x 3): rango 2
   Nuc T: dim 1, base [[1, 1, 1]]
   Im T:  dim 2, base: las columnas [1, 2] de A
   dim Nuc + dim Im = 3 = n;  uno a uno: False;  sobre R^3: False
~~~
</details>

Las cuatro combinaciones aparecen:

- $A$ es sobre $\mathbb{R}^2$ y no es uno a uno: su núcleo es $\operatorname{Gen}\{(-2, 1, 0)\}$,
  porque $T(\mathbf{e}_2) = 2T(\mathbf{e}_1)$.
- $E$ es uno a uno y no es sobre $\mathbb{R}^3$: su imagen es un plano de $\mathbb{R}^3$.
- $R$ es las dos cosas.
- $P$ no es ninguna: su núcleo es la recta de $(-4/3, 1)$, un múltiplo de $(-4, 3)$, la dirección
  perpendicular a $\mathbf{w}$, y su imagen es la recta de su primera columna,
  $(9/25, 12/25) = \frac{3}{5}\mathbf{w}$. $C$ tampoco: su núcleo es $\operatorname{Gen}\{\mathbf{1}\}$.

En las cinco, la dimensión del núcleo más la de la imagen es $n$, el número de columnas: el teorema
de rango y nulidad de la L12.
<!-- #endregion -->

**Completa:** la transformación de los pesos a las predicciones, $\mathbf{w} \mapsto X\mathbf{w}$,
para $X = [\mathbf{1}\ \mathbf{a}]$ y para $X = [\mathbf{1}\ \mathbf{a}_{\text{mm}}\ \mathbf{a}_{\text{cm}}]$
(la aleta en milímetros y en centímetros, L11). Halla el núcleo y la imagen de cada una y comprueba
que los pesos $\mathbf{w}_1 = (-5800, 50, 0)$ y $\mathbf{w}_2 = (-5800, 40, 100)$ dan las mismas
342 predicciones. La aleta entra como enteros (`astype(int)`) para que SymPy trabaje con números
exactos. Quita los `#` y completa.

```python
# a_mm = sp.Matrix(aleta.astype(int))
# X2 = sp.Matrix.hstack(sp.ones(n, 1), a_mm)
# X3 = sp.Matrix.hstack(sp.ones(n, 1), a_mm, ____)
# nucleo_imagen("[1 a]", X2)
# nucleo_imagen("[1 a_mm a_cm]", X3)
# w1 = sp.Matrix([-5800, 50, 0])
# w2 = sp.Matrix([-5800, 40, 100])
# print("X3 w1 == X3 w2:", ____, "  primeras predicciones:", (X3 @ w1)[0], (X3 @ w2)[0])
# print("w2 - w1 =", list(w2 - w1))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[1 a] (342 x 2): rango 2
   Nuc T: dim 0, base []
   Im T:  dim 2, base: las columnas [1, 2] de A
   dim Nuc + dim Im = 2 = n;  uno a uno: True;  sobre R^342: False
[1 a_mm a_cm] (342 x 3): rango 2
   Nuc T: dim 1, base [[0, -1/10, 1]]
   Im T:  dim 2, base: las columnas [1, 2] de A
   dim Nuc + dim Im = 3 = n;  uno a uno: False;  sobre R^342: False
X3 w1 == X3 w2: True   primeras predicciones: 3250 3250
w2 - w1 = [0, -10, 100]
~~~

Una solución:

~~~python
a_mm = sp.Matrix(aleta.astype(int))
X2 = sp.Matrix.hstack(sp.ones(n, 1), a_mm)
X3 = sp.Matrix.hstack(sp.ones(n, 1), a_mm, a_mm / 10)
nucleo_imagen("[1 a]", X2)
nucleo_imagen("[1 a_mm a_cm]", X3)
w1 = sp.Matrix([-5800, 50, 0])
w2 = sp.Matrix([-5800, 40, 100])
print("X3 w1 == X3 w2:", X3 @ w1 == X3 @ w2, "  primeras predicciones:", (X3 @ w1)[0], (X3 @ w2)[0])
print("w2 - w1 =", list(w2 - w1))
~~~

- $[\mathbf{1}\ \mathbf{a}]$ es uno a uno: pesos distintos dan predicciones distintas, así que los
  datos determinan los pesos (L10). No es sobre $\mathbb{R}^{342}$: casi ningún vector de 342 masas
  es la predicción de una recta (L07).
- $[\mathbf{1}\ \mathbf{a}_{\text{mm}}\ \mathbf{a}_{\text{cm}}]$ no es uno a uno: su núcleo es la recta
  de $(0, -1/10, 1)$. $\mathbf{w}_2 - \mathbf{w}_1 = (0, -10, 100)$ es 100 veces ese vector, así que
  los dos pesos dan las mismas 342 predicciones (la primera, 3250 g). Los cambios de pesos que no
  cambian ninguna predicción (L11) son el núcleo de esta transformación.
</details>
<!-- #endregion -->

## Paso 4: la nube de los pingüinos

$Z$ es la tabla de $342 \times 2$ de la aleta y la masa estandarizadas (L04): cada fila es un
pingüino, un punto del plano. Por eso la nube transformada por $A$ es `Z @ A.T`. La rotación por
$45^\circ$ debe conservar la norma de cada punto y la distancia entre cada par de pingüinos. La celda
mide el mayor cambio de cada una: el de las distancias, pingüino por pingüino, como la función
`vecinos` de la L02.

```python
X = np.column_stack([aleta, masa])
Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
print("r =", round(np.corrcoef(aleta, masa)[0, 1], 4))
R45 = rotacion(45)
ZR = Z @ R45.T
cambio_norma = np.abs(np.linalg.norm(ZR, axis=1) - np.linalg.norm(Z, axis=1)).max()
cambio_distancia = 0
for i in range(n):
    antes = np.linalg.norm(Z - Z[i], axis=1)
    despues = np.linalg.norm(ZR - ZR[i], axis=1)
    cambio_distancia = max(cambio_distancia, np.abs(despues - antes).max())
print(f"mayor cambio de una norma: {cambio_norma:.1e};  de una distancia: {cambio_distancia:.1e}")
plot_transform(R45, puntos=Z, titulo="rotacion 45: la nube girada")
plt.show()
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
r = 0.8712
mayor cambio de una norma: 4.4e-16;  de una distancia: 1.8e-15
~~~
</details>

La nube, alargada en la dirección de $(1, 1)$ porque la correlación es $r = 0.8712$, gira $45^\circ$
entera y queda alargada a lo largo del eje vertical. Ninguna norma ni ninguna distancia cambia más
que el redondeo, del orden de $10^{-15}$: la rotación conserva distancias, y con ellas los vecinos
más cercanos.
<!-- #endregion -->

La proyección sobre la recta de $\mathbf{u} = (1, 1)/\sqrt{2}$, la dirección de la L03, tiene matriz
$\mathbf{u}\mathbf{u}^T = \frac{1}{2}\begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}$. La coordenada de
un pingüino sobre esa recta es $\mathbf{u} \cdot \mathbf{z}$; lo que la proyección pierde es su
coordenada sobre la dirección perpendicular, $(-1, 1)/\sqrt{2}$, la del núcleo. Los pingüinos 6 y
337 (contados desde 0, como en pandas) quedan casi en el mismo punto de la recta: el dibujo los marca
con un punto negro antes de proyectar y una cruz roja después (`zorder=3` las pone encima de la nube).

```python
u = np.array([1, 1]) / np.sqrt(2)
Pu = np.outer(u, u)
ZP = Z @ Pu.T
print(Pu)
print("rango de Z:", np.linalg.matrix_rank(Z), "  de la nube proyectada:", np.linalg.matrix_rank(ZP))
no_crece = np.linalg.norm(ZP, axis=1) <= np.linalg.norm(Z, axis=1) + 1e-12
print("ninguna norma crece:", no_crece.sum() == n)
puntaje = Z @ u                               # u . z, la coordenada sobre la recta
otra = Z @ (np.array([-1, 1]) / np.sqrt(2))   # la coordenada que se pierde
for k in [6, 337]:
    print(f"pinguino {k}: aleta {aleta[k]:.0f} mm, masa {masa[k]:.0f} g;  "
          f"u . z = {puntaje[k]:.3f};  componente perdida {otra[k]:.3f}")
ax = plot_transform(Pu, puntos=Z, titulo="proyeccion sobre (1, 1)/raiz 2")
ax.scatter(Z[[6, 337], 0], Z[[6, 337], 1], s=60, color="black", zorder=3)
ax.scatter(ZP[[6, 337], 0], ZP[[6, 337], 1], s=150, color="red", marker="x", zorder=3)
plt.show()
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[0.5 0.5]
 [0.5 0.5]]
rango de Z: 2   de la nube proyectada: 1
ninguna norma crece: True
pinguino 6: aleta 195 mm, masa 4675 g;  u . z = 0.120;  componente perdida 0.715
pinguino 337: aleta 207 mm, masa 4000 g;  u . z = 0.128;  componente perdida -0.484
~~~
</details>

- La nube proyectada tiene rango 1: sus 342 puntos están en una recta. La tabla $Z$ tiene rango 2.
- Ningún punto se aleja del origen al proyectarlo.
- Los pingüinos 6 y 337 tienen coordenadas $0.120$ y $0.128$ sobre la recta, casi iguales, pero
  aletas de 195 y 207 mm y masas de 4675 y 4000 g. Lo que los distingue es la componente que la
  proyección pierde, $0.715$ contra $-0.484$. Después de proyectar, ya no se pueden separar.
<!-- #endregion -->

**Completa:** ¿qué pasa con los vecinos más cercanos? `vecinos` es la de la L02 con dos cambios. Da,
para cada pingüino, la **lista** de sus vecinos más cercanos, porque 68 pingüinos tienen la misma
aleta y la misma masa que otro, y muchos tienen más de un vecino a la menor distancia. Y redondea las distancias a 9
decimales: sin eso, el redondeo de $10^{-15}$ de la rotación decide algunos empates de otra manera.
Compara la lista de cada pingüino antes y después de la rotación, de la cizalla y de la escala.
Quita los `#` y completa.

```python
# def vecinos(M):
#     """Para cada fila de M, la lista de sus vecinos mas cercanos (varios si empatan)."""
#     resultado = []
#     for i in range(len(M)):
#         d = np.round(np.linalg.norm(M - M[i], axis=1), 9)   # 9 decimales: un empate sigue siendo empate
#         d[i] = np.inf                                       # nadie es su propio vecino
#         menor = d.min()
#         resultado.append([j for j in range(len(M)) if d[j] == menor])
#     return resultado
#
#
# antes = vecinos(Z)
# print("pinguinos con un empate:", sum([len(v) > 1 for v in antes]))
# Sh = catalogo["cizalla (1 1; 0 1)"]
# for nombre, B in [("rotacion 45", R45), ("cizalla", Sh), ("escala", catalogo["escala diag(2, 1/2)"])]:
#     despues = vecinos(____)
#     cambian = sum([a != b for a, b in zip(antes, despues)])
#     print(f"{nombre}: {cambian} de {n} pinguinos cambian de vecinos mas cercanos")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos con un empate: 77
rotacion 45: 0 de 342 pinguinos cambian de vecinos mas cercanos
cizalla: 128 de 342 pinguinos cambian de vecinos mas cercanos
escala: 101 de 342 pinguinos cambian de vecinos mas cercanos
~~~

Una solución:

~~~python
def vecinos(M):
    """Para cada fila de M, la lista de sus vecinos mas cercanos (varios si empatan)."""
    resultado = []
    for i in range(len(M)):
        d = np.round(np.linalg.norm(M - M[i], axis=1), 9)   # 9 decimales: un empate sigue siendo empate
        d[i] = np.inf                                       # nadie es su propio vecino
        menor = d.min()
        resultado.append([j for j in range(len(M)) if d[j] == menor])
    return resultado


antes = vecinos(Z)
print("pinguinos con un empate:", sum([len(v) > 1 for v in antes]))
Sh = catalogo["cizalla (1 1; 0 1)"]
for nombre, B in [("rotacion 45", R45), ("cizalla", Sh), ("escala", catalogo["escala diag(2, 1/2)"])]:
    despues = vecinos(Z @ B.T)
    cambian = sum([a != b for a, b in zip(antes, despues)])
    print(f"{nombre}: {cambian} de {n} pinguinos cambian de vecinos mas cercanos")
~~~

La rotación no cambia los vecinos de ningún pingüino: conserva todas las distancias. La cizalla
cambia los de 128 de los 342, y la escala $\operatorname{diag}(2, 1/2)$, los de 101: estiran unas
direcciones más que otras, y un pingüino que estaba más cerca en la dirección que se estira puede
quedar más lejos que otro. Un método que usa distancias, como el vecino más cercano, da otro
resultado después de una cizalla o una escala desigual, y el mismo después de una rotación.
</details>
<!-- #endregion -->

## Tu turno

### Ejercicio 1: la reflexión sobre una recta

La reflexión sobre la recta de la dirección unitaria $\mathbf{w}$ es $H = 2P - I$, con
$P = \mathbf{w}\mathbf{w}^T$ (la página de conceptos la deduce en la parte para leer después). Con
$\mathbf{w} = (3/5, 4/5)$, calcula $H$, comprueba que deja fijo $(3, 4)$ y que manda $(-4, 3)$ a
$(4, -3)$, y dibújala con `plot_transform`. ¿Qué le pasa a la circunferencia?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[[-0.28  0.96]
 [ 0.96  0.28]]
H(3, 4) = [3. 4.]   H(-4, 3) = [ 4. -3.]
~~~

Una solución:

~~~python
H = 2 * np.outer(w, w) - np.eye(2)
print(np.round(H, 4))
print("H(3, 4) =", np.round(H @ np.array([3, 4]), 4), "  H(-4, 3) =", np.round(H @ np.array([-4, 3]), 4))
plot_transform(H, titulo="reflexion sobre la recta de w")
plt.show()
~~~

$H = \frac{1}{25}\begin{pmatrix} -7 & 24 \\ 24 & 7 \end{pmatrix}$. El vector $(3, 4)$, sobre la
recta, no se mueve; $(-4, 3)$, perpendicular a ella, cambia de signo. La circunferencia queda sobre
sí misma, como en las otras reflexiones, y el cuadrado aparece del otro lado de la recta.
</details>
<!-- #endregion -->

### Ejercicio 2: colores

Un píxel es un vector $(r, g, b)$ de $\mathbb{R}^3$, cada componente de 0 a 255. El gris de un
píxel, con los pesos redondeados $0.3$, $0.6$ y $0.1$, es $0.3r + 0.6g + 0.1b$ (la norma ITU-R
BT.601 usa $0.299$, $0.587$ y $0.114$).

1. Calcula el gris de los cuatro píxeles de `imagen` (una fila por píxel). Escribe los pesos como
   `np.array([3, 6, 1]) / 10`, para que la cuenta sea exacta.
2. Halla con SymPy una base del núcleo de $(r, g, b) \mapsto 0.3r + 0.6g + 0.1b$. ¿Se pueden
   recuperar los colores de una foto a partir de la foto en gris?
3. El contraste multiplica por $1.5$ y recorta a 255: `np.clip(1.5 * x, 0, 255)` deja cada
   componente entre 0 y 255. El negativo es $255 - \mathbf{x}$. Con $\mathbf{x} = (200, 100, 50)$,
   decide si cada uno es lineal.

```python
imagen = np.array([[100, 100, 100],
                   [120, 90, 100],
                   [110, 100, 70],
                   [255, 0, 0]])           # cuatro pixeles, uno por fila: (r, g, b)
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
gris: [100.  100.  100.   76.5]
Nuc: [[-2, 1, 0], [-1/3, 0, 1]]
contraste: T(x) = [255. 150.  75.]  T(2x) = [255. 255. 150.]  2T(x) = [510. 300. 150.]
negativo: T(0) = [255 255 255]
~~~

Una solución:

~~~python
gris = imagen @ np.array([3, 6, 1]) / 10
print("gris:", gris)
G = sp.Matrix([[3, 6, 1]]) / 10
print("Nuc:", [list(v) for v in G.nullspace()])


def contraste(x):
    return np.clip(1.5 * x, 0, 255)


def negativo(x):
    return 255 - x


x = np.array([200, 100, 50])
print("contraste: T(x) =", contraste(x), " T(2x) =", contraste(2 * x), " 2T(x) =", 2 * contraste(x))
print("negativo: T(0) =", negativo(np.array([0, 0, 0])))
~~~

- Los tres primeros píxeles, distintos, dan el mismo gris, 100: difieren en vectores del núcleo.
  El núcleo tiene dimensión 2 (una base: $(-2, 1, 0)$ y $(-1/3, 0, 1)$, o $(2, -1, 0)$ y
  $(1, 0, -3)$), así que hay todo un plano de cambios de color que el gris no ve. Los colores no se
  pueden recuperar.
- El contraste no es lineal: $T(2\mathbf{x}) = (255, 255, 150)$ y $2T(\mathbf{x}) = (510, 300, 150)$.
  Mientras ninguna componente llega a 255, sí es multiplicar por $1.5$; el recorte lo rompe.
- El negativo no es lineal: manda $\mathbf{0}$ a $(255, 255, 255)$.
</details>
<!-- #endregion -->

### Ejercicio 3: predice antes de dibujar

Escoge una matriz de $2 \times 2$. Antes de dibujarla, escribe tu predicción: ¿la circunferencia
queda como circunferencia, se vuelve una elipse o se aplasta en un segmento? ¿Es uno a uno? Luego
dibújala con `plot_transform` y calcula su rango con `np.linalg.matrix_rank`.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

Depende de tu matriz. Una posible elección, con columnas paralelas:

~~~text
rango: 1   B(-2, 1) = [0 0]
~~~

~~~python
B = np.array([[1, 2],
              [2, 4]])
print("rango:", np.linalg.matrix_rank(B), "  B(-2, 1) =", B @ np.array([-2, 1]))
plot_transform(B, titulo="columnas paralelas")
plt.show()
~~~

La segunda columna es el doble de la primera, así que las dos flechas caen sobre la misma recta y la
predicción es un segmento: rango 1. No es uno a uno: $(-2, 1)$ está en el núcleo, y por eso la
circunferencia se aplasta. Con columnas no paralelas el rango es 2, la transformación es uno a uno, y
la circunferencia se vuelve una elipse (o queda como circunferencia, si la matriz es una rotación o
una reflexión).
</details>
<!-- #endregion -->

## Resumen

- `plot_transform(A)` dibuja lo que $A$ le hace al cuadrado y a la circunferencia unitarios; las
  flechas $A\mathbf{e}_1$ y $A\mathbf{e}_2$ son las columnas de $A$. Una nube con una observación
  por fila se transforma con `puntos @ A.T`.
- `matriz_estandar(T, n)` apila $T(\mathbf{e}_1), \ldots, T(\mathbf{e}_n)$ como columnas. Una prueba
  al azar puede mostrar que una función no es lineal, nunca que lo es.
- Con SymPy, el núcleo de $\mathbf{x} \mapsto A\mathbf{x}$ es `A.nullspace()` y la imagen, las
  columnas pivote. Uno a uno: rango $= n$. Sobre $\mathbb{R}^m$: rango $= m$.
- En los pingüinos, la rotación conserva normas, distancias y vecinos; la cizalla y la escala
  desigual cambian los vecinos de 128 y de 101 pingüinos; la proyección deja la nube en una recta, y
  dos pingüinos distintos pueden quedar casi en el mismo punto.
- Aplicar dos transformaciones una tras otra es lo que sigue en la Unidad IV.
