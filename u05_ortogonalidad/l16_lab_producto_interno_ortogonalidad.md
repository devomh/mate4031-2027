---
title: "Lab: Producto interno, ortogonalidad y complemento ortogonal"
unit: "V"
lesson: 16
type: lab
tags: [producto interno, ortogonalidad, complemento ortogonal, teorema de Pitágoras, producto interno con pesos, covarianza, correlación, numpy, sympy, pandas, matplotlib, pinguinos]
difficulty: intermediate
duration: "90 mins"
---

# Lab: Producto interno, ortogonalidad y complemento ortogonal

**Meta:** programar un producto interno como una función y poner a prueba sus axiomas con muestras;
calcular complementos ortogonales con SymPy y ver los cuatro subespacios de una matriz como dos parejas
de complementos; y medir con los pingüinos qué quiere decir "ortogonal" para las columnas de una tabla:
las indicadoras de especie, el centrado por especie, los tres cosenos del pico y la masa partida en dos
partes ortogonales. Acompaña a la página de conceptos
[Producto interno, ortogonalidad y complemento ortogonal](l16_concept_producto_interno_ortogonalidad.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u05_ortogonalidad/l16_lab_producto_interno_ortogonalidad.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy, pandas, SymPy y Matplotlib. La celda carga los
pingüinos de Palmer (licencia CC0), la misma copia de la Unidad I, y se queda con los que tienen las
cuatro medidas, como en la L12 y la L15. Ejecútala cada vez que abras el laboratorio.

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

Los 342 pingüinos con las cuatro medidas. Cada columna de la tabla es un vector de $\mathbb{R}^{342}$, con
una componente por pingüino: los Pasos 3 y 4 los miden con productos internos.
<!-- #endregion -->

## Paso 1: productos internos como funciones

El producto interno con pesos, $\langle \mathbf{u}, \mathbf{v} \rangle = d_1u_1v_1 + \cdots + d_nu_nv_n$,
multiplica cada producto de componentes por su peso $d_i$ antes de sumar. La función
`producto_pesos(u, v, d)` lo calcula: `d * u` multiplica componente a componente, y `@` suma los
productos con $\mathbf{v}$. Con todos los pesos iguales a 1 es el producto punto. `norma(v, d)` es
$\sqrt{\langle \mathbf{v}, \mathbf{v} \rangle}$. La celda usa los pesos $(2, 1)$ y los vectores
$\mathbf{u} = (1, 1)$ y $\mathbf{v} = (1, -2)$ de la página de conceptos.

```python
def producto_pesos(u, v, d):
    """<u, v> = d1 u1 v1 + ... + dn un vn, con los pesos d."""
    u, v, d = np.array(u), np.array(v), np.array(d)
    return (d * u) @ v


def norma(v, d):
    return np.sqrt(producto_pesos(v, v, d))


u = np.array([1, 1])
v = np.array([1, -2])
d = np.array([2, 1])
print("<u, v> con pesos (2, 1):", producto_pesos(u, v, d))
print("u . v (producto punto):", producto_pesos(u, v, [1, 1]))
print("normas con pesos:", round(norma(u, d), 4), round(norma(v, d), 4))
print("con pesos:          ", producto_pesos(u, u, d), "+", producto_pesos(v, v, d),
      "=", producto_pesos(u + v, u + v, d))
print("con el producto punto:", u @ u, "+", v @ v, "=", u @ u + v @ v,
      "  pero |u + v|^2 =", (u + v) @ (u + v))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
<u, v> con pesos (2, 1): 0
u . v (producto punto): -1
normas con pesos: 1.7321 2.4495
con pesos:           3 + 6 = 9
con el producto punto: 2 + 5 = 7   pero |u + v|^2 = 5
~~~
</details>

Con los pesos $(2, 1)$, $\mathbf{u}$ y $\mathbf{v}$ son ortogonales: $2 \cdot 1 \cdot 1 + 1 \cdot 1 \cdot (-2) =
0$. Con el producto punto no lo son: $\mathbf{u} \cdot \mathbf{v} = -1$. Las normas son $\sqrt 3 \approx
1.7321$ y $\sqrt 6 \approx 2.4495$, y el teorema de Pitágoras se cumple con los pesos, $3 + 6 = 9 =
\|\mathbf{u} + \mathbf{v}\|^2$. Con el producto punto falla: $2 + 5 = 7$, pero $\|\mathbf{u} +
\mathbf{v}\|^2 = 5$.
<!-- #endregion -->

Un polinomio $p(t) = a_0 + a_1t + a_2t^2$ de $\mathbb{P}_2$ se guarda como sus coeficientes
$(a_0, a_1, a_2)$. Sus valores en $-1$, $0$ y $1$ son $V\mathbf{a}$, con la matriz de Vandermonde de la
L10, de filas $(1, s, s^2)$. El producto interno de evaluación,
$\langle p, q \rangle = p(-1)q(-1) + p(0)q(0) + p(1)q(1)$, es el producto punto de los valores.
`np.degrees(np.arccos(c))` da el ángulo en grados, como en la L03.

```python
s = np.array([-1, 0, 1])
V = np.column_stack([np.ones(3), s, s ** 2])     # una fila (1, s, s^2) por punto


def producto_eval(p, q):
    """<p, q> = p(-1) q(-1) + p(0) q(0) + p(1) q(1); p y q son coeficientes (a0, a1, a2)."""
    return (V @ p) @ (V @ q)


uno = np.array([1, 0, 0])      # el polinomio 1
t = np.array([0, 1, 0])        # el polinomio t
t2 = np.array([0, 0, 1])       # el polinomio t^2
print("<1, t> =", producto_eval(uno, t), "  <t, t^2> =", producto_eval(t, t2),
      "  <1, t^2> =", producto_eval(uno, t2))
print("normas de 1, t y t^2:", round(np.sqrt(producto_eval(uno, uno)), 4),
      round(np.sqrt(producto_eval(t, t)), 4), round(np.sqrt(producto_eval(t2, t2)), 4))
c = producto_eval(uno, t2) / np.sqrt(producto_eval(uno, uno) * producto_eval(t2, t2))
print("coseno de 1 y t^2:", round(c, 4), "  angulo:", round(np.degrees(np.arccos(c)), 2))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
<1, t> = 0.0   <t, t^2> = 0.0   <1, t^2> = 2.0
normas de 1, t y t^2: 1.7321 1.4142 1.4142
coseno de 1 y t^2: 0.8165   angulo: 35.26
~~~
</details>

$1$ y $t$ son ortogonales, y también $t$ y $t^2$: sus valores en $-1, 0, 1$ son $(1, 1, 1)$, $(-1, 0, 1)$ y
$(1, 0, 1)$. $\langle 1, t^2 \rangle = 2$ no es cero, y el ángulo entre $1$ y $t^2$ es de $35.26^\circ$.
<!-- #endregion -->

Para descartar una fórmula basta un contraejemplo a uno de los axiomas. `prueba_axiomas(f)` busca uno:
toma una fórmula `f(u, v)` y la prueba con 200 ternas de vectores enteros al azar y un escalar $c$, con
semilla para que salgan siempre los mismos. Para cada terna compara $\langle \mathbf{u}, \mathbf{v}
\rangle$ con $\langle \mathbf{v}, \mathbf{u} \rangle$, $\langle \mathbf{u} + \mathbf{v}, \mathbf{w}
\rangle$ con $\langle \mathbf{u}, \mathbf{w} \rangle + \langle \mathbf{v}, \mathbf{w} \rangle$ y
$\langle c\mathbf{u}, \mathbf{v} \rangle$ con $c\langle \mathbf{u}, \mathbf{v} \rangle$, con una
tolerancia (los productos pueden ser decimales), y mira si $\langle \mathbf{u}, \mathbf{u} \rangle > 0$
cuando $\mathbf{u} \neq \mathbf{0}$. Devuelve el primer contraejemplo que encuentra.

```python
def prueba_axiomas(f, n=2, muestras=200, semilla=4031):
    """Busca un contraejemplo a los axiomas de un producto interno en muestras al azar."""
    rng = np.random.default_rng(semilla)
    for _ in range(muestras):
        u, v, w = rng.integers(-5, 6, size=(3, n))
        c = int(rng.integers(-5, 6))
        if abs(f(u, v) - f(v, u)) > 1e-9:
            return f"falla la simetria: u = {u.tolist()}, v = {v.tolist()}"
        if abs(f(u + v, w) - f(u, w) - f(v, w)) > 1e-9:
            return f"falla la suma: u = {u.tolist()}, v = {v.tolist()}, w = {w.tolist()}"
        if abs(f(c * u, v) - c * f(u, v)) > 1e-9:
            return f"falla el escalar: c = {c}, u = {u.tolist()}, v = {v.tolist()}"
        if np.linalg.norm(u) > 0 and f(u, u) <= 1e-9:
            return f"falla la positividad: u = {u.tolist()}, <u, u> = {f(u, u)}"
    return f"ningun contraejemplo en {muestras} muestras"


def pesos_2_1(u, v):
    return producto_pesos(u, v, [2, 1])


def resta(u, v):
    return u[0] * v[0] - u[1] * v[1]


def valor_absoluto(u, v):
    return abs(u @ v)


for nombre, f in [("pesos (2, 1)", pesos_2_1), ("u1 v1 - u2 v2", resta),
                  ("|u . v|", valor_absoluto)]:
    print(nombre + ":", prueba_axiomas(f))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pesos (2, 1): ningun contraejemplo en 200 muestras
u1 v1 - u2 v2: falla la positividad: u = [-3, 5], <u, u> = -16
|u . v|: falla la suma: u = [-4, 2], v = [5, 2], w = [-3, -5]
~~~
</details>

$u_1v_1 - u_2v_2$ cae en la positividad: con $\mathbf{u} = (-3, 5)$, $\langle \mathbf{u}, \mathbf{u}
\rangle = 9 - 25 = -16$. $\lvert \mathbf{u} \cdot \mathbf{v} \rvert$ cae en la suma: el valor absoluto
no se reparte sobre una suma. Para los pesos $(2, 1)$ la función no encuentra contraejemplo, y eso no
prueba que sea un producto interno: 200 muestras no son todos los vectores (L09). Lo prueba la página de
conceptos, con los axiomas en general: $2v_1^2 + v_2^2$ es una suma de términos que no son negativos, y
es $0$ solo si $v_1 = v_2 = 0$.
<!-- #endregion -->

**Completa:** la covarianza como producto interno. `cov(x, y)` es $\mathbf{x}_c \cdot \mathbf{y}_c /
(n - 1)$, el producto punto de los vectores centrados (L04). Calcula, con los cuatro datos de la página
de conceptos, $\mathbf{x} = (1, 1, 3, 3)$, $\mathbf{y} = (4, 6, 4, 6)$ y $\mathbf{z} = (1, 2, 3, 6)$, las
covarianzas, las normas $s_{\mathbf{x}}$ y $s_{\mathbf{z}}$ y la correlación $r(\mathbf{x}, \mathbf{z})$,
el coseno de esa covarianza. Después calcula $\operatorname{cov}(\mathbf{1}, \mathbf{1})$ y pasa `cov`
por `prueba_axiomas` en $\mathbb{R}^4$. Por último, mira los valores de $t^3 - t$ en $-1$, $0$ y $1$.
Quita los `#` y completa.

```python
# def cov(x, y):
#     x, y = np.array(x, dtype=float), np.array(y, dtype=float)
#     return (x - x.mean()) @ (____) / (len(x) - 1)
#
#
# x = np.array([1, 1, 3, 3])
# y = np.array([4, 6, 4, 6])
# z = np.array([1, 2, 3, 6])
# print("cov(x, y) =", cov(x, y), "  cov(x, z) =", cov(x, z))
# print("s_x =", round(np.sqrt(cov(x, x)), 4), "  s_z =", round(np.sqrt(cov(z, z)), 4))
# print("r(x, z) =", round(cov(x, z) / np.sqrt(cov(x, x) * cov(z, z)), 4))
# print("cov(1, 1) =", cov(np.ones(4), np.ones(4)))
# print("cov en R^4:", prueba_axiomas(cov, n=4))
# V3 = np.column_stack([np.ones(3), s, s ** 2, s ** 3])     # filas (1, s, s^2, s^3)
# p = np.array([0, -1, 0, 1])                               # t^3 - t
# print("valores de t^3 - t en -1, 0, 1:", (V3 @ p).tolist(), "  <p, p> =", ____)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
cov(x, y) = 0.0   cov(x, z) = 2.0
s_x = 1.1547   s_z = 2.1602
r(x, z) = 0.8018
cov(1, 1) = 0.0
cov en R^4: ningun contraejemplo en 200 muestras
valores de t^3 - t en -1, 0, 1: [0.0, 0.0, 0.0]   <p, p> = 0.0
~~~

Una solución:

~~~python
def cov(x, y):
    x, y = np.array(x, dtype=float), np.array(y, dtype=float)
    return (x - x.mean()) @ (y - y.mean()) / (len(x) - 1)


x = np.array([1, 1, 3, 3])
y = np.array([4, 6, 4, 6])
z = np.array([1, 2, 3, 6])
print("cov(x, y) =", cov(x, y), "  cov(x, z) =", cov(x, z))
print("s_x =", round(np.sqrt(cov(x, x)), 4), "  s_z =", round(np.sqrt(cov(z, z)), 4))
print("r(x, z) =", round(cov(x, z) / np.sqrt(cov(x, x) * cov(z, z)), 4))
print("cov(1, 1) =", cov(np.ones(4), np.ones(4)))
print("cov en R^4:", prueba_axiomas(cov, n=4))
V3 = np.column_stack([np.ones(3), s, s ** 2, s ** 3])     # filas (1, s, s^2, s^3)
p = np.array([0, -1, 0, 1])                               # t^3 - t
print("valores de t^3 - t en -1, 0, 1:", (V3 @ p).tolist(), "  <p, p> =", (V3 @ p) @ (V3 @ p))
~~~

La covarianza de $\mathbf{x}$ y $\mathbf{y}$ es $0$, y la de $\mathbf{x}$ y $\mathbf{z}$, $2$. Las normas
son las desviaciones estándar, $s_{\mathbf{x}} = \sqrt{4/3} \approx 1.1547$ y $s_{\mathbf{z}} =
\sqrt{14/3} \approx 2.1602$, y $r(\mathbf{x}, \mathbf{z}) \approx 0.8018$ es el coseno. Pero
$\operatorname{cov}(\mathbf{1}, \mathbf{1}) = 0$ con $\mathbf{1} \neq \mathbf{0}$: en $\mathbb{R}^4$ la
covarianza no es un producto interno. `prueba_axiomas` no lo vio, porque entre los 200 vectores
$\mathbf{u}$ que probó no hubo ninguno constante distinto de $\mathbf{0}$. Las muestras no prueban; un
contraejemplo sí. En el subespacio de los vectores centrados (L09), la covarianza sí es un producto
interno. Y $t^3 - t$ vale 0 en $-1$, $0$ y $1$: en $\mathbb{P}_3$, $\langle p, p \rangle = 0$ con
$p \neq 0$, y la evaluación en tres puntos deja de ser un producto interno.
</details>
<!-- #endregion -->

## Paso 2: el complemento ortogonal con SymPy

$W^{\perp}$, el complemento ortogonal de $W = \operatorname{Gen}\{\mathbf{v}_1, \mathbf{v}_2\}$, es el
espacio nulo de la matriz cuyas **filas** son $\mathbf{v}_1$ y $\mathbf{v}_2$: $\mathbf{x}$ es ortogonal
a los dos exactamente cuando $B\mathbf{x} = \mathbf{0}$. `sp.Matrix([v1, v2])` pone las listas como
filas, y `nullspace()` da una base del espacio nulo, como en la L11. La celda usa el plano
$W = \operatorname{Gen}\{(1, 1, 1), (1, 0, -1)\}$ de la página de conceptos.

```python
v1, v2 = [1, 1, 1], [1, 0, -1]
B = sp.Matrix([v1, v2])                  # las filas generan W
print("forma escalonada reducida:", B.rref()[0].tolist())
perp = B.nullspace()
print("base de W perp:", [list(h) for h in perp])
print("productos con v1 y v2:", list(B @ perp[0]))
print("dim W + dim W perp =", B.rank(), "+", len(perp), "=", B.rank() + len(perp))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
forma escalonada reducida: [[1, 0, -1], [0, 1, 2]]
base de W perp: [[1, -2, 1]]
productos con v1 y v2: [0, 0]
dim W + dim W perp = 2 + 1 = 3
~~~
</details>

$W^{\perp} = \operatorname{Gen}\{(1, -2, 1)\}$, una recta: la normal del plano $W$. Las dimensiones suman
$2 + 1 = 3$.
<!-- #endregion -->

El complemento del complemento: $(W^{\perp})^{\perp}$ es el espacio nulo de la matriz con fila
$(1, -2, 1)$. Para ver que es el mismo plano $W$, la celda junta su base con $\mathbf{v}_1$ y
$\mathbf{v}_2$ como columnas: si el rango sigue siendo 2, los cuatro vectores están en un mismo plano.

```python
C = sp.Matrix.hstack(*perp).T            # las filas generan W perp
doble = C.nullspace()
print("base de (W perp) perp:", [list(h) for h in doble])
juntos = sp.Matrix.hstack(*doble, sp.Matrix(v1), sp.Matrix(v2))
print("rango de esa base junto con v1 y v2:", juntos.rank())
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
base de (W perp) perp: [[2, 1, 0], [-1, 0, 1]]
rango de esa base junto con v1 y v2: 2
~~~
</details>

La base de $(W^{\perp})^{\perp}$ no es $\{\mathbf{v}_1, \mathbf{v}_2\}$, pero genera el mismo plano: el
rango no pasa de 2. Es $(W^{\perp})^{\perp} = W$.
<!-- #endregion -->

Los cuatro subespacios de la matriz $A$ de la L11, como dos parejas de complementos. `A @ N` multiplica
cada fila de $A$ por cada vector de la base de $\operatorname{Nul} A$; `Cb.T @ Y` hace lo mismo con
las columnas de $A$ y la base de $\operatorname{Nul} A^T$. Después, el certificado de la L11: un
vector $\mathbf{b}$ está en $\operatorname{Col} A$ exactamente cuando es ortogonal a
$\operatorname{Nul} A^T$.

```python
A = sp.Matrix([[1, 1, 2, -1],
               [1, 0, 1, 0],
               [1, -1, 0, 1]])
N = sp.Matrix.hstack(*A.nullspace())
Cb = sp.Matrix.hstack(*A.columnspace())
Y = sp.Matrix.hstack(*A.T.nullspace())
print("filas por Nul A:", (A @ N).tolist())
print("columnas por Nul A^T:", (Cb.T @ Y).tolist())
print("dim Fil A + dim Nul A =", len(A.rowspace()), "+", len(A.nullspace()), "=", A.cols)
print("dim Col A + dim Nul A^T =", len(A.columnspace()), "+", len(A.T.nullspace()), "=", A.shape[0])
y = A.T.nullspace()[0]
for b in ([3, 1, -1], [1, 2, 4]):
    print(b, "por", list(y), "=", (y.T @ sp.Matrix(b))[0])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
filas por Nul A: [[0, 0], [0, 0], [0, 0]]
columnas por Nul A^T: [[0], [0]]
dim Fil A + dim Nul A = 2 + 2 = 4
dim Col A + dim Nul A^T = 2 + 1 = 3
[3, 1, -1] por [1, -2, 1] = 0
[1, 2, 4] por [1, -2, 1] = 1
~~~
</details>

Todos los productos son cero: $\operatorname{Fil} A \perp \operatorname{Nul} A$ y $\operatorname{Col} A
\perp \operatorname{Nul} A^T$, y las dimensiones suman $4$ y $3$, el número de columnas y el de filas.
$(3, 1, -1)$ da producto $0$ con $(1, -2, 1)$: está en $\operatorname{Col} A$. $(1, 2, 4)$ da $1$: no
está.
<!-- #endregion -->

El dibujo, con ejes en 3D como en la L15. El plano $x_1 - 2x_2 + x_3 = 0$, es decir,
$x_2 = (x_1 + x_3)/2$, va como una malla de líneas grises: `np.outer` (L13) arma tres tablas del mismo
tamaño con las coordenadas de los puntos de la malla, y cada fila y cada columna de las tablas es una
línea del plano. Encima van $\mathbf{v}_1$ (azul), $\mathbf{v}_2$ (rojo) y la recta $W^{\perp}$ (verde),
los colores de la figura de la página de conceptos. Los tres ejes llevan la misma escala, para que un
ángulo recto se vea recto, y la vista se gira para que la recta se vea salir del plano.

```python
malla = np.linspace(-1.5, 1.5, 7)
X1 = np.outer(malla, np.ones(7))         # x1 cambia por filas
X3 = X1.T                                # x3 cambia por columnas
X2 = (X1 + X3) / 2                       # el plano x1 - 2 x2 + x3 = 0
fig = plt.figure(figsize=(6.5, 6.5))
ax = fig.add_subplot(projection="3d")
for i in range(7):                       # la malla del plano, en lineas grises
    ax.plot(X1[i], X2[i], X3[i], color="gray")
    ax.plot(X1[:, i], X2[:, i], X3[:, i], color="gray")
for vec, color in [(v1, "tab:blue"), (v2, "tab:red")]:
    ax.plot([0, vec[0]], [0, vec[1]], [0, vec[2]], color=color, lw=3)
recta = np.outer(np.array([-0.7, 0.7]), [1, -2, 1])    # dos puntos de la recta de (1, -2, 1)
ax.plot(recta[:, 0], recta[:, 1], recta[:, 2], color="tab:green", lw=3)
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_zlabel("x3")
ax.set_box_aspect((1, 1, 1), zoom=0.85)  # la misma escala en los tres ejes
ax.view_init(elev=15, azim=-135)         # una vista donde la recta sale del plano
ax.set_title("W (el plano) y W perp (la recta verde)")
plt.show()
```

<!-- #region -->
La recta verde atraviesa el plano por el origen y es perpendicular a él: es ortogonal a $\mathbf{v}_1$ y a
$\mathbf{v}_2$, y por eso a todo el plano. El complemento de un plano por el origen de $\mathbb{R}^3$ es
su recta normal.
<!-- #endregion -->

**Completa:** un subespacio dado por ecuaciones. La recta $x_1 - x_3 = 0$, $x_2 - 2x_3 = 0$ es el espacio
nulo de la matriz $E$ de sus coeficientes, así que su complemento es $\operatorname{Fil} E$, generado
por las filas de los coeficientes. Después, el complemento de la recta $\operatorname{Gen}\{(1, 2, 2)\}$
y sus dimensiones. Quita los `#` y completa.

```python
# E = sp.Matrix([[1, 0, -1],
#                [0, 1, -2]])            # los coeficientes de las dos ecuaciones
# print("la recta, Nul E:", [list(h) for h in E.nullspace()])
# print("su complemento, Fil E:", [list(f) for f in ____.rowspace()])
# R1 = sp.Matrix([[1, 2, 2]])            # una fila: la recta de (1, 2, 2)
# print("complemento de la recta de (1, 2, 2):", [list(h) for h in R1.nullspace()])
# print("dimensiones:", R1.rank(), "+", len(R1.nullspace()), "=", R1.cols)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
la recta, Nul E: [[1, 2, 1]]
su complemento, Fil E: [[1, 0, -1], [0, 1, -2]]
complemento de la recta de (1, 2, 2): [[-2, 1, 0], [-2, 0, 1]]
dimensiones: 1 + 2 = 3
~~~

Una solución:

~~~python
E = sp.Matrix([[1, 0, -1],
               [0, 1, -2]])            # los coeficientes de las dos ecuaciones
print("la recta, Nul E:", [list(h) for h in E.nullspace()])
print("su complemento, Fil E:", [list(f) for f in E.rowspace()])
R1 = sp.Matrix([[1, 2, 2]])            # una fila: la recta de (1, 2, 2)
print("complemento de la recta de (1, 2, 2):", [list(h) for h in R1.nullspace()])
print("dimensiones:", R1.rank(), "+", len(R1.nullspace()), "=", R1.cols)
~~~

La recta es $\operatorname{Gen}\{(1, 2, 1)\}$, y su complemento es el plano generado por las filas de
los coeficientes, $(1, 0, -1)$ y $(0, 1, -2)$: para escribirlo no hace falta resolver nada. El
complemento de la recta de $(1, 2, 2)$ es un plano, $\operatorname{Gen}\{(-2, 1, 0), (-2, 0, 1)\}$, el
plano $x_1 + 2x_2 + 2x_3 = 0$; las dimensiones suman $1 + 2 = 3$.
</details>
<!-- #endregion -->

## Paso 3: las indicadoras de especie

La tabla $S$ tiene una columna por especie, con un 1 en las filas de los pingüinos de esa especie y un 0
en las demás, como en la L12. `S.T @ S` da todos los productos punto de sus columnas a la vez: la
entrada $(i, j)$ es el producto de la columna $i$ con la columna $j$. `np.corrcoef(S, rowvar=False)` da
sus correlaciones, también todas a la vez (L12).

```python
S = pd.get_dummies(completos["species"]).astype(float)    # una columna por especie
print(S.T @ S)
print("correlaciones:")
print(np.round(np.corrcoef(S, rowvar=False), 3))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
           Adelie  Chinstrap  Gentoo
Adelie      151.0        0.0     0.0
Chinstrap     0.0       68.0     0.0
Gentoo        0.0        0.0   123.0
correlaciones:
[[ 1.    -0.443 -0.666]
 [-0.443  1.    -0.373]
 [-0.666 -0.373  1.   ]]
~~~
</details>

`S.T @ S` es diagonal: las tres columnas son ortogonales, porque ningún pingüino es de dos especies, y la
diagonal cuenta los pingüinos de cada especie. Las correlaciones, en cambio, son negativas: $-0.443$,
$-0.666$ y $-0.373$. Ortogonales no quiere decir no correlacionadas.
<!-- #endregion -->

La correlación es el coseno de las columnas **centradas**. Con $p_a$ la proporción de pingüinos de la
especie $a$, la indicadora centrada de $a$ vale $1 - p_a$ en sus pingüinos y $-p_a$ en los demás, y el
producto de dos indicadoras centradas es $-n\,p_ap_b$ (la página de conceptos lo deduce en "Para leer
después"). La celda lo comprueba.

```python
p = S.mean()                     # la proporcion de cada especie
Sc = S - p                       # las indicadoras centradas
print((Sc.T @ Sc).round(3))
for a, b in [("Adelie", "Chinstrap"), ("Adelie", "Gentoo"), ("Chinstrap", "Gentoo")]:
    print(a, b, "  -n p_a p_b =", round(-n * p[a] * p[b], 3))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
           Adelie  Chinstrap  Gentoo
Adelie     84.330    -30.023 -54.307
Chinstrap -30.023     54.480 -24.456
Gentoo    -54.307    -24.456  78.763
Adelie Chinstrap   -n p_a p_b = -30.023
Adelie Gentoo   -n p_a p_b = -54.307
Chinstrap Gentoo   -n p_a p_b = -24.456
~~~
</details>

Fuera de la diagonal, los productos de las indicadoras centradas son los de la fórmula: $-30.023$,
$-54.307$ y $-24.456$. Centrar resta a cada columna su proporción, y los ceros dejan de serlo: dos
columnas sin ningún pingüino en común, centradas, forman un ángulo obtuso.
<!-- #endregion -->

Dos complementos de $\mathbb{R}^{342}$. El de $\operatorname{Gen}\{\mathbf{1}\}$ son los vectores
centrados, los que suman 0. El de $W_{\text{esp}} = \operatorname{Col} S$ son los vectores ortogonales a
las tres indicadoras: los que suman 0 **dentro de cada especie**. Sus dimensiones salen del rango, porque
$\dim W + \dim W^{\perp} = n$. `np.linalg.matrix_rank` da el rango en punto flotante (L12).

```python
unos = np.ones((n, 1))
print("dim de Gen{1} perp:", n - np.linalg.matrix_rank(unos))
print("dim de W_esp perp:", n - np.linalg.matrix_rank(S.to_numpy()))
print("las tres indicadoras suman el vector 1:", np.array_equal(S.sum(axis=1), np.ones(n)))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
dim de Gen{1} perp: 341
dim de W_esp perp: 339
las tres indicadoras suman el vector 1: True
~~~
</details>

$\mathbf{1}$ es la suma de las tres indicadoras, así que $\operatorname{Gen}\{\mathbf{1}\}$ está dentro de
$W_{\text{esp}}$, y al revés con los complementos: $W_{\text{esp}}^{\perp}$, de dimensión $339$, está
dentro de $\operatorname{Gen}\{\mathbf{1}\}^{\perp}$, de dimensión $341$. Un vector que suma 0 dentro de
cada especie suma 0 en total.
<!-- #endregion -->

## Paso 4: el centrado por especie

La masa centrada, $\mathbf{m}_c = \mathbf{m} - \bar m\,\mathbf{1}$, está en
$\operatorname{Gen}\{\mathbf{1}\}^{\perp}$, pero no en $W_{\text{esp}}^{\perp}$: $S^T\mathbf{m}_c$ da la suma
de sus componentes dentro de cada especie. Centrar por especie es restar a cada pingüino la media de su
especie. `groupby("species")["body_mass_g"].transform("mean")` da, para cada pingüino, la media de la masa
de su especie, en una columna del largo de la tabla. La diferencia, $\mathbf{m}_w$, suma 0 dentro de cada
especie; la celda lo comprueba con una tolerancia, porque el redondeo deja números diminutos (L09).

```python
masa = completos["body_mass_g"].to_numpy()
m_c = masa - masa.mean()                                   # centrada
media_esp = completos.groupby("species")["body_mass_g"].transform("mean").to_numpy()
m_w = masa - media_esp                                     # centrada por especie
print("medias de cada especie:", sorted(set(media_esp.round(2).tolist())))
print("S^T m_c:", (S.to_numpy().T @ m_c).round(1))
print("S^T m_w:", (S.to_numpy().T @ m_w).round(6) + 0.0)
print("m_w en W_esp perp:", abs(S.to_numpy().T @ m_w).max() < 1e-6)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
medias de cada especie: [3700.66, 3733.09, 5076.02]
S^T m_c: [-75664.9 -31869.3 107534.2]
S^T m_w: [0. 0. 0.]
m_w en W_esp perp: True
~~~
</details>

Las medias de las especies son 3700.66 g (Adelie), 3733.09 g (Chinstrap) y 5076.02 g (Gentoo).
$S^T\mathbf{m}_c$ no es cero: las masas centradas de los Adelie y de los Chinstrap suman un número
negativo (están, en conjunto, por debajo de la media de todos), y las de los Gentoo, uno positivo.
$S^T\mathbf{m}_w$ es cero hasta el redondeo: $\mathbf{m}_w$ está en $W_{\text{esp}}^{\perp}$.
<!-- #endregion -->

Los tres cosenos del pico. La función `coseno(a, b)` es la de la L10; `centra_especie(col)` resta a una
columna la media de cada especie, como la celda anterior. El coseno de las columnas en bruto, el de las
centradas (la correlación $r$ de la L04) y el de las centradas por especie miden tres cosas distintas.

```python
def coseno(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


def centra_especie(col):
    x = completos[col].to_numpy()
    return x - completos.groupby("species")[col].transform("mean").to_numpy()


largo = completos["bill_length_mm"].to_numpy()
prof = completos["bill_depth_mm"].to_numpy()
lc, pc = largo - largo.mean(), prof - prof.mean()
lw, pw = centra_especie("bill_length_mm"), centra_especie("bill_depth_mm")
print("en bruto:             ", round(coseno(largo, prof), 4))
print("centrados (r):        ", round(coseno(lc, pc), 4))
print("centrados por especie:", round(coseno(lw, pw), 4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
en bruto:              0.9826
centrados (r):         -0.2351
centrados por especie: 0.5279
~~~
</details>

Tres números para las mismas dos medidas. En bruto, $0.9826$: las dos columnas tienen todas sus
componentes positivas, así que apuntan casi en la misma dirección de $\mathbb{R}^{342}$, y este coseno no
dice si un pico más largo va con uno más profundo. Centrados, $r = -0.2351$, la correlación de la L04:
compara a cada pingüino con la media de todos y mezcla las especies. Centrados por especie, $0.5279$:
compara a cada pingüino con la media de su especie, y responde si, dentro de una especie, un pico más
largo va con uno más profundo. Es la inversión de la L04 ($-0.235$ en total; $0.391$, $0.654$ y $0.643$
dentro de cada especie), leída como un cambio de subespacio: $\operatorname{Gen}\{\mathbf{1}\}^{\perp}$ o
$W_{\text{esp}}^{\perp}$.
<!-- #endregion -->

Las dos nubes, una al lado de la otra: a la izquierda los pingüinos centrados (se les resta la media de
todos), a la derecha centrados por especie (a cada uno, la media de su especie).

```python
especies = ["Adelie", "Chinstrap", "Gentoo"]
colores = ["tab:orange", "tab:purple", "tab:green"]
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
paneles = [(lc, pc, "centrados"), (lw, pw, "centrados por especie")]
for ax, (a, b, nombre) in zip(axs, paneles):
    for esp, color in zip(especies, colores):
        cual = (completos["species"] == esp).to_numpy()
        ax.scatter(a[cual], b[cual], s=8, color=color, label=esp)
    ax.set_title(f"{nombre}: coseno {coseno(a, b):.3f}")
    ax.set_xlabel("largo del pico (mm)")
    ax.set_ylabel("profundidad del pico (mm)")
axs[0].legend()
plt.show()
```

<!-- #region -->
A la izquierda, cada especie ocupa su propia zona: los Adelie, a la izquierda (picos más cortos que la
media de todos), y los Gentoo, abajo (picos menos profundos). A la derecha, las tres nubes quedan
centradas en el origen, una encima de otra, y cada una sube hacia la derecha: dentro de cada especie, un
pico más largo va con uno más profundo.
<!-- #endregion -->

La masa centrada es la suma de dos partes: la de dentro de las especies, $\mathbf{m}_w$, y la de entre
especies, $\mathbf{m}_b$, que le da a cada pingüino la media de su especie menos la media de todos. La
primera está en $W_{\text{esp}}^{\perp}$ y la segunda en $W_{\text{esp}}$ (es una combinación de las
indicadoras), así que son ortogonales, y por el teorema de Pitágoras sus normas al cuadrado suman
$\|\mathbf{m}_c\|^2$.

```python
m_b = media_esp - masa.mean()                              # entre especies
print("m_c = m_w + m_b:", np.allclose(m_c, m_w + m_b))
print("m_w . m_b =", round(m_w @ m_b, 4) + 0.0)
print("|m_c|^2 =", round(m_c @ m_c, 1))
print("|m_w|^2 + |m_b|^2 =", round(m_w @ m_w, 1), "+", round(m_b @ m_b, 1),
      "=", round(m_w @ m_w + m_b @ m_b, 1))
print("parte entre especies:", round((m_b @ m_b) / (m_c @ m_c), 4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
m_c = m_w + m_b: True
m_w . m_b = 0.0
|m_c|^2 = 219307697.4
|m_w|^2 + |m_b|^2 = 72443483.2 + 146864214.2 = 219307697.4
parte entre especies: 0.6697
~~~
</details>

$\mathbf{m}_w \cdot \mathbf{m}_b$ da un número del tamaño del redondeo, que la celda redondea a 0. Las
normas al cuadrado suman: $72\,443\,483.2 + 146\,864\,214.2 = 219\,307\,697.4 = \|\mathbf{m}_c\|^2$, el
teorema de Pitágoras en $\mathbb{R}^{342}$. La parte entre especies es $0.6697$ de $\|\mathbf{m}_c\|^2$: el
67% de la suma de los cuadrados de las desviaciones de la masa está entre las especies, y el 33%, dentro
de ellas. Es una proporción de normas al cuadrado, no una afirmación sobre causas.
<!-- #endregion -->

**Completa:** los tres cosenos de la aleta y la masa, y la varianza de la suma de las dos estandarizadas,
$\mathbf{z}_a + \mathbf{z}_m$. Quita los `#` y completa.

```python
# aleta = completos["flipper_length_mm"].to_numpy()
# a_c = aleta - aleta.mean()
# print("en bruto:             ", round(coseno(aleta, masa), 4))
# print("centrados (r):        ", round(coseno(a_c, ____), 4))
# print("centrados por especie:",
#       round(coseno(centra_especie("flipper_length_mm"), centra_especie("body_mass_g")), 4))
# z_a = a_c / aleta.std(ddof=1)
# z_m = m_c / masa.std(ddof=1)
# r = coseno(a_c, m_c)
# print("var(z_a + z_m) =", round((z_a + z_m).std(ddof=1) ** 2, 4), "  2 + 2r =", round(2 + 2 * r, 4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
en bruto:              0.9913
centrados (r):         0.8712
centrados por especie: 0.5848
var(z_a + z_m) = 3.7424   2 + 2r = 3.7424
~~~

Una solución:

~~~python
aleta = completos["flipper_length_mm"].to_numpy()
a_c = aleta - aleta.mean()
print("en bruto:             ", round(coseno(aleta, masa), 4))
print("centrados (r):        ", round(coseno(a_c, m_c), 4))
print("centrados por especie:",
      round(coseno(centra_especie("flipper_length_mm"), centra_especie("body_mass_g")), 4))
z_a = a_c / aleta.std(ddof=1)
z_m = m_c / masa.std(ddof=1)
r = coseno(a_c, m_c)
print("var(z_a + z_m) =", round((z_a + z_m).std(ddof=1) ** 2, 4), "  2 + 2r =", round(2 + 2 * r, 4))
~~~

La aleta y la masa: $0.9913$ en bruto, $r = 0.8712$ centrados (la correlación de la L04) y $0.5848$
centrados por especie. Los tres son positivos, y el centrado por especie es el menor. Y
$\operatorname{var}(\mathbf{z}_a + \mathbf{z}_m) = 3.7424 = 2 + 2r$, no $2$: cada estandarizada tiene
varianza 1, pero no son ortogonales en la covarianza ($r \neq 0$), así que Pitágoras no se aplica y
aparece el término $2\operatorname{cov}(\mathbf{z}_a, \mathbf{z}_m) = 2r$.
</details>
<!-- #endregion -->

## Tu turno

### Ejercicio 1: el peso de la población

Cuatro municipios (inventados) tienen dos indicadores, $\mathbf{x} = (2, 4, 6, 8)$ y
$\mathbf{y} = (5, 3, 3, 5)$, y poblaciones $(1, 1, 1, 5)$, en decenas de miles. Con las poblaciones como
pesos, calcula con `producto_pesos` las medias con pesos, $\bar x_{\mathbf{d}} = \langle \mathbf{x},
\mathbf{1} \rangle_{\mathbf{d}} / \langle \mathbf{1}, \mathbf{1} \rangle_{\mathbf{d}}$ y la de
$\mathbf{y}$; centra con ellas y comprueba que $\mathbf{x} - \bar x_{\mathbf{d}}\mathbf{1}$ es ortogonal
a $\mathbf{1}$ con los pesos, y no con el producto punto. Calcula la correlación sin pesos y la
correlación con pesos, el coseno de los vectores centrados con pesos para $\langle \cdot, \cdot
\rangle_{\mathbf{d}}$. ¿Cuál responde "entre los habitantes de los cuatro municipios, ¿los dos
indicadores van juntos?", y cuál "¿los municipios con $x$ más alto tienen $y$ más alto?"?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
medias con pesos: 6.5 4.5   sin pesos: 5.0 4.0
<x_d, 1> con pesos: 0.0   x_d . 1: -6.0
r sin pesos: 0.0
r con pesos: 0.3974
~~~

~~~python
x = np.array([2, 4, 6, 8])
y = np.array([5, 3, 3, 5])
pob = np.array([1, 1, 1, 5])                    # los pesos: la poblacion
unos4 = np.ones(4)
x_m = producto_pesos(x, unos4, pob) / producto_pesos(unos4, unos4, pob)
y_m = producto_pesos(y, unos4, pob) / producto_pesos(unos4, unos4, pob)
x_d, y_d = x - x_m, y - y_m                     # centrados con pesos
print("medias con pesos:", x_m, y_m, "  sin pesos:", x.mean(), y.mean())
print("<x_d, 1> con pesos:", producto_pesos(x_d, unos4, pob), "  x_d . 1:", x_d @ unos4)
print("r sin pesos:", round(coseno(x - x.mean(), y - y.mean()), 4))
print("r con pesos:", round(producto_pesos(x_d, y_d, pob) / (norma(x_d, pob) * norma(y_d, pob)), 4))
~~~

Con pesos, las medias son $6.5$ y $4.5$ (sin pesos, $5$ y $4$): el municipio de peso 5 cuenta cinco
veces. $\mathbf{x} - 6.5\,\mathbf{1}$ es ortogonal a $\mathbf{1}$ con los pesos, y no con el producto punto
($-6$): el centrado de la L04 da un vector ortogonal a $\mathbf{1}$ para el producto interno en el que se
hace. Sin pesos, $r = 0$: entre los cuatro municipios, los indicadores no están correlacionados. Con
pesos, $r_{\mathbf{d}} \approx 0.397$. La pregunta por los habitantes pide la correlación con pesos,
porque cada habitante cuenta una vez y el municipio grande tiene la mayoría de ellos; la pregunta por los
municipios pide la correlación sin pesos, porque cada municipio cuenta una vez.
</details>
<!-- #endregion -->

### Ejercicio 2: evaluación en cuatro puntos

En $\mathbb{P}_3$, ¿es $\langle p, q \rangle = p(-1)q(-1) + p(0)q(0) + p(1)q(1) + p(2)q(2)$ un producto
interno? Con tres puntos no lo era: $t^3 - t$ vale 0 en $-1$, $0$ y $1$. Después busca un polinomio
$p \neq 0$ de $\mathbb{P}_3$ ortogonal a $1$, $t$ y $t^2$ para este producto interno. **Pista:** con
$V_4$ la matriz de filas $(1, s, s^2, s^3)$, los productos de $p$ con $1$, $t$ y $t^2$ son las entradas
de $V_4[:, :3]^T V_4\,\mathbf{a}$, con $\mathbf{a}$ los coeficientes de $p$; busca $\mathbf{a}$ en el
espacio nulo, con SymPy.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
rango de V4: 4
coeficientes (a0, a1, a2, a3): [9, -13, -15, 10]
valores en -1, 0, 1, 2: [-3, 9, -9, 3]
productos con 1, t, t^2: [0, 0, 0]
~~~

~~~python
V4 = sp.Matrix([[1, a, a ** 2, a ** 3] for a in [-1, 0, 1, 2]])
print("rango de V4:", V4.rank())
G = V4[:, :3].T @ V4                       # fila i: el producto de t^i con p
coef = G.nullspace()[0] * 10               # coeficientes enteros
print("coeficientes (a0, a1, a2, a3):", list(coef))
print("valores en -1, 0, 1, 2:", list(V4 @ coef))
print("productos con 1, t, t^2:", list(G @ coef))
~~~

$V_4$ tiene rango 4: el único polinomio de $\mathbb{P}_3$ que vale 0 en los cuatro puntos es el
polinomio cero (la interpolación de la L10). Así que $\langle p, p \rangle = 0$ solo si $p = 0$, y la
evaluación en $-1, 0, 1, 2$ es un producto interno en $\mathbb{P}_3$; las otras tres propiedades se
cumplen como con tres puntos. $p(t) = 10t^3 - 15t^2 - 13t + 9$ es ortogonal a $1$, $t$ y $t^2$: sus
valores, $(-3, 9, -9, 3)$, son ortogonales a los de $1$, $t$ y $t^2$. El espacio nulo tiene dimensión 1,
así que, salvo múltiplos, es el único.
</details>
<!-- #endregion -->

### Ejercicio 3: predice antes de calcular

Escoge dos columnas de los pingüinos que no sean la pareja del pico ni la de la aleta y la masa. Antes
de calcular, predice el signo de sus tres cosenos (en bruto, centrados y centrados por especie). Después
calcúlalos con `coseno` y `centra_especie`, y calcula la parte entre especies de cada columna, como la
de la masa.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

Una respuesta posible, con la profundidad del pico y la aleta:

~~~text
en bruto:              0.9864
centrados (r):         -0.5839
centrados por especie: 0.4876
parte entre especies: 0.6798 0.7782
~~~

~~~python
def parte_entre(col):
    x = completos[col].to_numpy()
    x_c = x - x.mean()
    x_b = x_c - centra_especie(col)            # la parte entre especies
    return (x_b @ x_b) / (x_c @ x_c)


c1, c2 = "bill_depth_mm", "flipper_length_mm"
x1, x2 = completos[c1].to_numpy(), completos[c2].to_numpy()
print("en bruto:             ", round(coseno(x1, x2), 4))
print("centrados (r):        ", round(coseno(x1 - x1.mean(), x2 - x2.mean()), 4))
print("centrados por especie:", round(coseno(centra_especie(c1), centra_especie(c2)), 4))
print("parte entre especies:", round(parte_entre(c1), 4), round(parte_entre(c2), 4))
~~~

En bruto, $0.9864$: positivo, como el de cualquier pareja de columnas con todas sus componentes
positivas. Centrados, $r = -0.5839$: en el total, los pingüinos de aleta más larga tienen el pico menos
profundo, y los Gentoo tienen a la vez la aleta más larga y el pico menos profundo de las tres especies.
Centrados por especie, $0.4876$: dentro de cada especie, la relación es positiva. La parte entre especies
es $0.6798$ para la profundidad del pico y $0.7782$ para la aleta.
</details>
<!-- #endregion -->

## Resumen

- `producto_pesos(u, v, d)` calcula un producto interno con pesos, `(d * u) @ v`. Con los pesos
  $(2, 1)$, $(1, 1)$ y $(1, -2)$ son ortogonales; con el producto punto, no.
- El producto interno de evaluación en $\mathbb{P}_2$ es el producto punto de los valores $V\mathbf{a}$,
  con la matriz de Vandermonde de la L10.
- `prueba_axiomas` encuentra un contraejemplo cuando una muestra cae en él; si no lo encuentra, no prueba
  nada: no vio que $\operatorname{cov}(\mathbf{1}, \mathbf{1}) = 0$.
- El complemento de $\operatorname{Gen}\{\mathbf{v}_1, \ldots, \mathbf{v}_k\}$ es
  `sp.Matrix([v1, ..., vk]).nullspace()`, con los vectores como filas; el de un subespacio dado por
  ecuaciones lo generan las filas de los coeficientes. `A @ N` y `Cb.T @ Y` dan ceros:
  $(\operatorname{Fil} A)^{\perp} = \operatorname{Nul} A$ y $(\operatorname{Col} A)^{\perp} =
  \operatorname{Nul} A^T$.
- `S.T @ S` da todos los productos punto de las columnas: las indicadoras de especie son ortogonales, y
  sus correlaciones son negativas.
- `groupby("species")[col].transform("mean")` centra por especie. El coseno de dos columnas depende de lo
  que se les quite antes: $0.9826$, $-0.2351$ y $0.5279$ para el pico.
- La masa centrada es la suma de dos partes ortogonales, dentro y entre especies, y sus normas al
  cuadrado suman: el 67% está entre especies.
- Las próximas lecciones de la Unidad V usan la ortogonalidad para proyectar sobre un subespacio y para
  los mínimos cuadrados.
