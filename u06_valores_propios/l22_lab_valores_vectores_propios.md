---
title: "Lab: Valores y vectores propios: las direcciones que una matriz no gira"
unit: "VI"
lesson: 22
type: lab
tags: [vector propio, valor propio, ecuación característica, espacio propio, multiplicidad, np.linalg.eig, SymPy, matriz de correlaciones, pingüinos]
difficulty: intermediate
duration: "60 mins"
---

# Lab: Valores y vectores propios: las direcciones que una matriz no gira

**Meta:** decidir con código si un vector es vector propio de una matriz, y con qué valor propio; hallar los valores
propios y los espacios propios con SymPy, por la ecuación característica, y con `np.linalg.eig`, y leer lo que cada uno
devuelve; y leer los valores propios de la matriz de correlaciones de los pingüinos como varianzas. Acompaña a la página de
conceptos [Valores y vectores propios: las direcciones que una matriz no gira](l22_concept_valores_vectores_propios.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u06_valores_propios/l22_lab_valores_vectores_propios.ipynb)

## Preparación

Colab ya tiene todo lo que usa este laboratorio: no hay nada que instalar.

Los pingüinos son los de la lección 1, del mismo archivo: las 342 aves con las cuatro medidas completas, estandarizadas
como en la lección 17 ($Z$). `plot_transform` es la función de la lección 13, copiada aquí sin cambios.

El orden y los signos de las columnas que devuelve `np.linalg.eig`, y la última cifra de lo que calcula (los vectores
propios de los pingüinos, el número diminuto y el número de condición del Paso 3, los errores del Ejercicio 1), pueden
salir distintos en Colab. Por eso cada lectura habla de lo que dio esta corrida, y la celda de los pingüinos ordena los
valores propios de mayor a menor y fija el signo de $\mathbf{q}_1$ por su componente de la aleta.

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp

RUTA = Path("../u01_vectores/data/penguins.csv")
URL = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u01_vectores/data/penguins.csv"
pinguinos = pd.read_csv(RUTA if RUTA.exists() else URL)
VARIABLES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
completos = pinguinos.dropna(subset=VARIABLES).reset_index(drop=True)
X = completos[VARIABLES].to_numpy(dtype=float)
n = len(X)
Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)        # estandarizadas, como en la L17
print("pinguinos completos:", n, "  medidas:", X.shape[1])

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
pinguinos completos: 342   medidas: 4
~~~
</details>
<!-- #endregion -->

## Paso 1: vectores que no giran

Un vector $\mathbf{v} \neq \mathbf{0}$ es **vector propio** de $A$ si $A\mathbf{v} = \lambda\mathbf{v}$ para algún número
$\lambda$, su **valor propio**: $A$ no lo saca de su recta. La celda define $A$ y una función que lo decide. Si
$A\mathbf{v} = c\,\mathbf{v}$, al multiplicar por $\mathbf{v}$ queda $A\mathbf{v} \cdot \mathbf{v} = c\,(\mathbf{v} \cdot
\mathbf{v})$: el único múltiplo posible es el coeficiente de la proyección de $A\mathbf{v}$ sobre $\mathbf{v}$, el de la
lección 17. La función calcula ese $c$ y comprueba si $A\mathbf{v}$ es de verdad $c\,\mathbf{v}$.

```python
A = np.array([[4, 1],
              [2, 3]])

def es_vector_propio(A, v):
    """Devuelve el valor propio si Av es un multiplo de v (v distinto de 0); si no, None."""
    v = np.array(v, dtype=float)
    if np.allclose(v, 0):
        return None                           # el vector 0 nunca es vector propio
    Av = A @ v
    lam = (Av @ v) / (v @ v)                  # el unico multiplo posible: el coeficiente de la proyeccion (L17)
    return lam if np.allclose(Av, lam * v) else None

for v in [(1, 1), (1, -2), (1, 0), (0, 0)]:
    print("v =", v, "  Av =", A @ np.array(v), "  valor propio:", es_vector_propio(A, v))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
v = (1, 1)   Av = [5 5]   valor propio: 5.0
v = (1, -2)   Av = [ 2 -4]   valor propio: 2.0
v = (1, 0)   Av = [4 2]   valor propio: None
v = (0, 0)   Av = [0 0]   valor propio: None
~~~
</details>

$\mathbf{v}_1 = (1, 1)$ sale multiplicado por 5 y $\mathbf{v}_2 = (1, -2)$ por 2: son vectores propios de $A$, con valores
propios $\lambda_1 = 5$ y $\lambda_2 = 2$. $\mathbf{e}_1 = (1, 0)$ va a $(4, 2)$, que no está en su recta. El vector
$\mathbf{0}$ cumple $A\mathbf{0} = \lambda\mathbf{0}$ con cualquier $\lambda$, y por eso la definición lo deja fuera.
<!-- #endregion -->

La figura muestra lo mismo sobre el plano: $A$ con `plot_transform`, y las dos rectas de $\mathbf{v}_1$ y $\mathbf{v}_2$
en líneas discontinuas. Sobre cada recta, un vector de longitud 1 en negro y su imagen por $A$, en el color de la recta.

```python
ax = plot_transform(A, titulo="A y sus dos rectas de vectores propios")
for v, valor, color in [((1, 1), 5, "tab:green"), ((1, -2), 2, "tab:purple")]:
    u = np.array(v) / np.linalg.norm(v)                     # longitud 1, sobre la recta de v
    ax.plot([-10 * u[0], 10 * u[0]], [-10 * u[1], 10 * u[1]], "--", color=color,
            label=f"recta de {v}, valor propio {valor}")
    Au = A @ u
    ax.arrow(0, 0, Au[0], Au[1], color=color, width=0.06, length_includes_head=True)
    ax.arrow(0, 0, u[0], u[1], color="black", width=0.06, length_includes_head=True)
ax.set_xlim(-6, 6)
ax.set_ylim(-6, 6)
ax.set_xlabel("primera coordenada")
ax.set_ylabel("segunda coordenada")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
plt.show()
```

<!-- #region -->
Sobre la recta verde, el vector negro de longitud 1 va a la flecha verde, de longitud 5, en la misma recta y en el mismo
sentido; sobre la morada, a la flecha morada, de longitud 2. En cambio, $A\mathbf{e}_1$ (azul) y $A\mathbf{e}_2$ (roja)
salen de las rectas de $\mathbf{e}_1$ y $\mathbf{e}_2$: la circunferencia gris se vuelve una elipse naranja, y casi
todas las direcciones giran. Las rectas discontinuas no son perpendiculares: $\mathbf{v}_1 \cdot \mathbf{v}_2 = -1$.
<!-- #endregion -->

Ahora tú. **(a)** Usa `es_vector_propio` con cuatro aplicaciones de la lección 13: la reflexión
$\begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$ con $(1, 1)$, $(1, -1)$ y $(1, 0)$; la cizalla
$\begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}$ con $(1, 0)$, $(0, 1)$ y $(1, 1)$; la rotación por $\pi/2$ y la rotación
por $\pi$, cada una con $(1, 0)$ y $(1, 1)$. **(b)** Explica cada resultado con la geometría de la aplicación, sin
cuentas.

```python
# Completa las lineas marcadas con ____ y quita los # para ejecutarlas.
# reflexion = np.array([[0, 1],
#                       [1, 0]])
# cizalla = ____
# rotacion = ____                  # por pi/2
# rotacion180 = ____               # por pi
# for nombre, K, candidatos in [("reflexion", reflexion, [(1, 1), (1, -1), (1, 0)]),
#                               ("cizalla", cizalla, [(1, 0), (0, 1), (1, 1)]),
#                               ("rotacion", rotacion, [(1, 0), (1, 1)]),
#                               ("rotacion 180", rotacion180, [(1, 0), (1, 1)])]:
#     for v in candidatos:
#         print(f"{nombre:13}", "v =", v, "  valor propio:", ____)
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
reflexion     v = (1, 1)   valor propio: 1.0
reflexion     v = (1, -1)   valor propio: -1.0
reflexion     v = (1, 0)   valor propio: None
cizalla       v = (1, 0)   valor propio: 1.0
cizalla       v = (0, 1)   valor propio: None
cizalla       v = (1, 1)   valor propio: None
rotacion      v = (1, 0)   valor propio: None
rotacion      v = (1, 1)   valor propio: None
rotacion 180  v = (1, 0)   valor propio: -1.0
rotacion 180  v = (1, 1)   valor propio: -1.0
~~~

Una solución:

~~~python
reflexion = np.array([[0, 1],
                      [1, 0]])
cizalla = np.array([[1, 1],
                    [0, 1]])
rotacion = np.array([[0, -1],
                     [1, 0]])                 # por pi/2
rotacion180 = np.array([[-1, 0],
                        [0, -1]])             # por pi
for nombre, K, candidatos in [("reflexion", reflexion, [(1, 1), (1, -1), (1, 0)]),
                              ("cizalla", cizalla, [(1, 0), (0, 1), (1, 1)]),
                              ("rotacion", rotacion, [(1, 0), (1, 1)]),
                              ("rotacion 180", rotacion180, [(1, 0), (1, 1)])]:
    for v in candidatos:
        print(f"{nombre:13}", "v =", v, "  valor propio:", es_vector_propio(K, v))
~~~

**(a)** La reflexión: $1$ con $(1, 1)$, $-1$ con $(1, -1)$, y $(1, 0)$ no es vector propio. La cizalla: $1$ con $(1, 0)$;
ni $(0, 1)$ ni $(1, 1)$ lo son. La rotación por $\pi/2$: ninguno de los dos. La rotación por $\pi$: $-1$ con los dos.

**(b)** La reflexión es el espejo en la recta $y = x$: los puntos de esa recta se quedan (valor propio 1), los de la recta
perpendicular cambian de lado (valor propio $-1$), y $(1, 0)$ va a $(0, 1)$, otra recta. La cizalla mueve cada punto en la
dirección de $\mathbf{e}_1$, tanto como su segunda coordenada: solo los puntos del eje $x$ se quedan, y cualquier vector
con segunda coordenada distinta de 0 sale de su recta. La rotación por $\pi/2$ gira todas las direcciones. La rotación por
$\pi$ es $-I$: manda cada vector a su opuesto, en la misma recta, así que todo vector distinto de $\mathbf{0}$ es vector
propio, con $-1$.
</details>
<!-- #endregion -->

## Paso 2: la ecuación característica con SymPy

$\lambda$ es valor propio de $A$ si y solo si $A - \lambda I$ no es invertible, es decir, si $\det(A - \lambda I) = 0$:
la **ecuación característica**. Sus vectores propios, con $\mathbf{0}$, forman el **espacio propio**
$\operatorname{Nul}(A - \lambda I)$. La celda hace las dos cosas con SymPy, en fracciones exactas, para $A$ y para la
$M$ de $3 \times 3$ de la sección 2 de la página de conceptos: factoriza $\det(K - \lambda I)$, resuelve la ecuación y
pide una base de cada espacio nulo con `.nullspace()`, como en la lección 7.

```python
lam = sp.symbols("lambda")
M3 = sp.Matrix([[4, 0, 1],
                [-2, 1, 0],
                [-2, 0, 1]])
for nombre, K in [("A", sp.Matrix(A)), ("M", M3)]:
    I = sp.eye(K.rows)
    print(nombre, "  det(K - lambda I) =", sp.factor((K - lam * I).det()))
    for valor in sp.solve((K - lam * I).det(), lam):
        base = [list(b) for b in (K - valor * I).nullspace()]
        print("   lambda =", valor, "  base de Nul(K - lambda I):", base)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
A   det(K - lambda I) = (lambda - 5)*(lambda - 2)
   lambda = 2   base de Nul(K - lambda I): [[-1/2, 1]]
   lambda = 5   base de Nul(K - lambda I): [[1, 1]]
M   det(K - lambda I) = -(lambda - 3)*(lambda - 2)*(lambda - 1)
   lambda = 1   base de Nul(K - lambda I): [[0, 1, 0]]
   lambda = 2   base de Nul(K - lambda I): [[-1/2, 1, 1]]
   lambda = 3   base de Nul(K - lambda I): [[-1, 1, 1]]
~~~
</details>

Los valores propios de $A$ son 5 y 2, como en el Paso 1, y los de $M$ son 1, 2 y 3. Las bases de SymPy son múltiplos de las
de la página de conceptos: $\left(-\frac{1}{2}, 1\right) = -\frac{1}{2}(1, -2)$ para $A$; para $M$,
$\left(-\frac{1}{2}, 1, 1\right) = -\frac{1}{2}(1, -2, -2)$ y $(-1, 1, 1) = -(1, -1, -1)$. Un espacio propio es una recta (o
un plano, o más) y cualquier múltiplo no nulo de un vector propio también lo es: SymPy escoge el suyo, con un 1 en una
variable libre y 0 en las demás libres.
<!-- #endregion -->

Ahora tú. **(a)** Con $N = \begin{pmatrix} 5 & -2 & 0 \\ 1 & 2 & 0 \\ 0 & 0 & 3 \end{pmatrix}$, imprime
$\det(N - \lambda I)$ factorizado y una base de cada espacio propio, como en la celda, con su dimensión. Compara la
dimensión de cada espacio propio con la multiplicidad de su valor propio, que se lee en el polinomio factorizado.
**(b)** `sp.Matrix(...).eigenvects()` devuelve, para cada valor propio, el valor, su multiplicidad y una base de su espacio
propio. Úsalo con la cizalla $\begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}$ y lee lo que dice.

```python
# Completa las lineas marcadas con ____ y quita los # para ejecutarlas.
# (a) Los espacios propios de N
# N = sp.Matrix([[5, -2, 0],
#                [1, 2, 0],
#                [0, 0, 3]])
# I3 = sp.eye(3)
# print("N   det(N - lambda I) =", ____)
# for valor in sp.solve(____, lam):
#     base = [list(b) for b in ____]
#     print("   lambda =", valor, "  base:", base, "  dimension:", len(base))
# (b) La cizalla
# for valor, multiplicidad, base in ____.eigenvects():
#     print("cizalla   lambda =", valor, "  multiplicidad:", multiplicidad,
#           "  base:", [list(b) for b in base])
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
N   det(N - lambda I) = -(lambda - 4)*(lambda - 3)**2
   lambda = 3   base: [[1, 1, 0], [0, 0, 1]]   dimension: 2
   lambda = 4   base: [[2, 1, 0]]   dimension: 1
cizalla   lambda = 1   multiplicidad: 2   base: [[1, 0]]
~~~

Una solución:

~~~python
N = sp.Matrix([[5, -2, 0],
               [1, 2, 0],
               [0, 0, 3]])
I3 = sp.eye(3)
print("N   det(N - lambda I) =", sp.factor((N - lam * I3).det()))
for valor in sp.solve((N - lam * I3).det(), lam):
    base = [list(b) for b in (N - valor * I3).nullspace()]
    print("   lambda =", valor, "  base:", base, "  dimension:", len(base))
for valor, multiplicidad, base in sp.Matrix([[1, 1], [0, 1]]).eigenvects():
    print("cizalla   lambda =", valor, "  multiplicidad:", multiplicidad,
          "  base:", [list(b) for b in base])
~~~

**(a)** $\det(N - \lambda I) = -(\lambda - 3)^2(\lambda - 4)$: 3 es raíz doble (multiplicidad 2) y 4 es simple. El espacio
propio de 3 tiene base $(1, 1, 0)$, $(0, 0, 1)$: es un plano, de dimensión 2, igual a la multiplicidad. El de 4 es la recta
de $(2, 1, 0)$, de dimensión 1, también igual a la multiplicidad. Todo vector distinto de $\mathbf{0}$ del plano es vector
propio de $N$ con valor propio 3.

**(b)** La cizalla tiene un solo valor propio, 1, de multiplicidad 2, y su espacio propio es la recta de $(1, 0)$: una sola
dirección, aunque la raíz sea doble. Es lo que vio el Paso 1: solo los puntos del eje $x$ se quedan en su recta.
</details>
<!-- #endregion -->

## Paso 3: np.linalg.eig

`np.linalg.eig` hace lo mismo en punto flotante: `valores, vectores = np.linalg.eig(K)` devuelve los valores propios y una
matriz $V$ (`vectores`) cuya columna $j$ es un vector propio para `valores[j]`. La celda lo aplica a $A$ y a $M$ (las dos se
llaman $K$ dentro del ciclo), y comprueba las columnas todas a la vez: `vectores * valores` multiplica cada columna por su
valor propio, así que $K V$ debe ser igual a ella.

```python
for nombre, K in [("A", A), ("M", np.array(M3, dtype=float))]:
    valores, vectores = np.linalg.eig(K)
    print(nombre, "  valores:", valores.round(6) + 0.0)
    print("vectores (columnas):")
    print(vectores.round(4) + 0.0)
    print("K V = V por los valores:", np.allclose(K @ vectores, vectores * valores))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
A   valores: [5. 2.]
vectores (columnas):
[[ 0.7071 -0.4472]
 [ 0.7071  0.8944]]
K V = V por los valores: True
M   valores: [1. 3. 2.]
vectores (columnas):
[[ 0.      0.5774 -0.3333]
 [ 1.     -0.5774  0.6667]
 [ 0.     -0.5774  0.6667]]
K V = V por los valores: True
~~~
</details>

Los valores son los de SymPy, pero en el orden que dio esta corrida: para $M$, 1, 3 y 2, sin ordenar. Cada columna tiene
longitud 1 y es un múltiplo del vector de la página de conceptos: $(0.7071, 0.7071) = (1, 1)/\sqrt{2}$,
$(-0.4472, 0.8944) = -(1, -2)/\sqrt{5}$; para $M$, $(0, 1, 0)$, $(0.5774, -0.5774, -0.5774) = (1, -1, -1)/\sqrt{3}$ y
$(-0.3333, 0.6667, 0.6667) = -(1, -2, -2)/3$. El signo también es el de esta corrida. Para leer `eig`, se empareja cada
columna con su valor por la posición, y se compara la dirección, no los números.
<!-- #endregion -->

Ahora tú. **(a)** Aplica `np.linalg.eig` a la $N$ del Paso 2. Comprueba con `np.allclose` que $N V$ es $V$ por los valores,
y muestra que las dos columnas del valor doble 3 están en el plano del Paso 2, el de $\mathbf{b}_1 = (1, 1, 0)$ y
$\mathbf{b}_2 = (0, 0, 1)$. **(b)** Aplica `np.linalg.eig` a la cizalla. Imprime sus dos columnas y, con
`np.linalg.cond` (lección 21), el número de condición de la matriz que forman. ¿Qué no dice `eig`?

```python
# Completa las lineas marcadas con ____ y quita los # para ejecutarlas.
# (a) N en punto flotante
# N = sp.Matrix([[5, -2, 0],
#                [1, 2, 0],
#                [0, 0, 3]])
# Nf = np.array(N, dtype=float)
# valores_n, vectores_n = ____
# print("N   valores:", valores_n.round(6) + 0.0)
# print(vectores_n.round(4) + 0.0)
# print("N V = V por los valores:", ____)
# b1, b2 = np.array([1, 1, 0]), np.array([0, 0, 1])
# for j in range(3):
#     if np.allclose(valores_n[j], 3):
#         v = vectores_n[:, j]
#         print(f"columna {j + 1} en el plano de b1 y b2:", ____)   # v = v[0] b1 + v[2] b2?
# (b) La cizalla
# valores_c, vectores_c = ____
# print("cizalla   valores:", valores_c)
# print("columna 1:", vectores_c[:, 0])
# print("columna 2:", vectores_c[0, 1], f"{vectores_c[1, 1]:.1e}")
# print("numero de condicion de las columnas:", f"{____:.1e}")
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
N   valores: [4. 3. 3.]
[[0.8944 0.7071 0.    ]
 [0.4472 0.7071 0.    ]
 [0.     0.     1.    ]]
N V = V por los valores: True
columna 2 en el plano de b1 y b2: True
columna 3 en el plano de b1 y b2: True
cizalla   valores: [1. 1.]
columna 1: [1. 0.]
columna 2: -1.0 2.2e-16
numero de condicion de las columnas: 9.0e+15
~~~

Una solución (la $N$ es la del Paso 2):

~~~python
N = sp.Matrix([[5, -2, 0],
               [1, 2, 0],
               [0, 0, 3]])
Nf = np.array(N, dtype=float)
valores_n, vectores_n = np.linalg.eig(Nf)
print("N   valores:", valores_n.round(6) + 0.0)
print(vectores_n.round(4) + 0.0)
print("N V = V por los valores:", np.allclose(Nf @ vectores_n, vectores_n * valores_n))
b1, b2 = np.array([1, 1, 0]), np.array([0, 0, 1])
for j in range(3):
    if np.allclose(valores_n[j], 3):
        v = vectores_n[:, j]
        print(f"columna {j + 1} en el plano de b1 y b2:", np.allclose(v, v[0] * b1 + v[2] * b2))
valores_c, vectores_c = np.linalg.eig(np.array([[1, 1], [0, 1]], dtype=float))
print("cizalla   valores:", valores_c)
print("columna 1:", vectores_c[:, 0])
print("columna 2:", vectores_c[0, 1], f"{vectores_c[1, 1]:.1e}")
print("numero de condicion de las columnas:", f"{np.linalg.cond(vectores_c):.1e}")
~~~

**(a)** En esta corrida los valores salen en el orden 4, 3, 3, y $N V = V$ por los valores. La segunda y la tercera
columna, las del valor 3, son $(0.7071, 0.7071, 0) = 0.7071\,\mathbf{b}_1$ y $(0, 0, 1) = \mathbf{b}_2$: combinaciones de la base del Paso 2,
así que están en su plano. `eig` da otra base del mismo espacio propio, con columnas de longitud 1.

**(b)** `eig` da el valor 1 dos veces y dos columnas: $(1, 0)$ y $(-1, 2.2 \times 10^{-16})$. La segunda es $(-1, 0)$
salvo un error del tamaño del redondeo: las dos columnas son casi paralelas, y el número de condición de la matriz que
forman, $9.0 \times 10^{15}$, lo confirma (lección 21: columnas casi paralelas). Lo que `eig` no dice es que la cizalla tiene
una sola dirección propia: devuelve dos columnas, sin aviso, y hay que mirarlas para ver que son la misma recta. SymPy, en
el Paso 2, sí lo dijo: multiplicidad 2 y una base con un solo vector.
</details>
<!-- #endregion -->

## Paso 4: los pingüinos

Con datos estandarizados $Z$, la matriz de correlaciones es $R = Z^TZ/(n - 1)$, como en las lecciones 5 y 17 (en las
lecciones 11 y 19, $R$ era otra matriz). Si $\mathbf{q}$ es un vector propio unitario de $R$ con valor propio $\lambda$,
las coordenadas $Z\mathbf{q}$ de las aves a lo largo de $\mathbf{q}$ tienen varianza
$\mathbf{q}^TR\mathbf{q} = \lambda\,\mathbf{q}^T\mathbf{q} = \lambda$. La celda lo mira primero en la aleta y la masa, el
bloque de $2 \times 2$ de la lección 14, y después en las cuatro medidas, con los valores ordenados de mayor a menor.

```python
R = Z.T @ Z / (n - 1)                                   # la matriz de correlaciones (L05, L17)
r = R[2, 3]                                             # aleta y masa
valores2, vectores2 = np.linalg.eig(R[2:, 2:])
print("aleta y masa:  r =", round(r, 4), "  valores:", valores2.round(4), "  1 + r, 1 - r:", round(1 + r, 4), round(1 - r, 4))
print("vectores (columnas):")
print(vectores2.round(4))
valores, vectores = np.linalg.eig(R)
orden = np.argsort(valores)[::-1]                       # de mayor a menor
valores, vectores = valores[orden], vectores[:, orden]
print("cuatro medidas, valores:", valores.round(4), "  suma:", round(valores.sum(), 4))
print("parte de la varianza total (%):", (100 * valores / 4).round(1))
print("varianzas de las coordenadas Z q:", (Z @ vectores).var(axis=0, ddof=1).round(4))
q1 = vectores[:, 0] if vectores[2, 0] > 0 else -vectores[:, 0]
print("q1:", q1.round(3), "  coseno con g1:", round(q1 @ np.array([1, -1, 1, 1]) / 2, 3))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
aleta y masa:  r = 0.8712   valores: [0.1288 1.8712]   1 + r, 1 - r: 1.8712 0.1288
vectores (columnas):
[[-0.7071 -0.7071]
 [ 0.7071 -0.7071]]
cuatro medidas, valores: [2.7538 0.7725 0.3652 0.1085]   suma: 4.0
parte de la varianza total (%): [68.8 19.3  9.1  2.7]
varianzas de las coordenadas Z q: [2.7538 0.7725 0.3652 0.1085]
q1: [ 0.455 -0.4    0.576  0.548]   coseno con g1: 0.99
~~~
</details>

En la aleta y la masa, los valores propios son $1 - r = 0.1288$ y $1 + r = 1.8712$, en el orden de esta corrida, y las
columnas son las direcciones de la base $\mathcal{U}$ de la lección 14, $(-1, 1)$ y $(1, 1)$, divididas por $\sqrt{2}$ y
con el signo que dio `eig`: las varianzas que la lección 14 encontró en $\mathcal{U}$ eran estos valores propios. Con las
cuatro medidas, los valores son $2.7538$, $0.7725$, $0.3652$ y $0.1085$, y su suma es 4, la traza de $R$: cada medida
estandarizada tiene varianza 1. La línea de las varianzas confirma que cada valor propio es la varianza de las coordenadas
a lo largo de su vector propio. El primero lleva el 68.8 % de la varianza total. Su vector, $\mathbf{q}_1 = (0.455, -0.400,
0.576, 0.548)$, tiene coseno 0.99 con la dirección $\mathbf{g}_1$ de la lección 17: es el *tamaño*, con la profundidad del
pico en contra de las otras tres medidas.
<!-- #endregion -->

Ahora tú. Repite las cuatro medidas solo con los 123 pingüinos Gentoo (la primera línea de la celda los separa): su matriz de
correlaciones con `np.corrcoef`, sus valores propios de mayor a menor (`.round(4)`), la parte del primero en la varianza
total (`.round(1)`) y $\mathbf{q}_1$ con la componente de la aleta positiva (`.round(3)`), como los imprime la celda. ¿Se
sigue leyendo como el *tamaño*?

```python
# Completa las lineas marcadas con ____ y quita los # para ejecutarlas.
# gentoo = completos[completos["species"] == "Gentoo"]
# Xg = gentoo[VARIABLES].to_numpy(dtype=float)
# Rg = np.corrcoef(____)                          # una medida por fila
# valores_g, vectores_g = np.linalg.eig(Rg)
# orden_g = ____
# valores_g, vectores_g = valores_g[orden_g], vectores_g[:, orden_g]
# print("gentoo:", len(Xg), "  valores:", valores_g.round(4), "  suma:", round(valores_g.sum(), 4))
# print("parte del primero (%):", ____)
# q1g = ____
# print("q1:", q1g.round(3))
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
gentoo: 123   valores: [3.0518 0.3708 0.3002 0.2772]   suma: 4.0
parte del primero (%): 76.3
q1: [0.486 0.503 0.504 0.507]
~~~

Una solución:

~~~python
gentoo = completos[completos["species"] == "Gentoo"]
Xg = gentoo[VARIABLES].to_numpy(dtype=float)
Rg = np.corrcoef(Xg.T)                          # una medida por fila
valores_g, vectores_g = np.linalg.eig(Rg)
orden_g = np.argsort(valores_g)[::-1]
valores_g, vectores_g = valores_g[orden_g], vectores_g[:, orden_g]
print("gentoo:", len(Xg), "  valores:", valores_g.round(4), "  suma:", round(valores_g.sum(), 4))
print("parte del primero (%):", round(100 * valores_g[0] / 4, 1))
q1g = vectores_g[:, 0] if vectores_g[2, 0] > 0 else -vectores_g[:, 0]
print("q1:", q1g.round(3))
~~~

Los valores propios de los Gentoo son $3.0518$, $0.3708$, $0.3002$ y $0.2772$; el primero lleva el 76.3 % de la varianza
total, más que con las tres especies juntas. Su vector, $\mathbf{q}_1 = (0.486, 0.503, 0.504, 0.507)$, tiene las cuatro
componentes positivas y casi iguales: sí se lee como el *tamaño*, pero ahora las cuatro medidas crecen juntas. Dentro de
los Gentoo, la profundidad del pico ya no va en contra de las demás: eso era una diferencia entre especies, no una relación
dentro de una especie.
</details>
<!-- #endregion -->

## Tu turno

### Ejercicio 1: ¿la ecuación característica?

Alguien afirma: "NumPy debería hallar los valores propios resolviendo la ecuación característica: es la definición".
Trabaja con $D = \operatorname{diag}(1, 2, \ldots, 20)$, cuyos valores propios son $1, 2, \ldots, 20$.

**(a)** Calcula los 21 coeficientes exactos de su polinomio característico con
`sp.Matrix(D).charpoly(lam).all_coeffs()`. ¿Cuál es el mayor en tamaño? ¿Cuántos no se guardan exactos como `float`
(compara `sp.Rational(float(c))` con `c`)? Recuerda el $2^{53}$ de la lección 21.

**(b)** Calcula con `np.roots` las raíces del polinomio con los coeficientes como `float`, ordénalas por su parte real
(`raices[np.argsort(raices)]`: `np.argsort` ordena los complejos por la parte real primero) y da el mayor error, `np.abs(raices - np.arange(1, 21)).max()`. Si sale una raíz
compleja, su parte imaginaria cuenta en esa distancia.

**(c)** Construye $A_{20} = QDQ^T$, con la $Q$ ortogonal que dan las líneas para (c) de la celda. ¿Por qué sus valores propios son
$1, 2, \ldots, 20$? Da el mayor error de `np.linalg.eig`, emparejado de la misma manera.

**(d)** Calcula las raíces de los coeficientes ya redondeados, con 60 cifras, con las líneas para (d) de la celda, donde
`redondeados` son los coeficientes como `float`. Ordénalas por su parte real y da el mayor error. Veredicto: ¿es cierta la afirmación?

**Pista:** `.charpoly(lam)` calcula $\det(\lambda I - D)$, que aquí es igual a $\det(D - \lambda I)$ porque $n = 20$ es
par. Para ordenar y restar las raíces de (d), conviértelas antes en un arreglo con `np.array(..., dtype=float)`: aquí
todas son reales.

```python
# TODO: tu codigo aqui
# Para (c), una Q ortogonal de 20 x 20:
# rng = np.random.default_rng(22)
# Q, _ = np.linalg.qr(rng.standard_normal((20, 20)))
# Para (d), las raices con 60 cifras de los coeficientes redondeados:
# exactos = [sp.Rational(c) for c in redondeados]
# raices60 = sp.Poly(exactos, lam).nroots(n=60)
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
coeficientes: 21   el mayor en tamano: 1.4e+19   exacto como float: True
no exactos como float: 5 de 21
lambda^4: 8037811822645051776   como float: 8037811822645051392
np.roots, mayor error: 8.5e-02   tipo de las raices: float64
eig de A20, mayor error: 7.8e-14
raices con 60 cifras de los redondeados, mayor error: 6.2e-04
~~~

Una solución:

~~~python
D = np.diag(np.arange(1, 21))
coefs = sp.Matrix(D).charpoly(lam).all_coeffs()        # de lambda^20 a lambda^0
mayor = max(abs(c) for c in coefs)
print("coeficientes:", len(coefs), "  el mayor en tamano:", f"{float(mayor):.1e}",
      "  exacto como float:", sp.Rational(float(mayor)) == mayor)
no_exactos = [c for c in coefs if sp.Rational(float(c)) != c]
print("no exactos como float:", len(no_exactos), "de", len(coefs))
print("lambda^4:", coefs[-5], "  como float:", f"{float(coefs[-5]):.0f}")
redondeados = [float(c) for c in coefs]
raices = np.roots(redondeados)
raices = raices[np.argsort(raices)]
print("np.roots, mayor error:", f"{np.abs(raices - np.arange(1, 21)).max():.1e}",
      "  tipo de las raices:", raices.dtype)
rng = np.random.default_rng(22)
Q, _ = np.linalg.qr(rng.standard_normal((20, 20)))
A20 = Q @ D @ Q.T
valores20 = np.linalg.eig(A20)[0]
valores20 = valores20[np.argsort(valores20)]
print("eig de A20, mayor error:", f"{np.abs(valores20 - np.arange(1, 21)).max():.1e}")
exactos = [sp.Rational(c) for c in redondeados]
raices60 = sp.Poly(exactos, lam).nroots(n=60)
raices60 = np.array(raices60, dtype=float)          # aqui todas son reales
raices60 = raices60[np.argsort(raices60)]
print("raices con 60 cifras de los redondeados, mayor error:",
      f"{np.abs(raices60 - np.arange(1, 21)).max():.1e}")
~~~

**(a)** El mayor coeficiente en tamaño, el de $\lambda^2$, es de unos $1.4 \times 10^{19}$, y se guarda exacto aunque pasa
de $2^{53}$: un entero grande se guarda exacto cuando sus cifras binarias, desde el primer 1 hasta el último 1, caben en las
53 del `float`. Este tiene 64 cifras binarias, pero las 11 últimas son 0: el tamaño solo no lo decide. No se guardan exactos 5 de los 21, los de $\lambda^3$ a $\lambda^7$. El de $\lambda^4$, por ejemplo, es
8037811822645051776, y como `float` queda 8037811822645051392.

**(b)** En esta corrida, `np.roots` da 20 raíces reales (las devuelve como `float64`; con una sola compleja, todas
vendrían como `complex128`), y la peor está a $8.5 \times 10^{-2}$ de la verdadera: no queda
ni una cifra después del punto decimal en alguna de ellas.

**(c)** $Q$ tiene columnas ortonormales, así que $Q^TQ = I$ y $Q^T = Q^{-1}$ (lección 17). Entonces $A_{20} = QDQ^{-1}$ es
semejante a $D$, y las matrices semejantes tienen los mismos valores propios. `eig` los halla con un error de a lo sumo
$7.8 \times 10^{-14}$, en esta corrida.

**(d)** Las raíces exactas de los coeficientes redondeados, con 60 cifras, ya están a $6.2 \times 10^{-4}$ de
$1, 2, \ldots, 20$: guardar los coeficientes como `float` basta para mover una raíz esa distancia, antes de resolver
nada. Las raíces de un polinomio pueden moverse mucho con cambios diminutos en sus coeficientes.

**Veredicto:** falsa. Pasar por el polinomio pierde cifras desde que se guardan sus coeficientes, y `np.roots` pierde más:
$8.5 \times 10^{-2}$, contra $7.8 \times 10^{-14}$ de `eig` sobre una matriz con los mismos valores propios. Además,
`np.roots` no resuelve la ecuación con una fórmula: calcula los valores propios de una matriz construida con los
coeficientes, y aun así falla, porque los coeficientes ya trajeron el daño. Para hallar valores propios, NumPy trabaja con
la matriz, no con su polinomio.
</details>
<!-- #endregion -->

### Ejercicio 2: cuatro afirmaciones

Con la $A$ del Paso 1 y $B$ la cizalla $\begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}$, comprueba cada afirmación con
código, con los valores propios ordenados de mayor a menor, y da la razón:

1. "$A$ y su forma escalonada reducida tienen los mismos valores propios".
2. "$A$ y $A^T$ tienen los mismos valores propios y los mismos vectores propios".
3. "Los valores propios de $A + B$ son las sumas de los de $A$ y $B$".
4. "Los valores propios de $A^2$ son los cuadrados de los de $A$".

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
(1) rref de A: [[1, 0], [0, 1]]   valores: [1. 1.]   los de A: [5. 2.]
(2) valores de A^T: [5. 2.]   A^T v1 = [6 4]   valor propio: None
(3) A + B = [[5, 2], [2, 4]]   valores: [6.5616 2.4384]   los de B: [1. 1.]
(4) valores de A^2: [25.  4.]
~~~

Una solución:

~~~python
B = np.array([[1, 1],
              [0, 1]])

def ordenados(K):
    """Los valores propios de K, de mayor a menor, con 4 decimales."""
    valores_k = np.linalg.eig(np.array(K, dtype=float))[0]
    return valores_k[np.argsort(valores_k)[::-1]].round(4) + 0.0

escalonada = sp.Matrix(A).rref()[0]
print("(1) rref de A:", escalonada.tolist(), "  valores:", ordenados(escalonada), "  los de A:", ordenados(A))
print("(2) valores de A^T:", ordenados(A.T), "  A^T v1 =", A.T @ np.array([1, 1]),
      "  valor propio:", es_vector_propio(A.T, (1, 1)))
print("(3) A + B =", (A + B).tolist(), "  valores:", ordenados(A + B), "  los de B:", ordenados(B))
print("(4) valores de A^2:", ordenados(A @ A))
~~~

**(1)** Falsa. La forma escalonada reducida de $A$ es $I$, con valor propio 1 doble; los de $A$ son 5 y 2. Las operaciones
de fila pueden cambiar los valores propios, y aquí los cambiaron.

**(2)** Los valores, sí: $\det(A^T - \lambda I) = \det\left((A - \lambda I)^T\right) = \det(A - \lambda I)$, porque el
determinante de una transpuesta es el de la matriz (lección 15), así que el polinomio característico es el mismo. Los
vectores, no: $A^T\mathbf{v}_1 = (6, 4)$ no es múltiplo de $\mathbf{v}_1 = (1, 1)$. La afirmación entera es falsa.

**(3)** Falsa. $A + B = \begin{pmatrix} 5 & 2 \\ 2 & 4 \end{pmatrix}$ tiene valores propios
$\frac{9 + \sqrt{17}}{2} \approx 6.5616$ y $\frac{9 - \sqrt{17}}{2} \approx 2.4384$, y las sumas serían $5 + 1 = 6$ y
$2 + 1 = 3$. Las dos matrices no tienen ningún vector propio en común: el único de $B$, salvo múltiplos, es
$(1, 0)$, que no lo es de $A$. No hay un vector en el que los dos valores propios se sumen.

**(4)** Cierta: 25 y 4. Si $A\mathbf{v} = \lambda\mathbf{v}$, entonces $A^2\mathbf{v} = A(\lambda\mathbf{v}) =
\lambda A\mathbf{v} = \lambda^2\mathbf{v}$: cada vector propio de $A$ lo es de $A^2$, con el cuadrado.
</details>
<!-- #endregion -->

### Ejercicio 3: los gramos lo deciden

Alguien afirma: "el primer vector propio de la matriz de covarianzas de las cuatro medidas dice que la masa es lo que
distingue a los pingüinos: carga casi toda la varianza".

**(a)** Calcula la matriz de covarianzas de las cuatro medidas sin estandarizar, `np.cov(X.T)`, sus valores propios de
mayor a menor, la parte del primero en su suma y su vector propio unitario con la componente de la masa positiva.

**(b)** ¿Cuál es la varianza de la masa, y en qué unidades está?

**(c)** Compara ese vector con el $\mathbf{q}_1$ del Paso 4.

**(d)** Veredicto.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
valores: 643292.6 51.5 16.0 2.3
parte del primero (%): 99.99
primer vector propio: [ 0.0041 -0.0012  0.0153  0.9999]
varianzas de las medidas: 29.8 3.9 197.7 643131.1
varianza de la masa (g^2): 643131
q1 estandarizado: [ 0.455 -0.4    0.576  0.548]
~~~

Una solución:

~~~python
S = np.cov(X.T)
valores_s, vectores_s = np.linalg.eig(S)
orden_s = np.argsort(valores_s)[::-1]
valores_s, vectores_s = valores_s[orden_s], vectores_s[:, orden_s]
print("valores:", " ".join(f"{x:.1f}" for x in valores_s))
print("parte del primero (%):", round(100 * valores_s[0] / valores_s.sum(), 2))
p1 = vectores_s[:, 0] if vectores_s[3, 0] > 0 else -vectores_s[:, 0]
print("primer vector propio:", p1.round(4))
print("varianzas de las medidas:", " ".join(f"{x:.1f}" for x in np.diag(S)))
print("varianza de la masa (g^2):", f"{S[3, 3]:.0f}")
print("q1 estandarizado:", q1.round(3))
~~~

**(a)** El primer valor propio lleva el 99.99 % de la suma, y su vector propio unitario es
$(0.0041, -0.0012, 0.0153, 0.9999)$: casi $\mathbf{e}_4$, la dirección de la masa sola.

**(b)** La varianza de la masa es de 643131 gramos al cuadrado. La de la aleta, la mayor de las otras tres, es de unos
198 milímetros al cuadrado: los números de los gramos aplastan a los de los milímetros, y el primer vector propio sigue a la medida de números
más grandes.

**(c)** Estandarizadas, cada medida tiene varianza 1, y el $\mathbf{q}_1$ del Paso 4, $(0.455, -0.400, 0.576, 0.548)$,
tiene las cuatro componentes de tamaño parecido: las cuatro medidas cuentan.

**(d)** Falsa. Lo que decide ese vector son las unidades (lecciones 2 y 4), no los pingüinos: con la masa en kilogramos
su varianza se dividiría por un millón y el vector sería otro. Para comparar medidas en unidades distintas, primero se
estandariza, y se trabaja con la matriz de correlaciones.
</details>
<!-- #endregion -->

## Resumen

- $\mathbf{v} \neq \mathbf{0}$ es vector propio de $A$ con valor propio $\lambda$ si $A\mathbf{v} = \lambda\mathbf{v}$: $A$
  no lo saca de su recta. Con $A = \begin{pmatrix} 4 & 1 \\ 2 & 3 \end{pmatrix}$, $(1, 1)$ con 5 y $(1, -2)$ con 2. En la
  lección 13, la reflexión tiene 1 y $-1$, la cizalla solo 1 sobre una recta, y la rotación por $\pi/2$ ninguno real.
- Los valores propios son las raíces reales de la ecuación característica $\det(A - \lambda I) = 0$, y el espacio propio de
  $\lambda$ es $\operatorname{Nul}(A - \lambda I)$. SymPy los da exactos (`sp.factor`, `sp.solve`, `.nullspace()`,
  `.eigenvects()`), con bases que son múltiplos de las de la página de conceptos.
- Una raíz doble puede dar un plano de vectores propios (la $N$ del Paso 2) o una sola recta (la cizalla).
- `valores, vectores = np.linalg.eig(K)` da columnas de longitud 1, en el orden y con el signo de cada corrida;
  `np.allclose(K @ vectores, vectores * valores)` las comprueba. Con la cizalla dio dos columnas casi paralelas, sin aviso.
- En la matriz de correlaciones de los pingüinos, cada valor propio es la varianza de las coordenadas a lo largo de su
  vector propio unitario, y su suma es 4, la varianza total. El primero lleva el 68.8 %, y su $\mathbf{q}_1$ es el *tamaño*
  de la lección 17. En una matriz de covarianzas sin estandarizar, el primer vector sigue a los gramos.
- NumPy no halla los valores propios por el polinomio característico: con $\operatorname{diag}(1, \ldots, 20)$, solo
  redondear los coeficientes ya movió una raíz $6.2 \times 10^{-4}$.
- La próxima lección usa una base de vectores propios para escribir $A = PDP^{-1}$ y calcular potencias. Más adelante en la
  Unidad VI se verá por qué los vectores propios de los pingüinos son ortogonales.
