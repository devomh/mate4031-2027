---
title: "Lab: Subespacios y espacio generado"
unit: "III"
lesson: 9
type: lab
tags: [subespacio, espacio generado, espacio nulo, espacio columna, sympy, numpy, pinguinos, punto flotante]
difficulty: introductory
duration: "90 mins"
---

# Lab: Subespacios y espacio generado

**Meta:** buscar contraejemplos con la computadora y ver qué puede probar y qué no, decidir con
SymPy si un vector o un polinomio está en un espacio generado, escribir espacios nulos como espacios
generados, y comparar los espacios columna de una recta y de una parábola con los pingüinos.
Acompaña a la página de conceptos
[Espacios vectoriales, subespacios y espacio generado](l09_concept_subespacios_generado.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u03_subespacios/l09_lab_subespacios_generado.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy, pandas y SymPy. La celda de preparación
importa las bibliotecas, fija la semilla y carga los pingüinos de Palmer (licencia CC0), la misma
copia de la Unidad I. Ejecútala cada vez que abras el laboratorio.

```python
# Preparacion: bibliotecas, semilla y datos. Seguro de ejecutar de nuevo.
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp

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

print("pinguinos:", medidas.shape)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos: (342, 4)
~~~
</details>

`medidas` es la matriz de datos de la Unidad I: 342 pingüinos por 4 variables. Este laboratorio usa
la aleta (columna 2) y la masa (columna 3) en el paso 4.
<!-- #endregion -->

## Paso 1: buscar contraejemplos

Un conjunto es un subespacio si contiene $\mathbf{0}$ y no se sale de él sumando ni multiplicando
por números. La función `buscar_contraejemplo` lo pone a prueba: toma muchos pares de vectores del
conjunto y números al azar, y se detiene en el primer caso que sale. Recibe **dos funciones** como
argumentos: `pertenece(x)`, que dice si `x` está en el conjunto, y `generar()`, que da un vector
del conjunto. En Python una función se puede pasar a otra como cualquier valor, por su nombre y sin
paréntesis.

Lo nuevo en esta celda: `pruebas=1000` da al argumento `pruebas` un valor por omisión, que se usa si
no se pasa otro; `for _ in range(pruebas)` repite el ciclo sin usar el contador (`_` es un nombre
para una variable que no se usa); `rng.integers(a, b)` da un entero al azar entre `a` y `b - 1`; `.tolist()`
convierte un arreglo en una lista, que se imprime sin `array(...)`; y `None` es el valor de Python
para "nada": la función lo devuelve si no encuentra ningún caso.

```python
def buscar_contraejemplo(pertenece, generar, pruebas=1000):
    """Busca un caso que saque del conjunto: una suma o un multiplo.

    pertenece(x) dice si x esta en el conjunto; generar() da un vector del conjunto.
    Devuelve el primer caso que sale, o None si no hay ninguno.
    """
    for _ in range(pruebas):
        u, v = generar(), generar()
        c = int(rng.integers(-3, 4))
        if not pertenece(u + v):
            return f"suma: {u.tolist()} + {v.tolist()} = {(u + v).tolist()} no esta"
        if not pertenece(c * u):
            return f"multiplo: {c} * {u.tolist()} = {(c * u).tolist()} no esta"
    return None


def en_ejes(x):                 # la union de los dos ejes de R^2
    return x[0] == 0 or x[1] == 0


def generar_ejes():             # un punto de un eje, escogido al azar
    t = int(rng.integers(-5, 6))
    return np.array([t, 0]) if rng.integers(2) == 0 else np.array([0, t])


def en_cuadrante(x):            # el primer cuadrante
    return x[0] >= 0 and x[1] >= 0


def generar_cuadrante():
    return rng.integers(0, 6, size=2)


print("ejes:     ", buscar_contraejemplo(en_ejes, generar_ejes))
print("cuadrante:", buscar_contraejemplo(en_cuadrante, generar_cuadrante))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
ejes:      suma: [0, 5] + [2, 0] = [2, 5] no esta
cuadrante: multiplo: -3 * [1, 2] = [-3, -6] no esta
~~~
</details>

Los dos contraejemplos son los de la figura de la página de conceptos: en la unión de los ejes falla
la suma; en el primer cuadrante, un múltiplo negativo. Cada uno **prueba** que el conjunto no es un
subespacio: basta un caso.
<!-- #endregion -->

Ahora el plano $H$: $x_1 - 2x_2 + x_3 = 0$. Sus vectores se generan con la forma paramétrica de la
página de conceptos, $s(2, 1, 0) + t(-1, 0, 1)$, con $s$ y $t$ enteros.

```python
def en_plano(x):
    return x[0] - 2 * x[1] + x[2] == 0


def generar_plano():
    s, t = rng.integers(-5, 6, size=2)
    return s * np.array([2, 1, 0]) + t * np.array([-1, 0, 1])


print("plano, enteros:", buscar_contraejemplo(en_plano, generar_plano))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
plano, enteros: None
~~~
</details>

Ningún contraejemplo en 1000 pruebas. Eso **no** prueba que $H$ sea un subespacio: se probaron 1000
pares, y $H$ tiene infinitos. La prueba es la demostración de la página de conceptos, que vale para
todo par. La computadora solo puede probar el "no".
<!-- #endregion -->

Con decimales hay una trampa. La misma prueba, con $s$ y $t$ de un decimal:

```python
def generar_plano_decimales():
    s, t = rng.integers(-9, 10, size=2) / 10
    return s * np.array([2, 1, 0]) + t * np.array([-1, 0, 1])


caso = buscar_contraejemplo(en_plano, generar_plano_decimales)
print("plano, decimales: encontro un caso?", caso is not None)
x = np.array([0.1, 0.2, 0.3])
print("0.1 - 2(0.2) + 0.3 =", x[0] - 2 * x[1] + x[2])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
plano, decimales: encontro un caso? True
0.1 - 2(0.2) + 0.3 = -5.551115123125783e-17
~~~
</details>

La función encontró un "contraejemplo", pero es falso: $H$ es un subespacio. $(0.1, 0.2, 0.3)$ está
en $H$, y en punto flotante $0.1 - 2(0.2) + 0.3$ da $-5.6 \times 10^{-17}$, no $0$: los decimales no
se guardan exactos, y `== 0` falla. Es el cero redondeado de la L07. La prueba de pertenencia
necesita una **tolerancia**: aceptar todo número menor que $10^{-9}$ en valor absoluto. (`caso is not
None` es `True` cuando la función devolvió un caso.)
<!-- #endregion -->

```python
def en_plano_tol(x):
    return abs(x[0] - 2 * x[1] + x[2]) < 1e-9


print("plano, decimales, con tolerancia:",
      buscar_contraejemplo(en_plano_tol, generar_plano_decimales))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
plano, decimales, con tolerancia: None
~~~
</details>

Con la tolerancia, la prueba ya no se equivoca. Un contraejemplo que solo aparece en punto flotante
hay que comprobarlo con fracciones, o a mano.
<!-- #endregion -->

**Completa:** las columnas estandarizadas con $k = 5$ componentes: centradas, con
$\|\mathbf{z}\|^2 = k - 1 = 4$. La función `generar_estandarizado` ya está; escribe
`es_estandarizado`, con tolerancia en las dos condiciones (la suma de las componentes es 0, y
$\mathbf{z} \cdot \mathbf{z} = k - 1$). Quita los `#` y ejecuta. `.astype(float)` convierte los
enteros en decimales.

```python
k = 5


def generar_estandarizado():
    x = rng.integers(-5, 6, size=k).astype(float)
    xc = x - x.mean()
    return xc / np.linalg.norm(xc) * np.sqrt(k - 1)


# def es_estandarizado(x):
#     return abs(____) < 1e-9 and abs(____ - (k - 1)) < 1e-9   # <- completa

# print("estandarizados:", buscar_contraejemplo(es_estandarizado, generar_estandarizado) is not None)
z = generar_estandarizado()
print("||z||^2 =", round(z @ z, 6), "  ||2z||^2 =", round((2 * z) @ (2 * z), 6))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
||z||^2 = 4.0   ||2z||^2 = 16.0
~~~

Con tu función, la línea de `buscar_contraejemplo` imprime `estandarizados: True`.

Una solución:

~~~python
def es_estandarizado(x):
    return abs(x.sum()) < 1e-9 and abs(x @ x - (k - 1)) < 1e-9
~~~

Encuentra un contraejemplo: las estandarizadas no son un subespacio. El doble de una tiene
$\|2\mathbf{z}\|^2 = 16$, no $4$, como en **Por qué importa** de la página de conceptos.
</details>
<!-- #endregion -->

## Paso 2: ¿está $\mathbf{b}$ en el espacio generado?

$\mathbf{b}$ está en $\operatorname{Gen}\{\mathbf{v}_1, \ldots, \mathbf{v}_k\}$ si y solo si la
matriz aumentada $[\mathbf{v}_1 \ \cdots \ \mathbf{v}_k \mid \mathbf{b}]$ es consistente: si su última
columna no es columna pivote (L07). `sp.Matrix.hstack(...)` pone vectores columna uno al lado del
otro; el `*` delante de la lista pasa cada vector como un argumento aparte. La función
`en_generado` devuelve los coeficientes de una combinación que da $\mathbf{b}$, o `None` si
$\mathbf{b}$ no está. Si hay variables libres, les da el valor 0, y la combinación es una de
infinitas.

```python
def en_generado(vectores, b):
    """Coeficientes de una combinacion de los vectores que da b, o None si b no esta."""
    M = sp.Matrix.hstack(*[sp.Matrix(v) for v in vectores], sp.Matrix(b))
    R, pivotes = M.rref()
    k = len(vectores)
    if k in pivotes:                 # la ultima columna es columna pivote: inconsistente
        return None
    coef = [0] * k                   # las variables libres valen 0
    for fila, col in enumerate(pivotes):
        coef[col] = R[fila, k]
    return coef


v1, v2 = [1, 1, 1], [1, 0, -1]
print("b = (3, 1, -1):", en_generado([v1, v2], [3, 1, -1]))
print("c = (1, 2, 4): ", en_generado([v1, v2], [1, 2, 4]))
print("(2, 1, 0):     ", en_generado([v1, v2], [2, 1, 0]))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
b = (3, 1, -1): [1, 2]
c = (1, 2, 4):  None
(2, 1, 0):      [1, 1]
~~~
</details>

Son las respuestas de la página de conceptos: $\mathbf{b} = \mathbf{v}_1 + 2\mathbf{v}_2$,
$\mathbf{c}$ no está, y $(2, 1, 0) = \mathbf{v}_1 + \mathbf{v}_2$, uno de los generadores del plano
$H$ por su forma paramétrica.
<!-- #endregion -->

Un polinomio de $\mathbb{P}_2$ entra en `en_generado` como la lista de sus coeficientes,
$(a_0, a_1, a_2)$: sumar polinomios y multiplicarlos por números es sumar y multiplicar esas listas.

```python
p1 = [1, 1, 0]      # 1 + t
p2 = [0, 1, -1]     # t - t^2
print("2 + 3t - t^2:", en_generado([p1, p2], [2, 3, -1]))
print("1 + t + t^2: ", en_generado([p1, p2], [1, 1, 1]))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
2 + 3t - t^2: [2, 1]
1 + t + t^2:  None
~~~
</details>

$2 + 3t - t^2 = 2(1 + t) + 1(t - t^2)$, y $1 + t + t^2$ no está: lo mismo que se obtuvo a mano
igualando coeficientes.
<!-- #endregion -->

**Completa:** con $\mathbf{v}_3 = (0, 0, 1)$ añadido, $\mathbf{v}_1$, $\mathbf{v}_2$ y $\mathbf{v}_3$
generan $\mathbb{R}^3$ (página de conceptos, sección 3). Comprueba que $(5, -2, 7)$ y $(0, 0, 1)$
están en $\operatorname{Gen}\{\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3\}$. Quita los `#` y completa.

```python
v3 = [0, 0, 1]
# for b in ([5, -2, 7], [0, 0, 1]):
#     print(b, "->", en_generado(____, b))   # <- completa
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
[5, -2, 7] -> [-2, 7, 16]
[0, 0, 1] -> [0, 0, 1]
~~~

Una solución:

~~~python
for b in ([5, -2, 7], [0, 0, 1]):
    print(b, "->", en_generado([v1, v2, v3], b))
~~~

$-2(1, 1, 1) + 7(1, 0, -1) + 16(0, 0, 1) = (5, -2, 7)$. Como los tres vectores tienen un pivote en
cada fila, `en_generado` nunca devuelve `None` con ellos.
</details>
<!-- #endregion -->

## Paso 3: el espacio nulo y el espacio columna

`A.nullspace()` (L07) da un conjunto generador de $\operatorname{Nul} A$: un vector por cada
variable libre. La matriz es la de la panadería con cajas surtidas de la L07, con las filas del
azúcar y de la mantequilla multiplicadas por 2, como allá.

```python
A = sp.Matrix([[2, 1, 1, 3],
               [1, 2, 1, 3],
               [1, 1, 2, 2]])
gen = A.nullspace()
print("generadores de Nul A:", [h.T for h in gen])
h = gen[0]
print("A h =", (A @ h).T)
print("A (3h) =", (A @ (3 * h)).T, "  A (-h/2) =", (A @ (-h / 2)).T)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
generadores de Nul A: [Matrix([[-1, -1, 0, 1]])]
A h = Matrix([[0, 0, 0]])
A (3h) = Matrix([[0, 0, 0]])   A (-h/2) = Matrix([[0, 0, 0]])
~~~
</details>

$\operatorname{Nul} A = \operatorname{Gen}\{(-1, -1, 0, 1)\}$: una caja más y una tanda menos de
pan y de bizcocho sueltos, el vector $\mathbf{h}$ de la L07. Sus múltiplos siguen en
$\operatorname{Nul} A$. (`.T` transpone, para que cada vector se imprima en una fila.)
<!-- #endregion -->

Con dos variables libres, dos generadores; cualquier combinación de ellos sigue en el espacio nulo.

```python
B = sp.Matrix([[1, 0, 4, -1],
               [0, 1, -2, 3]])
h1, h2 = B.nullspace()
print("generadores:", h1.T, h2.T)
x = 2 * h1 - 5 * h2
print("x = 2 h1 - 5 h2 =", x.T, "  B x =", (B @ x).T)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
generadores: Matrix([[-4, 2, 1, 0]]) Matrix([[1, -3, 0, 1]])
x = 2 h1 - 5 h2 = Matrix([[-13, 19, 2, -5]])   B x = Matrix([[0, 0]])
~~~
</details>

Los dos vectores de la forma paramétrica de la página de conceptos, y una combinación que $B$ manda a
$\mathbf{0}$, como debe: $\operatorname{Nul} B$ es cerrado bajo combinaciones lineales.
<!-- #endregion -->

Para el espacio columna se usa `en_generado` con las columnas de $A$. `A[:, j]` es la columna `j`
de una matriz de SymPy, y `A.cols` su número de columnas.

```python
columnas = [A[:, j] for j in range(A.cols)]
print("(9, 7, 8) en Col A:", en_generado(columnas, [9, 7, 8]))
print("(1, 0, 0) en Col A:", en_generado(columnas, [1, 0, 0]))
print("pivotes de A:", A.rref()[1])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
(9, 7, 8) en Col A: [3, 1, 2, 0]
(1, 0, 0) en Col A: [3/4, -1/4, -1/4, 0]
pivotes de A: (0, 1, 2)
~~~
</details>

$(9, 7, 8)$ son los ingredientes del lunes (L06, con el azúcar y la mantequilla multiplicados por
2), y una producción que los da es $(3, 1, 2, 0)$, sin cajas (la caja es la variable libre, con valor
0). Hasta $(1, 0, 0)$, un kilogramo de harina y nada más, está en $\operatorname{Col} A$, con tandas
fraccionarias y negativas: $A$ tiene un pivote en cada fila, así que $\operatorname{Col} A =
\mathbb{R}^3$. $\operatorname{Nul} A$ vive en $\mathbb{R}^4$ (producciones) y $\operatorname{Col} A$
en $\mathbb{R}^3$ (ingredientes).
<!-- #endregion -->

## Paso 4: los pingüinos en $\mathbb{R}^{342}$

Cada columna de la matriz de datos es un vector de $\mathbb{R}^{342}$. Las predicciones de todas las
rectas $w_0 + w_1 \cdot \text{aleta}$ forman $\operatorname{Col} X$, con columnas $\mathbf{1}$ y la
aleta; las de todas las parábolas, $\operatorname{Col} Q$, con una tercera columna: la aleta al
cuadrado, entrada por entrada (`aleta**2`). Las medidas son enteros, y `.astype(int)` los guarda como
enteros, para que SymPy haga las cuentas exactas (L07).

```python
aleta = medidas[:, 2].astype(int)
masa = medidas[:, 3].astype(int)
unos = np.ones(n, dtype=int)
X = [unos, aleta]                       # recta: columnas 1 y aleta
Q = [unos, aleta, aleta**2]             # parabola: 1, aleta y aleta al cuadrado
print("masa en Col X (recta):   ", en_generado(X, masa))
print("masa en Col Q (parabola):", en_generado(Q, masa))
pred = 1940 * unos + 10 * aleta          # la recta de la L06
print("prediccion de la recta en Col Q:", en_generado(Q, pred))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
masa en Col X (recta):    None
masa en Col Q (parabola): None
prediccion de la recta en Col Q: [1940, 10, 0]
~~~
</details>

Ninguna recta y ninguna parábola pasan exactamente por los 342 pingüinos: la masa no está en ninguno
de los dos espacios columna. Las predicciones de la recta de la L06 sí están en
$\operatorname{Col} Q$, con $w_2 = 0$: $\operatorname{Col} X \subseteq \operatorname{Col} Q$.
<!-- #endregion -->

La razón, sin calcular: los pingüinos con la misma aleta.

```python
print("masas con aleta de 181 mm:", sorted(masa[aleta == 181].tolist()))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
masas con aleta de 181 mm: [2850, 3175, 3300, 3600, 3625, 3700, 3750]
~~~
</details>

Siete pingüinos con la aleta de 181 mm y siete masas distintas. En cualquier matriz construida solo
con la aleta, sus siete filas son iguales, y todo vector de su espacio columna tiene iguales esas
siete entradas; la masa no. Ningún modelo que use solo la aleta pasa por los 342.
<!-- #endregion -->

Por último, las columnas centradas: un subespacio de $\mathbb{R}^{342}$, el de los vectores cuyas
componentes suman 0. La aleta centrada más 3 veces la masa centrada debería sumar 0. En punto
flotante, y con fracciones exactas (`sp.Rational` y una suma sobre los pares de `zip`):

```python
ac = aleta - aleta.mean()
mc = masa - masa.mean()
s = ac + 3 * mc
print(f"suma de las componentes (punto flotante): {s.sum():.1e}")
media_a = sp.Rational(int(aleta.sum()), n)
media_m = sp.Rational(int(masa.sum()), n)
s_exacta = sum((int(a) - media_a) + 3 * (int(m) - media_m) for a, m in zip(aleta, masa))
print("suma de las componentes (fracciones):", s_exacta)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
suma de las componentes (punto flotante): 8.7e-11
suma de las componentes (fracciones): 0
~~~
</details>

$8.7 \times 10^{-11}$ es un cero redondeado: la suma recorre 342 componentes de tamaño $10^3$, y
cada una se guarda con unas 16 cifras. Con fracciones, la suma es exactamente 0, como dice la demostración: una
combinación de columnas centradas es centrada, sin volver a centrarla.
<!-- #endregion -->

## Tu turno

### Ejercicio 1: ¿subespacio o no?

Con `buscar_contraejemplo`, pon a prueba dos conjuntos. Escribe para cada uno `pertenece` y
`generar`.

**(a)** Las dos diagonales de $\mathbb{R}^2$: los $(x, y)$ con $|x| = |y|$. Para generar, toma un entero
$t$ y devuelve $(t, t)$ o $(t, -t)$ al azar.

**(b)** Los $(x, y, z)$ de $\mathbb{R}^3$ con $x + y = z$. Para generar, usa $s(1, 0, 1) + t(0, 1, 1)$.

Después, en papel: para el conjunto en que la prueba no encuentra nada, demuestra que es un
subespacio.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
diagonales: suma: [5, -5] + [2, 2] = [7, -3] no esta
plano_b:    None
~~~

La solución vuelve a fijar la semilla, para que el caso que encuentra no dependa de las celdas que
ya ejecutaste.

Una solución:

~~~python
rng = np.random.default_rng(4031)   # la semilla de nuevo: un resultado que no depende de lo anterior


def en_diagonales(x):
    return abs(x[0]) == abs(x[1])


def generar_diagonales():
    t = int(rng.integers(-5, 6))
    return np.array([t, t]) if rng.integers(2) == 0 else np.array([t, -t])


def en_plano_b(x):
    return x[0] + x[1] - x[2] == 0


def generar_plano_b():
    s, t = rng.integers(-5, 6, size=2)
    return s * np.array([1, 0, 1]) + t * np.array([0, 1, 1])


print("diagonales:", buscar_contraejemplo(en_diagonales, generar_diagonales))
print("plano_b:   ", buscar_contraejemplo(en_plano_b, generar_plano_b))
~~~

**(a)** No es un subespacio: el contraejemplo lo prueba. **(b)** La prueba no encuentra nada, y eso no
prueba nada. La demostración: el conjunto es $\operatorname{Nul}\begin{pmatrix} 1 & 1 & -1
\end{pmatrix}$, y todo espacio nulo es un subespacio.
</details>
<!-- #endregion -->

### Ejercicio 2: espacios generados

**(a)** ¿Están $(2, 7, 3, -1)$ y $(1, 1, 1, 1)$ en $\operatorname{Gen}\{(1, 2, 0, 1), (0, 1, 1, -1)\}$?

**(b)** ¿Está $4 - t + 3t^2$ en $\operatorname{Gen}\{1 - t,\ t + t^2,\ 1 + t^2\}$? Si está, ¿de cuántas
maneras se puede escribir?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
(2, 7, 3, -1): [2, 3]
(1, 1, 1, 1):  None
4 - t + 3t^2: [4, 3, 0]
~~~

Una solución:

~~~python
w1, w2 = [1, 2, 0, 1], [0, 1, 1, -1]
print("(2, 7, 3, -1):", en_generado([w1, w2], [2, 7, 3, -1]))
print("(1, 1, 1, 1): ", en_generado([w1, w2], [1, 1, 1, 1]))
q1, q2, q3 = [1, -1, 0], [0, 1, 1], [1, 0, 1]      # 1 - t, t + t^2, 1 + t^2
print("4 - t + 3t^2:", en_generado([q1, q2, q3], [4, -1, 3]))
~~~

**(a)** $(2, 7, 3, -1) = 2(1, 2, 0, 1) + 3(0, 1, 1, -1)$; $(1, 1, 1, 1)$ no está. **(b)** Sí:
$4 - t + 3t^2 = 4(1 - t) + 3(t + t^2)$. El tercer coeficiente es 0 porque la columna de $1 + t^2$ no
es columna pivote (`rref()[1]` da `(0, 1)`), y `en_generado` da el valor 0 a las variables libres;
un 0 por sí solo no dice que haya una variable libre (en el paso 4, `[1940, 10, 0]` no tiene
ninguna). Hay infinitas maneras, porque $1 + t^2 = (1 - t) + (t + t^2)$ ya está en el espacio
generado por los otros dos (ejercicio 10(b) de la página de ejercicios).
</details>
<!-- #endregion -->

### Ejercicio 3: el espacio nulo y el espacio columna de otra matriz

Sea $C = \begin{pmatrix} 1 & 2 & -1 & 3 \\ 2 & 4 & 1 & 0 \\ 3 & 6 & 0 & 3 \end{pmatrix}$. Escribe
$\operatorname{Nul} C$ como un espacio generado y comprueba que $C$ manda cada generador a
$\mathbf{0}$. ¿Están $(2, -1, 1)$ y $(1, 1, 1)$ en $\operatorname{Col} C$? Mira las filas de $C$:
¿qué ecuación cumplen los vectores de $\operatorname{Col} C$?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
generadores de Nul C: [Matrix([[-2, 1, 0, 0]]), Matrix([[-1, 0, 2, 1]])]
C g: [Matrix([[0, 0, 0]]), Matrix([[0, 0, 0]])]
(2, -1, 1) en Col C: [1/3, 0, -5/3, 0]
(1, 1, 1) en Col C: None
~~~

Una solución:

~~~python
C = sp.Matrix([[1, 2, -1, 3],
               [2, 4, 1, 0],
               [3, 6, 0, 3]])
gen_C = C.nullspace()
print("generadores de Nul C:", [g.T for g in gen_C])
print("C g:", [(C @ g).T for g in gen_C])
colC = [C[:, j] for j in range(C.cols)]
print("(2, -1, 1) en Col C:", en_generado(colC, [2, -1, 1]))
print("(1, 1, 1) en Col C:", en_generado(colC, [1, 1, 1]))
~~~

La fila 3 de $C$ es la suma de las filas 1 y 2, así que todo $C\mathbf{x}$ cumple $b_3 = b_1 + b_2$:
$(2, -1, 1)$ la cumple y está; $(1, 1, 1)$ no ($1 \neq 2$). $\operatorname{Col} C$ es el plano
$b_1 + b_2 - b_3 = 0$ de $\mathbb{R}^3$, y $\operatorname{Nul} C$ está en $\mathbb{R}^4$.
</details>
<!-- #endregion -->

## Resumen

- Una prueba con muestras (`buscar_contraejemplo`) puede probar que un conjunto **no** es un
  subespacio, con un contraejemplo; nunca que lo es. En punto flotante, la pertenencia se decide con
  una tolerancia, y un contraejemplo dudoso se comprueba con fracciones.
- `en_generado` reduce $[\mathbf{v}_1 \cdots \mathbf{v}_k \mid \mathbf{b}]$ con SymPy: `None` si la
  última columna es columna pivote, y si no, unos coeficientes. Los polinomios entran como listas
  de coeficientes.
- `A.nullspace()` da un conjunto generador de $\operatorname{Nul} A$; `en_generado` con las columnas
  de $A$ decide si $\mathbf{b}$ está en $\operatorname{Col} A$.
- Con los pingüinos, las predicciones de una recta forman $\operatorname{Col} X$, dentro del de una
  parábola, $\operatorname{Col} Q$; la masa no está en ninguno. Las columnas centradas forman un
  subespacio: sus combinaciones son centradas.
- La L10 pregunta cuántos vectores hacen falta para generar un subespacio: independencia lineal,
  bases y dimensión.
