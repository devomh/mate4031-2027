---
title: "Lab: Rango numérico y seudoinversa: la solución más corta"
unit: "VII"
lesson: 27
type: lab
tags: [rango numérico, tolerancia, seudoinversa, mínimos cuadrados, descomposición en valores singulares, pingüinos, casas de Ames, numpy]
difficulty: intermediate
duration: "60 mins"
---

# Lab: Rango numérico y seudoinversa: la solución más corta

**Meta:** contar el rango numérico con una tolerancia; armar la seudoinversa $A^+$ con la SVD y compararla con
`np.linalg.pinv`; ver que `np.linalg.lstsq` devuelve $\mathbf{x}^+ = A^+\mathbf{b}$, la solución por mínimos cuadrados
más corta; y decidir con el error de los datos qué rango y qué pesos tienen sentido. Acompaña a la página de conceptos
[Rango numérico y seudoinversa: la solución más corta](l27_concept_rango_numerico_seudoinversa.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u07_svd/l27_lab_rango_numerico_seudoinversa.ipynb)

## Preparación

Colab ya tiene todo lo que usa este laboratorio: no hay nada que instalar.

La celda carga dos conjuntos de datos que ya conoces. Los pingüinos de la lección 1, los 342 con las cuatro medidas
completas, con la masa en gramos (`masa_g`), la masa redondeada a 0.1 kg (`masa_kg_red`) y la tabla de ocho columnas
$T_8$ de la lección 12. Y las 2001 casas de Ames de la lección 20, con el precio y la matriz $X_5$ de la intercepción, el
área y los tres pisos.

Un valor singular que en aritmética exacta es 0, un producto punto que debería dar 0 y las últimas cifras de cada número
pueden salir distintos en Colab. Por eso cada lectura habla de lo que dio esta corrida.

```python
from pathlib import Path

import numpy as np
import pandas as pd

RUTA = Path("../u01_vectores/data/penguins.csv")
URL = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u01_vectores/data/penguins.csv"
pinguinos = pd.read_csv(RUTA if RUTA.exists() else URL)
VARIABLES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
completos = pinguinos.dropna(subset=VARIABLES).reset_index(drop=True)
n = len(completos)
aleta = completos["flipper_length_mm"].to_numpy(dtype=float)
masa_g = completos["body_mass_g"].to_numpy(dtype=float)
masa_kg_red = np.round(masa_g / 1000, 1)              # redondeada a 0.1 kg (L12)
especies = pd.get_dummies(completos["species"]).astype(float)
T8 = np.column_stack([np.ones(n), especies["Adelie"], especies["Chinstrap"],
                      especies["Gentoo"], completos["bill_length_mm"],
                      completos["bill_depth_mm"], masa_g, masa_kg_red])   # L12
RUTA_A = Path("../u05_ortogonalidad/data/ames.csv")
URL_A = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u05_ortogonalidad/data/ames.csv"
casas = pd.read_csv(RUTA_A if RUTA_A.exists() else URL_A)
precio = casas["saleprice"].to_numpy(dtype=float)
X5 = np.column_stack([np.ones(len(casas)), casas["gr_liv_area"],
                      casas["1st_flr_sf"], casas["2nd_flr_sf"],
                      casas["low_qual_fin_sf"]])               # la de la L20
print("pinguinos completos:", n, "  T8:", T8.shape)
print("casas:", len(casas), "  X5:", X5.shape)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pinguinos completos: 342   T8: (342, 8)
casas: 2001   X5: (2001, 5)
~~~
</details>

Quedan 342 pingüinos, cada uno con sus ocho entradas en $T_8$: la intercepción, las tres columnas de especie, el largo y
la profundidad del pico, la masa en gramos y la masa redondeada en kilogramos. Y 2001 casas, cada una con sus cinco
entradas en $X_5$.
<!-- #endregion -->

## Paso 1: la seudoinversa con la SVD

La celda arma la seudoinversa de la matriz de rango 1 de la página de conceptos,
$A = \begin{pmatrix} 2 & 1 \\ 4 & 2 \\ 4 & 2 \end{pmatrix}$, con $\mathbf{b} = (0, 3, 6)$. Primero cuenta los valores
singulares por encima de la tolerancia de `matrix_rank`, $\tau = \sigma_1\max(m, n)\,\varepsilon$: ese número es el
rango numérico $r$. Después invierte solo esos: $A^+ = V_r\Sigma_r^{-1}U_r^T$, con las $r$ primeras filas de `Vt` y las
$r$ primeras columnas de `U`. Al final mira la matriz $C = [\,\mathbf{1}\ \ t\ \ 3 - t\,]$ de la lección 20 (allí se
llamaba $B$), con $t = 0, \ldots, 4$.

```python
A = np.array([[2.0, 1.0],
              [4.0, 2.0],
              [4.0, 2.0]])
b = np.array([0.0, 3.0, 6.0])
U, s, Vt = np.linalg.svd(A)
tol = s[0] * max(A.shape) * np.finfo(float).eps      # la tolerancia de matrix_rank
r = int(np.sum(s > tol))                              # el rango numerico
print("s:", s.round(4), "  tolerancia:", f"{tol:.1e}", "  r:", r,
      "  matrix_rank:", np.linalg.matrix_rank(A))
A_mas = Vt[:r].T @ np.diag(1 / s[:r]) @ U[:, :r].T    # V_r Sigma_r^-1 U_r^T
print("45 A+:")
print((45 * A_mas).round(4) + 0.0)
print("igual a pinv(A):", np.allclose(A_mas, np.linalg.pinv(A)))
x_mas = A_mas @ b
x_lstsq = np.linalg.lstsq(A, b, rcond=None)[0]
print("x+ =", x_mas.round(4), "  lstsq:", x_lstsq.round(4))
print("A x+ =", (A @ x_mas).round(4) + 0.0, "  b =", b)
t = np.arange(5.0)
C = np.column_stack([np.ones(5), t, 3 - t])           # la de la L20, rango 2
print("C: s =", np.linalg.svd(C, compute_uv=False), "  matrix_rank:",
      np.linalg.matrix_rank(C))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
s: [6.7082 0.    ]   tolerancia: 4.5e-15   r: 1   matrix_rank: 1
45 A+:
[[2. 4. 4.]
 [1. 2. 2.]]
igual a pinv(A): True
x+ = [0.8 0.4]   lstsq: [0.8 0.4]
A x+ = [2. 4. 4.]   b = [0. 3. 6.]
C: s = [5.80174578e+00 4.04224516e+00 4.14056496e-16]   matrix_rank: 2
~~~
</details>

- **El rango.** El segundo valor singular de $A$ es 0 en aritmética exacta, y en esta corrida se imprime `0.`; queda
  por debajo de la tolerancia, 4.5e-15. Así que $r = 1$, lo mismo que cuenta `matrix_rank`: esa función hace
  exactamente esta cuenta.
- **La seudoinversa.** La celda imprime $45A^+$ para que se lean enteros: $A^+$ es $\frac{1}{45}$ por esa matriz. Armada
  con un solo valor singular, coincide con `np.linalg.pinv(A)`.
- **La solución más corta.** $\mathbf{x}^+ = A^+\mathbf{b} = (0.8, 0.4)$ es lo mismo que devuelve `lstsq`. Es un
  múltiplo de $(2, 1)$, la fila de $A$: está en $\operatorname{Fil} A$.
- **No resuelve el sistema.** $A\mathbf{x}^+ = (2, 4, 4)$ no es $\mathbf{b}$: $\mathbf{b}$ no está en
  $\operatorname{Col} A$, y $(2, 4, 4)$ es su proyección sobre esa recta. $\mathbf{x}^+$ es una solución por mínimos
  cuadrados, no una solución.
- **Un cero calculado.** El tercer valor singular de $C$ sale 4.1e-16 en esta corrida, no 0: el redondeo deja un
  residuo diminuto. Está muy por debajo de la tolerancia de $C$, así que `matrix_rank` cuenta 2, el rango exacto de la
  lección 20.
<!-- #endregion -->

**Te toca.** Con la matriz $C$ de la celda, $\mathbf{b} = (3, 1, 2, 5, 9)$ en `bt` y $\mathbf{h} = (3, -1, -1)$ en `h`:

- **(a)** Calcula `x_C = np.linalg.pinv(C) @ bt` e imprímelo junto a `np.linalg.lstsq(C, bt, rcond=None)[0]`.
- **(b)** Calcula `C @ h` y `x_C @ h`.
- **(c)** Calcula `np.linalg.norm(x_C)`, `np.linalg.norm(x_C + h)` y `np.allclose(C @ (x_C + h), C @ x_C)`.

¿Cuál de las infinitas soluciones por mínimos cuadrados devolvió `lstsq` en la lección 20?

```python
# Completa las lineas marcadas con ____ y quitales el #.
bt = np.array([3.0, 1.0, 2.0, 5.0, 9.0])
h = np.array([3.0, -1.0, -1.0])
# x_C = ____
# print("x_C:", x_C.round(4), "  lstsq:", ____)
# print("C h:", ____, "  x_C . h = 0:", np.allclose(____, 0))
# print("|x_C|:", ____, "  |x_C + h|:", ____, "  mismas predicciones:", ____)
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
x_C = np.linalg.pinv(C) @ bt
print("x_C:", x_C.round(4), "  lstsq:",
      np.linalg.lstsq(C, bt, rcond=None)[0].round(4))
print("C h:", C @ h, "  x_C . h = 0:", np.allclose(x_C @ h, 0))
print("|x_C|:", np.linalg.norm(x_C).round(4),
      "  |x_C + h|:", np.linalg.norm(x_C + h).round(4),
      "  mismas predicciones:", np.allclose(C @ (x_C + h), C @ x_C))
~~~

~~~text
x_C: [0.5818 1.6727 0.0727]   lstsq: [0.5818 1.6727 0.0727]
C h: [0. 0. 0. 0. 0.]   x_C . h = 0: True
|x_C|: 1.7725   |x_C + h|: 3.7606   mismas predicciones: True
~~~
</details>

**(a)** Las dos rutas dan $(0.5818, 1.6727, 0.0727)$, que es $\left(\frac{32}{55}, \frac{92}{55}, \frac{4}{55}\right)$,
la respuesta de la lección 20.

**(b)** Los dos dan 0: $\mathbf{h}$ está en $\operatorname{Nul} C$, y $\mathbf{x}_C$ es ortogonal a $\mathbf{h}$.

**(c)** $\|\mathbf{x}_C\| = 1.7725$ y $\|\mathbf{x}_C + \mathbf{h}\| = 3.7606$, con las mismas predicciones (`True`):
$\mathbf{x}_C + \mathbf{h}$ es otra solución por mínimos cuadrados, más larga. Lo que `lstsq` devolvió en la lección 20
era $\mathbf{x}^+$, la más corta.
<!-- #endregion -->

## Paso 2: los pisos de Ames

En la lección 20, el área habitable de cada casa resultó ser la suma de sus tres pisos: la columna del área de $X_5$ es
la suma de las otras tres columnas de superficie. La celda mira cómo lo ven los valores singulares, compara `lstsq` con
`pinv` y prueba que los pesos de `lstsq` son ortogonales a $\mathbf{h}_5 = (0, 1, -1, -1, -1)$, el vector que dice
"área menos los tres pisos".

```python
s5 = np.linalg.svd(X5, compute_uv=False)
print("s / s[0]:", s5 / s5[0])
w5, _, rango5, _ = np.linalg.lstsq(X5, precio, rcond=None)
print("matrix_rank:", np.linalg.matrix_rank(X5), "  rango de lstsq:", rango5)
print("lstsq:         ", w5.round(2))
print("pinv @ precio: ", (np.linalg.pinv(X5) @ precio).round(2))
h5 = np.array([0.0, 1.0, -1.0, -1.0, -1.0])      # area = los tres pisos
print("X5 h5 = 0:", np.allclose(X5 @ h5, 0), "   w5 . h5 =", f"{w5 @ h5:.1e}")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
s / s[0]: [1.00000000e+00 2.41299614e-01 2.82258420e-02 1.35646126e-04
 9.55784400e-17]
matrix_rank: 4   rango de lstsq: 4
lstsq:          [-27709.08     49.09    104.59     41.01    -96.51]
pinv @ precio:  [-27709.08     49.09    104.59     41.01    -96.51]
X5 h5 = 0: True    w5 . h5 = -1.9e-08
~~~
</details>

- **El rango.** El quinto valor singular es 9.6e-17 veces el primero en esta corrida: un cero calculado. `matrix_rank`
  y el rango que devuelve `lstsq` coinciden en 4, para cinco columnas.
- **Dos rutas, los mismos pesos.** `lstsq` y `pinv @ precio` dan los mismos cinco pesos, al centavo.
- **¿Cuál de las soluciones?** $X_5\mathbf{h}_5 = \mathbf{0}$, así que sumar a los pesos cualquier múltiplo de
  $\mathbf{h}_5$ no cambia ninguna predicción. $\mathbf{w}_5 \cdot \mathbf{h}_5$ sale -1.9e-08 en esta corrida, cero
  salvo redondeo para pesos de decenas de miles: los pesos de `lstsq` son ortogonales a $\operatorname{Nul} X_5$. Esa
  es la marca de $\mathbf{x}^+$, la solución más corta.
<!-- #endregion -->

**Te toca.**

- **(a)** Calcula `w_otro = w5 - w5[1] * h5`, la otra solución de la lección 20, e imprime sus pesos. ¿Cuánto pesa el
  área?
- **(b)** Calcula las longitudes de `w5`, de `w_otro` y de `w5 + 10 * h5`.
- **(c)** Calcula la mayor diferencia, en dólares, entre `X5 @ w5` y `X5 @ w_otro`.

¿Por qué $\|\mathbf{w}_5 + t\mathbf{h}_5\|^2 = \|\mathbf{w}_5\|^2 + 4t^2$ para todo número $t$?

```python
# Completa las lineas marcadas con ____ y quitales el #.
# w_otro = ____
# print("w_otro:", w_otro.round(2) + 0.0)
# print("longitudes:", ____, ____, ____)
# dif = np.abs(____).max()
# print("mayor diferencia (dolares):", f"{dif:.0e}")
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
w_otro = w5 - w5[1] * h5
print("w_otro:", w_otro.round(2) + 0.0)
print("longitudes:", np.linalg.norm(w5).round(2), np.linalg.norm(w_otro).round(2),
      np.linalg.norm(w5 + 10 * h5).round(2))
dif = np.abs(X5 @ w5 - X5 @ w_otro).max()
print("mayor diferencia (dolares):", f"{dif:.0e}")
~~~

~~~text
w_otro: [-27709.08      0.      153.68     90.11    -47.42]
longitudes: 27709.52 27709.69 27709.53
mayor diferencia (dolares): 1e-10
~~~
</details>

**(a)** Los pesos de la lección 20: $-27709.08$, $0$, $153.68$, $90.11$ y $-47.42$. El área pesa 0, y los tres pisos
cargan con lo que el área llevaba.

**(b)** 27709.52, 27709.69 y 27709.53. La intercepción domina las tres longitudes, así que difieren poco, pero la más
corta es la de `lstsq`.

**(c)** 1e-10 dólares en esta corrida: solo redondeo. Las dos soluciones predicen el mismo precio para cada casa.

**¿Por qué?** $\mathbf{w}_5 \perp \mathbf{h}_5$ y $\|\mathbf{h}_5\|^2 = 0^2 + 1^2 + 3 \cdot (-1)^2 = 4$, así que, por
Pitágoras, $\|\mathbf{w}_5 + t\mathbf{h}_5\|^2 = \|\mathbf{w}_5\|^2 + t^2\|\mathbf{h}_5\|^2 = \|\mathbf{w}_5\|^2 + 4t^2$.
El mínimo está en $t = 0$: $\mathbf{w}_5$ es la más corta de la recta de soluciones. `w_otro` es $t = -49.09$, y
`w5 + 10 * h5` es $t = 10$.
<!-- #endregion -->

## Paso 3: el rango numérico de los pingüinos

La tabla $T = [\,\mathbf{1}\ \ \text{masa en kg}\ \ \text{masa redondeada a 0.1 kg}\,]$ tiene dos columnas de masa casi
iguales. En aritmética exacta su rango es 3, porque el redondeo las separa un poco. ¿Es 3 el rango que tiene sentido?
La masa redondeada difiere de la masa en kg por el vector `e`; cada entrada de `e` mide a lo sumo 0.05 kg, la mitad de
0.1 kg, así que $\|\mathbf{e}\| \le 0.05\sqrt{n}$, con $n = 342$. Ese tope es la tolerancia de los datos,
$\tau = 0.05\sqrt{n}$: un valor singular por debajo de $\tau$ puede venir del redondeo. La celda cuenta el rango con las
dos tolerancias y ajusta la aleta con cada una.

```python
T = np.column_stack([np.ones(n), masa_g / 1000, masa_kg_red])   # masas en kg
s_T = np.linalg.svd(T, compute_uv=False)
tol_np = s_T[0] * max(T.shape) * np.finfo(float).eps
print("s:", s_T.round(4), "  tolerancia de NumPy:", f"{tol_np:.1e}")
e = masa_kg_red - masa_g / 1000                       # lo que cambio el redondeo
tau = 0.05 * np.sqrt(n)                               # 0.05 kg por pinguino
print("longitud del redondeo:", np.linalg.norm(e).round(4), "  tau:", tau.round(4))
print("rango: con NumPy", np.linalg.matrix_rank(T),
      "  con tau", np.linalg.matrix_rank(T, tol=tau))
for rc in [None, tau / s_T[0]]:
    w, _, rango, _ = np.linalg.lstsq(T, aleta, rcond=rc)
    tipico = np.linalg.norm(aleta - T @ w) / np.sqrt(n)
    print("rango", rango, " pesos:", w.round(2), " suma de masas:",
          (w[1] + w[2]).round(2), " residuo tipico:", tipico.round(4))
print("con la masa sola:", np.linalg.lstsq(T[:, :2], aleta, rcond=None)[0].round(2))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
s: [113.3404   3.419    0.4203]   tolerancia de NumPy: 8.6e-12
longitud del redondeo: 0.5948   tau: 0.9247
rango: con NumPy 3   con tau 2
rango 3  pesos: [136.73  13.6    1.68]  suma de masas: 15.27  residuo tipico: 6.8929
rango 2  pesos: [136.77   8.02   7.25]  suma de masas: 15.27  residuo tipico: 6.8953
con la masa sola: [136.73  15.28]
~~~
</details>

- **Dos tolerancias, dos rangos.** $\sigma_3 = 0.4203$ está muy por encima de la tolerancia de NumPy, 8.6e-12, y por
  debajo de $\tau = 0.9247$: el rango es 3 para NumPy y 2 para los datos. Hasta queda por debajo de la longitud del
  redondeo, 0.5948. Sin redondeo las dos columnas de masa serían iguales y el tercer valor singular sería 0; el
  redondeo suma la matriz que tiene `e` en la tercera columna, cuyo mayor valor singular es $\|\mathbf{e}\|$, y eso
  mueve cada valor singular a lo sumo $\|\mathbf{e}\|$.
- **Los pesos.** Con rango 3, `lstsq` reparte la pendiente entre las dos masas como 13.6 y 1.68; con rango 2 (el
  argumento `rcond` es la tolerancia dividida entre $\sigma_1$), como 8.02 y 7.25. El reparto depende de
  $\sigma_3$, que viene del redondeo. La suma, 15.27 mm de aleta por kg, es la misma en los dos casos, y casi la
  pendiente de 15.28 de la masa sola.
- **Lo que cuesta.** Quitar $\sigma_3$ sube el residuo típico de 6.8929 a 6.8953 mm: lo que el redondeo añadía
  explicaba casi nada de la aleta.
<!-- #endregion -->

**Te toca.** Con la tabla $T_8$ de la lección 12 (la de `Preparación`) y el `tau` de la celda:

- **(a)** Calcula `s8 = np.linalg.svd(T8, compute_uv=False)` e imprime $\sigma_6$, $\sigma_7$, $\sigma_8$ y $\sigma_1$.
  Compara $\sigma_6$ y $\sigma_7$ con la longitud del redondeo y con `tau`.
- **(b)** Calcula `np.linalg.matrix_rank(T8)` y `np.linalg.matrix_rank(T8, tol=tau)`.

¿Qué es cada uno de los tres valores singulares pequeños?

```python
# Completa las lineas marcadas con ____ y quitales el #.
# s8 = ____
# print("sigma6, sigma7:", s8[5:7].round(4), "  sigma8:", f"{s8[7]:.0e}",
#       "  sigma1:", ____)
# print("sigma6, sigma7 > tau:", ____)
# print("rango: con NumPy", ____, "  con tau", ____)
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
s8 = np.linalg.svd(T8, compute_uv=False)
print("sigma6, sigma7:", s8[5:7].round(4), "  sigma8:", f"{s8[7]:.0e}",
      "  sigma1:", s8[0].round(1))
print("sigma6, sigma7 > tau:", s8[5:7] > tau)
print("rango: con NumPy", np.linalg.matrix_rank(T8),
      "  con tau", np.linalg.matrix_rank(T8, tol=tau))
~~~

~~~text
sigma6, sigma7: [1.1607 0.5938]   sigma8: 3e-14   sigma1: 79107.4
sigma6, sigma7 > tau: [ True False]
rango: con NumPy 7   con tau 6
~~~
</details>

**(a)** En esta corrida $\sigma_6 = 1.1607$, $\sigma_7 = 0.5938$ y $\sigma_8 = 3 \times 10^{-14}$, con $\sigma_1 = 79107.4$.
$\sigma_6$ pasa $\tau = 0.9247$; $\sigma_7$ no la pasa, y queda justo por debajo de la longitud del redondeo, 0.5948.

**(b)** El rango es 7 con la tolerancia de NumPy y 6 con $\tau$.

- $\sigma_8$ es un cero calculado: la relación de la lección 10 entre las especies (las tres columnas de especie suman
  la columna de unos).
- $\sigma_7$ es la masa redondeada en kg, la columna que daba el rango 7 de la lección 12: cabe dentro del redondeo.
- $\sigma_6$ pasa $\tau$: lo que mide no se explica con el redondeo de la masa.
<!-- #endregion -->

## Tu turno

### Ejercicio 1: ¿Aletas más cortas en los más pesados?

Alguien ajusta la aleta sobre las ocho columnas de $T_8$ y afirma: "con la masa redondeada, el rango de $T_8$ es 7 y
`lstsq` usa las ocho columnas; el peso negativo de `masa_g` dice que, a igual masa redondeada, un pingüino más pesado
tiene la aleta más corta".

- **(a)** Ajusta `aleta` sobre `T8` con `lstsq`, primero con `rcond=None` y después con `rcond=tau / s8[0]`. Para
  cada uno, da el rango, el peso de los gramos por kg (`1000 * w[6]`) y el peso de `masa_kg_red`, los dos con 4
  decimales, y el residuo típico.
- **(b)** Para cada uno, calcula el efecto de un kg más, `1000 * w[6] + w[7]`.
- **(c)** ¿Es cierta la afirmación? Revisa sus dos mitades.

**Pista:** el bucle de la celda del Paso 3 sirve casi tal cual. Calcula `s8` en tu celda si no completaste el Paso 3.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
s8 = np.linalg.svd(T8, compute_uv=False)
for rc in [None, tau / s8[0]]:
    w, _, rango, _ = np.linalg.lstsq(T8, aleta, rcond=rc)
    tipico = np.linalg.norm(aleta - T8 @ w) / np.sqrt(n)
    print("rango", rango, " gramos por kg:", (1000 * w[6]).round(4),
          " masa_kg_red:", w[7].round(4), " residuo tipico:", tipico.round(4))
    print("   un kg mas:", (1000 * w[6] + w[7]).round(2), "mm")
~~~

~~~text
rango 7  gramos por kg: -0.9185  masa_kg_red: 6.4542  residuo tipico: 5.1785
   un kg mas: 5.54 mm
rango 6  gramos por kg: 6.534  masa_kg_red: -0.9876  residuo tipico: 5.184
   un kg mas: 5.55 mm
~~~
</details>

**(a)** Con `rcond=None` el rango es 7, los gramos pesan $-0.9185$ por kg y `masa_kg_red` pesa $6.4542$; el residuo
típico es 5.1785 mm. Con `rcond=tau / s8[0]` el rango es 6, los gramos pesan $6.534$ por kg y `masa_kg_red`,
$-0.9876$; el residuo típico es 5.184 mm.

**(b)** Un kg más suma 5.54 mm de aleta con rango 7 y 5.55 mm con rango 6.

**(c)** La afirmación es falsa.

- **Primera mitad.** El rango es 7 solo con la tolerancia de NumPy; con la del redondeo es 6, porque $\sigma_7$ queda
  por debajo de la longitud del redondeo. Y con cualquiera de los dos rangos `lstsq` da un peso a cada una de las ocho
  columnas: que use las ocho no dice nada del rango.
- **Segunda mitad.** Cómo se reparte el efecto de la masa entre gramos y kg redondeados lo decide $\sigma_7$, que es
  el redondeo. Con rango 6 el peso de los gramos sale positivo. Los dos ajustes coinciden en lo que importa: el
  efecto de un kg más (5.54 y 5.55 mm) y las predicciones (residuos de 5.1785 y 5.184 mm). Además, con la masa
  redondeada fija, los gramos solo pueden variar dentro de 100 g: el signo del peso de los gramos no es un hallazgo
  sobre los pingüinos.
<!-- #endregion -->

### Ejercicio 2: tres afirmaciones

Comprueba cada afirmación con NumPy y da la razón o un contraejemplo.

- **(1)** "$(FG)^+ = G^+F^+$", con $F = \begin{pmatrix} 1 & 1 \end{pmatrix}$ y
  $G = \begin{pmatrix} 1 \\ 0 \end{pmatrix}$, escritas `F = np.array([[1.0, 1.0]])` y
  `G = np.array([[1.0], [0.0]])` ($G$ es una columna de $2 \times 1$: `pinv` toma una matriz, no un arreglo de una
  dimensión).
- **(2)** "$A^+A = I$", en $M = \begin{pmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \end{pmatrix}$, escrita
  `M = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])`, y en `M.T`.
- **(3)** "$(A^+)^+ = A$", en las dos, con `np.linalg.pinv(np.linalg.pinv(M))`.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
F = np.array([[1.0, 1.0]])
G = np.array([[1.0], [0.0]])
print("(FG)+:", np.linalg.pinv(F @ G).round(4), "  G+ F+:",
      (np.linalg.pinv(G) @ np.linalg.pinv(F)).round(4))
M = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
print("3 M+ M:")
print((3 * np.linalg.pinv(M) @ M).round(4) + 0.0)
print("M M+ = I:", np.allclose(M @ np.linalg.pinv(M), np.eye(2)),
      "  (M^T)+ M^T = I:", np.allclose(np.linalg.pinv(M.T) @ M.T, np.eye(2)))
print("(M+)+ = M:", np.allclose(np.linalg.pinv(np.linalg.pinv(M)), M),
      "  ((M^T)+)+ = M^T:", np.allclose(np.linalg.pinv(np.linalg.pinv(M.T)), M.T))
~~~

~~~text
(FG)+: [[1.]]   G+ F+: [[0.5]]
3 M+ M:
[[ 2. -1.  1.]
 [-1.  2.  1.]
 [ 1.  1.  2.]]
M M+ = I: True   (M^T)+ M^T = I: True
(M+)+ = M: True   ((M^T)+)+ = M^T: True
~~~
</details>

**(1)** Falsa: $FG = (1)$, así que $(FG)^+ = 1$, pero $G^+F^+ = 0.5$. La regla del producto de la inversa no pasa a la
seudoinversa.

**(2)** Falsa en general. $M^+M = \frac{1}{3}\begin{pmatrix} 2 & -1 & 1 \\ -1 & 2 & 1 \\ 1 & 1 & 2 \end{pmatrix}$, que
no es $I$; en cambio $MM^+ = I$ y $(M^T)^+M^T = I$, salvo redondeo en esta corrida. $A^+A = I$ vale exactamente cuando
las columnas de $A$ son independientes
([la sección 2 de la página de conceptos](l27_concept_rango_numerico_seudoinversa.qmd#la-seudoinversa)): las tres columnas de $M$
están en $\mathbb{R}^2$ y son dependientes; las dos de $M^T$ son independientes.

**(3)** Cierta en las dos, y en general: lo demuestra el
[Ejercicio 7 de la página de ejercicios](l27_exercises_rango_numerico_seudoinversa.qmd#ejercicio-7-avanzado).
<!-- #endregion -->

## Resumen

- El rango numérico es el número de valores singulares por encima de una tolerancia $\tau$. `matrix_rank` usa
  $\tau = \sigma_1\max(m, n)\,\varepsilon$, del tamaño del redondeo de la máquina, y descarta los ceros calculados. Una
  tolerancia fijada por el error de los datos, como $0.05\sqrt{n}$ para una masa redondeada a 0.1 kg, descarta también
  los valores singulares que ese error puede haber creado.
- $A^+ = V_r\Sigma_r^{-1}U_r^T$ se arma con `Vt[:r].T @ np.diag(1 / s[:r]) @ U[:, :r].T`, y coincide con
  `np.linalg.pinv(A)`.
- `np.linalg.lstsq(A, b, rcond=None)` devuelve $\mathbf{x}^+ = A^+\mathbf{b}$ cuando bajo su corte solo quedan ceros
  calculados, valores singulares que son 0 en aritmética exacta (así fue para la matriz $C$ y para los pisos de Ames): entre todas las soluciones por mínimos cuadrados,
  la más corta, la ortogonal a $\operatorname{Nul} A$.
- El argumento `rcond` de `lstsq` es la tolerancia dividida entre $\sigma_1$: elegirla es elegir el rango y, con él,
  cómo se reparten los pesos entre columnas casi dependientes. En los pingüinos, las predicciones y la suma de esos pesos
  casi no cambiaron.
- La seudoinversa no hereda todas las reglas de la inversa: $(FG)^+ \ne G^+F^+$ en un ejemplo, y $A^+A = I$ exige
  columnas independientes; $(A^+)^+ = A$ sí vale.
- Lo que sigue: la aproximación de bajo rango (la lección 28) y PCA (la lección 29).
