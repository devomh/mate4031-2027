---
title: "Lab: Mínimos cuadrados y la regresión lineal como proyección"
unit: "V"
lesson: 20
type: lab
tags: [mínimos cuadrados, ecuaciones normales, factorización QR, regresión lineal, matriz de diseño, coeficiente de determinación, multicolinealidad, numpy, pandas, casas de Ames, pinguinos]
difficulty: intermediate
duration: "90 mins"
---

# Lab: Mínimos cuadrados y la regresión lineal como proyección

**Meta:** escribir la solución por mínimos cuadrados de $A\mathbf{x} = \mathbf{b}$ en una función y compararla con otros dos
caminos, $R\mathbf{x} = Q^T\mathbf{b}$ y `np.linalg.lstsq`; ajustar rectas y modelos con más columnas al precio de las casas de
Ames; medir con $R^2$ cuánto explica cada ajuste, y leer qué dice un peso y qué no dice. Acompaña a la página de conceptos
[Mínimos cuadrados y la regresión lineal como proyección](l20_concept_minimos_cuadrados.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u05_ortogonalidad/l20_lab_minimos_cuadrados.ipynb)

## Preparación

Colab ya tiene todo lo que usa este laboratorio: no hay nada que instalar.

Los datos nuevos son las casas de Ames: 2001 ventas normales de casas unifamiliares en Ames, Iowa, entre 2006 y 2010, con a
lo sumo 4000 pies cuadrados de área habitable (De Cock 2011, *Journal of Statistics Education*). Como en la fuente, los
precios están en dólares y las áreas en pies cuadrados; un metro cuadrado son 10.7639 pies cuadrados. La fuente no indica
una licencia. De sus 15 columnas usamos el precio (`saleprice`), el área habitable (`gr_liv_area`) y, más adelante, unas
pocas más. Los pingüinos se cargan como en la lección 19: las 342 filas con las cuatro medidas completas, y de ellas cuatro vectores,
`largo` y `profundidad` del pico, `aleta` y `masa`. En la celda, `.to_numpy(dtype=float)` convierte una columna de la tabla en
un vector de NumPy de números decimales.

```python
from pathlib import Path

import numpy as np
import pandas as pd

RUTA = Path("data/ames.csv")
URL = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u05_ortogonalidad/data/ames.csv"
casas = pd.read_csv(RUTA if RUTA.exists() else URL)
precio = casas["saleprice"].to_numpy(dtype=float)       # dolares
area = casas["gr_liv_area"].to_numpy(dtype=float)       # pies cuadrados habitables
n = len(casas)
uno = np.ones(n)
RUTA_P = Path("../u01_vectores/data/penguins.csv")
URL_P = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u01_vectores/data/penguins.csv"
pinguinos = pd.read_csv(RUTA_P if RUTA_P.exists() else URL_P)
VARIABLES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
completos = pinguinos.dropna(subset=VARIABLES).reset_index(drop=True)
largo, profundidad, aleta, masa = completos[VARIABLES].to_numpy().T   # cuatro vectores de R^342
print("casas:", n, "  columnas:", casas.shape[1], "  pinguinos completos:", len(masa))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
casas: 2001   columnas: 15   pinguinos completos: 342
~~~
</details>

Cada casa es una fila: `precio` y `area` son vectores de $\mathbb{R}^{2001}$, y `uno` es el vector $\mathbf{1}$ de ese mismo
espacio. Cada pingüino es una fila de su tabla, con vectores de $\mathbb{R}^{342}$.
<!-- #endregion -->

## Paso 1: mínimos cuadrados, tres caminos

La función `minimos_cuadrados` resuelve las ecuaciones normales $A^TA\mathbf{x} = A^T\mathbf{b}$ con `np.linalg.solve`. Pide
columnas independientes: si son dependientes, $A^TA$ no es invertible ([sección 1 de la página de conceptos](l20_concept_minimos_cuadrados.qmd)).
La celda la usa con el ejemplo de la página de conceptos, un sistema sin solución, y compara su $\hat{\mathbf{x}}$ con el de
otros dos caminos: $R\mathbf{x} = Q^T\mathbf{b}$, con la factorización de `np.linalg.qr`, y `lstsq`.

`np.linalg.lstsq(A, b, rcond=None)` devuelve cuatro cosas, y `[0]` toma la primera, la solución; `rcond=None` deja la
tolerancia de redondeo que NumPy usa por defecto. Como en la lección 19, `np.round(..., 10) + 0.0` limpia el redondeo y
escribe `0.` en lugar de `-0.`.

```python
def minimos_cuadrados(A, b):
    """Solucion por minimos cuadrados de Ax = b, por las ecuaciones normales.
    Solo si las columnas de A son independientes."""
    return np.linalg.solve(A.T @ A, A.T @ b)

A = np.array([[1, 1],
              [1, -1],
              [2, 1]])
b = np.array([6, 2, 3])
x_mc = minimos_cuadrados(A, b)
r = b - A @ x_mc
print("x:", np.round(x_mc, 10) + 0.0, "  residuo:", np.round(r, 10) + 0.0)
print("A^T r:", np.round(A.T @ r, 10) + 0.0, "  error:", np.linalg.norm(r).round(4))
Q, R = np.linalg.qr(A)
print("con QR:", np.round(np.linalg.solve(R, Q.T @ b), 10) + 0.0)
print("con lstsq:", np.round(np.linalg.lstsq(A, b, rcond=None)[0], 10) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
x: [2. 1.]   residuo: [ 3.  1. -2.]
A^T r: [0. 0.]   error: 3.7417
con QR: [2. 1.]
con lstsq: [2. 1.]
~~~
</details>

La solución por mínimos cuadrados es $\hat{\mathbf{x}} = (2, 1)$. Su residuo, $\mathbf{r} = (3, 1, -2)$, no es $\mathbf{0}$: el
sistema no tiene solución, y $A\hat{\mathbf{x}} = \mathbf{b} - \mathbf{r} = (3, 1, 5)$ es la proyección de $\mathbf{b}$ sobre
$\operatorname{Col} A$. Los dos ceros de $A^T\mathbf{r}$ dicen que el residuo es ortogonal a las dos columnas de $A$: eso es lo
que piden las ecuaciones normales. El error de mínimos cuadrados es $\|\mathbf{r}\| = \sqrt{14} \approx 3.7417$. Los tres
caminos dan el mismo $\hat{\mathbf{x}}$, porque las dos columnas de $A$ son independientes y entonces hay una sola solución
por mínimos cuadrados.
<!-- #endregion -->

Ahora tú. Toma $t = 0, 1, 2, 3, 4$ y $\mathbf{b} = (3, 1, 2, 5, 9)$, en código `t` y `bt`.

**(a)** Sea $A$ la matriz con columnas $\mathbf{1}$, $\mathbf{t}$ y $\mathbf{t}^2$ (en código `At`). Calcula $\hat{\mathbf{x}}$ por los
tres caminos de la celda anterior, y el error de mínimos cuadrados.

**(b)** Sea $B$ la matriz con columnas $\mathbf{1}$, $\mathbf{t}$ y $3 - t$ (en código `Bt`). Llama a `minimos_cuadrados` dentro de
un `try`, como en la lección 7: ¿qué pasa? ¿Qué da `lstsq`? Compara $B\hat{\mathbf{x}}$ con las predicciones de la recta, la
de columnas $\mathbf{1}$ y $\mathbf{t}$.

Quita el `#` de cada línea y completa los espacios.

```python
t = np.arange(5)
bt = np.array([3, 1, 2, 5, 9])

# At = np.column_stack([____])
# x_t = minimos_cuadrados(At, bt)
# print("normales:", np.round(x_t, 10) + 0.0)
# Q_t, R_t = np.linalg.qr(At)
# print("con QR:  ", np.round(np.linalg.solve(____), 10) + 0.0)
# print("lstsq:   ", np.round(____, 10) + 0.0)
# print("error:", np.linalg.norm(____).round(4))

# Bt = np.column_stack([np.ones(5), t, 3 - t])
# try:
#     print(minimos_cuadrados(Bt, bt))
# except np.linalg.LinAlgError as error:
#     print("minimos_cuadrados:", error)
# x_b = ____
# print("lstsq:", np.round(x_b, 4) + 0.0, "  por 55:", np.round(55 * x_b, 10) + 0.0)
# print("B x:   ", np.round(Bt @ x_b, 10) + 0.0)
# T1 = np.column_stack([np.ones(5), t])
# print("recta: ", np.round(T1 @ minimos_cuadrados(____), 10) + 0.0)
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
normales: [ 2.8 -2.4  1. ]
con QR:   [ 2.8 -2.4  1. ]
lstsq:    [ 2.8 -2.4  1. ]
error: 0.6325
minimos_cuadrados: Singular matrix
lstsq: [0.5818 1.6727 0.0727]   por 55: [32. 92.  4.]
B x:    [0.8 2.4 4.  5.6 7.2]
recta:  [0.8 2.4 4.  5.6 7.2]
~~~

Una solución:

~~~python
At = np.column_stack([np.ones(5), t, t**2])
x_t = minimos_cuadrados(At, bt)
print("normales:", np.round(x_t, 10) + 0.0)
Q_t, R_t = np.linalg.qr(At)
print("con QR:  ", np.round(np.linalg.solve(R_t, Q_t.T @ bt), 10) + 0.0)
print("lstsq:   ", np.round(np.linalg.lstsq(At, bt, rcond=None)[0], 10) + 0.0)
print("error:", np.linalg.norm(bt - At @ x_t).round(4))

Bt = np.column_stack([np.ones(5), t, 3 - t])
try:
    print(minimos_cuadrados(Bt, bt))
except np.linalg.LinAlgError as error:
    print("minimos_cuadrados:", error)
x_b = np.linalg.lstsq(Bt, bt, rcond=None)[0]
print("lstsq:", np.round(x_b, 4) + 0.0, "  por 55:", np.round(55 * x_b, 10) + 0.0)
print("B x:   ", np.round(Bt @ x_b, 10) + 0.0)
T1 = np.column_stack([np.ones(5), t])
print("recta: ", np.round(T1 @ minimos_cuadrados(T1, bt), 10) + 0.0)
~~~

**(a)** Los tres caminos dan $\hat{\mathbf{x}} = \left(\frac{14}{5}, -\frac{12}{5}, 1\right)$: la parábola más cercana a los cinco
valores es $\frac{14}{5} - \frac{12}{5}t + t^2$. Las tres columnas son independientes, así que es la única. El error es
$0.6325$, es decir, $\sqrt{2/5}$.

**(b)** `np.linalg.solve` se detiene con un `np.linalg.LinAlgError`: la tercera columna es $3 \cdot \mathbf{1} - \mathbf{t}$, las
columnas son dependientes y $B^TB$ no es invertible. `lstsq` sí da una respuesta, $\left(\frac{32}{55}, \frac{92}{55},
\frac{4}{55}\right)$, pero es una de infinitas: $B(3, -1, -1) = \mathbf{0}$, así que sumarle cualquier múltiplo de
$(3, -1, -1)$ da otra solución por mínimos cuadrados. Cuál de ellas elige `lstsq` es tema de la unidad VII. Todas
predicen lo mismo, $B\hat{\mathbf{x}} = \left(\frac{4}{5}, \frac{12}{5}, 4, \frac{28}{5}, \frac{36}{5}\right)$, las predicciones de la
recta: $\operatorname{Col} B$ es el mismo plano que generan $\mathbf{1}$ y $\mathbf{t}$, y la proyección de $\mathbf{b}$ sobre él
es una sola.
</details>
<!-- #endregion -->

## Paso 2: la recta del precio

Ahora con datos. La matriz de diseño $X$ tiene dos columnas, $\mathbf{1}$ y el área, y una fila por casa. La celda calcula los
pesos $\hat{\mathbf{w}}$, las predicciones $\hat{\mathbf{y}} = X\hat{\mathbf{w}}$, los residuos $\mathbf{r} = \mathbf{y} - \hat{\mathbf{y}}$ y
$R^2 = 1 - \|\mathbf{r}\|^2 / \|\mathbf{y}_c\|^2$, donde $\mathbf{y}_c$ es el precio menos su media. La suma de los residuos no da
exactamente 0 en punto flotante: la celda la compara con una tolerancia proporcional al total de los precios.

```python
X = np.column_stack([uno, area])
w = minimos_cuadrados(X, precio)
pred = X @ w
r = precio - pred
R2 = 1 - (r @ r) / np.sum((precio - precio.mean())**2)
print("pesos:", w.round(2), "  area minima:", area.min(), "pies cuadrados")
print("R^2:", R2.round(4), "  suma de residuos, casi 0:", abs(r.sum()) < 1e-6 * n * precio.mean())
print("residuo tipico:", np.sqrt(r @ r / n).round(0), "dolares")
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
pesos: [9926.32  113.18]   area minima: 334.0 pies cuadrados
R^2: 0.5944   suma de residuos, casi 0: True
residuo tipico: 45982.0 dolares
~~~
</details>

La recta de mínimos cuadrados es $y = 9926.32 + 113.18x$, con $x$ en pies cuadrados y $y$ en dólares. La pendiente se lee
así: de dos casas cuyas áreas difieren en un pie cuadrado, la de más área tiene una predicción 113.18 dólares más alta. El
intercepto, 9926.32 dólares, es la predicción para un área de 0, y la casa más pequeña tiene 334 pies cuadrados: el
intercepto coloca la recta, no describe ninguna casa. La suma de los residuos es 0 porque $\mathbf{1}$ es una columna de $X$, y
el residuo es ortogonal a cada columna. $R^2 = 0.5944$: el Paso 4 lo lee como una razón de longitudes. El residuo típico, $\|\mathbf{r}\|/\sqrt{n}$, es de 45982 dólares: en promedio cuadrático, cada precio queda a esa
distancia vertical de la recta.
<!-- #endregion -->

La figura dibuja las casas y la recta. `extremos` tiene el área más pequeña y la más grande, y la recta se traza entre ellas.
En el código, `\u00e1` es la á, `\u00ed` la í y `\u00f3` la ó (el código se escribe sin acentos).

```python
import matplotlib.pyplot as plt

extremos = np.array([area.min(), area.max()])
fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
ax.scatter(area, precio, s=4, color="tab:blue", label="casas")
ax.plot(extremos, w[0] + w[1] * extremos, color="tab:green", lw=2,
        label="recta de m\u00ednimos cuadrados")
ax.set_xlim(0, 1.05 * area.max())
ax.set_ylim(0, 1.05 * precio.max())
ax.set_xlabel("\u00e1rea habitable (pies cuadrados)")
ax.set_ylabel("precio (d\u00f3lares)")
ax.set_title("Precio contra \u00e1rea habitable: 2001 casas de Ames")
ax.legend(loc="upper left")
plt.show()
```

<!-- #region -->
La nube sube de izquierda a derecha, y la recta pasa por su centro. Cada residuo es la distancia vertical de un punto a la
recta, no la perpendicular: el ajuste compara precios con precios. Los puntos se separan más de la recta a la derecha: el
residuo típico de las casas de menos de 1500 pies cuadrados es de unos 27000 dólares, y el de las de 2500 o más, de unos
88000. La recta resume la nube; no la describe igual de bien en todas partes.

Ahora tú. Repite el ajuste con el área en metros cuadrados y el precio en miles de dólares (en código `area_m2`, `X_m`,
`w_m` y `pred_m`). Antes de calcular, piensa qué esperas.

**(a)** Los pesos.

**(b)** $R^2$.

**(c)** La predicción para una casa de 2000 pies cuadrados con cada ajuste, a partir de los pesos sin redondear, con `.2f`.

Quita el `#` de cada línea y completa los espacios.
<!-- #endregion -->

```python
# area_m2 = area / ____
# X_m = np.column_stack([uno, ____])
# w_m = minimos_cuadrados(X_m, ____)
# pred_m = X_m @ w_m
# res_m = precio / 1000 - pred_m
# print("pesos:", w_m.round(3))
# print("R^2:", (1 - (res_m @ res_m) / np.sum((____)**2)).round(4))
# print(f"2000 pies cuadrados: {____:.2f} dolares, {____:.2f} miles de dolares")
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
pesos: [9.926 1.218]
R^2: 0.5944
2000 pies cuadrados: 236290.32 dolares, 236.29 miles de dolares
~~~

Una solución:

~~~python
area_m2 = area / 10.7639
X_m = np.column_stack([uno, area_m2])
w_m = minimos_cuadrados(X_m, precio / 1000)
pred_m = X_m @ w_m
res_m = precio / 1000 - pred_m
print("pesos:", w_m.round(3))
print("R^2:", (1 - (res_m @ res_m) / np.sum((precio / 1000 - precio.mean() / 1000)**2)).round(4))
print(f"2000 pies cuadrados: {w[0] + w[1] * 2000:.2f} dolares, {w_m[0] + w_m[1] * 2000 / 10.7639:.2f} miles de dolares")
~~~

**(a)** El intercepto pasa a $9.926$ miles de dólares: es $9926.32$ entre 1000. La pendiente pasa a $1.218$ miles de dólares
por metro cuadrado: un metro cuadrado son $10.7639$ pies cuadrados, así que es $113.18 \cdot 10.7639 / 1000$. Cada peso
cambia con las unidades de su columna y las de $\mathbf{y}$.

**(b)** $R^2 = 0.5944$, el mismo. La columna nueva es el área dividida entre $10.7639$, así que $\operatorname{Col} X$ no cambió, y
dividir el precio entre 1000 divide entre 1000 la proyección y el residuo. La razón $\|\mathbf{r}\|^2/\|\mathbf{y}_c\|^2$ queda igual.

**(c)** $236290.32$ dólares y $236.29$ miles de dólares: la misma predicción, en otras unidades.
</details>
<!-- #endregion -->

## Paso 3: más columnas

`ajuste(columnas, y=precio)` arma $X$ con $\mathbf{1}$ y las columnas de la lista, y devuelve los pesos y $R^2$. Si no le das
`y`, usa `precio`. La celda ajusta cuatro modelos: el área sola, los dormitorios solos, los dos juntos, y el área con la
calidad general, una nota de 1 a 10. Al escribir, `f"{p:.1f}"` da cada peso con un decimal.

`", ".join(...)` pone esos textos uno tras otro, separados por comas.

```python
dormitorios = casas["bedroom_abvgr"].to_numpy(dtype=float)
calidad = casas["overall_qual"].to_numpy(dtype=float)       # de 1 a 10

def ajuste(columnas, y=precio):
    """Pesos de minimos cuadrados con 1 y las columnas, y su R^2."""
    X = np.column_stack([np.ones(len(y))] + columnas)
    pesos = minimos_cuadrados(X, y)
    res = y - X @ pesos
    return pesos, 1 - (res @ res) / np.sum((y - y.mean())**2)

for nombre, columnas in [("area", [area]), ("dormitorios", [dormitorios]),
                         ("area, dormitorios", [area, dormitorios]),
                         ("area, calidad", [area, calidad])]:
    pesos, R2_m = ajuste(columnas)
    print(f"{nombre:18} pesos:", ", ".join(f"{p:.1f}" for p in pesos), f"  R^2: {R2_m:.4f}")
print("r de area y dormitorios:", np.corrcoef(area, dormitorios)[0, 1].round(4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
area               pesos: 9926.3, 113.2   R^2: 0.5944
dormitorios        pesos: 97105.5, 28068.0   R^2: 0.0746
area, dormitorios  pesos: 50619.6, 132.1, -23631.8   R^2: 0.6308
area, calidad      pesos: -90122.6, 64.6, 28795.5   R^2: 0.7680
r de area y dormitorios: 0.5591
~~~
</details>

Fila por fila:

- **El área sola** es la recta del Paso 2.
- **Los dormitorios solos** tienen un peso positivo, 28068.0 dólares por dormitorio: entre todas las casas, las que tienen
  más dormitorios tienen predicciones más altas. Pero $R^2 = 0.0746$: explican poco.
- **El área y los dormitorios.** El peso de los dormitorios pasa a $-23631.8$: de dos casas con la misma área, la que tiene un
  dormitorio más tiene una predicción 23631.8 dólares más baja. Es otra pregunta que la de la fila anterior, que no fijaba el
  área. La correlación $r = 0.5591$ es positiva: las casas con más área tienden a tener más dormitorios, y sin el área en
  $X$, el peso de los dormitorios recoge también parte de lo que da el área.
- **El área y la calidad.** Con la calidad fija, cada pie cuadrado más sube la predicción 64.6 dólares, no 113.2. $R^2$ llega
  a $0.7680$.

El peso del área es 113.2, 132.1 o 64.6 según qué otra columna lo acompaña. Un peso se lee siempre con las demás columnas
de $X$ fijas, y cambia cuando cambian esas columnas.
<!-- #endregion -->

Ahora tú.

**(a)** Con `ajuste`, el modelo con $\mathbf{1}$, el área y el área al cuadrado (en código `w_2` y `R2_2`): los pesos, con `.4g`
(4 cifras significativas), y $R^2$.

**(b)** Aquí ningún peso deja fijo al otro: el área y su cuadrado no cambian por separado. Cuántos dólares sube la predicción
por cada pie cuadrado más lo da la derivada, $\hat{w}_1 + 2\hat{w}_2x$. Calcúlala en 1000 y en 2500 pies cuadrados.

**(c)** Di en palabras, con sus unidades, qué significa el peso de la calidad en la última fila de la celda anterior.

Quita el `#` de cada línea y completa los espacios.

```python
# w_2, R2_2 = ajuste([area, ____])
# print("pesos:", ", ".join(f"{p:.4g}" for p in w_2), f"  R^2: {R2_2:.4f}")
# for x in (1000, 2500):
#     print(f"en {x} pies cuadrados: {____:.1f} dolares por pie cuadrado")
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
pesos: 2.736e+04, 90.41, 0.006702   R^2: 0.5956
en 1000 pies cuadrados: 103.8 dolares por pie cuadrado
en 2500 pies cuadrados: 123.9 dolares por pie cuadrado
~~~

Una solución:

~~~python
w_2, R2_2 = ajuste([area, area**2])
print("pesos:", ", ".join(f"{p:.4g}" for p in w_2), f"  R^2: {R2_2:.4f}")
for x in (1000, 2500):
    print(f"en {x} pies cuadrados: {w_2[1] + 2 * w_2[2] * x:.1f} dolares por pie cuadrado")
~~~

**(a)** Los pesos son $27360$ (`2.736e+04` es $2.736 \cdot 10^4$), $90.41$ y $0.006702$: la curva es
$y = 27360 + 90.41x + 0.006702x^2$. Es una parábola en el área, pero el modelo es lineal en los pesos, y por eso lo resuelven
los mínimos cuadrados. $R^2 = 0.5956$, un poco más que los $0.5944$ de la recta.

**(b)** En 1000 pies cuadrados, la predicción sube unos $103.8$ dólares por pie cuadrado más; en 2500, unos $123.9$. El peso
$90.41$ solo no dice nada de eso: no hay forma de cambiar el área con su cuadrado fijo.

**(c)** De dos casas con la misma área, la que tiene un punto más de calidad tiene una predicción 28795.5 dólares más alta.
</details>
<!-- #endregion -->

## Paso 4: lo que mide $R^2$

Con $\mathbf{1}$ en $X$, el precio centrado se descompone como $\mathbf{y}_c = \hat{\mathbf{y}}_c + \mathbf{r}$, con
$\hat{\mathbf{y}}_c$ las predicciones menos su media, y los dos sumandos son ortogonales. Por Pitágoras,
$\|\mathbf{y}_c\|^2 = \|\hat{\mathbf{y}}_c\|^2 + \|\mathbf{r}\|^2$, y $R^2$ es la parte que toman las predicciones. La celda lo
comprueba con la recta del Paso 2, la compara con la correlación $r$ de la lección 4, y añade una columna de números al azar.
`np.isclose(a, b)` dice si dos números son iguales salvo el redondeo.

```python
yc = precio - precio.mean()
pc = pred - pred.mean()
print("||y_c||^2 = ||pred_c||^2 + ||r||^2:", np.isclose(yc @ yc, pc @ pc + r @ r))
print("R^2:", R2.round(4), "  r de area y precio:", np.corrcoef(area, precio)[0, 1].round(4))
azar = np.random.default_rng(4031).standard_normal(n)
print("R^2 sin y con una columna al azar:", R2.round(6), ajuste([area, azar])[1].round(6))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
||y_c||^2 = ||pred_c||^2 + ||r||^2: True
R^2: 0.5944   r de area y precio: 0.771
R^2 sin y con una columna al azar: 0.594425 0.594439
~~~
</details>

Pitágoras se cumple, y $R^2 = 0.5944$ es la fracción de $\|\mathbf{y}_c\|^2$ que queda en las predicciones. Con una sola
columna además de $\mathbf{1}$, $R^2$ es el cuadrado de la correlación: $0.771^2 \approx 0.5944$.

La columna al azar no tiene nada que ver con el precio, y aun así $R^2$ sube, de $0.594425$ a $0.594439$. No podía bajar.
Con una columna más, $\operatorname{Col} X$ crece o queda igual. Los pesos de antes, con peso 0 para la columna nueva, siguen
disponibles, y los de mínimos cuadrados quedan a lo sumo igual de lejos de $\mathbf{y}$. Entonces $\|\mathbf{r}\|$ no sube,
$\mathbf{y}_c$ no cambia, y $R^2 = 1 - \|\mathbf{r}\|^2/\|\mathbf{y}_c\|^2$ no baja. Que $R^2$ suba al añadir una columna no dice
que la columna sirva.
<!-- #endregion -->

Ahora tú.

**(a)** $R^2$ del área sola, de la calidad sola y de las dos juntas, el modelo de la última fila del Paso 3, con pesos
$-90122.6$, $64.6$ y $28795.5$. ¿Es el último la suma de los dos primeros?

**(b)** Añade después del área cinco columnas de `np.random.default_rng(20).standard_normal(n)`, una a la vez, todas del mismo
generador, y da $R^2$ cada vez.

Quita el `#` de cada línea y completa los espacios.

```python
# for nombre, columnas in [("area", [area]), ("calidad", [____]), ("area, calidad", [____])]:
#     print(f"{nombre:14} R^2: {ajuste(columnas)[1]:.4f}")
# gen = np.random.default_rng(20)
# con_azar = [area]
# for k in range(1, 6):
#     con_azar = con_azar + [gen.standard_normal(____)]
#     print(f"con {k} al azar: {____:.6f}")
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
area           R^2: 0.5944
calidad        R^2: 0.6493
area, calidad  R^2: 0.7680
con 1 al azar: 0.594469
con 2 al azar: 0.594555
con 3 al azar: 0.594886
con 4 al azar: 0.594970
con 5 al azar: 0.595112
~~~

Una solución:

~~~python
for nombre, columnas in [("area", [area]), ("calidad", [calidad]), ("area, calidad", [area, calidad])]:
    print(f"{nombre:14} R^2: {ajuste(columnas)[1]:.4f}")
gen = np.random.default_rng(20)
con_azar = [area]
for k in range(1, 6):
    con_azar = con_azar + [gen.standard_normal(n)]
    print(f"con {k} al azar: {ajuste(con_azar)[1]:.6f}")
~~~

**(a)** $0.5944$, $0.6493$ y $0.7680$. La suma de los dos primeros pasa de 1, y el último es mucho menos. Las dos
columnas comparten parte de lo que dan: la calidad sola explica más que el área sola, pero junto al área añade unos
$0.17$, no $0.6493$.

**(b)** $0.594469$, $0.594555$, $0.594886$, $0.594970$ y $0.595112$: sube cada vez, con columnas que no tienen que ver con el
precio.
</details>
<!-- #endregion -->

## Tu turno

### Ejercicio 1: ¿los dormitorios bajan el precio?

Un titular dice: "según los datos de Ames, cada dormitorio le quita unos 23600 dólares al precio de una casa".

**(a)** ¿De qué pesos del Paso 3 sale ese número? ¿Qué da el peso de los dormitorios sin el área?

**(b)** Toma las casas de 1400 a 1600 pies cuadrados de área, las dos incluidas. ¿Cuántas son? Agrúpalas por número de
dormitorios y da, para cada grupo, cuántas casas tiene y su precio medio. Los grupos de 2, 3 y 4 dormitorios son los grandes.

**(c)** Veredicto: ¿qué dice el número, y qué le añade el titular?

**Pista:** `(area >= 1400) & (area <= 1600)` es un vector de verdaderos y falsos. En esas casas hay de 0 a 5
dormitorios.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
solo dormitorios: [97105.5 28068. ]   con el area: [ 50619.6    132.1 -23631.8]
casas de 1400 a 1600: 318
0 dormitorios:   1 casas, precio medio 260000
1 dormitorios:   3 casas, precio medio 261667
2 dormitorios:  31 casas, precio medio 202919
3 dormitorios: 251 casas, precio medio 177496
4 dormitorios:  30 casas, precio medio 142251
5 dormitorios:   2 casas, precio medio 150000
~~~

Una solución:

~~~python
print("solo dormitorios:", ajuste([dormitorios])[0].round(1),
      "  con el area:", ajuste([area, dormitorios])[0].round(1))
entre = (area >= 1400) & (area <= 1600)
print("casas de 1400 a 1600:", entre.sum())
for d in range(6):
    grupo = entre & (dormitorios == d)
    print(f"{d:.0f} dormitorios: {grupo.sum():3} casas, precio medio {precio[grupo].mean():.0f}")
~~~

**(a)** Sale del peso de los dormitorios en el modelo con el área, $-23631.8$ dólares. Sin el área, el peso de los
dormitorios es positivo, $28068.0$.

**(b)** Son 318 casas. Con 2 dormitorios hay 31, de precio medio 202919 dólares; con 3, 251, de 177496; con 4, 30, de
142251. Los otros grupos son pequeños: 1 casa con 0 dormitorios, 3 con 1 y 2 con 5. En los tres grupos grandes, el precio
medio baja con cada dormitorio más.

**(c)** El número compara casas, no cambia una casa: entre casas de la misma área, las que tienen más dormitorios tienen
precios más bajos, como muestra (b) con casas de área parecida. Eso es lo que dice el peso. El titular añade que quitarle o
ponerle un dormitorio a una casa cambia su precio. Eso habla de cambiar una casa, y el ajuste solo compara las casas que hay
en la tabla.
</details>
<!-- #endregion -->

### Ejercicio 2: la masa de los pingüinos

Los 342 pingüinos de la Preparación. Su matriz de diseño se arma con `np.ones(len(masa))`: `uno` tiene la longitud de las
casas. `ajuste(columnas, y=masa)` arma la suya.

**(a)** La recta de mínimos cuadrados de la masa sobre la aleta: sus pesos y su residuo típico. Compara ese residuo típico con
el de la recta que propusimos a ojo en la lección 5, $-5780 + 50a$, y da también la media de los residuos de esa recta.

**(b)** Con la aleta, el largo y la profundidad del pico: los pesos, $R^2$ (y el de la aleta sola) y el residuo típico. Ese
residuo típico es la distancia típica de la masa a lo que generan $\mathbf{1}$ y las tres medidas, 391.1 g en la lección 19:
¿por qué?

**(c)** La predicción para un pingüino de aleta 200 mm, pico de 45 mm de largo y 17 mm de profundidad.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
pesos: -5780.83, 49.69
residuo tipico, recta de L05: 398.3 g   media de sus residuos: -64.0 g
residuo tipico, la recta: 393.1 g
pesos: -6424.76, 50.27, 4.16, 20.05
R^2, aleta: 0.7590   R^2, las tres: 0.7615
residuo tipico, las tres: 391.1 g
prediccion: 4157 g
~~~

Una solución:

~~~python
Xp = np.column_stack([np.ones(len(masa)), aleta])
wp = minimos_cuadrados(Xp, masa)
res_p = masa - Xp @ wp
res_5 = masa - (-5780 + 50 * aleta)
print("pesos:", ", ".join(f"{p:.2f}" for p in wp))
print(f"residuo tipico, recta de L05: {np.sqrt(res_5 @ res_5 / len(masa)):.1f} g",
      f"  media de sus residuos: {res_5.mean():.1f} g")
print(f"residuo tipico, la recta: {np.sqrt(res_p @ res_p / len(masa)):.1f} g")
Xp3 = np.column_stack([np.ones(len(masa)), aleta, largo, profundidad])
wp3 = minimos_cuadrados(Xp3, masa)
res_p3 = masa - Xp3 @ wp3
print("pesos:", ", ".join(f"{p:.2f}" for p in wp3))
print(f"R^2, aleta: {ajuste([aleta], y=masa)[1]:.4f}",
      f"  R^2, las tres: {ajuste([aleta, largo, profundidad], y=masa)[1]:.4f}")
print(f"residuo tipico, las tres: {np.sqrt(res_p3 @ res_p3 / len(masa)):.1f} g")
print(f"prediccion: {np.array([1, 200, 45, 17]) @ wp3:.0f} g")
~~~

**(a)** La recta es $-5780.83 + 49.69a$, con la masa en gramos y la aleta en milímetros: muy cerca de la de la lección 5.
Su residuo típico es $393.1$ g, y el de la recta de la lección 5, $398.3$ g. La de mínimos cuadrados queda más cerca, como
debe: ninguna recta tiene un residuo típico menor. Los residuos de la recta de la lección 5 tienen media $-64.0$ g, no 0, así
que esa recta no es la de mínimos cuadrados: con $\mathbf{1}$ en $X$, los residuos de mínimos cuadrados suman 0.

**(b)** Los pesos son $-6424.76$ g, $50.27$ g por mm de aleta, $4.16$ g por mm de largo y $20.05$ g por mm de profundidad,
cada uno con las otras dos medidas fijas. $R^2$ pasa de $0.7590$ con la aleta sola a $0.7615$ con las tres. El residuo típico es
$391.1$ g, el número de la lección 19, porque es la misma cuenta: el residuo es la masa menos su proyección sobre el
subespacio que generan $\mathbf{1}$, la aleta, el largo y la profundidad, y su longitud entre $\sqrt{342}$ es la distancia típica
de la masa a ese subespacio.

**(c)** Unos 4157 g.
</details>
<!-- #endregion -->

### Ejercicio 3: un peso que no significa nada

Sea $X_5 = [\,\mathbf{1}\ \ \text{área}\ \ \text{primer piso}\ \ \text{segundo piso}\ \ \text{baja calidad}\,]$, con las columnas
`1st_flr_sf`, `2nd_flr_sf` y `low_qual_fin_sf` (el área del primer piso, la del segundo y el área terminada de baja calidad,
en pies cuadrados). Alguien afirma: "`lstsq` le da al área un peso de 49 dólares por pie cuadrado".

**(a)** El rango de $X_5$, con `np.linalg.matrix_rank`, y los pesos que da `lstsq`.

**(b)** Un vector de $\operatorname{Nul} X_5$, y por qué lo es.

**(c)** Otra solución por mínimos cuadrados, con peso 0 para el área. Compara las predicciones de las dos y su $R^2$.

**(d)** Veredicto sobre la afirmación.

**Pista:** $X_5$ tiene cinco columnas y una sola dependencia entre ellas. Si $\hat{\mathbf{w}}$ es una solución por mínimos
cuadrados y $X_5\mathbf{v} = \mathbf{0}$, también lo es $\hat{\mathbf{w}} + s\mathbf{v}$. `minimos_cuadrados` no sirve aquí: calcula
$R^2$ a mano.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado y solución</summary>

~~~text
rango: 4
lstsq: [-27709.08     49.09    104.59     41.01    -96.51]
norma de X5 v: 0.0
otra:  [-27709.08      0.      153.68     90.11    -47.42]
norma de la diferencia de las predicciones, menor que 1e-6: True
R^2: 0.6791 0.6791
~~~

Una solución:

~~~python
primer = casas["1st_flr_sf"].to_numpy(dtype=float)
segundo = casas["2nd_flr_sf"].to_numpy(dtype=float)
baja = casas["low_qual_fin_sf"].to_numpy(dtype=float)
X5 = np.column_stack([uno, area, primer, segundo, baja])
print("rango:", np.linalg.matrix_rank(X5))
pesos_l = np.linalg.lstsq(X5, precio, rcond=None)[0]
print("lstsq:", np.round(pesos_l, 2) + 0.0)
v = np.array([0, 1, -1, -1, -1])
print("norma de X5 v:", np.linalg.norm(X5 @ v))
pesos_o = pesos_l - pesos_l[1] * v
print("otra: ", np.round(pesos_o, 2) + 0.0)
print("norma de la diferencia de las predicciones, menor que 1e-6:",
      np.linalg.norm(X5 @ pesos_l - X5 @ pesos_o) < 1e-6)
yc5 = precio - precio.mean()
res_l = precio - X5 @ pesos_l
res_o = precio - X5 @ pesos_o
print("R^2:", (1 - (res_l @ res_l) / (yc5 @ yc5)).round(4), (1 - (res_o @ res_o) / (yc5 @ yc5)).round(4))
~~~

**(a)** El rango es 4, no 5: las columnas son dependientes. `lstsq` da los pesos $-27709.08$, $49.09$, $104.59$, $41.01$ y
$-96.51$: es cierto que al área le toca 49.09.

**(b)** $\mathbf{v} = (0, 1, -1, -1, -1)$: en cada fila, el área es la suma del primer piso, el segundo y el área de baja calidad,
así que $X_5\mathbf{v} = \text{área} - \text{primer piso} - \text{segundo piso} - \text{baja calidad} = \mathbf{0}$.

**(c)** Restando $49.09\,\mathbf{v}$ sale $(-27709.08, 0, 153.68, 90.11, -47.42)$. Las predicciones son las mismas, salvo el
redondeo, y $R^2 = 0.6791$ en las dos.

**(d)** La afirmación es falsa como lectura del área. `lstsq` da 49.09, pero $\hat{\mathbf{w}} + s\mathbf{v}$ es otra solución por
mínimos cuadrados para cada $s$, y el peso del área, $49.09 + s$, puede ser cualquier número. Leerlo "con las demás columnas
fijas" tampoco sirve: con los tres pisos fijos, el área no puede cambiar. Solo las predicciones están determinadas.
</details>
<!-- #endregion -->

## Resumen

- `minimos_cuadrados(A, b)` resuelve las ecuaciones normales $A^TA\mathbf{x} = A^T\mathbf{b}$. Con columnas independientes da la
  única solución por mínimos cuadrados, la misma que $R\mathbf{x} = Q^T\mathbf{b}$ y `np.linalg.lstsq(A, b, rcond=None)[0]`. Con
  columnas dependientes, `np.linalg.solve` puede detenerse, y `lstsq` da una de infinitas soluciones, todas con las mismas
  predicciones.
- El residuo de mínimos cuadrados es ortogonal a cada columna: $A^T\mathbf{r} = \mathbf{0}$. Con $\mathbf{1}$ en $X$, los residuos
  suman 0.
- Con $\mathbf{1}$ en $X$, $R^2 = 1 - \|\mathbf{r}\|^2/\|\mathbf{y}_c\|^2$ es la fracción de $\|\mathbf{y}_c\|^2$ que queda en las
  predicciones. Al añadir una columna, $R^2$ no baja, aunque la columna sea ruido.
- Un peso se lee con las demás columnas fijas, en las unidades de su columna y de $\mathbf{y}$, y cambia cuando cambian las
  otras columnas: el de los dormitorios pasó de $28068.0$ a $-23631.8$ dólares al entrar el área. Con el área y su cuadrado,
  lo que se lee es la derivada; con columnas dependientes, un peso solo no significa nada.
- Un peso compara casas, no dice qué pasa si se cambia una.
- La próxima lección mira el punto flotante: qué pasa con las ecuaciones normales, con QR y con `lstsq` cuando las columnas
  son casi dependientes.
