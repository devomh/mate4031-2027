---
title: "Lab: Centrado, estandarización, covarianza y correlación"
unit: "I"
lesson: 4
type: lab
tags: [centrado, estandarizacion, covarianza, correlacion, numpy, pinguinos]
difficulty: introductory
duration: "60 mins"
---

# Lab: Centrado, estandarización, covarianza y correlación

**Meta:** centrar y estandarizar la matriz de datos con NumPy, calcular covarianzas y
correlaciones como productos punto de columnas centradas, y comprobar que, después de
estandarizar, el vecino más cercano ya no depende de las unidades. Acompaña a la página de
conceptos [Centrado, estandarización, covarianza y correlación](l04_concept_centrado_covarianza.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u01_vectores/l04_lab_centrado_covarianza.ipynb)

## Preparación

Este laboratorio no instala nada: Colab ya trae NumPy, pandas y Matplotlib. La celda de preparación importa
las bibliotecas, fija la semilla y carga los datos: los pingüinos de Palmer (licencia CC0), la
misma copia de la L01. Ejecútala cada vez que abras el laboratorio.

```python
# Preparacion: bibliotecas, semilla y datos. Seguro de ejecutar de nuevo.
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(4031)

# Los pinguinos de Palmer (Gorman, Williams y Fraser, 2014; CC0), copia del curso.
RUTA = Path("data/penguins.csv")
URL = "https://raw.githubusercontent.com/devomh/mate4031-2027/main/u01_vectores/data/penguins.csv"
pinguinos = pd.read_csv(RUTA if RUTA.exists() else URL)

# Las cuatro medidas; se descartan los 2 pinguinos que no tienen medidas.
VARIABLES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
completos = pinguinos.dropna(subset=VARIABLES).reset_index(drop=True)
X = completos[VARIABLES].to_numpy()
especie = completos["species"].to_numpy()
n = len(X)

print("matriz X:", X.shape)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
matriz X: (342, 4)
~~~
</details>

Como en la L02, `X` es la matriz de datos: 342 pingüinos por 4 variables, el largo y la
profundidad del pico (mm), el largo de la aleta (mm) y la masa (g).
<!-- #endregion -->

## Paso 1: centrar la matriz de datos

`X.mean(axis=0)` es el vector media de la L01: la media de cada columna. `X - media` le resta
ese vector a **cada fila**, por difusión, como `X - X[0]` en la L02. Cada columna de `Xc` queda
centrada (*centered*): sus componentes suman 0.

```python
media = X.mean(axis=0)
Xc = X - media                                   # cada columna, centrada
print("media:", np.round(media, 2))
print("las columnas centradas suman 0:", np.allclose(Xc.sum(axis=0), 0))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
media: [  43.92   17.15  200.92 4201.75]
las columnas centradas suman 0: True
~~~
</details>

`np.allclose` compara dentro de una tolerancia: la suma da $0$ salvo por el redondeo de la
computadora, del orden de $10^{-12}$.
<!-- #endregion -->

La desviación estándar (*standard deviation*) de una columna es la norma de la columna centrada
entre $\sqrt{n - 1}$. Con `axis=0`, `np.linalg.norm` calcula la norma de **cada columna**, como
con `axis=1` calculaba la de cada fila. NumPy tiene la desviación estándar ya hecha, con un
detalle: por omisión divide entre $n$, no entre $n - 1$. El argumento `ddof=1` le dice que divida
entre $n - 1$.

```python
s = np.linalg.norm(Xc, axis=0) / np.sqrt(n - 1)  # la desviacion estandar de cada columna
print("desde la norma:       ", np.round(s, 2))
print("X.std(axis=0, ddof=1):", np.round(X.std(axis=0, ddof=1), 2))
print("X.std(axis=0):        ", np.round(X.std(axis=0), 2))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
desde la norma:        [  5.46   1.97  14.06 801.95]
X.std(axis=0, ddof=1): [  5.46   1.97  14.06 801.95]
X.std(axis=0):         [  5.45   1.97  14.04 800.78]
~~~
</details>

Las dos primeras líneas coinciden. La tercera divide entre $n = 342$ en lugar de $341$: la
diferencia es pequeña con tantos pingüinos (14.04 contra 14.06 en la aleta), pero en el ejemplo de la
heladería de la página de conceptos, con $n = 4$, sería grande. En este curso la desviación estándar divide
entre $n - 1$, como pandas y `np.cov`.
<!-- #endregion -->

## Paso 2: covarianza y correlación de la aleta y la masa

La covarianza (*covariance*) es el producto punto de las columnas centradas entre $n - 1$, y la
correlación (*correlation*) es el coseno del ángulo entre ellas. `np.corrcoef(a, b)` devuelve
una tabla de $2 \times 2$ con las correlaciones de `a` y `b` consigo mismas y entre sí; la
correlación entre las dos está en la posición `[0, 1]`.

```python
aleta_c, masa_c = Xc[:, 2], Xc[:, 3]
cov = aleta_c @ masa_c / (n - 1)
r = aleta_c @ masa_c / (np.linalg.norm(aleta_c) * np.linalg.norm(masa_c))
print("covarianza (mm*g):", round(cov, 2))
print("correlacion:", round(r, 4))
print("np.corrcoef:", round(np.corrcoef(X[:, 2], X[:, 3])[0, 1], 4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
covarianza (mm*g): 9824.42
correlacion: 0.8712
np.corrcoef: 0.8712
~~~
</details>

La correlación es positiva y cercana a 1: los pingüinos con la aleta más larga tienden a pesar
más. La covarianza también es positiva, pero su tamaño, 9824.42, viene en milímetros multiplicados
por gramos y no dice por sí solo si la relación es fuerte.
<!-- #endregion -->

Ahora la misma pregunta con la masa en kilogramos. Centrar y después cambiar de unidades da lo
mismo que cambiar de unidades y después centrar, así que basta multiplicar `masa_c` por
$0.001$. Completa las dos líneas marcadas, quita los `#` y ejecuta.

```python
masa_kg_c = masa_c * 0.001                      # la masa centrada, en kilogramos
# cov_kg = ____                                 # <- completa: la covarianza en mm*kg
# r_kg = ____                                   # <- completa: la correlacion en kg
# print("covarianza (mm*kg):", round(cov_kg, 4))
# print("correlacion:", round(r_kg, 4))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
covarianza (mm*kg): 9.8244
correlacion: 0.8712
~~~
</details>

La covarianza se dividió entre 1000, como la masa. La correlación no cambió: el factor $0.001$
aparece arriba y abajo de la fracción y se cancela. La correlación no tiene unidades.
<!-- #endregion -->

## Paso 3: estandarizar y el vecino más cercano

Estandarizar (*standardize*) es dividir cada columna centrada entre su desviación estándar: `Xc / s`
divide cada fila entre el vector `s`, otra vez por difusión. Cada columna de `Z` queda con media
0 y norma al cuadrado $n - 1 = 341$.

```python
Z = Xc / s                                       # cada columna, entre su desviacion estandar
print("las columnas de Z tienen media 0:", np.allclose(Z.mean(axis=0), 0))
print("norma al cuadrado de cada columna:", np.round((Z ** 2).sum(axis=0), 6))

d = np.linalg.norm(Z - Z[0], axis=1)             # la distancia de cada pinguino al primero
vecino = np.argsort(d)[1]                        # [0] es el mismo pinguino, a distancia 0
print("vecino estandarizado:", vecino, X[vecino], especie[vecino])
print("distancia:", round(d[vecino], 3))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
las columnas de Z tienen media 0: True
norma al cuadrado de cada columna: [341. 341. 341. 341.]
vecino estandarizado: 144 [  39.    18.7  185.  3650. ] Adelie
distancia: 0.311
~~~
</details>

En la L02, sin estandarizar, el vecino del pingüino 0 era el 148 en gramos y el 5 en
kilogramos. Estandarizado es el 144, un Adelie que no tiene ni la misma masa ni la misma aleta,
pero se parece en las cuatro medidas a la vez.
<!-- #endregion -->

¿Y en kilogramos? La función `estandarizar` repite el Paso 1 y este paso para cualquier matriz,
y `vecinos` es la de la L02: el vecino más cercano de cada pingüino. Completa la línea marcada,
quita los `#` y ejecuta.

```python
def estandarizar(M):
    return (M - M.mean(axis=0)) / M.std(axis=0, ddof=1)


def vecinos(M):
    resultado = []
    for i in range(len(M)):
        d = np.linalg.norm(M - M[i], axis=1)
        d[i] = np.inf                            # nadie es su propio vecino
        resultado.append(d.argmin())
    return np.array(resultado)


X_kg = X.copy()
X_kg[:, 3] = X[:, 3] * 0.001                     # la masa, de gramos a kilogramos

# v_z = vecinos(estandarizar(X))
# v_z_kg = ____                    # <- completa: los vecinos estandarizados, con la masa en kg
# print("estandarizados, vecinos que cambian:", (v_z != v_z_kg).sum(), "de", n)
# print("sin estandarizar, vecinos que cambian:", (vecinos(X) != vecinos(X_kg)).sum(), "de", n)
# print("misma especie, estandarizados:", round((especie[v_z] == especie).mean(), 3))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
estandarizados, vecinos que cambian: 0 de 342
sin estandarizar, vecinos que cambian: 323 de 342
misma especie, estandarizados: 0.982
~~~
</details>

Estandarizados, ningún vecino cambia: dividir la masa entre 1000 también divide su desviación
estándar entre 1000, y `Z` queda igual. Sin estandarizar cambian 323 de 342, como en la L02. Y el
98.2% de los pingüinos tiene un vecino estandarizado de su especie (en la L02: 87.1% en gramos,
96.5% en kilogramos).
<!-- #endregion -->

## Paso 4: el pico, todos juntos y por especie

La función `correlacion` centra dos columnas y calcula el coseno entre ellas. Con una máscara de
verdadero y falso, como en la L01, se calcula para cada especie por separado.

```python
largo, prof = X[:, 0], X[:, 1]


def correlacion(a, b):
    ac, bc = a - a.mean(), b - b.mean()
    return ac @ bc / (np.linalg.norm(ac) * np.linalg.norm(bc))


print("todos juntos:", round(correlacion(largo, prof), 3))
for nombre in ["Adelie", "Chinstrap", "Gentoo"]:
    k = especie == nombre
    print(nombre + ":", round(correlacion(largo[k], prof[k]), 3))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
todos juntos: -0.235
Adelie: 0.391
Chinstrap: 0.654
Gentoo: 0.643
~~~
</details>
<!-- #endregion -->

```python
fig, ax = plt.subplots(figsize=(7, 5))
for nombre, color in [("Adelie", "tab:blue"), ("Chinstrap", "tab:orange"),
                      ("Gentoo", "tab:green")]:
    k = especie == nombre
    ax.scatter(largo[k], prof[k], s=14, alpha=0.6, color=color, label=nombre)
ax.set_xlabel("largo del pico (mm)")
ax.set_ylabel("profundidad del pico (mm)")
ax.legend(fontsize=9, loc="lower right")
plt.show()
```

**Cómo leer la figura.** Dentro de cada especie, los puntos suben hacia la derecha: un pico más
largo va con un pico más profundo, y las tres correlaciones son positivas. Pero las especies
están en lugares distintos: los Gentoo tienen picos largos y poco profundos, abajo a la derecha;
los Adelie, cortos y profundos, arriba a la izquierda. Al juntar las tres nubes, la tendencia
entre especies gana y la correlación de todos juntos sale negativa, $-0.235$. Es la paradoja de
Simpson (*Simpson's paradox*).

## Tu turno

### Ejercicio 1: todas las parejas

Calcula la correlación de cada pareja de las cuatro medidas con `np.corrcoef` (seis parejas), y
comprueba una de ellas con la función `correlacion` del Paso 4. ¿Cuál pareja tiene la correlación más fuerte? ¿Cuál medida tiene correlación negativa
con las otras tres?

```python
# TODO: tu codigo aqui (dos ciclos for sobre las columnas; range(i + 1, 4) da cada pareja una vez)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
bill_length_mm bill_depth_mm -0.235
bill_length_mm flipper_length_mm 0.656
bill_length_mm body_mass_g 0.595
bill_depth_mm flipper_length_mm -0.584
bill_depth_mm body_mass_g -0.472
flipper_length_mm body_mass_g 0.871
~~~

Una solución:

~~~python
for i in range(4):
    for j in range(i + 1, 4):
        print(VARIABLES[i], VARIABLES[j], round(np.corrcoef(X[:, i], X[:, j])[0, 1], 3))
~~~

`round(correlacion(X[:, 2], X[:, 3]), 3)` da el mismo $0.871$ que la última línea.

La más fuerte es la aleta con la masa, $0.871$. La profundidad del pico tiene correlación
negativa con las otras tres, por el mismo motivo que en el Paso 4: los Gentoo, los más grandes,
tienen el pico menos profundo.
</details>
<!-- #endregion -->

### Ejercicio 2: ¿los picos largos son más profundos?

Un biólogo pregunta: "en un pingüino, ¿un pico más largo va con un pico más profundo?". ¿Cuál de
las correlaciones del Paso 4 responde su pregunta, la de todos juntos o las de cada especie?
Contesta en dos oraciones.

<!-- #region -->
<details><summary>Una respuesta posible</summary>

Las de cada especie: la pregunta compara pingüinos parecidos entre sí, y dentro de cada especie
la respuesta es sí ($0.391$, $0.654$ y $0.643$). La de todos juntos, $-0.235$, mezcla la
diferencia entre especies con la relación dentro de ellas, y responde otra pregunta: si entre
todos los pingüinos de la muestra los de pico largo tienden a tenerlo menos profundo, porque muchos
son Gentoo.
</details>
<!-- #endregion -->

### Ejercicio 3: una relación que la correlación no ve

Con `x = np.array([-2, -1, 0, 1, 2])` y `y = x ** 2`, calcula `correlacion(x, y)`. ¿Quiere decir
el resultado que `y` no depende de `x`?

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
0.0
~~~

La correlación es exactamente 0, y sin embargo `y` es una función de `x`: conociendo `x` se
conoce `y`. La correlación mide solo la parte **lineal** de una relación. Aquí la relación es
una parábola: a la izquierda `y` baja cuando `x` sube y a la derecha sube, y las dos mitades se
cancelan en el producto punto.
</details>
<!-- #endregion -->

## Resumen

- `X - X.mean(axis=0)` centra cada columna; las columnas centradas suman 0.
- La desviación estándar es `np.linalg.norm(Xc, axis=0) / np.sqrt(n - 1)`, igual a
  `X.std(axis=0, ddof=1)`; sin `ddof=1`, NumPy divide entre $n$.
- La covarianza es `a_c @ b_c / (n - 1)`, y la correlación,
  `a_c @ b_c / (np.linalg.norm(a_c) * np.linalg.norm(b_c))`; `np.corrcoef(a, b)[0, 1]` la da ya
  hecha. Un cambio de unidades cambia la covarianza, no la correlación.
- `Xc / s` estandariza `X`: con las variables estandarizadas, el vecino más cercano fue el mismo
  en gramos y en kilogramos para los 342 pingüinos.
- Una correlación de grupos mezclados puede tener otro signo que dentro de cada grupo (el pico:
  $-0.235$ juntos, positiva en cada especie), y una correlación 0 no quiere decir "sin
  relación".
- Próxima unidad (II): matrices y sistemas de ecuaciones; el producto de una matriz por un
  vector, `X @ w`, es una combinación de las columnas de `X`.
