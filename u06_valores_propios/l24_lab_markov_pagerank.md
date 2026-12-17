---
title: "Lab: Cadenas de Markov, PageRank y el método de la potencia"
unit: "VI"
lesson: 24
type: lab
tags: [cadenas de Markov, matriz estocástica, vector estacionario, método de la potencia, centralidad de vector propio, PageRank, NetworkX, club de karate]
difficulty: intermediate
duration: "60 mins"
---

# Lab: Cadenas de Markov, PageRank y el método de la potencia

**Meta:** seguir los estados de una cadena de Markov con `np.linalg.matrix_power` y hallar su vector estacionario con
`np.linalg.eig`; usar el método de la potencia (la función `potencia`) y ver cuándo se acerca y cuándo falla; y ordenar a los miembros del
club de karate por su grado, por su centralidad de vector propio y por su PageRank, comprobados contra NetworkX. Acompaña a
la página de conceptos [Cadenas de Markov, PageRank y el método de la potencia](l24_concept_markov_pagerank.qmd).

> **Cómo usar este laboratorio:** en el sitio del curso esta página es de solo lectura: muestra el código junto con lo que produjo. Para ejecutarlo, ábrelo en Google Colab y usa *Archivo, Guardar una copia en Drive* antes de trabajar. Ejecuta las celdas en orden, de arriba abajo.
>
> [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devomh/mate4031-2027/blob/main/u06_valores_propios/l24_lab_markov_pagerank.ipynb)

## Preparación

Colab ya tiene todo lo que usa este laboratorio: no hay nada que instalar.

El club de karate es el de la lección 5, el grafo que trae NetworkX, aquí sin pesos: la matriz de adyacencia $A$ tiene un
1 donde dos miembros son amigos y un 0 donde no lo son. Los miembros se numeran desde 0, como en NetworkX.

El número de iteraciones del método de la potencia, las últimas cifras de algunos resultados y el orden en que
`np.linalg.eig` devuelve los valores propios pueden salir distintos en Colab. Por eso cada lectura habla de lo que dio esta
corrida.

```python
import numpy as np
import networkx as nx

G = nx.karate_club_graph()                        # el club de karate (L05)
A = nx.to_numpy_array(G, weight=None)             # 1 si son amigos, 0 si no (L05)
n = len(A)
grados = A @ np.ones(n)                           # el grado de cada miembro (L05)
print("miembros:", n, "  amistades:", G.number_of_edges(), "  suma de los grados:", grados.sum())
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
miembros: 34   amistades: 78   suma de los grados: 156.0
~~~
</details>

El club tiene 34 miembros y 78 amistades. La suma de los grados es $156 = 2 \cdot 78$: cada amistad cuenta en el grado de
los dos amigos. Ese 156 vuelve en el Paso 3.
<!-- #endregion -->

## Paso 1: cadenas de Markov

Un servicio de música tiene dos planes: el estado 0 es el plan gratis y el estado 1 el plan de pago (los números son
inventados). La matriz estocástica $M$ dice cómo se pasa de un estado al siguiente; la columna $j$: desde el estado $j$.
De quienes están en el plan gratis, 0.8 siguen en él y 0.2 pasan al de pago; de quienes pagan, 0.4 vuelven al gratis y
0.6 siguen pagando. Cada columna suma 1.

La celda sigue a un usuario nuevo, $\mathbf{x}_0 = (1, 0)$, con $\mathbf{x}_k = M^k\mathbf{x}_0$ para varios $k$. Después
busca el vector estacionario con la receta de `np.linalg.eig`: el vector propio del valor propio 1 (el más cercano a 1,
porque en punto flotante quizá no sea exactamente 1), dividido entre la suma de sus entradas para que sea un vector de
probabilidad.

```python
M = np.array([[0.8, 0.4],
              [0.2, 0.6]])                        # columnas: desde gratis, desde pago
x0 = np.array([1.0, 0.0])                         # un usuario nuevo, en el plan gratis
for k in [1, 2, 3, 10, 30]:
    print("k =", k, "  x_k =", (np.linalg.matrix_power(M, k) @ x0).round(4))
valores, V = np.linalg.eig(M)
j = np.argmin(np.abs(valores - 1))                # el valor propio 1
q = V[:, j] / V[:, j].sum()                       # que sus entradas sumen 1
print("valores propios:", valores.round(4), "  q =", q.round(4), "  M q == q:", np.allclose(M @ q, q))
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
k = 1   x_k = [0.8 0.2]
k = 2   x_k = [0.72 0.28]
k = 3   x_k = [0.688 0.312]
k = 10   x_k = [0.6667 0.3333]
k = 30   x_k = [0.6667 0.3333]
valores propios: [1.  0.4]   q = [0.6667 0.3333]   M q == q: True
~~~
</details>

Los estados $\mathbf{x}_1 = (0.8, 0.2)$, $\mathbf{x}_2 = (0.72, 0.28)$ y $\mathbf{x}_3 = (0.688, 0.312)$ se acercan a un
vector fijo: en $k = 10$, con cuatro decimales, ya es $(0.6667, 0.3333)$, y $k = 30$ da lo mismo. Ese vector es
$\mathbf{q} = (2/3, 1/3)$, el que devuelve la receta, y $M\mathbf{q} = \mathbf{q}$. Los valores propios de $M$ son 1 y
0.4: en cada paso la diferencia $\mathbf{x}_k - \mathbf{q}$ se multiplica por 0.4. A la larga, un usuario que empezó en el
plan gratis está en él con probabilidad $2/3$.
<!-- #endregion -->

**Tu parte.**

- **(a)** `M_per` es la cadena que alterna de la
  [sección 1 de la página de conceptos](l24_concept_markov_pagerank.qmd): cambia de estado en cada paso. Aplica la receta a `M_per` y a la identidad `np.eye(2)`:
  sus valores propios y el $\mathbf{q}$ que devuelve. Calcula `np.linalg.matrix_power(M_per, k) @ [1, 0]`, y lo mismo con
  la identidad, para $k = 1, \ldots, 4$. ¿Qué dice cada una sobre el largo plazo?
- **(b)** `M3` es una cadena de tres estados. ¿Es regular? Basta ver si $M_3^2$ tiene todas sus entradas positivas. Halla
  su $\mathbf{q}$ con la receta y compáralo con `np.linalg.matrix_power(M3, 30) @ [1, 0, 0]`.

```python
# Completa cada linea marcada con ____ y quitale el # para ejecutarla.
M_per = np.array([[0, 1],
                  [1, 0]])                        # la columna j: desde el estado j
# (a)
# for nombre, cadena in [("M_per", M_per), ("identidad", np.eye(2))]:
#     valores_a, V_a = ____
#     j_a = np.argmin(np.abs(valores_a - 1))
#     q_a = ____
#     print(nombre.ljust(10), "valores propios:", valores_a.round(4), "  q =", q_a.round(4))
#     for k in [1, 2, 3, 4]:
#         print("   k =", k, "  x_k =", ____ @ [1, 0])
M3 = np.array([[0, 0.2, 0.2],
               [0.2, 0.6, 0.2],
               [0.8, 0.2, 0.6]])                  # la columna j: desde el estado j
# (b)
# print("M3^2 con todas sus entradas positivas:", ____)
# valores3, V3 = np.linalg.eig(M3)
# j3 = np.argmin(np.abs(valores3 - 1))
# q3 = ____
# print("valores propios:", valores3.round(4), "  q =", q3.round(4))
# print("k = 30  x_k =", (____ @ [1, 0, 0]).round(4))
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
for nombre, cadena in [("M_per", M_per), ("identidad", np.eye(2))]:
    valores_a, V_a = np.linalg.eig(cadena)
    j_a = np.argmin(np.abs(valores_a - 1))
    q_a = V_a[:, j_a] / V_a[:, j_a].sum()
    print(nombre.ljust(10), "valores propios:", valores_a.round(4), "  q =", q_a.round(4))
    for k in [1, 2, 3, 4]:
        print("   k =", k, "  x_k =", np.linalg.matrix_power(cadena, k) @ [1, 0])
print("M3^2 con todas sus entradas positivas:", (np.linalg.matrix_power(M3, 2) > 0).all())
valores3, V3 = np.linalg.eig(M3)
j3 = np.argmin(np.abs(valores3 - 1))
q3 = V3[:, j3] / V3[:, j3].sum()
print("valores propios:", valores3.round(4), "  q =", q3.round(4))
print("k = 30  x_k =", (np.linalg.matrix_power(M3, 30) @ [1, 0, 0]).round(4))
~~~

~~~text
M_per      valores propios: [ 1. -1.]   q = [0.5 0.5]
   k = 1   x_k = [0 1]
   k = 2   x_k = [1 0]
   k = 3   x_k = [0 1]
   k = 4   x_k = [1 0]
identidad  valores propios: [1. 1.]   q = [1. 0.]
   k = 1   x_k = [1. 0.]
   k = 2   x_k = [1. 0.]
   k = 3   x_k = [1. 0.]
   k = 4   x_k = [1. 0.]
M3^2 con todas sus entradas positivas: True
valores propios: [-0.2  1.   0.4]   q = [0.1667 0.3333 0.5   ]
k = 30  x_k = [0.1667 0.3333 0.5   ]
~~~
</details>

**(a)** `M_per` tiene los valores propios 1 y $-1$, y la receta da $\mathbf{q} = (0.5, 0.5)$, su único vector
estacionario. Pero desde $(1, 0)$ los estados se alternan, $(0, 1), (1, 0), (0, 1), \ldots$, y nunca se acercan a
$\mathbf{q}$: como $M_{per}^2 = I$, sus potencias son $M_{per}$ e $I$, una y otra vez, y todas tienen ceros, así que la
cadena no es regular. La identidad tiene el valor propio 1 dos veces, y la receta devuelve $(1, 0)$, pero para $I$ todo
vector de probabilidad es estacionario: la receta da uno de infinitos. Los estados nunca se mueven: el largo plazo es el
estado inicial.

**(b)** $M_3$ tiene un 0 (la entrada $m_{00}$), pero $M_3^2$ tiene todas sus entradas positivas: la cadena es regular. La
receta da $\mathbf{q} = (1/6, 1/3, 1/2)$, y $M_3^{30}(1, 0, 0) = (0.1667, 0.3333, 0.5000)$ con cuatro decimales, el mismo
vector. Sus otros valores propios, $-0.2$ y $0.4$, tienen valor absoluto menor que 1, y sus términos ya no se ven en
$k = 30$.
<!-- #endregion -->

## Paso 2: el método de la potencia

La función `potencia` hace el método de la potencia como en la
[sección 2 de la página de conceptos](l24_concept_markov_pagerank.qmd). En cada iteración calcula $A\mathbf{x}_k$, toma
como $\mu_k$ su entrada de mayor valor absoluto, con su signo, y divide entre ella: así la entrada mayor del nuevo
$\mathbf{x}$ es 1. Se detiene cuando $\mathbf{x}$ cambia menos que `tol` en cada entrada, o después de `max_iter`
iteraciones, con un aviso. La celda la prueba con la matriz de la lección 23 (aquí `B`, porque `A` es el club), de valores
propios 5 y 2, desde $(1, 0)$ y desde $(1, -2)$, y con `M_per`.

```python
def potencia(A, x0, tol=1e-10, max_iter=1000):
    """Metodo de la potencia: devuelve mu, x y el numero de iteraciones."""
    x = np.asarray(x0, dtype=float)
    for k in range(1, max_iter + 1):
        y = A @ x
        mu = y[np.argmax(np.abs(y))]              # la entrada de mayor valor absoluto
        x_nuevo = y / mu
        if np.abs(x_nuevo - x).max() < tol:       # ya casi no cambia
            return mu, x_nuevo, k
        x = x_nuevo
    print("no se acerca en", max_iter, "iteraciones")
    return mu, x_nuevo, max_iter

B = np.array([[4, 1],
              [2, 3]])                            # la de la L23: valores propios 5 y 2
mu, x, k = potencia(B, [1, 0])
print("desde (1, 0):   mu =", mu.round(6), "  x =", x.round(6), "  iteraciones:", k)
mu, x, k = potencia(B, [1, -2])
print("desde (1, -2):  mu =", mu.round(6), "  x =", x.round(6), "  iteraciones:", k)
M_per = np.array([[0, 1],
                  [1, 0]])                        # valores propios 1 y -1
mu, x, k = potencia(M_per, [1, 0])
print("M_per:          mu =", mu, "  x =", x)
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
desde (1, 0):   mu = 5.0   x = [1. 1.]   iteraciones: 27
desde (1, -2):  mu = 2.0   x = [-0.5  1. ]   iteraciones: 2
no se acerca en 1000 iteraciones
M_per:          mu = 1.0   x = [1. 0.]
~~~
</details>

Desde $(1, 0)$, el método da $\mu = 5$, el valor propio dominante, y $\mathbf{x} = (1, 1)$, el vector propio
$\mathbf{v}_1$ de la lección 23 con su entrada mayor igual a 1, en 27 iteraciones en esta corrida; aquí
$|\lambda_2/\lambda_1| = 2/5 = 0.4$. Desde $(1, -2)$, que es $\mathbf{v}_2$, el vector propio del 2, el coeficiente $c_1$
es 0: el método nunca ve el 5, y en 2 iteraciones devuelve $\mu = 2$ y $\mathbf{x} = (-0.5, 1)$, un múltiplo de
$(1, -2)$. Con `M_per`, de valores propios 1 y $-1$, ninguno es dominante: $\mathbf{x}$ salta entre $(1, 0)$ y $(0, 1)$, y
la función se detiene a las 1000 iteraciones con su aviso. El $\mu = 1$ y el $\mathbf{x} = (1, 0)$ que devuelve son solo
la última iteración, no una respuesta.
<!-- #endregion -->

**Tu parte.** Una red de siete miembros, que ninguna página dibuja, con sus amistades en `aristas`.

- **(a)** Corre `potencia(A_red, np.ones(7))`: $\mu$, $\mathbf{x}$ y el número de iteraciones.
- **(b)** Divide $\mathbf{x}$ entre su norma y compáralo con `nx.eigenvector_centrality(red)` usando
  `np.allclose(..., atol=1e-5)`.
- **(c)** Calcula `np.linalg.matrix_power(A_red, k) @ np.ones(7)` para $k = 1, 2, 3$. El miembro 4 tiene más amigos que el
  3: ¿cuándo lo pasa el 3?

```python
# Completa cada linea marcada con ____ y quitale el # para ejecutarla.
aristas = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 4), (4, 5), (4, 6)]
red = nx.Graph(aristas)
A_red = nx.to_numpy_array(red, nodelist=range(7), weight=None)
# (a)
# mu_r, x_r, k_r = ____
# print("(a) mu =", mu_r.round(4), "  iteraciones:", k_r)
# print("    x =", x_r.round(4))
# (b)
# cent_r = nx.eigenvector_centrality(red)
# x_norma = ____
# print("(b) x con norma 1:", x_norma.round(4))
# print("    como NetworkX:", np.allclose(x_norma, [cent_r[i] for i in range(7)], atol=1e-5))
# (c)
# for k in [1, 2, 3]:
#     print("(c) k =", k, "  A^k 1 =", ____)
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
mu_r, x_r, k_r = potencia(A_red, np.ones(7))
print("(a) mu =", mu_r.round(4), "  iteraciones:", k_r)
print("    x =", x_r.round(4))
cent_r = nx.eigenvector_centrality(red)
x_norma = x_r / np.linalg.norm(x_r)
print("(b) x con norma 1:", x_norma.round(4))
print("    como NetworkX:", np.allclose(x_norma, [cent_r[i] for i in range(7)], atol=1e-5))
for k in [1, 2, 3]:
    print("(c) k =", k, "  A^k 1 =", np.linalg.matrix_power(A_red, k) @ np.ones(7))
~~~

~~~text
(a) mu = 2.6751   iteraciones: 77
    x = [1.     1.     0.9275 0.7476 0.4812 0.1799 0.1799]
(b) x con norma 1: [0.5188 0.5188 0.4812 0.3879 0.2496 0.0933 0.0933]
    como NetworkX: True
(c) k = 1   A^k 1 = [3. 3. 3. 2. 3. 1. 1.]
(c) k = 2   A^k 1 = [8. 8. 9. 6. 5. 3. 3.]
(c) k = 3   A^k 1 = [23. 23. 21. 16. 15.  5.  5.]
~~~
</details>

**(a)** $\lambda_1 = 2.6751$, y $\mathbf{x} = (1, 1, 0.9275, 0.7476, 0.4812, 0.1799, 0.1799)$, de los miembros 0 a 6, en
77 iteraciones en esta corrida.

**(b)** Con norma 1, $\mathbf{x}$ es $(0.5188, 0.5188, 0.4812, 0.3879, 0.2496, 0.0933, 0.0933)$, y coincide con la
centralidad de vector propio de NetworkX (`True`). El 0.4812 aparece en las dos listas, pero no es del mismo miembro: en
$\mathbf{x}$ es del miembro 4, y con norma 1 es del miembro 2.

**(c)** $A\mathbf{1} = (3, 3, 3, 2, 3, 1, 1)$ son los grados: el 4 tiene 3 amigos y el 3 tiene 2. $A^2\mathbf{1}$ suma
los grados de los amigos de cada miembro: los amigos del 3 son el 0 y el 1, con 3 cada uno, y los del 4 son el 2, el 5 y
el 6, con $3 + 1 + 1$. Así, en $k = 2$ el 3 pasa al 4, 6 contra 5, y sigue por encima en $k = 3$, 16 contra 15, y en
$\mathbf{x}$, 0.7476 contra 0.4812: en la centralidad de vector propio importa a quién conoces, no solo cuántos amigos
tienes.
<!-- #endregion -->

## Paso 3: el club de karate

Primero, la red pequeña y la web de la
[sección 3 de la página de conceptos](l24_concept_markov_pagerank.qmd). La caminata por la red divide la columna $j$ de
$A$ entre el grado del miembro $j$; la celda mira si $M^5$ y $M^6$ tienen todas sus entradas positivas, y calcula el
PageRank de la red y el de la web con `nx.pagerank`, con su $\alpha = 0.85$. En la web, la arista $(i, j)$ es un enlace de
la página $i$ a la página $j$.

```python
red3 = nx.Graph([(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (4, 5), (4, 6)])   # la red de siete miembros
A_s3 = nx.to_numpy_array(red3, nodelist=range(7), weight=None)
M_s3 = A_s3 / (A_s3 @ np.ones(7))                 # su caminata
for k in [5, 6]:
    print("k =", k, "  todas las entradas de M^k positivas:", (np.linalg.matrix_power(M_s3, k) > 0).all())
pr_red = nx.pagerank(red3, weight=None)
print("PageRank de la red:", [round(pr_red[i], 4) for i in range(7)])
web = nx.DiGraph([(0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (2, 0), (3, 2)])   # la web: un enlace de i a j
pr_web = nx.pagerank(web)
print("PageRank de la web:", [round(pr_web[i], 4) for i in range(4)])
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
k = 5   todas las entradas de M^k positivas: False
k = 6   todas las entradas de M^k positivas: True
PageRank de la red: [0.2284, 0.1705, 0.1183, 0.1183, 0.2053, 0.0796, 0.0796]
PageRank de la web: [0.3797, 0.1451, 0.3301, 0.1451]
~~~
</details>

$M^5$ todavía tiene una entrada 0 y $M^6$ ya no: la caminata por la red es regular. En la red, el 0 tiene el mayor
PageRank, 0.2284. Los miembros 1 y 4 tienen 3 amigos cada uno, pero sus PageRank son distintos, 0.1705 y 0.2053: el
PageRank no es solo el grado. En la web, la página 2 recibe tres enlaces (de la 0, la 1 y la 3) y la 0 solo dos (de la 1 y
la 2), pero la 0 queda primera, con 0.3797 contra 0.3301: el único enlace que sale de la página 2 va a la 0, así que quien
está en la 2 y sigue un enlace siempre llega a la 0.
<!-- #endregion -->

Ahora el club, con tres maneras de medir quién importa. La centralidad de vector propio es el $\mathbf{x}$ que da
`potencia` sobre $A$, dividido entre su norma para compararlo con NetworkX; la celda también compara $A$ con $A + I$, la
matriz con la que itera NetworkX. La caminata `M_cam` divide la columna $j$ de $A$ entre el grado de $j$, y la matriz de
Google es $M_\alpha = \alpha M + \frac{1 - \alpha}{n}\mathbf{1}\mathbf{1}^T$, con $M$ la caminata y $\alpha = 0.85$; su vector estacionario,
dividido entre su suma, es el PageRank. Al final, los seis primeros de cada medida, cuántos pares de miembros quedan al
revés del grado, y quiénes suben o bajan en PageRank respecto de $\mathbf{d}/156$. La función `np.linalg.eigvalsh`, para
matrices simétricas como $A$, da solo los valores propios, sin los vectores propios; `np.linalg.eigvals`, que usa tu parte,
hace lo mismo con cualquier matriz cuadrada.

```python
mu, x, k = potencia(A, np.ones(n))
centralidad = x / np.linalg.norm(x)               # norma 1, como NetworkX
nx_cent = nx.eigenvector_centrality(G)
print("lambda_1 =", mu.round(4), "  iteraciones:", k,
      "  como NetworkX:", np.allclose(centralidad, [nx_cent[i] for i in range(n)], atol=1e-5))
k_I = potencia(A + np.eye(n), np.ones(n))[2]      # como NetworkX: con A + I
for nombre, matriz in [("A", A), ("A + I", A + np.eye(n))]:
    mayores = np.sort(np.abs(np.linalg.eigvalsh(matriz)))[::-1][:2]
    print(nombre.ljust(6), "dos mayores |lambda|:", mayores.round(4), f"  cociente: {mayores[1] / mayores[0]:.3f}")
print("iteraciones con A + I:", k_I)
M_cam = A / grados                                # la caminata: la columna j entre el grado de j
alfa = 0.85
M_alfa = alfa * M_cam + (1 - alfa) / n * np.ones((n, n))    # la matriz de Google
mu_g, x_g, k_g = potencia(M_alfa, np.ones(n))
pagerank = x_g / x_g.sum()                        # que sume 1
nx_pr = nx.pagerank(G, alpha=alfa, weight=None)
print("PageRank: iteraciones:", k_g,
      "  como NetworkX:", np.allclose(pagerank, [nx_pr[i] for i in range(n)], atol=1e-5))
for nombre, v in [("grado", grados), ("vector propio", centralidad), ("PageRank", pagerank)]:
    orden = np.argsort(v, kind="stable")[::-1][:6]    # estable: el 3 y el 31 empatan en grado
    print(nombre.ljust(14), "los 6 primeros:", orden)
    print(" " * 14, "valores:", v[orden].round(4))
    al_reves = sum(int(grados[i] > grados[j] and v[i] < v[j]) for i in range(n) for j in range(n))
    print(" " * 14, "pares con mayor grado y menor valor:", al_reves)   # los empates no cuentan
sube = pagerank > grados / 156                    # el PageRank, respecto de grados/156
for nombre, grupo in [("1 a 3", grados <= 3), ("4", grados == 4), ("al menos 5", grados >= 5)]:
    print("con", nombre.ljust(10), "amigos, suben respecto de grados/156:", sube[grupo].sum(), "de", grupo.sum())
```

<!-- #region -->
<details><summary>Resultado esperado</summary>

~~~text
lambda_1 = 6.7257   iteraciones: 59   como NetworkX: True
A      dos mayores |lambda|: [6.7257 4.9771]   cociente: 0.740
A + I  dos mayores |lambda|: [7.7257 5.9771]   cociente: 0.774
iteraciones con A + I: 64
PageRank: iteraciones: 62   como NetworkX: True
grado          los 6 primeros: [33  0 32  2  1 31]
               valores: [17. 16. 12. 10.  9.  6.]
               pares con mayor grado y menor valor: 0
vector propio  los 6 primeros: [33  0  2 32  1  8]
               valores: [0.3734 0.3555 0.3172 0.3086 0.266  0.2274]
               pares con mayor grado y menor valor: 70
PageRank       los 6 primeros: [33  0 32  2  1 31]
               valores: [0.1009 0.097  0.0717 0.0571 0.0529 0.0372]
               pares con mayor grado y menor valor: 0
con 1 a 3      amigos, suben respecto de grados/156: 18 de 18
con 4          amigos, suben respecto de grados/156: 3 de 6
con al menos 5 amigos, suben respecto de grados/156: 0 de 10
~~~
</details>

**Centralidad de vector propio.** El método da $\lambda_1 = 6.7257$ en 59 iteraciones en esta corrida, y su
$\mathbf{x}$ con norma 1 coincide con el de NetworkX. NetworkX itera con $A + I$: tiene los mismos vectores propios y cada
valor propio aumentado en 1, así que el cociente $|\lambda_2/\lambda_1|$ sube de 0.740 a 0.774, y la misma función tarda 64
iteraciones en lugar de 59.

**PageRank.** El método sobre $M_\alpha$ tarda 62 iteraciones en esta corrida y coincide con
`nx.pagerank(G, alpha=alfa, weight=None)`.

**Tres maneras de medir.** Por grado y por PageRank los seis primeros son los mismos, 33, 0, 32, 2, 1 y 31, en el mismo
orden. Por grado, el sexto lugar es un empate: el 31 y el 3 tienen 6 amigos cada uno, y el orden estable de la celda pone
al 31. Por vector propio cambian: el 2, con 10 amigos, pasa al 32, que tiene 12, y el 8 entra en lugar del 31. En el club,
70 pares de miembros quedan al revés del grado en la centralidad de vector propio (uno tiene mayor grado y menor valor), y
ninguno en el PageRank. Las tres últimas líneas comparan el PageRank con $\mathbf{d}/156$: los 18 miembros con 1 a 3
amigos suben, los 10 con al menos 5 bajan, y los 6 con 4 se reparten, 3 y 3. El salto de $M_\alpha$, que reparte
$(1 - \alpha)/n$ entre todos, da a quienes tienen pocos amigos y quita a quienes tienen muchos.
<!-- #endregion -->

**Tu parte.**

- **(a)** La caminata: corre `potencia(M_cam, np.ones(n))`. ¿Cuántas iteraciones tarda? Divide su $\mathbf{x}$ entre su
  suma y compáralo con `grados / 156` usando `np.allclose(..., atol=1e-5)`.
- **(b)** Halla los dos mayores $|\lambda|$ de `M_cam` y de `M_alfa` con
  `np.sort(np.abs(np.linalg.eigvals(...)))[::-1][:2]`, y compara el segundo de `M_alfa` con `alfa` por el segundo de
  `M_cam`. ¿Por qué la caminata tarda más iteraciones que la matriz de Google?

```python
# Completa cada linea marcada con ____ y quitale el # para ejecutarla.
# (a)
# mu_c, x_c, k_c = ____
# print("(a) iteraciones:", k_c, "  x / suma == grados / 156:", np.allclose(____, grados / 156, atol=1e-5))
# (b)
# dos_cam = np.sort(np.abs(np.linalg.eigvals(M_cam)))[::-1][:2]
# dos_alfa = ____
# print("(b) caminata:", dos_cam.round(4), "  Google:", dos_alfa.round(4))
# print("    alfa por el segundo de la caminata:", (alfa * dos_cam[1]).round(4))
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
mu_c, x_c, k_c = potencia(M_cam, np.ones(n))
print("(a) iteraciones:", k_c, "  x / suma == grados / 156:", np.allclose(x_c / x_c.sum(), grados / 156, atol=1e-5))
dos_cam = np.sort(np.abs(np.linalg.eigvals(M_cam)))[::-1][:2]
dos_alfa = np.sort(np.abs(np.linalg.eigvals(M_alfa)))[::-1][:2]
print("(b) caminata:", dos_cam.round(4), "  Google:", dos_alfa.round(4))
print("    alfa por el segundo de la caminata:", (alfa * dos_cam[1]).round(4))
~~~

~~~text
(a) iteraciones: 132   x / suma == grados / 156: True
(b) caminata: [1.     0.8677]   Google: [1.     0.7376]
    alfa por el segundo de la caminata: 0.7376
~~~
</details>

**(a)** En esta corrida, la caminata tarda 132 iteraciones, contra las 62 de la matriz de Google, y su vector estacionario
es $\mathbf{d}/156$: la probabilidad de estar en cada miembro es su grado entre la suma de los grados.

**(b)** Las dos matrices tienen el valor propio 1, y sus segundos $|\lambda|$ son 0.8677 (la caminata) y 0.7376 (Google),
que es 0.85 veces el de la caminata: la última línea lo calcula. Con $\lambda_1 = 1$, el error del método se reduce como $|\lambda_2/\lambda_1|^k = |\lambda_2|^k$:
0.8677 está más cerca de 1 que 0.7376, y la caminata necesita más iteraciones para llegar a la misma tolerancia. En esta
corrida, $0.8677^{132}$ y $0.7376^{62}$ son los dos del orden de $10^{-8}$. Por qué el error se reduce como $|\lambda_2/\lambda_1|^k$ está en la
[sección 2 de la página de conceptos](l24_concept_markov_pagerank.qmd); por qué el segundo $|\lambda|$ de la matriz de
Google es $\alpha$ veces el de la caminata, en su *Para leer después*.
<!-- #endregion -->

## Tu turno

### Ejercicio 1: cuatro afirmaciones

Decide si cada afirmación es verdadera o falsa, con código y con una razón.

1. "Si $M$ es estocástica, $M^2$ tiene los mismos vectores estacionarios que $M$." Prueba con `M_per`.
2. "La matriz de Google del club tiene todas sus entradas positivas para todo $\alpha$ con $0 < \alpha < 1$." Compruébalo
   para $\alpha = 0.1$, 0.5, 0.85 y 0.99, y di por qué vale, o no, para todo $\alpha$ así.
3. "El miembro con más amigos tiene la mayor centralidad de vector propio." Prueba con la red
   `[(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (5, 6)]`.
4. "`potencia` desde $\mathbf{1}$ siempre da el valor propio de mayor valor absoluto." Prueba con
   $\begin{pmatrix} 2 & -1 \\ -1 & 2 \end{pmatrix}$.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
# (1)
M2 = np.linalg.matrix_power(M_per, 2)
print("(1) M_per^2 =", M2.tolist())
print("    M_per^2 (1, 0) =", M2 @ [1, 0], "  M_per (1, 0) =", M_per @ [1, 0])
# (2)
for a in [0.1, 0.5, 0.85, 0.99]:
    M_a = a * M_cam + (1 - a) / n * np.ones((n, n))
    print("(2) alfa =", a, "  todas las entradas positivas:", (M_a > 0).all())
# (3)
otra = nx.Graph([(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (5, 6)])
A_otra = nx.to_numpy_array(otra, nodelist=range(7), weight=None)
cent_otra = nx.eigenvector_centrality(otra)
print("(3) grados de 0 y 1:", (A_otra @ np.ones(7))[:2],
      "  centralidades:", round(cent_otra[0], 4), round(cent_otra[1], 4))
# (4)
A4 = np.array([[2, -1],
               [-1, 2]])
mu4, x4, k4 = potencia(A4, np.ones(2))
print("(4) mu =", mu4, "  x =", x4, "  iteraciones:", k4, "  valores propios:", np.linalg.eigvalsh(A4))
~~~

~~~text
(1) M_per^2 = [[1, 0], [0, 1]]
    M_per^2 (1, 0) = [1 0]   M_per (1, 0) = [0 1]
(2) alfa = 0.1   todas las entradas positivas: True
(2) alfa = 0.5   todas las entradas positivas: True
(2) alfa = 0.85   todas las entradas positivas: True
(2) alfa = 0.99   todas las entradas positivas: True
(3) grados de 0 y 1: [4. 3.]   centralidades: 0.4971 0.5479
(4) mu = 1.0   x = [1. 1.]   iteraciones: 1   valores propios: [1. 3.]
~~~
</details>

**Veredictos.**

**(1) Falsa.** $M_{per}^2 = I$, y para $I$ todo vector de probabilidad es estacionario; $(1, 0)$ lo es para $M_{per}^2$,
pero $M_{per}(1, 0) = (0, 1)$: no lo es para $M_{per}$, cuyo único vector estacionario es $(0.5, 0.5)$. La mitad que sí
vale: si $M\mathbf{q} = \mathbf{q}$, entonces $M^2\mathbf{q} = M\mathbf{q} = \mathbf{q}$. Lo que falla es la otra
dirección.

**(2) Verdadera.** Las cuatro dan `True`, y vale para todo $\alpha$ con $0 < \alpha < 1$: cada entrada de $M_\alpha$ es
$\alpha m_{ij} + \frac{1 - \alpha}{n}$, con $\alpha m_{ij} \ge 0$ porque $\alpha > 0$ y $m_{ij} \ge 0$, y
$\frac{1 - \alpha}{n} > 0$ porque $\alpha < 1$. La suma es positiva.

**(3) Falsa.** En esa red, el 0 tiene 4 amigos y el 1 tiene 3, pero la centralidad del 1 es mayor: 0.5479 contra 0.4971.
Aparte del 1, los amigos del 0 (el 2, el 3 y el 4) no tienen otro amigo; aparte del 0, los del 1, el 5 y el 6, son amigos entre sí y tienen 2 cada
uno.

**(4) Falsa.** Los valores propios son 1 y 3, y `potencia` desde $\mathbf{1}$ devuelve $\mu = 1$ en una iteración:
$\mathbf{1}$ es un vector propio del 1, porque cada fila de la matriz suma $2 - 1 = 1$. Su coeficiente $c_1$ en la dirección de
$\mathbf{v}_1 = (1, -1)$, el vector propio del 3, es 0, y el método nunca ve el 3.
<!-- #endregion -->

### Ejercicio 2: ¿Con pesos o sin pesos?

Un compañero corre `nx.pagerank(G)` y concluye: "el miembro 23 es el séptimo más importante del club, por encima del 3".

- **(a)** Lista los 8 primeros de `nx.pagerank(G)` y de `nx.pagerank(G, weight=None)`, con el PageRank de los miembros 23
  y 3 en cada uno.
- **(b)** ¿Qué pesos tienen las amistades 0-2 y 23-33? Sin `weight=None`, `nx.to_numpy_array(G)` pone en la matriz el
  peso de cada amistad, el que NetworkX guarda en `G.edges[0, 2]["weight"]`. (Lección 5: el peso dice en cuántos
  contextos interactuaron los dos.)
- **(c)** Juzga la conclusión para la red de amistades.

```python
# TODO: tu codigo aqui
```

<!-- #region -->
<details><summary>Solución y resultado esperado</summary>

~~~python
# sin decir nada, NetworkX usa los pesos
pr_pesos = nx.pagerank(G)
pr_sin = nx.pagerank(G, weight=None)
for nombre, pr in [("con pesos", pr_pesos), ("sin pesos", pr_sin)]:
    v = np.array([pr[i] for i in range(n)])
    orden = np.argsort(v)[::-1][:8]
    print(nombre.ljust(10), "los 8 primeros:", orden)
    print(" " * 10, "PageRank de 23:", round(pr[23], 4), "  de 3:", round(pr[3], 4))
W = nx.to_numpy_array(G)                          # sin weight=None: los pesos
print("pesos de las amistades 0-2 y 23-33:", W[0, 2], W[23, 33])
~~~

~~~text
con pesos  los 8 primeros: [33  0 32  2  1 31 23  3]
           PageRank de 23: 0.0411   de 3: 0.0372
sin pesos  los 8 primeros: [33  0 32  2  1 31  3 23]
           PageRank de 23: 0.0315   de 3: 0.0359
pesos de las amistades 0-2 y 23-33: 5.0 4.0
~~~
</details>

**(a)** Con pesos, los 8 primeros son 33, 0, 32, 2, 1, 31, 23 y 3; sin pesos, 33, 0, 32, 2, 1, 31, 3 y 23. Con pesos, el
23 tiene 0.0411 y el 3 tiene 0.0372; sin pesos, el 3 tiene 0.0359 y el 23 tiene 0.0315. Aquí el 0.0372 es del
miembro 3, con pesos; en la celda del club, el 0.0372 del sexto lugar es del miembro 31, sin pesos.

**(b)** 5 y 4: el 0 y el 2 interactuaron en 5 contextos, el 23 y el 33 en 4. Si no se le dice nada, `nx.pagerank` usa esos
pesos: quien camina va a cada amigo con probabilidad proporcional al peso de la amistad, no a todos por igual.

**(c)** La conclusión vale solo con los pesos, es decir, para la red de interacciones. En la red de amistades el 3 es el
séptimo y el 23 el octavo. Los seis primeros son los mismos con pesos y sin pesos, así que una conclusión sobre ellos no
depende de esa elección; el séptimo lugar sí. Antes de decir quién es el séptimo, hay que decir de qué red se habla.
<!-- #endregion -->

## Resumen

- Una cadena de Markov se sigue con $\mathbf{x}_k = M^k\mathbf{x}_0$ (`np.linalg.matrix_power`), y su vector estacionario
  sale de `np.linalg.eig`: el vector propio del valor propio 1, dividido entre su suma (si 1 es simple).
- Si la cadena es regular, $\mathbf{x}_k$ se acerca a $\mathbf{q}$ desde cualquier estado inicial. `M_per` no es regular:
  sus estados se alternan. Con la identidad, todo vector de probabilidad es estacionario.
- Si $A$ es diagonalizable, tiene un valor propio dominante y $c_1 \neq 0$, el método de la potencia se acerca a la recta
  de $\mathbf{v}_1$; si además las entradas de $\mathbf{v}_1$ son todas positivas, $\mu$ se acerca a $\lambda_1$. Su
  velocidad depende de $|\lambda_2/\lambda_1|$, y falla sin valor propio dominante (`M_per`) o con $c_1 = 0$.
- En el club, el grado, la centralidad de vector propio y el PageRank son tres maneras de medir quién importa. NetworkX
  calcula la centralidad con $A + I$ y el PageRank con la matriz de Google; sin `weight=None`, `nx.pagerank` usa los pesos
  del grafo.
- La próxima lección trata las matrices simétricas, como la $A$ del club, y explica por qué sus valores propios son reales.
