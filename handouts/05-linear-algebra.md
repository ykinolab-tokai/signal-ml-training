# 第05回 線形代数

## この回の目標

ベクトル・行列の演算を NumPy で実装し，幾何学的な意味を説明できる。

## 解説

この回では，第3回で扱った NumPy と Matplotlib を使い，ベクトルと行列の演算を計算して，その幾何学的な意味を図で確かめる。
線形代数は，信号処理や機械学習における基礎的なツールであり，極めて重要である。
スクリプトの先頭には，第3回と同様に次の処理を書く。

```python
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

figure_dir = Path("outputs/exec05")
figure_dir.mkdir(parents=True, exist_ok=True)
```

以下のコード例は，このコードに続けて書いて実行する。

### 1. ベクトルと行列

#### ベクトル

**ベクトル (vector)** は，数を一列に並べたものである。
並べた数をベクトルの **成分 (component)**，成分の個数をベクトルの **次元 (dimension)** という。
次式の $\boldsymbol{v}$ のように成分を縦に並べたベクトルを **列ベクトル (column vector)** といい，
$\boldsymbol{u}$ のように成分を横に並べたベクトルを **行ベクトル (row vector)** という。
この資料では，ベクトルを太字の小文字で表し，特に明記しない限り列ベクトルとして扱う。

$$
\boldsymbol{v} = \begin{pmatrix} v_1 \\ v_2 \end{pmatrix}, \quad
\boldsymbol{u} = (u_1, u_2)
$$

成分が実数である $n$ 次元のベクトル全体を $\mathbb{R}^n$ と書く。
2 次元のベクトル $(v_1, v_2)^\top$ は，平面上で原点から点 $(v_1, v_2)$ へ向かう矢印として図示できる。

NumPy では，ベクトルを 1 次元配列で表す。
例えば，`v = np.array([2, 1])` の形は `(2,)` である。
第3回で見たように，1 次元配列は行と列の区別を持たない。
縦と横を区別する必要がある場合は，`v.reshape(2, 1)`（形 `(2, 1)` の列ベクトル）や `v.reshape(1, 2)`（形 `(1, 2)` の行ベクトル）のように 2 次元配列にする。

#### 行列と転置

**行列 (matrix)** は，以下の $\boldsymbol{A}$ のように数を縦横の2方向に並べたものである。
横の並びを **行 (row)**，縦の並びを **列 (column)** といい，$m$ 個の行と $n$ 個の列を持つ行列を $m\times n$ 行列という。
上述した列ベクトルは $m \times 1$ の行列として，行ベクトルは $1 \times n$ の行列としてみなすことができる。
この資料では，行列を太字の大文字で表し，$i$ 行 $j$ 列の成分を $a_{ij}$ と書く。

$$
\boldsymbol{A} = \begin{pmatrix} a_{11} & a_{12} & a_{13} \\ a_{21} & a_{22} & a_{23} \end{pmatrix}
$$

行列の行と列を入れ替える操作を **転置 (transpose)** といい，$\boldsymbol{A}$ の転置を $\boldsymbol{A}^\top$ と書く。
$m\times n$ 行列の転置は $n\times m$ 行列であり，その $i$ 行 $j$ 列の成分は $a_{ji}$ である。
転置を用いると列ベクトルを $\boldsymbol{v} = (v_1, v_2)^\top$ として表記できる。
この記法は，列ベクトルを縦方向の長さを抑えて記述できるため，よく用いられる。

NumPy では，行列を 2 次元配列で表し，`shape` は `(行数, 列数)` となる。
NumPy の添字は 0 から始まるため，数式の $a_{ij}$ は `A[i - 1, j - 1]` に対応する。
また，NumPy では転置を `A.T` で計算する。

```python
A = np.array([[1, 2, 3], [4, 5, 6]])
print(A.shape, A.T.shape)  # (2, 3) (3, 2)
print(A.T)
```

```text
[[1 4]
 [2 5]
 [3 6]]
```

NumPy の 1 次元配列は行と列の区別がないため，
1 次元配列 `v` に対する `v.T` は `v` と同じ形 `(2,)` の配列を返すことに注意が必要である。

#### 行列が等しい条件

2 つの行列の行数と列数がそれぞれ同じで対応する位置の成分がすべて等しいとき，それらの **行列は等しい** といい，$\boldsymbol{A}=\boldsymbol{B}$ と書く。
すなわち，ともに $m\times n$ の行列 $\boldsymbol{A}$，$\boldsymbol{B}$ について，

$$
\boldsymbol{A}=\boldsymbol{B}
\quad\Longleftrightarrow\quad
a_{ij}=b_{ij}\quad(i=1,\ldots,m,\ j=1,\ldots,n)
$$

である。
例えば，$\begin{pmatrix}a&2\\3&b\end{pmatrix}=\begin{pmatrix}1&2\\3&4\end{pmatrix}$ が成り立つのは，$a=1$ かつ $b=4$ のときである。

#### 和・スカラー倍・線形結合

同じ形のベクトルや行列の **和** と **差** は，対応する成分どうしの和と差として次式の通り定義される。
また，スカラー $c$ をベクトルや行列に掛ける **スカラー倍** は，すべての成分を $c$ 倍する演算として定義される。

$$
\begin{pmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{pmatrix}
+ \begin{pmatrix} b_{11} & b_{12} \\ b_{21} & b_{22} \end{pmatrix}
= \begin{pmatrix} a_{11}+b_{11} & a_{12}+b_{12} \\ a_{21}+b_{21} & a_{22}+b_{22} \end{pmatrix}
$$

$$
c\begin{pmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{pmatrix}
= \begin{pmatrix} c\,a_{11} & c\,a_{12} \\ c\,a_{21} & c\,a_{22} \end{pmatrix}
$$

第3回で扱った通り，NumPy の計算は基本的に要素ごとの計算であるため，ベクトルや行列の和やスカラー倍は `A + B` や `c * A` で計算できる。

```python
A = np.array([[2, 1], [0, 3]])
B = np.array([[-1, 2], [4, -2]])
print(A + B)
print(2 * A)
print(A - 2 * B)
```

```text
[[1 3]
 [4 1]]
[[4 2]
 [0 6]]
[[ 4 -3]
 [-8  7]]
```

いくつかのベクトルをそれぞれスカラー倍して足し合わせた $c_1\boldsymbol{v}_1 + c_2\boldsymbol{v}_2 + \cdots + c_k\boldsymbol{v}_k$ を，$\boldsymbol{v}_1, \ldots, \boldsymbol{v}_k$ の **線形結合 (linear combination)** という。
例えば，$\boldsymbol{e}_1 = (1, 0)^\top$，$\boldsymbol{e}_2 = (0, 1)^\top$ とすると，任意の 2 次元ベクトルは $(v_1, v_2)^\top = v_1\boldsymbol{e}_1 + v_2\boldsymbol{e}_2$ という線形結合で表せる。
いくつかのベクトルのどれもが，残りのベクトルの線形結合で表せないとき，
それらのベクトルは **線形独立 (linearly independent)** であるという。

次のコードでは，係数がともに 1 の線形結合 `a + b` を図示する。

```python
a = np.array([2, 1])
b = np.array([-1, 2])
s = a + b
fig, ax = plt.subplots()
ax.quiver(0, 0, a[0], a[1], angles="xy", scale_units="xy", scale=1, color="tab:blue", label="a")
ax.quiver(0, 0, b[0], b[1], angles="xy", scale_units="xy", scale=1, color="tab:orange", label="b")
ax.quiver(0, 0, s[0], s[1], angles="xy", scale_units="xy", scale=1, color="tab:green", label="a + b")
ax.set_xlim(-2, 4)
ax.set_ylim(-1, 4)
ax.set_aspect("equal")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.legend()
ax.grid(True)
fig.savefig(figure_dir / "session05_example_vectors.png")
plt.show()
plt.close(fig)
```

`ax.quiver(x0, y0, u, v, angles="xy", scale_units="xy", scale=1)` は，点 $(x_0, y_0)$ から成分 $(u, v)$ の矢印を描く。
`angles="xy"`，`scale_units="xy"`，`scale=1` を指定すると，矢印の成分が座標軸の目盛りと同じ単位で扱われ，矢印の終点は $(x_0+u, y_0+v)$ になる。
`quiver` は矢印の終点に合わせて表示範囲を広げないため，`set_xlim` と `set_ylim` で範囲を指定している。
`ax.set_aspect("equal")` は，縦軸と横軸の目盛りの間隔をそろえる。
目盛りの間隔が縦と横で異なると，図の上で矢印の長さや角度が正しく表示されないことに注意する。

#### 行列の階数（ランク）

ベクトル $\boldsymbol{a}_1, \cdots, \boldsymbol{a}_n$ を並べた行列 $\boldsymbol{A} = (\boldsymbol{a}_1, \cdots, \boldsymbol{a}_n)$ について，
$\boldsymbol{a}_1, \cdots, \boldsymbol{a}_n$ から選べる線形独立なベクトルの最大個数を
行列 $\boldsymbol{A}$ の **階数 (ランク，rank)** といい， $\mathrm{rank}(\boldsymbol{A})$ と書く。
$m\times n$ 行列の階数は常に $\min(m,n)$ 以下であり， $\mathrm{rank}(\boldsymbol{A}) = \min(m, n)$ のとき，その行列は **フルランク (full rank)** であるという。

**例1：フルランクの場合**

$$
\boldsymbol{A}=\begin{pmatrix}
1&0&0&1\\
0&1&0&1\\
0&0&1&1
\end{pmatrix}
$$

第 1〜3 列の $(1,0,0)^\top$，$(0,1,0)^\top$，$(0,0,1)^\top$ は，どれも残り 2 つの線形結合では表せず，線形独立である。
第 4 列は，これら 3 つの列ベクトルの和である。
したがって，線形独立な列ベクトルを選べる最大個数は 3 であり，$\mathrm{rank}(\boldsymbol{A})=3$ である。
これは 3×4 行列の階数の最大値 $\min(3,4)=3$ に等しいので，$\boldsymbol{A}$ はフルランクである。

**例2：フルランクでない場合**

$$
\boldsymbol{B}=\begin{pmatrix}
1&0&1&2\\
0&1&1&1\\
1&1&2&3
\end{pmatrix}
$$

第 1 列 $\boldsymbol{b}_1=(1,0,1)^\top$ と第 2 列 $\boldsymbol{b}_2=(0,1,1)^\top$ は，一方を他方のスカラー倍で表せないため，線形独立である。
一方，第 3 列は $\boldsymbol{b}_1+\boldsymbol{b}_2$，第 4 列は $2\boldsymbol{b}_1+\boldsymbol{b}_2$ であり，すべての列がこの 2 つのベクトルの線形結合で表せる。
したがって，線形独立な列ベクトルを選べる最大個数は 2 であり，$\mathrm{rank}(\boldsymbol{B})=2<\min(3,4)=3$ なので，$\boldsymbol{B}$ はフルランクではない。

NumPy では，階数を `np.linalg.matrix_rank(A)` で計算できる。

```python
A = np.array([[1, 0, 0, 1],
              [0, 1, 0, 1],
              [0, 0, 1, 1]])
B = np.array([[1, 0, 1, 2],
              [0, 1, 1, 1],
              [1, 1, 2, 3]])
print(np.linalg.matrix_rank(A))  # 3：フルランク
print(np.linalg.matrix_rank(B))  # 2：フルランクではない
```

### 2. 内積とノルム

#### 内積

同じ次元の 2 つの実ベクトル $\boldsymbol{u}$，$\boldsymbol{v} \in \mathbb{R}^n$ の **内積 (inner product)** を，対応する成分どうしの積の和として次式の通り定義する。

$$
\boldsymbol{u}\cdot\boldsymbol{v} = u_1v_1 + u_2v_2 + \cdots + u_n v_n = \sum_{i=1}^{n} u_i v_i
$$

内積は，$\langle\boldsymbol{u}, \boldsymbol{v}\rangle$ と表記されることもある。
内積は2つのベクトル間の演算であるが，その結果はベクトルではなくスカラーとなる。

NumPy では，内積を `np.dot(u, v)` で計算する。
`u * v` は成分ごとの積を並べた配列となるため，その和 `np.sum(u * v)` として内積を計算することもできる。

#### ノルムと単位ベクトル

ベクトルの長さを **ノルム (norm)** といい，$\lVert\boldsymbol{v}\rVert$ と書く。
ノルムは，任意の実ベクトル $\boldsymbol{u},\boldsymbol{v}\in\mathbb{R}^n$ と任意の実数 $c$ に対して，次の 3 つの条件（**ノルムの公理**）を満たす。
ここで，$\boldsymbol{0}$ はすべての成分が 0 の零ベクトルを表す。

1. **正値性**：値は 0 以上であり，0 になるのは零ベクトルのときに限る。

    $$
    \lVert\boldsymbol{v}\rVert\ge0,\qquad
    \lVert\boldsymbol{v}\rVert=0\quad\Longleftrightarrow\quad\boldsymbol{v}=\boldsymbol{0}
    $$

2. **絶対斉次性**：ベクトルを $c$ 倍すると，ノルムは $|c|$ 倍になる。

    $$
    \lVert c\boldsymbol{v}\rVert=|c|\,\lVert\boldsymbol{v}\rVert
    $$

3. **三角不等式**：和のノルムは，それぞれのノルムの和以下である。

    $$
    \lVert\boldsymbol{u}+\boldsymbol{v}\rVert\le\lVert\boldsymbol{u}\rVert+\lVert\boldsymbol{v}\rVert
    $$

自分自身との内積の平方根 $\sqrt{\boldsymbol{v} \cdot \boldsymbol{v}}$ は，これらの公理を満たすノルムの 1 つである（内積から導かれるノルム）。
前述の内積から導かれるノルムは次式で与えられ，ユークリッドノルムやL2ノルムと呼ばれる。

$$
\lVert\boldsymbol{v}\rVert = \sqrt{\boldsymbol{v}\cdot\boldsymbol{v}}
= \sqrt{v_1^2 + v_2^2 + \cdots + v_n^2}
$$

NumPy では，ノルムを `np.linalg.norm(v)` で計算する。
ノルムが 1 のベクトルを **単位ベクトル (unit vector)** という。
零ベクトルでない $\boldsymbol{v}$ をそのノルムで割った $\boldsymbol{v}/\lVert\boldsymbol{v}\rVert$ は，$\boldsymbol{v}$ と同じ向きの単位ベクトルになる。

#### なす角と直交

零ベクトルでない 2 つのベクトルのなす角 $\theta$（$0\le\theta\le\pi$）を，内積が導くノルムを用いて次式を満たすものとして定義する。

$$
\cos\theta = \frac{\boldsymbol{u}\cdot\boldsymbol{v}}{\lVert\boldsymbol{u}\rVert\,\lVert\boldsymbol{v}\rVert}
$$

ノルムは正なので，内積の符号は $\cos\theta$ の符号と一致する。
内積が正なら $0\le\theta<\pi/2$，負なら $\pi/2<\theta\le\pi$，0 なら $\theta=\pi/2$ である。
内積が 0 になる 2 つのベクトルは **直交する (orthogonal)** という。

$\theta=0$ のとき，2 つのベクトルは同じ向きであり，$\cos\theta=1$ となる。
$\theta=\pi$（$180^\circ$）のとき，2 つのベクトルは平行で向きが反対であり，$\cos\theta=-1$ となる。
例えば，$\boldsymbol{u}=(1,0)^\top$ と $\boldsymbol{v}=(-2,0)^\top$ のなす角は $\pi$ である。

$\cos\theta$ は，2 つのベクトルの近さをそれらの長さによらずに測る量と考えることができ，これを **コサイン類似度 (cosine similarity)** と呼ぶことがある。

```python
a = np.array([2, 1])
b = np.array([-1, 2])
c = np.array([3, 4])
print(np.dot(a, b), np.dot(a, c))  # 0 10
print(np.linalg.norm(c))           # 5.0
cos = np.dot(a, c) / (np.linalg.norm(a) * np.linalg.norm(c))
print(cos)                         # 約 0.894
print(np.degrees(np.arccos(cos)))  # 約 26.57
print(c / np.linalg.norm(c))       # [0.6 0.8]
```

`np.dot(a, b)` が 0 なので，`a` と `b` は直交する。
`np.arccos` は $\cos\theta$ の値から角度 $\theta$ をラジアンで返し，`np.degrees` はラジアンを度数法に変換する。
丸め誤差によって `cos` が 1 をわずかに超えると，`np.arccos` は `nan` を返す。
このような場合は，`np.clip(cos, -1, 1)` で値を $[-1, 1]$ の範囲に収めてから `np.arccos` に渡す。


### 3. 行列積

#### 行列積の定義

$l\times m$ 行列 $\boldsymbol{A}$ と $m\times n$ 行列 $\boldsymbol{B}$ の **行列積 (matrix product)** を，
$\boldsymbol{A}$ の第 $i$ 行と $\boldsymbol{B}$ の第 $j$ 列の内積をすべての $i, j$ について計算する演算として定義し，
$\boldsymbol{AB}$ と書く。
行列積 $\boldsymbol{A}\boldsymbol{B}$ は $l\times n$ 行列であり，
その $i$ 行 $j$ 列の成分 $(\boldsymbol{AB})_{ij}$ は次式で与えられる。

$$
(\boldsymbol{A}\boldsymbol{B})_{ij} = \sum_{k=1}^{m} a_{ik}b_{kj}
$$

行列積が定義されるのは，左の行列の行ベクトルと右の行列の列ベクトルの内積が計算できるとき，すなわち，
左の行列の列数と右の行列の行数が等しいときだけである。

![行列積の計算例：A の第 1 行と B の第 1 列の内積が AB の 1 行 1 列の成分になる](../textbook/figures/source/06a-basics-of-linear-algebra/05_matrix_product.png)

NumPy では，行列積を計算する演算子として `@` が用意されており，`A @ B` のように行列積を計算できる。
形 `(l, m)` と `(m, n)` の配列の `@` の結果の形は `(l, n)` となる。
行列積が定義されない配列の組が与えられたときには `ValueError` が発生する。

```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(A @ B)
print(B @ A)
print(A * B)
```


```text
[[19 22]
 [43 50]]
[[23 34]
 [31 46]]
[[ 5 12]
 [21 32]]
```

上の例からわかるように，一般に $\boldsymbol{A}\boldsymbol{B}\neq\boldsymbol{B}\boldsymbol{A}$ であり，行列積では掛ける順序を入れ替えられない。
また，`A * B` は要素ごとの積であり，行列積とは異なる。

転置と行列積の間には，$(\boldsymbol{A}\boldsymbol{B})^\top = \boldsymbol{B}^\top\boldsymbol{A}^\top$ という関係が成り立つ。

#### 行列・ベクトル積

$n$ 次元の列ベクトル $\boldsymbol{x}$ は $n\times1$ 行列なので，$m\times n$ 行列 $\boldsymbol{A}$ との積 $\boldsymbol{A}\boldsymbol{x}$ も，上で定義した行列積として計算できる。
結果は $m\times1$ 行列，すなわち $m$ 次元の列ベクトルになる。
$\boldsymbol{A}$ の列ベクトルを $\boldsymbol{a}_1,\ldots,\boldsymbol{a}_n$ とすると，この積は次の線形結合として表せる。

$$
\boldsymbol{A}\boldsymbol{x}
= \begin{pmatrix}\boldsymbol{a}_1 & \cdots & \boldsymbol{a}_n\end{pmatrix}\boldsymbol{x}
= x_1\boldsymbol{a}_1+x_2\boldsymbol{a}_2+\cdots+x_n\boldsymbol{a}_n
$$

例えば，2×2 行列の場合は，行列積の各成分を列ごとにまとめ直すと，次のようになる。

$$
\begin{pmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{pmatrix}
\begin{pmatrix} x_1 \\ x_2 \end{pmatrix}
= \begin{pmatrix} a_{11}x_1+a_{12}x_2 \\ a_{21}x_1+a_{22}x_2 \end{pmatrix}
= x_1\begin{pmatrix}a_{11}\\a_{21}\end{pmatrix} + x_2\begin{pmatrix}a_{12}\\a_{22}\end{pmatrix}
$$

つまり，$\boldsymbol{A}\boldsymbol{x}$ は，$\boldsymbol{A}$ の各列を，$\boldsymbol{x}$ の対応する成分でスカラー倍して足し合わせたものだと見なすことができる。

同じ次元の列ベクトル $\boldsymbol{u}$，$\boldsymbol{v}$ に対して，$1\times n$ 行列 $\boldsymbol{u}^\top$ と $n\times1$ 行列 $\boldsymbol{v}$ の積は，内積 $\boldsymbol{u}\cdot\boldsymbol{v}$ を唯一の成分とする $1\times1$ 行列になる。
このため，内積は $\boldsymbol{u}^\top\boldsymbol{v}$ とも書くことができ，以降ではこの表記も用いる。

### 4. 線形変換

#### 写像と変換

2つの集合 $A, B$ について， $A$ の各元に対して $B$ のある1つの要素を結びつける対応を，
$A$ から $B$ への **写像 (map)** といい $f: A \to B$ などと書く。
このとき， $a \in A$ に対応する $b \in B$ を $b = f(a)$ と書く。
写像のことを **関数 (function)** ということもある。
関数という語を，写像のうち $A$ が数（スカラー）の集合であるもの（例えば $\mathbb{R}$ や $\mathbb{C}$）に限って用いる場合もある。
$A$ から $A$ 自身への写像を **変換 (transform)** という。

実ベクトルを実ベクトルに対応させる写像 $f:\mathbb{R}^n\to\mathbb{R}^m$ を考える。
任意の $\boldsymbol{x},\boldsymbol{y}\in\mathbb{R}^n$ と任意の実数 $c$ に対して，次の 2 つの条件を満たす写像を **線形写像 (linear map)** という。

$$
f(\boldsymbol{x}+\boldsymbol{y})=f(\boldsymbol{x})+f(\boldsymbol{y}),\qquad
f(c\boldsymbol{x})=c\,f(\boldsymbol{x})
$$

この性質を **線形性 (linearity)** という（第4回で扱った微分を，関数を別の関数に結びつける写像だと考えれば，微分は線形写像である）。
上の 2 条件は，任意の $\boldsymbol{x}_1,\boldsymbol{x}_2\in\mathbb{R}^n$ と実数 $c_1,c_2$ に対して，次の式が成り立つことと同値である。

$$
f(c_1\boldsymbol{x}_1+c_2\boldsymbol{x}_2)
=c_1f(\boldsymbol{x}_1)+c_2f(\boldsymbol{x}_2)
$$

スカラー倍の条件で $c=0$ とすれば $f(\boldsymbol{0})=\boldsymbol{0}$ なので，線形写像は必ず原点を原点に移す。

$\mathbb{R}^n$ から $\mathbb{R}^m$ への線形写像は，ある $m\times n$ 行列 $\boldsymbol{A}$ を使って，$f(\boldsymbol{x})=\boldsymbol{A}\boldsymbol{x}$ と表せる。
逆に，任意の $m\times n$ 行列 $\boldsymbol{A}$ に対して，写像 $f(\boldsymbol{x})=\boldsymbol{A}\boldsymbol{x}$ は線形写像となる。

線形写像 $f$ が行列 $\boldsymbol{A}$ の積として表現できることを確かめよう。
第 $j$ 成分だけが 1 で，他の成分はすべて 0 の $n$ 次元ベクトルを $\boldsymbol{e}_j$ とする。
任意のベクトル $\boldsymbol{x}=(x_1,\ldots,x_n)^\top$ は，次の線形結合で表せる。

$$
\boldsymbol{x}=x_1\boldsymbol{e}_1+\cdots+x_n\boldsymbol{e}_n
$$

$f$ は線形性を持つため次が成り立つ。

$$
\begin{aligned}
f(\boldsymbol{x})
&=x_1f(\boldsymbol{e}_1)+\cdots+x_nf(\boldsymbol{e}_n)\\
&=\begin{pmatrix}f(\boldsymbol{e}_1)&\cdots&f(\boldsymbol{e}_n)\end{pmatrix}\boldsymbol{x}
\end{aligned}
$$

$f(\boldsymbol{e}_j)$ は $m$ 次元ベクトルだから，
$\begin{pmatrix}f(\boldsymbol{e}_1)&\cdots&f(\boldsymbol{e}_n)\end{pmatrix}$
は $m\times n$ 行列となる。
この行列を $\boldsymbol{A}$ とすると，
$f(\boldsymbol{x}) = \boldsymbol{A} \boldsymbol{x}$
が導かれ，線形写像を行列積で表せることが確かめられた。


#### 行列による平面の変換

2×2 行列 $\boldsymbol{A}$ を使って，平面上の点 $\boldsymbol{x} = (x_1, x_2)^\top$ を点 $\boldsymbol{y} = \boldsymbol{A}\boldsymbol{x}$ に移す線形変換を考える。

$\boldsymbol{e}_1=(1,0)^\top$，$\boldsymbol{e}_2=(0,1)^\top$ とすると，$\boldsymbol{x} = x_1\boldsymbol{e}_1 + x_2\boldsymbol{e}_2$ と書ける。
線形性から $\boldsymbol{A}\boldsymbol{x} = x_1\boldsymbol{A}\boldsymbol{e}_1 + x_2\boldsymbol{A}\boldsymbol{e}_2$ となる。
ここで， $\boldsymbol{A}\boldsymbol{e}_1$ と $\boldsymbol{A}\boldsymbol{e}_2$ は，それぞれ $\boldsymbol{A}$ の第 1 列と第 2 列に一致する。
つまり，$\boldsymbol{e}_1$ と $\boldsymbol{e}_2$ の移り先が分かれば，行列 $\boldsymbol{A}$ が定まり，平面全体の移り方が決まる。

#### 回転・拡大縮小・せん断

原点を中心に角度 $\theta$ だけ反時計回りに回転する変換 $\boldsymbol{R}(\theta)$，横方向に $s_1$ 倍・縦方向に $s_2$ 倍する変換 $\boldsymbol{S}$，各点を高さに比例して横にずらす **せん断 (shear)** $\boldsymbol{H}$ は，それぞれ次の行列で表される。

$$
\boldsymbol{R}(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix},\qquad
\boldsymbol{S} = \begin{pmatrix} s_1 & 0 \\ 0 & s_2 \end{pmatrix},\qquad
\boldsymbol{H} = \begin{pmatrix} 1 & k \\ 0 & 1 \end{pmatrix}
$$

$\boldsymbol{R}(\theta)$ の第 1 列 $(\cos\theta, \sin\theta)^\top$ は $\boldsymbol{e}_1$ を角度 $\theta$ だけ回転した点に対応し，
第 2 列 $(-\sin\theta, \cos\theta)^\top$ は $\boldsymbol{e}_2$ を同じ角度だけ回転した点に対応する。
行列 $\boldsymbol{S}, \boldsymbol{H}$ についても同様に，それらの各列は $\boldsymbol{e}_1, \boldsymbol{e}_2$ をそれぞれ変換した点に対応する。

多数の点 $\boldsymbol{x}_1, \cdots, \boldsymbol{x}_n$ を行列 $\boldsymbol{A}$ でまとめて変換するには，
$\boldsymbol{A}$と，
それらの点を並べた行列 $(\boldsymbol{x}_1, \cdots, \boldsymbol{x}_n)$ との積を計算すれば良い。

$$
\boldsymbol{A} (\boldsymbol{x}_1, \cdots, \boldsymbol{x}_n) = (\boldsymbol{A} \boldsymbol{x}_1, \cdots, \boldsymbol{A} \boldsymbol{x}_n)
$$

この計算は，NumPy で以下のように実装できる。

```python
square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])  # 単位正方形の頂点（最後に始点を繰り返す）
A = np.array([[2, 1], [1, 1]])
moved = square @ A.T
print(moved)

fig, ax = plt.subplots()
ax.plot(square[:, 0], square[:, 1], label="original")
ax.plot(moved[:, 0], moved[:, 1], label="transformed")
ax.set_aspect("equal")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.legend()
ax.grid(True)
fig.savefig(figure_dir / "session05_example_transform.png")
plt.show()
plt.close(fig)
```

```text
[[0 0]
 [2 1]
 [3 2]
 [1 1]
 [0 0]]
```

ここで，行列積と転置の関係
$(\boldsymbol{A}\boldsymbol{p})^\top = \boldsymbol{p}^\top\boldsymbol{A}^\top$
を利用した。

#### 合成変換

変換 $\boldsymbol{A}$ を施した後に変換 $\boldsymbol{B}$ を施すと，$\boldsymbol{B}(\boldsymbol{A}\boldsymbol{x}) = (\boldsymbol{B}\boldsymbol{A})\boldsymbol{x}$ となる。
つまり，2 つの線形変換を続けて施す **合成変換** は，行列積 $\boldsymbol{B}\boldsymbol{A}$ で表される。
先に施す変換の行列が右に来ることに注意する。

#### 行列式と面積

2×2 行列に対して，

$$
\det\begin{pmatrix} a & b \\ c & d \end{pmatrix} = ad - bc
$$

を **行列式 (determinant)** という。
単位正方形は，$\boldsymbol{A}$ による変換で，$\boldsymbol{A}$ の 2 つの列を 2 辺とする平行四辺形に移る。
その面積は $\lvert\det\boldsymbol{A}\rvert$ である。
一般に，$\boldsymbol{A}$ による変換で，図形の面積は $\lvert\det\boldsymbol{A}\rvert$ 倍になる。
$\det\boldsymbol{A}<0$ のときは，図形が裏返る（頂点を反時計回りにたどる順序が，変換後は時計回りになる）。
$\det\boldsymbol{A}=0$ のときは，平面全体が直線または 1 点につぶれる。

一般の正方行列について， **その行列式が0でない値を持つのは，その行列はフルランクであるとき，かつそのときに限る。**

NumPy では，行列式を `np.linalg.det(A)` で計算できる。
例えば，上の例の `np.linalg.det(A)` は `1.0` であり，平行四辺形の面積は単位正方形と同じ 1 である。

### 5. 射影

#### ベクトルへの射影

零ベクトルでないベクトル $\boldsymbol{u}$ の向きに伸びる，原点を通る直線を考える。
ベクトル $\boldsymbol{v}$ の終点からこの直線に垂線を下ろしたとき，原点から垂線の足へ向かうベクトルを，$\boldsymbol{v}$ の $\boldsymbol{u}$ への **射影 (projection)** といい，次式で表される。

$$
\mathrm{proj}_{\boldsymbol{u}}\boldsymbol{v} = \frac{\boldsymbol{u}^\top\boldsymbol{v}}{\boldsymbol{u}^\top\boldsymbol{u}}\,\boldsymbol{u}
$$

このことは，以下のように確かめられる。
射影は $\boldsymbol{u}$ に平行な直線上にあるので，数 $c$ を使って $c\,\boldsymbol{u}$ と書ける。
ここで，**残差 (residual)** を
$\boldsymbol{v}$ と射影の差 $\boldsymbol{r} = \boldsymbol{v} - c\,\boldsymbol{u}$ とすると，
残差は $\boldsymbol{u}$ と直交する。
この性質を用いることによって， $c$ が定まる。

$$
\boldsymbol{u}^\top(\boldsymbol{v} - c\,\boldsymbol{u}) = 0
\quad\Longrightarrow\quad
c = \frac{\boldsymbol{u}^\top\boldsymbol{v}}{\boldsymbol{u}^\top\boldsymbol{u}}
$$

任意のベクトル $\boldsymbol{v}$ は $\boldsymbol{v} = \mathrm{proj}_{\boldsymbol{u}}\boldsymbol{v} + \boldsymbol{r}$ と書けることから，$\boldsymbol{v}$ は「$\boldsymbol{u}$ の向きの成分」と「$\boldsymbol{u}$ に直交する成分」に分解できる。
また，射影は，直線上の点のうち $\boldsymbol{v}$ に最も近い（残差のノルムを最小にする）点でもある。

NumPy を用いて残差を計算する例を以下に示す。

```python
u = np.array([3, 1])
v = np.array([1, 2])
c = (u @ v) / (u @ u)
proj = c * u
r = v - proj
print(c)                  # 0.5
print(proj, r)            # [1.5 0.5] [-0.5  1.5]
print(u @ r)              # 0.0
print(np.linalg.norm(r))  # 約 1.581
```

`u @ r` が 0 になることから，残差が $\boldsymbol{u}$ と直交していることを確かめられる。

#### 射影行列

射影の式は，次のように行列とベクトルの積に書き直せる。

$$
\mathrm{proj}_{\boldsymbol{u}}\boldsymbol{v}
= \boldsymbol{u}\,\frac{\boldsymbol{u}^\top\boldsymbol{v}}{\boldsymbol{u}^\top\boldsymbol{u}}
= \frac{\boldsymbol{u}\boldsymbol{u}^\top}{\boldsymbol{u}^\top\boldsymbol{u}}\,\boldsymbol{v}
= \boldsymbol{P}\boldsymbol{v},
\qquad
\boldsymbol{P} = \frac{\boldsymbol{u}\boldsymbol{u}^\top}{\boldsymbol{u}^\top\boldsymbol{u}}
$$

$\boldsymbol{P}$ を，$\boldsymbol{u}$ の向きの直線への **射影行列 (projection matrix)** という。
$\boldsymbol{u}\boldsymbol{u}^\top$ は，$n\times1$ 行列（列ベクトル）と $1\times n$ 行列（行ベクトル）の行列積だから，
$\boldsymbol{P}$は $n\times n$ 行列である。

NumPy を用いて
1 次元配列 `u` から $\boldsymbol{u}\boldsymbol{u}^\top$ を計算する際には，`np.outer(u, u)` を用いることができる。

```python
P = np.outer(u, u) / (u @ u)
print(P @ v)  # [1.5 0.5]
print(P)
```

```text
[[0.9 0.3]
 [0.3 0.1]]
```

`P @ v` は，上で求めた射影 `proj` と一致する。

### 6. 逆行列と連立一次方程式

#### 単位行列と逆行列

対角成分（$i$ 行 $i$ 列の成分）がすべて 1 で，それ以外の成分がすべて 0 の正方行列を **単位行列 (identity matrix)** といい，$\boldsymbol{I}$ や $\boldsymbol{E}$ などの記号で表される。
ここでは，単位行列を $\boldsymbol{I}$ と表記する。
任意のベクトル $\boldsymbol{x}$ に対して $\boldsymbol{I}\boldsymbol{x} = \boldsymbol{x}$ である。
NumPy では，第3回で扱った `np.eye(n)` で $n\times n$ の単位行列を作成できる。

正方行列 $\boldsymbol{A}$ に対して

$$
\boldsymbol{A}\boldsymbol{A}^{-1} = \boldsymbol{A}^{-1}\boldsymbol{A} = \boldsymbol{I}
$$

を満たす行列 $\boldsymbol{A}^{-1}$ を，$\boldsymbol{A}$ の **逆行列 (inverse matrix)** という。
逆行列の定義より， $\boldsymbol{y} = \boldsymbol{A}\boldsymbol{x}$ であるとき，$\boldsymbol{A}^{-1}\boldsymbol{y} = \boldsymbol{A}^{-1}\boldsymbol{A}\boldsymbol{x} = \boldsymbol{x}$ となる。

2×2 行列の逆行列は，行列式を使って次のように書ける。

$$
\boldsymbol{A} = \begin{pmatrix} a & b \\ c & d \end{pmatrix},\qquad
\boldsymbol{A}^{-1} = \frac{1}{\det \boldsymbol{A}}\begin{pmatrix} d & -b \\ -c & a \end{pmatrix}\qquad(ad - bc\neq0)
$$

ある正方行列について，**その逆行列が存在するのは，その行列式が 0 でないとき，かつそのときに限る。**
逆行列を持つ行列のことを **正則行列 (regular matrix)** という。
一方，行列式が0であるような正方行列には逆行列が存在しない。
逆行列を持たない行列を **特異行列 (singular matrix)** という。

NumPy では，逆行列を `np.linalg.inv(A)` で計算できる。
`np.linalg.inv` に特異行列を渡すと，`numpy.linalg.LinAlgError` が発生する。

#### 連立一次方程式

連立一次方程式

$$
\begin{cases} 3x_1 + x_2 = 9 \\ x_1 + 2x_2 = 8 \end{cases}
$$

は，係数を並べた行列 $\boldsymbol{A} = \begin{pmatrix} 3 & 1 \\ 1 & 2 \end{pmatrix}$ と，$\boldsymbol{x} = (x_1, x_2)^\top$，$\boldsymbol{b} = (9, 8)^\top$ を使って，$\boldsymbol{A}\boldsymbol{x} = \boldsymbol{b}$ と書ける。
$\boldsymbol{A}$ が逆行列を持つなら，両辺に左から $\boldsymbol{A}^{-1}$ を掛けて，解 $\boldsymbol{x} = \boldsymbol{A}^{-1}\boldsymbol{b}$ が得られる。

NumPy では，連立一次方程式を `np.linalg.solve(A, b)` で解くことができる。

```python
A = np.array([[3, 1], [1, 2]])
b = np.array([9, 8])
print(np.linalg.det(A))          # 約 5.0
print(np.linalg.matrix_rank(A))  # 2
x = np.linalg.solve(A, b)
print(x)                         # [2. 3.]
print(np.allclose(A @ x, b))     # True
print(np.linalg.inv(A) @ b)      # [2. 3.]
print(np.linalg.inv(A))
```

```text
[[ 0.4 -0.2]
 [-0.2  0.6]]
```

`np.allclose(p, q)` は，2 つの配列の対応する要素がすべてほぼ等しいときに `True` を返す。
明示的に逆行列を計算する `np.linalg.inv(A) @ b` でも解が得られるが，
逆行列の計算は，計算コストが高く丸め誤差の影響を受けやすいという弱点がある。
そのため，連立一次方程式を解く目的では `np.linalg.solve` を使う。

### 7. 固有値と固有ベクトル

#### 定義

正方行列 $\boldsymbol{A}$ による変換で，零ベクトルでない $\boldsymbol{v}$ が自分自身のスカラー倍になる場合を考える。

$$
\boldsymbol{A}\boldsymbol{v} = \lambda\boldsymbol{v},\qquad \boldsymbol{v}\neq\boldsymbol{0}
$$

このとき，$\lambda$ を $\boldsymbol{A}$ の **固有値 (eigenvalue)**，$\boldsymbol{v}$ をその固有値に対応する **固有ベクトル (eigenvector)** という。
$\boldsymbol{A}(c\boldsymbol{v}) = c\boldsymbol{A}\boldsymbol{v} = \lambda(c\boldsymbol{v})$ より，
ある固有ベクトル $\boldsymbol{v}$ について，それを $c \neq 0$ でスカラー倍したベクトルも，同じ固有値 $\lambda$ に対応する固有ベクトルとなる。
よって，固有ベクトルの長さや符号は一意には決まらない。

例として，次の行列とベクトルを考える。

$$
\boldsymbol{A} = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix},\qquad
\boldsymbol{v}_1 = \begin{pmatrix} 1 \\ 1 \end{pmatrix},\qquad
\boldsymbol{v}_2 = \begin{pmatrix} 1 \\ -1 \end{pmatrix}
$$

このとき，$\boldsymbol{A}\boldsymbol{v}_1 = 3\boldsymbol{v}_1$ であり， $\boldsymbol{A}\boldsymbol{v}_2 = \boldsymbol{v}_2$ である。
よって， $\boldsymbol{v}_1, \boldsymbol{v}_2$ は共に $\boldsymbol{A}$ の固有ベクトルであり，対応する固有値はそれぞれ 3 と 1 である。

#### 固有値と固有ベクトルの求め方

固有値の定義より，$(\boldsymbol{A}-\lambda\boldsymbol{I})\boldsymbol{v}=\boldsymbol{0}$ が常に成り立つ。
固有ベクトルは，この方程式の零ベクトルでない解だと言える。
ここで， $\boldsymbol{A}-\lambda\boldsymbol{I}$ が逆行列を持つとすると $\boldsymbol{v}=\boldsymbol{0}$ となってしまい，固有ベクトルの条件を満たさない。
よって，もとの方程式が零ベクトルでない解を持つ条件は，次の式で表せる。

$$
\det(\boldsymbol{A}-\lambda\boldsymbol{I})=0
$$

これを $\lambda$ について解くことで， $\boldsymbol{A}$ の固有値が複数求められる。
その後，各固有値を $(\boldsymbol{A}-\lambda\boldsymbol{I})\boldsymbol{v}=\boldsymbol{0}$ に代入し，
$\boldsymbol{v}$ について解けば，代入した固有値に対応する固有ベクトルが求められる。
実行列でも，固有値や固有ベクトルの要素が複素数になることがある。

NumPy では，`np.linalg.eig(A)` で固有値と固有ベクトルをまとめて計算できる。

```python
A = np.array([[2.0, 1.0], [1.0, 2.0]])
eigenvalues, eigenvectors = np.linalg.eig(A)
print(eigenvalues.shape, eigenvectors.shape)  # (2,) (2, 2)
print(np.sort(eigenvalues))                   # [1. 3.]
for i in range(2):
    v = eigenvectors[:, i]
    print(np.allclose(A @ v, eigenvalues[i] * v))  # どちらも True
```

$n\times n$ 行列に対して，`eigenvalues` の形は `(n,)`，`eigenvectors` の形は `(n, n)` である。
`eigenvalues[i]` に対応する固有ベクトルは，`eigenvectors` の **第 `i` 列** `eigenvectors[:, i]` に格納される。
返される固有ベクトルのノルムは 1 に正規化される。
固有値の返される順序は決まっておらず，上の `np.sort` は表示するときだけ値を昇順に並べている。

### 8. 対角化

#### 基底と座標

$n$ 個の $n$ 次元ベクトル $\boldsymbol{v}_1,\ldots,\boldsymbol{v}_n$ が線形独立なら，
任意の $n$ 次元ベクトル $\boldsymbol{x}$ を，それらの線形結合でただ 1 通りに表せる。

$$
\boldsymbol{x} = c_1\boldsymbol{v}_1+\cdots+c_n\boldsymbol{v}_n
$$

このようなベクトルの組を **基底 (basis)** といい，線形結合の係数 $c_1, \cdots, c_n$ をその基底に関する **座標 (coordinates)** という。

$\boldsymbol{P} = \begin{pmatrix} \boldsymbol{v}_1 & \cdots & \boldsymbol{v}_n \end{pmatrix}$ とすると，
列が線形独立なので $\boldsymbol{P}$ はフルランクであり，逆行列が存在する。
よって， $\boldsymbol{c} = (c_1, \cdots, c_n)^\top$ とすると，次のように書ける。

$$
\boldsymbol{x} = c_1\boldsymbol{v}_1+\cdots+c_n\boldsymbol{v}_n = \boldsymbol{P}\boldsymbol{c},\qquad
\boldsymbol{c}=\boldsymbol{P}^{-1}\boldsymbol{x}
$$

このことから， $\boldsymbol{P}^{-1}$ は，元の基底に関する座標（成分表示） $\boldsymbol{x}$ を新しい基底での座標 $\boldsymbol{c}$ に変換する行列であり， $\boldsymbol{P}$ はその座標を元の座標に戻す行列であるといえる。

#### 対角行列

対角成分 $d_1, \cdots, d_n$ 以外がすべて 0 の $n \times n$ の正方行列を， $n$ 次の **対角行列 (diagonal matrix)** という。

$$
\boldsymbol{D}=
\begin{pmatrix}
d_1 &     &        & 0   \\
    & d_2 &        &     \\
    &     & \ddots &     \\
0   &     &        & d_n
\end{pmatrix}
$$

この行列 $\boldsymbol{D}$ を $\boldsymbol{D}=\mathrm{diag}(d_1,\cdots,d_n)$ と書く。
対角成分 $d_1, \cdots, d_n$ には0が含まれていてもよい。

NumPy では， `np.diag` に数のリストを渡すことで，そのリストの要素を対角に並べた対角行列を作成できる。

#### 対角化

$n\times n$ の正方行列 $\boldsymbol{A}$ に， $n$ 次対角行列 $\boldsymbol{D}$ と $n$ 次正則行列 $\boldsymbol{P}$ が存在して，

$$
\boldsymbol{P}^{-1}\boldsymbol{A}\boldsymbol{P}=\boldsymbol{D}
$$

とできるとき， $\boldsymbol{D}$ を計算する操作を **対角化 (diagonalization)** といい，
行列 $\boldsymbol{A}$ は対角化可能であるという。

行列 $\boldsymbol{A}$ が対角化可能であるための必要十分条件は，
$\boldsymbol{A}$ が $n$ 個の線形独立な固有ベクトルを持つことである。
このとき， $\boldsymbol{P}$ はそれらの固有ベクトルを列として並べた行列となり，
$\boldsymbol{D}$ は固有値を固有ベクトルに対応する順に並べた対角行列となる。


## 演習

次の表を参考に，基礎・標準・発展から**一つのレベル**を選んでください。
大問1から大問3まで，**同じレベルの問題**に取り組みます。
各大問では，冒頭の説明を読んでから，選んだレベルの3小問に答えてください（計9小問）。

| レベル | 大問1 | 大問2 | 大問3 |
| --- | --- | --- | --- |
| 基礎 | 内積から射影を計算 | 連立一次方程式の解 | 固有ベクトルと固有値 |
| 標準 | 射影行列と残差 | 元の点が一つに決まる条件 | 固有ベクトルによる対角化 |
| 発展 | 射影行列が変わらない条件 | 異なる点が同じ点に移る条件 | 変換を繰り返したときの向き |

**解答の書き方**

[作業リポジトリ](README.md#作業場所と保存先)の `exercise/` に，大問ごとに解答ファイルを一つ作成してください。
ファイル名は，大問1が `exec05_01.py`，大問2が `exec05_02.py`，大問3が `exec05_03.py` です。
各ファイルの先頭に `# 基礎` のように選んだレベルをコメントで書いてください。
各ファイルには，選んだレベルの3小問の解答を書きます。
準備用のコードも，大問の冒頭と選んだレベルの指示に従って，同じファイルに書いてください。

- **手計算**　コードを実行する前に，計算の過程と答えをコメントに書きます。
- **実装**　Pythonで計算し，実行結果を手計算の答えと比べます。
- **考察**　計算結果を根拠に，問いへの答えを1〜2文のコメントにまとめます。

### 大問1　ベクトルの直線への射影

「$\boldsymbol{u}$ への射影」とは，原点を通り $\boldsymbol{u}$ に平行な直線への射影を指します。
この大問では $\boldsymbol{u}=(1,1)^\top$ とします。ベクトルは1次元配列で表し，内積や行列積には `@` を使えます。

```python
import numpy as np

u = np.array([1., 1.])
```

#### 基礎　内積から射影を求める

$\boldsymbol{v}=(4,2)^\top$ を $\boldsymbol{u}$ に射影します。

1. **手計算**　$\boldsymbol{p}=\dfrac{\boldsymbol{u}^\top\boldsymbol{v}}{\boldsymbol{u}^\top\boldsymbol{u}}\boldsymbol{u}$ に値を代入し，射影 $\boldsymbol{p}$ を求めてください。
2. **実装**　`v = np.array([4., 2.])` とします。二つの内積を `@` で計算し，射影を表す配列 `p` を表示してください。
3. **考察**　射影の二つの成分が等しくなるのはなぜですか。$\boldsymbol{u}$ の成分に注目して説明してください。

#### 標準　残差が射影先の直線に直交するかを調べる

$\boldsymbol{v}=(3,1)^\top$ を $\boldsymbol{u}$ に射影します。

1. **手計算**　内積を使って，射影 $\boldsymbol{p}$ を求めてください。
2. **実装**　原点を通り $\boldsymbol{u}$ に平行な直線への射影行列を作ってください。`v = np.array([3., 1.])` とし，このベクトルに射影行列を左から掛けて結果を表示してください。
3. **考察**　残差 $\boldsymbol{v}-\boldsymbol{p}$ と $\boldsymbol{u}$ は直交していますか。残差と $\boldsymbol{u}$ の内積を計算し，その値を根拠に説明してください。

#### 発展　ベクトルの長さや向きと射影行列の関係を調べる

零ベクトルでない $\boldsymbol{z}$ への射影行列を $\boldsymbol{Q}(\boldsymbol{z})$ とします。

1. **手計算**　$a$ を0でない実数とします。射影行列の定義を使って，$\boldsymbol{Q}(a\boldsymbol{u})-\boldsymbol{Q}(\boldsymbol{u})$ を求めてください。
2. **実装**　ベクトル `z` を受け取り，射影行列 $\boldsymbol{Q}(\boldsymbol{z})$ を返す関数 `projector(z)` を書いてください。$a=-3$ とし，この関数で求めた二つの射影行列の差 $\boldsymbol{Q}(a\boldsymbol{u})-\boldsymbol{Q}(\boldsymbol{u})$ を表示してください。
3. **考察**　$a$ が負でも射影先の直線が変わらないのはなぜですか。ベクトルの向きと射影先の直線の関係に注目して説明してください。

### 大問2　線形変換と元の座標

平面上の点を表す列ベクトルに，左から行列を掛けて座標を変換します。
変換後の座標から元の点が一つに決まるかどうかを調べます。
どのレベルでも，次のコードの `import` 文でNumPyを読み込みます。
基礎と標準では次の行列 $\boldsymbol{A}$ を使い，発展では設問に示す行列 $\boldsymbol{B}$ を使います。

```python
import numpy as np

A = np.array([[3., 1.], [1., 3.]])
```

#### 基礎　変換前の点を求める

点 $\boldsymbol{x}=(x_1,x_2)^\top$ は，行列 $\boldsymbol{A}$ による変換で点 $\boldsymbol{b}=(5,7)^\top$ に移ります。

1. **手計算**　$\boldsymbol{A}\boldsymbol{x}=\boldsymbol{b}$ を成分ごとに書くと，$3x_1+x_2=5$，$x_1+3x_2=7$ です。この連立一次方程式を解いて，元の点 $\boldsymbol{x}$ を求めてください。
2. **実装**　変換後の座標を配列 `b` に格納し，`np.linalg.solve(A, b)` で変換前の座標を求めて表示してください。
3. **考察**　変換後の第1成分 $5$ を $3$ で割っても，$x_1$ が求まらないのはなぜですか。連立一次方程式の最初の式を使って説明してください。

#### 標準　変換後の点から元の座標を求める

点 $\boldsymbol{x}$ は，行列 $\boldsymbol{A}$ による変換で点 $\boldsymbol{b}=(7,5)^\top$ に移ります。

1. **手計算**　連立一次方程式を立てて解き，変換前の点 $\boldsymbol{x}$ を求めてください。
2. **実装**　行列と変換後の座標を受け取り，変換前の座標を返す関数を書いてください。この関数に行列 `A` と点 $\boldsymbol{b}$ の座標を渡し，結果を表示してください。
3. **考察**　変換後の点から元の点が一意に決まるのはなぜですか。$\det\boldsymbol{A}=8$ であることを踏まえ，逆行列が存在する条件を使って説明してください。

#### 発展　異なる点が同じ点に移る変換を調べる

行列 $\boldsymbol{B}=\begin{pmatrix}1&2\\2&4\end{pmatrix}$ を使います。
二つの点 $\boldsymbol{x}=(1,2)^\top$ と $\boldsymbol{y}=(3,t)^\top$ をそれぞれ $\boldsymbol{B}$ で変換します。

1. **手計算**　$\boldsymbol{B}\boldsymbol{x}=\boldsymbol{B}\boldsymbol{y}$ となる $t$ を求めてください。
2. **実装**　$-2$ から $3$ までの整数を一つずつ $t$ に代入し，変換後の二つの点が一致する $t$ だけを表示してください。比較には `np.allclose` を使えます。
3. **考察**　変換後の点から元の点を特定できないのはなぜですか。$\boldsymbol{B}$ の二つの列ベクトルの関係から説明してください。

### 大問3　固有ベクトルと線形変換

行列 $\boldsymbol{A}$ を掛けたとき，固有ベクトル $\boldsymbol{u}$ と $\boldsymbol{w}$ がそれぞれどう変わるかを調べます。
次のコードの `u`，`w`，`A` は，それぞれ $\boldsymbol{u}$，$\boldsymbol{w}$，$\boldsymbol{A}$ を表します。

```python
import numpy as np

u = np.array([1., 1.])
w = np.array([1., -1.])
A = np.array([[3., 1.], [1., 3.]])
```

`np.column_stack([u, w])` は，`u` と `w` をこの順に列として並べた行列を作ります。
行列積には `@` を使えます。

#### 基礎　変換によって固有ベクトルは何倍になるか

行列 $\boldsymbol{P}$ の第1列を $\boldsymbol{u}$，第2列を $\boldsymbol{w}$ とします。

1. **手計算**　$\boldsymbol{A}\boldsymbol{w}$ を計算し，$\boldsymbol{w}$ の何倍になるかを求めてください。
2. **実装**　`P = np.column_stack([u, w])` とします。`np.linalg.inv(P)` と行列積を使って $\boldsymbol{P}^{-1}\boldsymbol{A}\boldsymbol{P}$ を計算し，右下の成分を表示してください。この値を手計算で求めた倍率と比べてください。
3. **考察**　$\boldsymbol{w}$ に対応する固有値が対角行列の右下に現れるのはなぜですか。$\boldsymbol{P}$ の列の順序に注目して説明してください。

#### 標準　固有ベクトルを基底にして線形変換を表す

$\boldsymbol{A}$ の固有ベクトル $\boldsymbol{u},\boldsymbol{w}$ を，この順に列として並べた行列を $\boldsymbol{P}$ とします。

1. **手計算**　$\boldsymbol{A}\boldsymbol{u}=\lambda\boldsymbol{u}$ を満たす固有値 $\lambda$ を求めてください。
2. **実装**　`u` と `w` から `P` を作り，$\boldsymbol{P}^{-1}\boldsymbol{A}\boldsymbol{P}$ を表示してください。左上の成分と，手計算で求めた $\lambda$ を比べてください。
3. **考察**　実装で表示した行列では，対角成分以外がすべて0になるのはなぜですか。各固有ベクトルに $\boldsymbol{A}$ を掛けると，その向きがどうなるかに注目して説明してください。

#### 発展　変換を繰り返すとベクトルの向きはどう変わるか

$\boldsymbol{u}+\boldsymbol{w}$ に $\boldsymbol{A}$ を3回掛けた結果を $a\boldsymbol{u}+b\boldsymbol{w}$ と書きます。

1. **手計算**　二つの固有値を使って，変換後の係数の比 $a/b$ を求めてください。
2. **実装**　`u + w` に行列 `A` を3回掛けてください。変換後のベクトルを `u` と `w` の線形結合で表します。連立一次方程式を解いて二つの係数を求め，その比 $a/b$ を表示してください。
3. **考察**　さらに同じ変換を繰り返すと，ベクトルの向きは $\boldsymbol{u}$ と $\boldsymbol{w}$ のどちらの向きに近づきますか。係数の比の変化をもとに説明してください。

## 詰まったときに見る資料

- [第5回　ベクトルの射影と射影行列](#5-射影)
- [NumPy　連立一次方程式を解く（`np.linalg.solve`）](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html)
- [NumPy　固有値と固有ベクトルを求める（`np.linalg.eig`）](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html)
- [Matplotlib　ベクトルを矢印で描く（`Axes.quiver`）](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.quiver.html)
