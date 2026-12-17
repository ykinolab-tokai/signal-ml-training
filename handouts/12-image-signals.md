# 第12回 画像信号

## この回の目標

画像を 2 次元信号として読み書き・表示し，空間領域と周波数領域の表現を対応づけられる。

## 解説

この回では，第7回，第8回，第10回で 1 次元の離散時間信号に対して扱った信号の演算，DFT，線形時不変システムを，画像という 2 次元の信号に広げる。
画像の読み書きには Python のライブラリ **Pillow** を，2 次元の畳み込みには SciPy の信号処理モジュール `scipy.signal` を使う。
どちらも授業用の環境定義に含まれる。
[共通手順](README.md#python環境の準備更新と演習の実行) に従い，環境の同期と演習の実行は作業リポジトリで行い，実行時には作業リポジトリ内の `.venv` を有効にする。
各関数の詳細は，[Pillow documentation](https://pillow.readthedocs.io/en/stable/) と [SciPy signal processing](https://docs.scipy.org/doc/scipy/reference/signal.html) で調べられる。
コード例と演習では，教材リポジトリの [data/](../data/) にある `cat.png` を，作業リポジトリの `data/cat.png` に保存して使う（[共通手順](README.md#作業場所と保存先)）。
スクリプトの先頭には，次の処理を書く。

```python
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import signal
from pathlib import Path

figure_dir = Path("outputs/exec12")
figure_dir.mkdir(parents=True, exist_ok=True)
```

Pillow は，Python からは `PIL` という名前でインポートする。
`from PIL import Image` は，画像を扱う `Image` モジュールを読み込む。
`from scipy import signal` と書くと，`scipy.signal.convolve2d` のような関数を `signal.convolve2d` と書いて呼び出せる。
以下のコード例は，このコードに続けて書いて実行する。

### 1. 画像の表現

画像は，縦と横の空間座標を独立変数とし，その位置の光の強さ（明るさ）を値とする 2 次元信号として表せる。
すなわち，画像は，座標 $(n_1, n_2)$ における明るさを表す信号 $x[n_1, n_2]$ である。
画像を構成する 1 つ 1 つの点を **画素 (pixel)** といい，$x[n_1, n_2]$ を **画素値 (pixel value)** という。
画像を扱う場合，$n_1$ を行方向の空間座標（下向きに増える），$n_2$ を列方向の空間座標（右向きに増える）とし，原点 $(n_1, n_2) = (0, 0)$ を画像の左上隅に置くことが一般的である。
高さ $N_1$ 画素，幅 $N_2$ 画素の画像では，$n_1 = 0, 1, \ldots, N_1 - 1$，$n_2 = 0, 1, \ldots, N_2 - 1$ である。

画素値は整数や浮動小数点数で表す。
整数を用いる場合には $[0, 255]$ の範囲で，浮動小数点数を用いる場合には $[0, 1]$ の範囲で扱うことが多く，どちらも最小値が黒，最大値が白を表す。
一方，信号処理の理論を考えるうえでは，画素値を複素数とする方が便利である。
第4節の 2 次元 DFT のように，複素正弦波を使った計算では，結果が複素数になるからである。

カラー画像は，赤 (red)，緑 (green)，青 (blue) のそれぞれに対応する 3 つの画素値 $x_r[n_1, n_2]$，$x_g[n_1, n_2]$，$x_b[n_1, n_2]$ で表すことが多い。
このように RGB の組み合わせで表した画像を **RGB 画像 (RGB image)** という。
各画素が持つ値の種類を **チャネル (channel)** といい，RGB 画像は 3 チャネルの 2 次元信号である。
これに対し，各画素が 1 つの画素値 $x[n_1, n_2]$ だけを持つ画像を **グレースケール画像 (grayscale image)** という。

#### 画像の読み込み

画像をファイルから読み込むには，Pillow の `Image.open` 関数を使う。
`Image.open` は，画像を表す `PIL.Image.Image` クラスのオブジェクト（以下，`Image` オブジェクト）を返す。
`Image` オブジェクトの `mode` 属性は画素値の表し方を，`size` 属性は画像の大きさを表す。
次の例では，`data/cat.png` を読み込み，その一部を切り出して NumPy 配列に変換する。

```python
img = Image.open("data/cat.png")
print(img.mode)                          # RGB

patch = img.crop((600, 400, 760, 520))   # (left, upper, right, lower)
print(patch.size)                        # (160, 120)
patch_arr = np.array(patch)
print(patch_arr.shape, patch_arr.dtype)  # (120, 160, 3) uint8
print(np.array_equal(patch_arr, np.array(img)[400:520, 600:760]))  # True
```

`mode` が `"RGB"` の画像は，各チャネルの値を 8 ビットの整数で表した RGB 画像である。
グレースケール画像の `mode` は `"L"` である。
`crop` は，左端，上端，右端，下端の座標を並べたタプル `(left, upper, right, lower)` で指定した長方形の領域を切り出す。
右端と下端の座標の画素は，切り出す領域に含まれない。
`size` は `(幅, 高さ)` の順のタプルであり，`patch` は幅 160 画素，高さ 120 画素の画像である。
`np.array(patch)` は，`Image` オブジェクトを NumPy 配列に変換する。
RGB 画像を変換した配列の形は `(高さ, 幅, チャネル数)`，すなわち $(N_1, N_2, 3)$ である。
`dtype` の `uint8` は，0 から 255 までの整数を表す 8 ビットの符号なし整数の型である。
`patch_arr[:, :, 0]` が赤，`patch_arr[:, :, 1]` が緑，`patch_arr[:, :, 2]` が青のチャネルの画素値を表す。

Pillow の座標は（横，縦）の順であるのに対し，NumPy の添字は `[行, 列]`，すなわち（縦，横）の順である。
最後の行では，`crop((600, 400, 760, 520))` で切り出した領域が，配列の `[400:520, 600:760]` と同じであることを確かめている。
`size` と `shape` で縦と横の順が逆になることは，典型的な見落としである。
また，配列の形を `(高さ, 幅, チャネル数)` とするのは Pillow や Matplotlib の規則であり，第20回で扱うように，PyTorch では `(チャネル数, 高さ, 幅)` の順にする。

#### グレースケール画像への変換

`convert("L")` は，RGB 画像をグレースケール画像に変換する。
Pillow は，各画素の赤，緑，青の値 $R$，$G$，$B$ から次の式で明るさ $L$ を計算し，整数に丸める。

$$
L = 0.299R + 0.587G + 0.114B
$$

3 つの係数は正で，和は 1 である。
このため，$L$ は $R$，$G$，$B$ のうち最小の値以上，最大の値以下になる。
緑の係数が最も大きいのは，人の目が緑の光を最も明るく感じるからである。

```python
gray_patch = np.array(patch.convert("L"))
print(gray_patch.shape, gray_patch.dtype)  # (120, 160) uint8
print(patch_arr[0, 0], gray_patch[0, 0])   # [127 109  87] 112
```

グレースケール画像を変換した配列は，チャネルの軸を持たない形 $(N_1, N_2)$ の 2 次元配列になる。
左上の画素の値 112 は，$0.299 \times 127 + 0.587 \times 109 + 0.114 \times 87 = 111.874$ を丸めたものである。
ただし，式の値の小数部分がちょうど 0.5 になる画素では，Pillow の内部の計算方法により，切り上げと切り捨てのどちらになるかが画素によって異なる。

#### 画像の保存と NumPy 配列からの変換

NumPy 配列を `Image` オブジェクトに変換するには `Image.fromarray` を，`Image` オブジェクトをファイルに保存するには `save` メソッドを使う。
`Image.fromarray` は，形 $(N_1, N_2)$ の `uint8` 型の配列からは `mode` が `"L"` の画像を，形 $(N_1, N_2, 3)$ の `uint8` 型の配列からは `mode` が `"RGB"` の画像を作る。
次の例では，左端の黒から右端の白へ明るさが変わる画像を作って保存し，読み込み直す。

```python
ramp = np.tile(np.linspace(0.0, 1.0, 256), (64, 1))  # values in [0, 1]
print(ramp.shape)                                     # (64, 256)
ramp_u8 = np.clip(np.round(255 * ramp), 0, 255).astype(np.uint8)
ramp_img = Image.fromarray(ramp_u8)
print(ramp_img.mode, ramp_img.size)                   # L (256, 64)
ramp_img.save(figure_dir / "session12_example_ramp.png")
loaded = np.array(Image.open(figure_dir / "session12_example_ramp.png"))
print(np.array_equal(loaded, ramp_u8))                # True
```

`np.tile(a, (64, 1))` は，1 次元配列 `a` を縦に 64 回並べた 2 次元配列を返す。
区間 $[0, 1]$ の浮動小数点数で表した画素値を保存するときは，255 倍して `np.round` で丸め，`np.clip` で区間 $[0, 255]$ に収めてから，`astype(np.uint8)` で `uint8` 型に変換する。
`astype` は小数部分を切り捨てるので，最も近い整数に丸めたい場合は先に `np.round` を使う。
`save` は，ファイル名の拡張子（ここでは `.png`）から保存の形式を決める。
PNG は画素値を変えずに保存する形式なので，読み込み直した配列は保存前の配列と一致する。
`Image.fromarray` に渡す配列は，原則として `uint8` 型にしておく。
例えば，`float64` 型の 2 次元配列を渡すと `mode` が `"F"`（浮動小数点数）の画像になり，PNG として保存できない。

#### uint8 型の計算

`uint8` 型の配列どうしの計算や，`uint8` 型の配列と整数の計算の結果は，`uint8` 型のままになる。
このため，結果が 0 から 255 までの範囲を超えると，256 で割った余りの値になる。
この現象を **オーバーフロー (overflow)** という。

```python
pixels = np.array([20, 120, 240], dtype=np.uint8)
print(pixels + 30)  # [ 50 150  14]
print(pixels - 30)  # [246  90 210]

y = 1.2 * pixels.astype(np.float64) - 30
print(y)                                              # [ -6. 114. 258.]
print(np.clip(np.round(y), 0, 255).astype(np.uint8))  # [  0 114 255]
```

$240 + 30 = 270$ は $270 - 256 = 14$ に，$20 - 30 = -10$ は $-10 + 256 = 246$ になっている。
画素値を計算で変えるときは，`astype(np.float64)` で `float64` 型に変換してから計算し，最後に丸めて区間 $[0, 255]$ にクリップしてから `uint8` 型に戻す。
クリップせずに `astype(np.uint8)` で変換すると，範囲外の値が意図しない値に変わる。

#### 画像の表示

画像を表示するには，Matplotlib の `imshow` を使う。
`imshow` には，`Image` オブジェクトも NumPy 配列も渡せる。
形 $(N_1, N_2, 3)$ の `uint8` 型の配列は，各画素の値がそのまま RGB の色として表示される。
一方，2 次元配列は，値の大小を **カラーマップ (colormap)** によって色に対応づけて表示される。
既定のカラーマップは紫から黄色に変わる `viridis` なので，グレースケール画像を白黒で表示するには `cmap="gray"` を指定する。
また，既定では配列の最小値と最大値がカラーマップの両端（`cmap="gray"` では黒と白）に対応づけられるため，画素値の範囲が狭い画像はコントラストを強めて表示される。
画素値そのものの明るさで表示するには，`vmin=0, vmax=255` を指定して，0 を黒，255 を白に固定する。

```python
darker = gray_patch // 2
fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
axes[0].imshow(patch_arr)
axes[0].set_title("RGB")
axes[1].imshow(gray_patch, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("gray, vmin=0, vmax=255")
axes[2].imshow(darker, cmap="gray")
axes[2].set_title("gray // 2, default range")
axes[3].imshow(darker, cmap="gray", vmin=0, vmax=255)
axes[3].set_title("gray // 2, vmin=0, vmax=255")
for ax in axes:
    ax.set_xlabel("n2")
    ax.set_ylabel("n1")
fig.tight_layout()
fig.savefig(figure_dir / "session12_example_display.png")
plt.show()
plt.close(fig)
```

`imshow` は，行の番号 $n_1$ を下向きの縦軸に，列の番号 $n_2$ を横軸にとって表示するので，軸の目盛りから画素の座標を読み取れる。
目盛りが不要な場合は，`ax.axis("off")` で軸を非表示にする。
`gray_patch // 2` は，すべての画素値を半分にした暗い画像である。
3 枚目は `vmin` と `vmax` を指定していないため，最小値と最大値が黒と白に対応づけられ，2 枚目とほとんど同じ明るさに見える。
4 枚目のように `vmin=0, vmax=255` を指定すると，画素値が半分になって暗くなったことが表示に反映される。
画像の明るさを比べる図では，`vmin` と `vmax` を固定する。
表示の詳細は [Matplotlib image tutorial](https://matplotlib.org/stable/tutorials/images.html) にある。

### 2. 2次元信号

信号処理の理論を考えるうえで重要な 2 次元信号として，単位インパルス信号と複素正弦波を紹介する。

#### 単位インパルス信号

次の信号 $\delta[n_1, n_2]$ を，2 次元の **単位インパルス信号 (unit impulse signal)** という。

$$
\delta[n_1, n_2] = \begin{cases}
1 & n_1 = 0, n_2 = 0 \\
0 & \text{otherwise}
\end{cases}
$$

1 次元の場合（第10回）と同様に，任意の 2 次元信号は，シフトした単位インパルス信号の重み付き和として表せる。

$$
x[n_1, n_2] = \sum_{k_1=-\infty}^{\infty} \sum_{k_2=-\infty}^{\infty} x[k_1, k_2]\, \delta[n_1 - k_1, n_2 - k_2]
$$

この式は，第5節で線形シフト不変システムの入出力関係を導くときに使う。

#### 複素正弦波

次の信号を，2 次元の **複素正弦波 (complex sinusoid)** という。

$$
e^{j (\omega_1 n_1 + \omega_2 n_2)}
$$

ここで，$\omega_1$，$\omega_2$ は，それぞれ $n_1$ 方向，$n_2$ 方向の **空間角周波数 (spatial angular frequency)** であり，単位は rad/画素である。
指数法則より，2 次元複素正弦波は，$n_1$ 方向の 1 次元複素正弦波と $n_2$ 方向の 1 次元複素正弦波の積で表せる。

$$
e^{j (\omega_1 n_1 + \omega_2 n_2)} = e^{j \omega_1 n_1} e^{j \omega_2 n_2}
$$

また，オイラーの公式より，2 次元複素正弦波は次のように表せる。

$$
e^{j (\omega_1 n_1 + \omega_2 n_2)} = \cos(\omega_1 n_1 + \omega_2 n_2) + j \sin(\omega_1 n_1 + \omega_2 n_2)
$$

$\cos(\omega_1 n_1 + \omega_2 n_2)$ や $\sin(\omega_1 n_1 + \omega_2 n_2)$ を，**2 次元正弦波 (2-D sinusoid)** という。

#### 2次元正弦波の縞模様

2 次元正弦波の値は，位相 $\omega_1 n_1 + \omega_2 n_2$ だけで決まる。
このため，位相が等しい点を結んだ直線 $\omega_1 n_1 + \omega_2 n_2 = c$（$c$ は定数）の上では値が等しく，画像として表示すると，この直線に沿った縞模様が現れる。
縞の伸びる向きは，ベクトル $(\omega_1, \omega_2)$ と直交する。
$n_1$ が 1 増えると位相は $\omega_1$ だけ変化するので，$|\omega_1|$ が大きいほど，$n_1$ 方向に沿って明暗が速く入れ替わる。
特に，正の整数 $P$ を使って $\omega_1 = 2\pi/P$ と表せるときは，$n_1$ 方向に $P$ 画素ごとに同じ値を繰り返す（$n_2$ 方向も同様である）。
また，$n_1$，$n_2$ は整数なので，第7回の離散時間信号と同様に，$\omega_1$ を $\omega_1 + 2\pi$ に置き換えても同じ信号になる。
このため，空間角周波数は $-\pi \le \omega_1 < \pi$，$-\pi \le \omega_2 < \pi$ の範囲で考えれば十分である。

```python
N1, N2 = 48, 64
n1 = np.arange(N1)
n2 = np.arange(N2)
n1_grid, n2_grid = np.meshgrid(n1, n2, indexing="ij")
print(n1_grid.shape, n2_grid.shape)  # (48, 64) (48, 64)
print(n1_grid[:2, :3].tolist(), n2_grid[:2, :3].tolist())  # [[0, 0, 0], [1, 1, 1]] [[0, 1, 2], [0, 1, 2]]

w1, w2 = 2 * np.pi / 12, 2 * np.pi / 32
wave = np.cos(w1 * n1_grid + w2 * n2_grid)
print(np.allclose(wave[12:, :], wave[:-12, :]))  # True
print(np.allclose(wave[:, 32:], wave[:, :-32]))  # True

fig, ax = plt.subplots()
ax.imshow(wave, cmap="gray", vmin=-1, vmax=1)
ax.set_title("cos(2 pi n1 / 12 + 2 pi n2 / 32)")
ax.set_xlabel("n2")
ax.set_ylabel("n1")
fig.savefig(figure_dir / "session12_example_sinusoid.png")
plt.show()
plt.close(fig)
```

`np.meshgrid(n1, n2, indexing="ij")` は，形 $(N_1, N_2)$ の 2 つの配列を返す。
`n1_grid[i, j]` は `n1[i]` に，`n2_grid[i, j]` は `n2[j]` に等しいので，`w1 * n1_grid + w2 * n2_grid` で，すべての画素の位相 $\omega_1 n_1 + \omega_2 n_2$ を `for` 文を使わずに計算できる。
`indexing` を指定しない `np.meshgrid(n1, n2)` は形 $(N_2, N_1)$ の配列を返し，1 つ目の配列では `n1` の値が横に並ぶので，$n_1$ と $n_2$ の役割が入れ替わる。
画像が正方形のときは配列の形が変わらないためエラーにならず，縦と横が入れ替わった図になる点に注意する。
`wave[12:, :]` と `wave[:-12, :]` は，$n_1$ 方向に 12 画素ずれた位置どうしを並べた配列である。
したがって，1 つ目の `np.allclose` の結果は，$n_1$ 方向に 12 画素ごとに同じ値を繰り返すことを表す。
同様に，2 つ目の結果は，$n_2$ 方向に 32 画素ごとに同じ値を繰り返すことを表す。
図では，縞がベクトル $(\omega_1, \omega_2) = (2\pi/12, 2\pi/32)$ と直交する向き，すなわち右上がりの向きに伸びている。

### 3. 2次元信号の演算

2 次元信号に対しても，第7回で 1 次元信号に対して扱った演算と同様の基本演算が定義される。
以下では，信号はすべての整数の組 $(n_1, n_2)$ で定義されているものとして式を書き，画像の配列として計算するときの注意をあわせて説明する。

#### シフト

信号を平行移動させる演算を **シフト (shift)** という。

$$
y[n_1, n_2] = x[n_1 - k_1, n_2 - k_2]
$$

ここで，$k_1, k_2 \in \mathbb{Z}$ はシフト量である。
$x$ の位置 $(m_1, m_2)$ の値は $y$ の位置 $(m_1 + k_1, m_2 + k_2)$ に移るので，$k_1 > 0$ なら下へ，$k_2 > 0$ なら右へ移動する。

#### 反転

信号の座標の向きを逆にする演算を **反転 (reflection)** という。

$$
y[n_1, n_2] = x[-n_1, n_2], \qquad y[n_1, n_2] = x[n_1, -n_2]
$$

左の式は $n_1$ の向きを逆にする上下の反転，右の式は $n_2$ の向きを逆にする左右の反転である。

#### 拡大・縮小

信号を伸び縮みさせる演算は，次式で表される。

$$
y[n_1, n_2] = x[a n_1, a n_2]
$$

ここで，$a > 0$ は定数であり，$a n_1$ または $a n_2$ が整数でない場合は $x[a n_1, a n_2] = 0$ とする。
$x$ の位置 $(a n_1, a n_2)$ の値が $y$ の位置 $(n_1, n_2)$ に移るので，$y$ は $x$ を $1/a$ 倍に拡大・縮小した信号である。
つまり，$a > 1$ なら縮小，$0 < a < 1$ なら拡大になる。
例えば，$a = 2$ のときは，$x$ の偶数番目の行と列の値だけを取り出して並べた信号になる。
$a = 1/2$ のときは，$n_1$ と $n_2$ がともに偶数の位置に $x$ の値を並べ，それ以外の位置を 0 とした信号になる。
縦と横で異なる倍率を使う場合は，$y[n_1, n_2] = x[a_1 n_1, a_2 n_2]$ とする。

#### 配列による計算

NumPy では，シフト，反転，$a = 2$ の縮小を，次のように計算できる。

```python
small = np.arange(12).reshape(3, 4)
print(np.roll(small, shift=(1, 2), axis=(0, 1)))
print(small[::-1, :])
print(small[::2, ::2])
```

```text
[[10 11  8  9]
 [ 2  3  0  1]
 [ 6  7  4  5]]
[[ 8  9 10 11]
 [ 4  5  6  7]
 [ 0  1  2  3]]
[[ 0  2]
 [ 8 10]]
```

`np.roll(x, shift=(k1, k2), axis=(0, 1))` は，配列を下へ $k_1$，右へ $k_2$ だけずらし，配列の端からはみ出した要素を反対側の端から戻す。
これは第7回で扱った巡回シフトを 2 次元にしたものであり，式で書くと $y[n_1, n_2] = x[(n_1 - k_1) \bmod N_1, (n_2 - k_2) \bmod N_2]$ である。
ここで，$m \bmod N$ は $m$ を $N$ で割った余り（0 以上 $N$ 未満）を表す。
画像の範囲外の値を 0 とみなしてシフトの式を適用すると，はみ出した画素は失われ，空いた部分は 0 になるので，画像の端の付近で `np.roll` の結果とは異なる。
`small[::-1, :]` は行の順番を逆にした上下の反転，`small[:, ::-1]` は列の順番を逆にした左右の反転である。
`small[::2, ::2]` は偶数番目の行と列だけを取り出すので，$a = 2$ の縮小 $y[n_1, n_2] = x[2n_1, 2n_2]$ にあたる。

#### 回転

信号を原点のまわりに角度 $\theta$ だけ回転させる演算は，次式で表される。

$$
y[n_1, n_2] = x[m_1, m_2], \qquad
\begin{pmatrix} m_1 \\ m_2 \end{pmatrix}
= \boldsymbol{R}(\theta) \begin{pmatrix} n_1 \\ n_2 \end{pmatrix}, \qquad
\boldsymbol{R}(\theta) = \begin{pmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{pmatrix}
$$

この式は，出力 $y$ の各位置 $(n_1, n_2)$ について，入力 $x$ のどの位置 $(m_1, m_2)$ の値を持ってくるかを表している。
$\boldsymbol{R}(\theta)$ の逆行列は $\boldsymbol{R}(-\theta)$ なので，入力の位置 $(m_1, m_2)$ にあった値は，出力の位置 $\boldsymbol{R}(-\theta)(m_1, m_2)^\top$ に移る。
$n_1$ 軸を下向き，$n_2$ 軸を右向きにとって表示すると，$\theta > 0$ のとき，この変換は反時計回りの回転になる。
一般に $(m_1, m_2)$ は整数にならないので，画像の回転では，次の「幾何変換」で説明する補間が必要になる。

#### 幾何変換

整数の座標 $(n_1, n_2)$ を実数の座標 $(m_1, m_2)$ に対応させる写像 $f$ を使って

$$
y[n_1, n_2] = x[m_1, m_2], \qquad
\begin{pmatrix} m_1 \\ m_2 \end{pmatrix} = f\left( \begin{pmatrix} n_1 \\ n_2 \end{pmatrix} \right)
$$

で与えられる変換を，**幾何変換 (geometric transformation)** という。
$f$ が次の形で与えられるとき，**射影変換 (projective transformation)** という。

$$
\begin{pmatrix} u_1 \\ u_2 \\ w \end{pmatrix}
= \begin{pmatrix} a_{11} & a_{12} & a_{13} \\ a_{21} & a_{22} & a_{23} \\ a_{31} & a_{32} & a_{33} \end{pmatrix}
\begin{pmatrix} n_1 \\ n_2 \\ 1 \end{pmatrix}, \qquad
m_1 = \frac{u_1}{w}, \quad m_2 = \frac{u_2}{w}
$$

$a_{31} = a_{32} = 0$，$a_{33} = 1$ の場合は $w = 1$ となり，$(m_1, m_2)$ は $(n_1, n_2)$ の 1 次式で表される。
この場合を **アフィン変換 (affine transformation)** という。
アフィン変換のうち，左上の 2 行 2 列の部分

$$
\boldsymbol{A} = \begin{pmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{pmatrix}
$$

が 0 でない実数 $s$ と回転行列 $\boldsymbol{R}(\theta)$ を用いて $\boldsymbol{A} = s\boldsymbol{R}(\theta)$ と表される場合を，**相似変換 (similarity transformation)** という。
相似変換はアフィン変換の，アフィン変換は射影変換の，射影変換は幾何変換の特別な場合である。
シフト，反転，拡大・縮小，回転は，いずれもアフィン変換の特別な場合である。

幾何変換の $(m_1, m_2)$ は一般に整数にならないので，整数の座標の画素値から，実数の座標での値を求める必要がある。
この処理を **補間 (interpolation)** という。
**最近傍補間 (nearest-neighbor interpolation)** は，$(m_1, m_2)$ に最も近い整数の座標の画素値をそのまま使う。
**双線形補間 (bilinear interpolation)** は，$(m_1, m_2)$ を囲む 4 つの画素の値を，$(m_1, m_2)$ との距離に応じた重みで平均する。
$(m_1, m_2)$ が入力の画像の範囲外になる出力の画素には，0 などの決まった値を入れる。
出力の各画素から入力の位置を求める向きに計算すると，出力のすべての画素に値が 1 つずつ定まる。
逆に，入力の各画素を出力の位置に移す向きに計算すると，値が入らない出力の画素や，複数の値が重なる出力の画素が生じる。

Pillow の `rotate(angle)` は，画像の中心のまわりに `angle` 度だけ反時計回りに回転した画像を返す。
引数 `resample` で補間の方法を選べ，既定は最近傍補間（`Image.Resampling.NEAREST`）である。
既定では出力の大きさは入力と同じであり，`expand=True` を指定すると，回転した画像全体が収まるように出力が大きくなる。
入力の範囲外を参照する部分は，既定では 0（黒）で埋められる。

```python
bar = np.zeros((60, 90), dtype=np.uint8)
bar[10:50, 20:30] = 255  # vertical bar
bar[40:50, 20:70] = 255  # horizontal bar
bar_img = Image.fromarray(bar)
rot_nearest = bar_img.rotate(20)
rot_bilinear = bar_img.rotate(20, resample=Image.Resampling.BILINEAR, expand=True)
print(rot_nearest.size, rot_bilinear.size)        # (90, 60) (106, 88)
print(np.unique(np.array(rot_nearest)).tolist())  # [0, 255]
print(np.unique(np.array(rot_bilinear)).size)     # 135

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
axes[0].imshow(bar, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("original")
axes[1].imshow(rot_nearest, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("rotate(20), nearest")
axes[2].imshow(rot_bilinear, cmap="gray", vmin=0, vmax=255)
axes[2].set_title("rotate(20), bilinear, expand")
fig.tight_layout()
fig.savefig(figure_dir / "session12_example_rotate.png")
plt.show()
plt.close(fig)
```

`rot_nearest` では，L 字形が画像の中心のまわりに反時計回りに 20° 回転している。
最近傍補間は入力の画素値をそのまま使うので，画素値は 0 と 255 の 2 種類だけであり，斜めになった輪郭は階段状になる。
双線形補間を使った `rot_bilinear` では，輪郭の付近に 0 と 255 の間の値が現れ（画素値は 135 種類），輪郭がなめらかに見える。
`expand=True` を指定した `rot_bilinear` の大きさは `(106, 88)` に広がり，回転した図形の全体が収まっている。
`rotate` が返す画像の `size` も，`(幅, 高さ)` の順である。

#### 振幅スケーリング・オフセット

画素値を定数倍して定数を加える演算は，次式で表される。

$$
y[n_1, n_2] = a\, x[n_1, n_2] + b
$$

ここで，$a$ は振幅の倍率（負の数なら明暗が反転する），$b$ はオフセット（振幅方向の平行移動量）である。
画像では，$b > 0$ で全体が明るくなり，$|a| > 1$ で画素値の差が広がってコントラストが強くなる。
`uint8` 型の画像に適用するときは，第1節で説明したように，`float64` 型に変換して計算し，丸めて区間 $[0, 255]$ にクリップしてから `uint8` 型に戻す。

#### 2つの信号の演算

2 つの 2 次元信号 $x_1$，$x_2$ の和と積は，同じ位置の値どうしの和と積として定義される。

$$
y[n_1, n_2] = x_1[n_1, n_2] + x_2[n_1, n_2], \qquad y[n_1, n_2] = x_1[n_1, n_2]\, x_2[n_1, n_2]
$$

$x_1$ と $x_2$ の **内積 (inner product)** は，次式で定義される。

$$
\langle x_1, x_2 \rangle = \sum_{n_1=-\infty}^{\infty} \sum_{n_2=-\infty}^{\infty} \overline{x_1[n_1, n_2]}\, x_2[n_1, n_2]
$$

ここで，$\overline{z}$ は複素数 $z$ の複素共役を表す。
画像のように有限の範囲だけで値を持つ信号では，範囲外の値を 0 とみなし，和は画像の範囲だけでとる。

$x_1$ と $x_2$ の **畳み込み (convolution)** と **相関 (correlation)** は，それぞれ次式で定義される。

$$
(x_1 * x_2)[n_1, n_2] = \sum_{k_1=-\infty}^{\infty} \sum_{k_2=-\infty}^{\infty} x_1[k_1, k_2]\, x_2[n_1 - k_1, n_2 - k_2]
$$

$$
(x_1 \star x_2)[n_1, n_2] = \sum_{k_1=-\infty}^{\infty} \sum_{k_2=-\infty}^{\infty} \overline{x_1[k_1, k_2]}\, x_2[n_1 + k_1, n_2 + k_2]
$$

畳み込みでは，一方の信号の座標の向きを上下左右とも逆にしてからずらして積和をとるのに対し，相関では向きを変えずにずらして積和をとる。
相関 $(x_1 \star x_2)[n_1, n_2]$ は，$x_1$ と，$x_2$ を $(-n_1, -n_2)$ だけシフトした信号との内積である。
畳み込みは，第5節で線形シフト不変システムの出力を表すために使う。

### 4. 2次元DFT

#### 2次元DFTと逆DFT

1 次元の場合（第8回）と同様に，大きさ $N_1 \times N_2$ の 2 次元信号は，次の複素正弦波の線形結合として表せる。

$$
\phi_{k_1, k_2}[n_1, n_2] = e^{j 2\pi (k_1 n_1 / N_1 + k_2 n_2 / N_2)}, \qquad k_1 = 0, \ldots, N_1 - 1, \quad k_2 = 0, \ldots, N_2 - 1
$$

$n_1 = 0, \ldots, N_1 - 1$，$n_2 = 0, \ldots, N_2 - 1$ の範囲で内積をとると，これらの複素正弦波は互いに直交し，$\langle \phi_{k_1, k_2}, \phi_{k_1, k_2} \rangle = N_1 N_2$ である。
各複素正弦波の係数 $X[k_1, k_2]$ を求める変換を **2 次元離散フーリエ変換 (2-D discrete Fourier transform, 2-D DFT)**，係数から信号を求める変換を **2 次元逆離散フーリエ変換 (2-D inverse DFT)** という。

$$
X[k_1, k_2] = \langle \phi_{k_1, k_2}, x \rangle = \sum_{n_1=0}^{N_1-1} \sum_{n_2=0}^{N_2-1} x[n_1, n_2]\, e^{-j 2\pi (k_1 n_1 / N_1 + k_2 n_2 / N_2)}
$$

$$
x[n_1, n_2] = \frac{1}{N_1 N_2} \sum_{k_1=0}^{N_1-1} \sum_{k_2=0}^{N_2-1} X[k_1, k_2]\, e^{j 2\pi (k_1 n_1 / N_1 + k_2 n_2 / N_2)}
$$

$X[k_1, k_2]$ は，空間角周波数 $(\omega_1, \omega_2) = (2\pi k_1/N_1, 2\pi k_2/N_2)$ の複素正弦波の成分を表す。
1 次元の場合と同様に，$|X[k_1, k_2]|$ を振幅スペクトル，$\angle X[k_1, k_2]$ を位相スペクトルという。
$X[k_1, k_2]$ は $k_1$ について周期 $N_1$，$k_2$ について周期 $N_2$ を持つ。
このため，$k_1 \ge N_1/2$ の成分は，負の空間角周波数 $2\pi(k_1 - N_1)/N_1$ の成分とみなせる（$k_2$ も同様である）。

#### 行と列に分けた計算

2 次元 DFT の式の指数関数は $e^{-j 2\pi k_1 n_1 / N_1}$ と $e^{-j 2\pi k_2 n_2 / N_2}$ の積に分けられるので，次のように書き直せる。

$$
X[k_1, k_2] = \sum_{n_1=0}^{N_1-1} \left( \sum_{n_2=0}^{N_2-1} x[n_1, n_2]\, e^{-j 2\pi k_2 n_2 / N_2} \right) e^{-j 2\pi k_1 n_1 / N_1}
$$

かっこの中は，$x$ の $n_1$ 番目の行に沿った 1 次元 DFT である。
したがって，2 次元 DFT は，各行に 1 次元 DFT を適用した後，その結果の各列に 1 次元 DFT を適用して計算できる。
逆 DFT も同様である。
NumPy の `np.fft.fft(x, axis=1)` は 2 次元配列 `x` の各行に，`np.fft.fft(x, axis=0)` は各列に 1 次元 DFT を適用する。

#### NumPy による計算

`np.fft.fft2` は 2 次元 DFT を，`np.fft.ifft2` は 2 次元逆 DFT を，FFT（第8回）を使って計算する。
`np.fft.fft2(x)` が返す配列 `X` の要素 `X[k1, k2]` は，$X[k_1, k_2]$（$0 \le k_1 < N_1$，$0 \le k_2 < N_2$）である。
`np.fft.fftshift` は，各軸で配列の前半と後半を入れ替え，直流成分 $(k_1, k_2) = (0, 0)$ を配列の中央の添字 `(N1 // 2, N2 // 2)` に移す。
`np.fft.fftfreq(N)` は，各添字 $k$ に対応する周波数 $k/N$ を，$k \ge N/2$ では $(k - N)/N$ として並べた配列を返す。
これを $2\pi$ 倍すると空間角周波数になる。
各関数の詳細は [NumPy discrete Fourier transform](https://numpy.org/doc/stable/reference/routines.fft.html) にある。

```python
N = 8
n1_8, n2_8 = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
x8 = np.cos(2 * np.pi * (2 * n1_8 + 1 * n2_8) / N)
X8 = np.fft.fft2(x8)
print(X8.shape, X8.dtype)                       # (8, 8) complex128
print(np.argwhere(np.abs(X8) > 1e-9).tolist())  # [[2, 1], [6, 7]]
print(np.round(np.abs(X8[2, 1]), 6), np.round(np.abs(X8[6, 7]), 6))  # 32.0 32.0
X8_shifted = np.fft.fftshift(X8)
print(np.argwhere(np.abs(X8_shifted) > 1e-9).tolist())  # [[2, 3], [6, 5]]
print(np.fft.fftshift(np.fft.fftfreq(N)))  # [-0.5   -0.375 -0.25  -0.125  0.     0.125  0.25   0.375]
print(np.allclose(np.fft.ifft2(X8), x8))   # True
```

`x8` は，$(\omega_1, \omega_2) = (2\pi \cdot 2/8, 2\pi \cdot 1/8)$ の 2 次元正弦波である。
`np.argwhere` は，条件を満たす要素の添字を 1 行に 1 つずつ並べた配列を返す。
$\cos\theta = (e^{j\theta} + e^{-j\theta})/2$ より，`x8` は $(k_1, k_2) = (2, 1)$ と $(-2, -1)$ の 2 つの複素正弦波の和の半分である。
$X[k_1, k_2]$ は $k_1$，$k_2$ について周期 8 を持つので，$(-2, -1)$ の成分は添字 $(6, 7)$ に現れる。
複素正弦波の自分自身との内積は $N_1 N_2 = 64$ なので，2 つのピークの値はどちらも $64/2 = 32$ になる。
fftshift の後は，直流成分が添字 $(4, 4)$ に移り，2 つのピークは $(4, 4)$ について点対称な添字 $(6, 5)$ と $(2, 3)$ に現れる。
`np.fft.fftshift(np.fft.fftfreq(8))` は，fftshift の後の各添字に対応する $k/N$ を表す。
例えば，fftshift の後の添字 6 は $0.25$，すなわち空間角周波数 $2\pi \times 0.25 = \pi/2$ に対応する。
`np.fft.ifft2` で逆 DFT を計算すると元の信号に戻るが，結果は複素数型の配列になる（この例では虚部はほぼ 0 である）。

#### 振幅スペクトルの表示

画像の振幅スペクトルは，直流成分付近の値が他よりはるかに大きく，そのまま表示するとほとんどが黒に見える。
そこで，振幅スペクトルを $20\log_{10}(|X[k_1, k_2]| + \varepsilon)$ で **デシベル (decibel, dB)** の値に変換して表示することが多い。
$\varepsilon$ は $\log_{10} 0$ を避けるための小さな正の数であり，ここでは $10^{-9}$ を使う。

```python
box = np.zeros((64, 64))
box[24:40, 28:36] = 1.0  # 16 rows x 8 columns
B = np.fft.fftshift(np.fft.fft2(box))
B_db = 20 * np.log10(np.abs(B) + 1e-9)
print(round(B_db.max(), 2), round(B_db.min(), 1))  # 42.14 -180.0

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(box, cmap="gray")
axes[0].set_title("box (16 x 8)")
im = axes[1].imshow(B_db, cmap="gray", vmin=-20, vmax=45)
axes[1].set_title("magnitude [dB] after fftshift")
fig.colorbar(im, ax=axes[1])
fig.tight_layout()
fig.savefig(figure_dir / "session12_example_box_spectrum.png")
plt.show()
plt.close(fig)
```

16 行 8 列の長方形の画素値の和は 128 なので，直流成分の値は 128，すなわち $20\log_{10}128 \approx 42.14$ dB である。
最小値の $-180$ dB は，振幅が 0 の成分で $20\log_{10}10^{-9} = -180$ となったものである。
このような極端な値で表示の範囲が決まらないように，`vmin` と `vmax` で表示する範囲を指定している。
`fig.colorbar(im, ax=axes[1])` は，色と値の対応を表すカラーバーを描く。
長方形は縦に長いが，スペクトルは横に長く広がっている。
これは，信号が狭い範囲に集中している向きほど，スペクトルが広い範囲に広がることを表している。

### 5. 線形シフト不変システム

2 次元の場合にも，信号 $x$ を信号 $y$ に変換する信号処理システム $\mathcal{S}$ を考えることができる。
第10回と同様に，システム $\mathcal{S}$ によって入力 $x$ が出力 $y$ に変換されることを $y = \mathcal{S}\{x\}$ と書く。

#### 線形性

任意の $a, b \in \mathbb{C}$ および任意の信号 $x_1, x_2$ に対して，次の性質を満たすシステム $\mathcal{S}$ を，**線形システム (linear system)** という。

$$
\mathcal{S}\{a x_1 + b x_2\} = a \mathcal{S}\{x_1\} + b \mathcal{S}\{x_2\}
$$

#### シフト不変性

信号を $(m_1, m_2)$ だけシフトさせる次のシステム $\mathcal{D}_{m_1, m_2}$ を考える。

$$
y[n_1, n_2] = \mathcal{D}_{m_1, m_2}\{x\}[n_1, n_2] = x[n_1 - m_1, n_2 - m_2]
$$

任意の信号 $x$ および任意の整数 $m_1, m_2$ に対して，次の性質を満たすシステム $\mathcal{S}$ を，**シフト不変システム (shift-invariant system)** という。

$$
\mathcal{S}\{\mathcal{D}_{m_1, m_2}\{x\}\} = \mathcal{D}_{m_1, m_2}\{\mathcal{S}\{x\}\}
$$

つまり，入力をシフトしてから処理しても，処理してから出力をシフトしても，結果が同じになるシステムである。
これは 1 次元の時不変性（第10回）にあたる性質であり，画像では，画像のどの位置にも同じ処理を行うことを表す。

#### 線形シフト不変システムと畳み込み

線形性とシフト不変性の両方を満たすシステムを，**線形シフト不変システム (linear shift-invariant system, LSI システム)** という。
単位インパルス信号 $\delta$ を入力したときの出力 $h = \mathcal{S}\{\delta\}$ を，システムの **インパルス応答 (impulse response)** という。
第2節の式で入力を単位インパルス信号の重み付き和に分解し，線形性とシフト不変性を使うと，第10回と同様にして，LSI システムの出力はインパルス応答との畳み込みで表される。

$$
y[n_1, n_2] = (x * h)[n_1, n_2] = \sum_{k_1=-\infty}^{\infty} \sum_{k_2=-\infty}^{\infty} x[k_1, k_2]\, h[n_1 - k_1, n_2 - k_2]
$$

画像処理では，インパルス応答の 0 でない値を並べた 2 次元配列（例えば $3 \times 3$ の配列）を，フィルタと呼ぶことが多い。

#### 2次元畳み込みの計算

SciPy の `signal.convolve2d(x, h)` は，2 次元配列 `x` と `h` の畳み込みを計算する。
`signal.correlate2d(x, h)` は，`h` の向きを変えずにずらしながら `x` との積和をとる相関 $(h \star x)[n_1, n_2]$ を計算する（実数値の場合）。
どちらも，既定では配列の範囲外の値を 0 とみなして計算する。

```python
impulse = np.zeros((5, 5))
impulse[2, 2] = 1.0
h = np.array([[1.0, 2.0, 3.0],
              [4.0, 5.0, 6.0]])
y_conv = signal.convolve2d(impulse, h)
y_corr = signal.correlate2d(impulse, h)
print(y_conv.shape, y_corr.shape)
print(y_conv[2:4, 2:5])
print(y_corr[2:4, 2:5])
print(signal.convolve2d(impulse, h, mode="same").shape)
print(signal.convolve2d(impulse, h, mode="valid").shape)
```

```text
(6, 7) (6, 7)
[[1. 2. 3.]
 [4. 5. 6.]]
[[6. 5. 4.]
 [3. 2. 1.]]
(5, 5)
(4, 3)
```

単位インパルス信号との畳み込みの結果には，インパルスの位置 $(2, 2)$ から `h` がそのまま現れる。
これは，`h` がこのシステムのインパルス応答であることを表している。
相関の結果には，`h` を上下左右とも逆に並べた配列が現れる。
引数 `mode` は，出力する範囲を決める。
既定の `mode="full"` は，値が 0 でない可能性があるすべての位置を出力するので，形 $(N_1, N_2)$ の `x` と形 $(M_1, M_2)$ の `h` に対して，出力の形は $(N_1 + M_1 - 1, N_2 + M_2 - 1)$ になる。
`mode="same"` は `"full"` の出力の中央から `x` と同じ形の部分を取り出し，`mode="valid"` は `h` が `x` からはみ出さない位置だけを出力するので，出力の形はそれぞれ $(N_1, N_2)$，$(N_1 - M_1 + 1, N_2 - M_2 + 1)$ になる。
引数 `boundary` は，範囲外の値の扱いを決める。
既定の `boundary="fill"` は範囲外を 0 とし，`boundary="symm"` は画像の端で折り返した値を，`boundary="wrap"` は反対側の端の値を使う。
範囲外を 0 とすると，画像の端の付近で平均化などの出力が暗くなるので，画像には `boundary="symm"` を使うことが多い。

#### 周波数応答

第10回と同様に，LSI システムに 2 次元複素正弦波 $e^{j(\omega_1 n_1 + \omega_2 n_2)}$ を入力すると，出力は同じ複素正弦波を次の $H(\omega_1, \omega_2)$ 倍したものになる。

$$
H(\omega_1, \omega_2) = \sum_{k_1=-\infty}^{\infty} \sum_{k_2=-\infty}^{\infty} h[k_1, k_2]\, e^{-j(\omega_1 k_1 + \omega_2 k_2)}
$$

$H(\omega_1, \omega_2)$ を 2 次元の LSI システムの周波数応答といい，第10回で扱った周波数応答を 2 次元に広げたものである。
振幅応答 $|H(\omega_1, \omega_2)|$ は，空間角周波数 $(\omega_1, \omega_2)$ の成分の振幅が何倍になるかを表す。
第10回と同様に，空間角周波数の低い成分を通して高い成分を弱めるフィルタを低域通過フィルタ，低い成分を弱めて高い成分を通すフィルタを高域通過フィルタという。
`np.fft.fft2(h, s=(N1, N2))` は，`h` の右と下に 0 を補って形 $(N_1, N_2)$ にしてから 2 次元 DFT を計算するので，$(\omega_1, \omega_2) = (2\pi k_1/N_1, 2\pi k_2/N_2)$ における $H$ の値が得られる。
このとき `h[0, 0]` が原点 $(0, 0)$ の値として扱われる。
`h` の中央の要素を原点とみなした場合と比べると，周波数応答は位相だけが異なり，振幅応答 $|H|$ は同じになる。

```python
h_diff = np.array([[1.0, -1.0]])  # y[n1, n2] = x[n1, n2] - x[n1, n2 - 1]
gray_f = gray_patch.astype(np.float64)
edges = signal.convolve2d(gray_f, h_diff, mode="same", boundary="symm")
print(edges.shape)  # (120, 160)

H = np.fft.fft2(h_diff, s=(64, 64))
print(np.round(np.abs(H[0, [0, 16, 32]]), 4))          # [0.     1.4142 2.    ]
print(np.allclose(np.abs(H[10, :]), np.abs(H[0, :])))  # True

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(edges, cmap="gray", vmin=-50, vmax=50)
axes[0].set_title("convolution with [[1, -1]]")
im = axes[1].imshow(np.abs(np.fft.fftshift(H)), cmap="gray")
axes[1].set_title("|H| after fftshift (64 x 64)")
fig.colorbar(im, ax=axes[1])
fig.tight_layout()
fig.savefig(figure_dir / "session12_example_difference.png")
plt.show()
plt.close(fig)
```

`h_diff` との畳み込みは $y[n_1, n_2] = x[n_1, n_2] - x[n_1, n_2 - 1]$ であり，左右に隣り合う画素の差を計算する。
このため，出力は縦に伸びる輪郭や毛並みの縞の位置で絶対値が大きくなり，明るさが一様な部分では 0 に近くなる。
出力は負の値もとるので，`vmin` と `vmax` を正負対称に指定し，0 を中間の灰色に対応させて表示している。
周波数応答は $H(\omega_1, \omega_2) = 1 - e^{-j\omega_2}$ であり，$|H(\omega_1, \omega_2)| = 2|\sin(\omega_2/2)|$ となる。
$k_2 = 0, 16, 32$（$\omega_2 = 0, \pi/2, \pi$）での値 $0, \sqrt{2}, 2$ が，プログラムの結果と一致している。
$|H|$ は $\omega_1$ によらないので，`H[10, :]` と `H[0, :]` の振幅は等しい。
つまり，このフィルタは，$n_2$ 方向の変化に対しては高域通過フィルタとして働き，$n_1$ 方向の変化には反応しない。

#### 2次元の畳み込み定理

第10回の畳み込み定理は，2 次元でも成り立つ。
大きさ $N_1 \times N_2$ の 2 つの信号 $x$，$h$ の **2 次元巡回畳み込み (2-D circular convolution)** を次式で定義すると，その 2 次元 DFT は，それぞれの 2 次元 DFT の積に等しい。

$$
(x \circledast h)[n_1, n_2] = \sum_{k_1=0}^{N_1-1} \sum_{k_2=0}^{N_2-1} x[k_1, k_2]\, h[(n_1 - k_1) \bmod N_1, (n_2 - k_2) \bmod N_2]
\quad \overset{\mathrm{DFT}}{\longleftrightarrow} \quad X[k_1, k_2]\, H[k_1, k_2]
$$

線形畳み込みの結果を DFT で求めたい場合は，第10回と同様に，両方の信号に 0 を補って線形畳み込みの結果と同じ大きさにしてから DFT を計算する。

```python
full = signal.convolve2d(gray_f, h_diff)  # linear convolution
lhs = np.fft.fft2(full)
rhs = np.fft.fft2(gray_f, s=full.shape) * np.fft.fft2(h_diff, s=full.shape)
print(full.shape, np.allclose(lhs, rhs))  # (120, 161) True
```

`full` は線形畳み込みの結果であり，形は $(120 + 1 - 1, 160 + 2 - 1) = (120, 161)$ である。
`s=full.shape` で両方の信号に 0 を補ってこの形にそろえると，巡回畳み込みと線形畳み込みが一致するので，`full` の DFT は 2 つの DFT の積に等しくなる。
DFT の積は，周波数ごとに成分を何倍にするかを指定することにあたる。
逆に，DFT に周波数ごとの倍率を並べた配列を掛けてから逆 DFT を計算すると，その配列を周波数応答とする LSI システムの出力（巡回畳み込みの結果）が得られる。

## 演習

次の表を参考に，基礎・標準・発展から**一つのレベル**を選んでください。
大問1から大問3まで，**同じレベルの問題**に取り組みます。
各大問では，冒頭の説明を読んでから，選んだレベルの3小問に答えてください（計9小問）。

| レベル | 大問1 | 大問2 | 大問3 |
| --- | --- | --- | --- |
| 基礎 | 上下反転 | 横縞の周波数 | 9画素の平均 |
| 標準 | 左右反転 | 縦縞の周波数 | 9画素の重み付き平均 |
| 発展 | 反時計回りに90度回転 | 斜めの縞の周波数 | 縦縞を消すフィルタの設計 |

**解答の書き方**

[作業リポジトリ](README.md#作業場所と保存先)の `exercise/` に，大問ごとに解答ファイルを一つ作成してください。
ファイル名は，大問1が `exec12_01.py`，大問2が `exec12_02.py`，大問3が `exec12_03.py` です。
各ファイルの先頭に `# 基礎` のように選んだレベルをコメントで書いてください。
各ファイルには，選んだレベルの3小問の解答を書きます。
準備用のコードも，大問の冒頭と選んだレベルの指示に従って，同じファイルに書いてください。

- **手計算**　コードを実行する前に，計算の過程と答えをコメントに書きます。
- **実装**　Pythonで計算し，実行結果を手計算の答えと比べます。ただし，手計算で求めた値を入力に使う場合は，出力が設問の条件を満たすかを確かめます。
- **考察**　計算結果や図を根拠に，問いへの答えを1〜2文のコメントにまとめます。

[猫の画像](../data/cat.png)を `data/cat.png` に保存してください。図は作業リポジトリの `outputs/exec12/` に保存します。

### 大問1　画像の反転と回転

猫の目の周りを切り出した150行150列のグレースケール画像 `x` を使います。
切り出した画像の左上を $(0,0)$ とし，座標を **（行，列）** の順で表します。
行番号は下に向かって，列番号は右に向かって増えます。

座標 $(75,65)$ の画素を「目印」にして，画像を反転・回転するとこの画素がどこに移るかを調べます。
次のコードで `x` をコピーし，目印の画素値だけを $-1$ にした画像 `marked` を作ってください。
通常の画素値は0〜255なので，処理後も値が $-1$ の画素を探せば，目印の位置が分かります。

```python
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

figure_dir = Path("outputs/exec12")
figure_dir.mkdir(parents=True, exist_ok=True)

gray = np.array(Image.open("data/cat.png").convert("L"), dtype=float)
x = gray[430:580, 300:450]
marked = x.copy()
marked[75, 65] = -1

def save_pair(before, after, name):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    for ax, image, title in zip(axes, [before, after], ["Input", "Output"]):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        if np.any(image == -1):
            row, col = np.argwhere(image == -1)[0]
            ax.plot(col, row, "ro", markerfacecolor="none", markersize=10)
            title += f"  (row, col) = ({row}, {col})"
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(figure_dir / name)
    plt.close(fig)
```

`save_pair` は処理前の画像を左に，処理後の画像を右に並べ，目印の画素を赤丸で囲みます。
図の右側では，`Output` に続いて処理後の目印の座標が表示されます。この座標を手計算の結果と比べてください。

#### 基礎　画像を上下に反転する

1. **手計算**　`marked` を上下に反転すると，行番号 $r$ は $149-r$ に変わり，列番号は変わりません。目印の画素はどの座標に移りますか。
2. **実装**　スライス `[::-1]` で `marked` の行を逆順に並べ，結果を `y` に代入してください。`save_pair(marked, y, "exec12_01.png")` で反転前後の画像を並べた図を保存してください。
3. **考察**　150行の画像を上下に反転するとき，式 $149-r$ の149は何を表していますか。最初の行と最後の行がそれぞれどこに移るかをもとに説明してください。

#### 標準　画像を左右に反転する

1. **手計算**　`marked` を左右に反転すると，目印の画素はどの座標に移りますか。
2. **実装**　スライスで `marked` を左右に反転し，結果を `y` に代入してください。`save_pair(marked, y, "exec12_01.png")` で反転前後の画像を並べた図を保存してください。
3. **考察**　画像を左右に反転するとき，列の順序だけを逆にするのはなぜですか。図の赤丸の座標が反転の前後でどう変わったかをもとに説明してください。

#### 発展　画像を反時計回りに90度回転する

画像の中心 $(74.5,74.5)$ を固定して，`marked` を反時計回りに90度回転させます。

1. **手計算**　目印の画素の回転後の座標を求めてください。
2. **実装**　転置 `.T` とスライスを組み合わせて回転後の画像 `y` を作り，`save_pair(marked, y, "exec12_01.png")` で図を保存してください。
3. **考察**　転置だけでは指定した回転にならないのはなぜですか。元の画像の左上の画素が，転置した場合と回転した場合にそれぞれどの位置に来るかに注目してください。

### 大問2　縞模様と2次元DFT

8行8列の縞模様を作り，2次元DFTの振幅スペクトルが最大になる位置を調べます。
次のコードで，各画素の行番号を入れた配列 `n1` と，列番号を入れた配列 `n2` を用意してください。

```python
import numpy as np

n1, n2 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
```

振幅スペクトルの位置を $(k_1,k_2)$ で表します。$k_1$ は縦方向，$k_2$ は横方向の周波数を表す添字です。
どちらも0から7までとし，`fftshift` は使いません。
振幅スペクトルを `A` とすると，`np.argwhere(np.isclose(A, A.max()))` で振幅が最大になる位置をすべて取得できます。

#### 基礎　横縞の周波数を求める

どの列でも，上から順に画素値が $1,-1,1,-1,\ldots$ と並ぶ横縞を考えます。
縦に8画素進む間に模様が繰り返される回数を $k_1$，横に8画素進む間に繰り返される回数を $k_2$ とします。画素値が変わらない方向では，対応する添字は0です。

1. **手計算**　横縞の周期が2行であることから，振幅スペクトルが最大になる位置 $(k_1,k_2)$ を求めてください。
2. **実装**　`stripes = (-1.0) ** n1` とし，`np.fft.fft2` と `np.abs` で振幅スペクトルを計算してください。振幅が最大になる位置を表示してください。
3. **考察**　縞が横に伸びているのに，横方向の周波数が0になるのはなぜですか。1行の中で画素値がどう並んでいるかに注目して説明してください。

#### 標準　縦縞と2次元DFTのピーク

どの行でも，左から順に画素値が $1,-1,1,-1,\ldots$ と並ぶ縦縞を考えます。

1. **手計算**　縦方向と横方向で画素値がそれぞれどう変わるかを考え，振幅スペクトルが最大になる位置 $(k_1,k_2)$ を求めてください。
2. **実装**　列番号 `n2` を使って縦縞の配列を作り，2次元DFTの絶対値が最大になる位置を表示してください。
3. **考察**　縞が縦に伸びているのに，振幅スペクトルのピークでは，二つの添字のうち $k_2$ だけが0以外の値をとるのはなぜですか。

#### 発展　斜めの縞と振幅スペクトルの二つのピーク

8行8列の画像で，画素値を $\cos(2\pi(n_1+2n_2)/8)$ とします。

1. **手計算**　余弦を二つの複素正弦波の和で表し，振幅スペクトルが最大になる二つの位置 $(k_1,k_2)$ を求めてください。
2. **実装**　`n1` と `n2` を使って画像を作り，2次元DFTの絶対値が最大になる位置をすべて表示してください。
3. **考察**　ピークは二つあるのに，縞が一方向にしか伸びていないのはなぜですか。二つのピークに対応する周波数を符号付きで表し，縦方向と横方向に分けて比べてください。

### 大問3　フィルタの働き

フィルタをかけたとき，基礎と標準では猫の毛並みが，発展では縞模様がどう変わるかを調べます。
発展を選んだ場合は，`import numpy as np` でNumPyを読み込み，「発展」の設問に進んでください。

基礎と標準では，猫の目の周りを切り出したグレースケール画像 `x` を使います。目印は付けません。
手計算には，`x[75, 65]` を中心に3行3列の画素値を並べた次の行列を使ってください。

$$
\begin{pmatrix}
13 & 9 & 9 \\
46 & 31 & 8 \\
90 & 73 & 8
\end{pmatrix}
$$

実装では，次のコードで画像 `x` と，処理前後の画像を左右に並べて保存する関数 `save_pair` を用意してください。

```python
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import signal
from pathlib import Path

figure_dir = Path("outputs/exec12")
figure_dir.mkdir(parents=True, exist_ok=True)

gray = np.array(Image.open("data/cat.png").convert("L"), dtype=float)
x = gray[430:580, 300:450]

def save_pair(before, after, name):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    for ax, image, title in zip(axes, [before, after], ["Input", "Output"]):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(figure_dir / name)
    plt.close(fig)
```

設問に従ってフィルタ `h` を作ったら，`y = signal.convolve2d(x, h, mode="same", boundary="symm")` で画像 `x` に適用してください。
フィルタの中央を原点とし，処理後の画像を `y` とします。

#### 基礎　3行3列の画素値を平均する

1. **手計算**　大問3の冒頭に示した行列で，中央の画素の値は処理後にいくつになりますか。9個の画素値を同じ重みで平均してください。分数のままで構いません。
2. **実装**　`np.ones((3, 3))` を使い，9個の重みがすべて等しく，和が1になるフィルタ `h` を作ってください。フィルタを `x` に適用して `y[75, 65]` を表示し，`save_pair(x, y, "exec12_03.png")` で図を保存してください。
3. **考察**　処理後の画像で猫の細かい毛並みがぼやけるのはなぜですか。明るい画素と暗い画素の値を一緒に平均すると，明暗の差がどう変わるかに注目してください。

#### 標準　中央の画素に大きな重みを付ける

列ベクトル $a=(1,2,1)^\top/4$ からフィルタ $h=aa^\top$ を作り，画像を滑らかにします。

1. **手計算**　大問3の冒頭に示した行列で，中央の画素の値は処理後にいくつになりますか。9個の画素値に，それぞれの位置に対応する重みを掛けて足し合わせてください。
2. **実装**　1次元配列 `a` から `np.outer` でフィルタ `h` を作り，`x` に適用してください。`y[75, 65]` を表示し，`save_pair(x, y, "exec12_03.png")` で図を保存してください。
3. **考察**　このフィルタの振幅応答は，直流成分に対しては1，1列ごとに明暗が入れ替わる縦縞の周波数成分に対しては0です。この違いは，明るさがほぼ一定の部分と細かな毛並みの部分に，それぞれどう表れていますか。処理前後の画像を比べて説明してください。

#### 発展　縦縞を消すフィルタを設計する

横に並ぶ3画素の値に，左から順に $(a,1-2a,a)$ の重みを掛けて足し合わせます。ここでは，画像の端から離れた部分を考えます。

1. **手計算**　列ごとに画素値が $1,-1,1,-1,\ldots$ と変わる縦縞を消すには，$a$ をいくつにすればよいですか。中央の画素値が1のときの出力から求めてください。
2. **実装**　手計算で求めた $a$ から1行3列の配列 `h` を作り，`np.abs(np.fft.fft2(h, s=(8, 8)))` で振幅応答を計算してください。縦縞に対応する位置 `[0, 4]` の倍率を表示し，このフィルタで縦縞が消えるかを確かめてください。
3. **考察**　このフィルタで，行ごとに明暗が入れ替わる横縞も消せますか。1行の中の画素値の並びと，重みの和に注目して説明してください。

## 詰まったときに見る資料

- [第12回　画像のシフト・反転・回転](#3-2次元信号の演算)
- [第12回　縞模様と2次元DFT](#4-2次元dft)
- [第10回　フィルタと周波数応答](10-lti-systems-and-convolution.md#5-フィルタと周波数応答)
- [Pillow　画像の読み込み・変換・保存](https://pillow.readthedocs.io/en/stable/handbook/index.html)
