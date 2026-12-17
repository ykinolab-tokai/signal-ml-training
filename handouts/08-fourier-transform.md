# 第08回 Fourier 変換

## この回の目標

DFT と逆変換を使い，信号の周波数成分と窓関数の影響を確認できる。

## 解説

この回では，第7回で扱った標本化と信号の内積，第5回で扱った線形独立と行列とベクトルの積を使い，信号を複素正弦波の重ね合わせに分解する離散フーリエ変換を計算する。
ここで扱う DFT と窓関数は，第9回の短時間フーリエ変換や，第10回の畳み込みの計算の基礎になる。
スクリプトの先頭には，第7回と同様に次の処理を書く。

```python
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

figure_dir = Path("outputs/exec08")
figure_dir.mkdir(parents=True, exist_ok=True)
```

以下のコード例は，このコードに続けて書いて実行する。

### 1. Fourier (フーリエ) 変換

信号を（複素）正弦波の重ね合わせの形に分解することを **フーリエ変換 (Fourier transform)** という。
Fourier 変換には，対象とする信号の種類（連続時間か離散時間か，有限長か無限長か）によっていくつかの種類がある。
ここでは，コンピュータを用いた数値計算に適した離散フーリエ変換 (DFT) を扱う。

#### ベクトルの分解

$N$ 個の $N$ 次元ベクトル $\boldsymbol{e}_1, \cdots, \boldsymbol{e}_N$ が線形独立（第5回）であるとき，任意の $N$ 次元ベクトル $\boldsymbol{x}$ は，それらの線形結合として次式のとおりただ 1 通りに表せる。

$$
\boldsymbol{x} = a_1 \boldsymbol{e}_1 + \cdots + a_N \boldsymbol{e}_N
$$

ここで，$a_1, \cdots, a_N$ はスカラーである。
このような $\boldsymbol{e}_1, \cdots, \boldsymbol{e}_N$ を，$N$ 次元ベクトル全体の **基底 (basis)** という。

言い換えると，ベクトル $\boldsymbol{x}$ は，より単純なベクトル $\boldsymbol{e}_1, \cdots, \boldsymbol{e}_N$ の成分に分解できる。
このことは，複雑な対象（ベクトル）を解析するために役立つ。
例えば，平面上を運動する物体の位置 $\boldsymbol{x} = (x_1, x_2)^\top$ は，$\boldsymbol{e}_1 = (1, 0)^\top$ と $\boldsymbol{e}_2 = (0, 1)^\top$ を用いて，水平方向の運動と垂直方向の運動に分解して考えることができる。

$$
\boldsymbol{x} = x_1 \boldsymbol{e}_1 + x_2 \boldsymbol{e}_2
$$

基底 $\boldsymbol{e}_1, \cdots, \boldsymbol{e}_N$ が互いに直交し，さらに自分自身との内積がすべて同じ正の値 $\alpha$ であるとき，すなわち

$$
\langle \boldsymbol{e}_i, \boldsymbol{e}_j \rangle =
\begin{cases}
\alpha & i = j \\
0 & i \neq j
\end{cases}
$$

を満たすとき，$\boldsymbol{e}_1$ と $\boldsymbol{x}$ の内積をとると，$\boldsymbol{e}_1$ の係数 $a_1$ が得られる。

$$
\langle \boldsymbol{e}_1, \boldsymbol{x} \rangle
= \langle \boldsymbol{e}_1, a_1 \boldsymbol{e}_1 + \cdots + a_N \boldsymbol{e}_N \rangle
= a_1 \langle \boldsymbol{e}_1, \boldsymbol{e}_1 \rangle + \cdots + a_N \langle \boldsymbol{e}_1, \boldsymbol{e}_N \rangle
= a_1 \alpha
$$

ここで，内積は第7回で定義した $\langle \boldsymbol{u}, \boldsymbol{v} \rangle = \boldsymbol{u}^* \boldsymbol{v}$ であり，2 つ目の引数について和とスカラー倍を外に出せること（線形性）を使った。
よって，$a_1 = \langle \boldsymbol{e}_1, \boldsymbol{x} \rangle / \alpha$ となる。
他の係数も同様に，$a_i = \langle \boldsymbol{e}_i, \boldsymbol{x} \rangle / \alpha$ で求められる。
特に，$\alpha = 1$ のとき，$a_1 = \langle \boldsymbol{e}_1, \boldsymbol{x} \rangle$ となる。
このように，直交する基底を使うと，連立一次方程式を解かなくても，内積だけで係数が求められる。

#### 複素正弦波信号

複素数値離散時間信号 $e^{j \omega n}$ を，角周波数 $\omega$ の離散時間 **複素正弦波信号 (complex sinusoid)** という。
ここで，$j$ は虚数単位（$j^2 = -1$）である。
**オイラーの公式 (Euler's formula)** $e^{j \theta} = \cos\theta + j \sin\theta$ を使うと，複素正弦波信号は次のように表せる。

$$
e^{j \omega n} = \cos(\omega n) + j \sin(\omega n)
$$

すなわち，複素正弦波信号は，実部が角周波数 $\omega$ の余弦波，虚部が角周波数 $\omega$ の正弦波である。
複素平面の上では，$e^{j\omega n}$ は原点を中心とする半径 1 の円の上の点であり，$n$ が 1 増えるごとに角度 $\omega$ だけ回転する。
$\omega > 0$ なら反時計回り，$\omega < 0$ なら時計回りに回転するので，複素正弦波信号では正と負の角周波数を区別できる。
周波数 $F$ [Hz] の連続時間信号をサンプリング周波数 $F_s$ で標本化した場合，第7回で見たように $\omega = 2\pi F/F_s$ である。
$f = \omega / 2\pi = F / F_s$ を **正規化周波数 (normalized frequency)** といい，1 サンプルあたりに進む周期の数を表す。

離散時間の複素正弦波信号は，連続時間の場合と異なり，常に周期信号になるとは限らない。
すべての $n$ について $e^{j \omega (n + N)} = e^{j \omega n}$ が成り立つには，$e^{j\omega N} = 1$，すなわち $\omega N$ が $2\pi$ の整数倍でなければならない。
したがって，複素正弦波信号は $\omega / 2\pi$ が有理数となる場合に限り周期信号となる。
$\omega / 2\pi = k / N$（$k$ と $N$ は互いに素な整数，$N > 0$）と既約分数で表せるとき，基本周期は $N$ である。
例えば，$\omega = 2\pi \cdot 3/10$ のとき，$2\pi / \omega = 10/3$ は整数ではないが，基本周期は $N = 10$ である。
$\omega = 1$ のように $\omega / 2\pi$ が無理数の場合は，同じ値を繰り返すことはない。

```python
omega = 2 * np.pi * 3 / 10
n = np.arange(30)
x = np.exp(1j * omega * n)
print(x.dtype, x.shape)              # complex128 (30,)
print(2 * np.pi / omega)             # 3.3333333333333335
print(np.allclose(x[10:], x[:-10]))  # True
print(np.allclose(x[5:], x[:-5]))    # False

fig, axes = plt.subplots(2, 1, sharex=True)
axes[0].stem(n, x.real)
axes[0].set_ylabel("Real part")
axes[1].stem(n, x.imag)
axes[1].set_ylabel("Imaginary part")
axes[1].set_xlabel("n")
fig.savefig(figure_dir / "session08_example_complex_sinusoid.png")
plt.show()
plt.close(fig)
```

Python では，虚数単位を `1j` と書く。
`np.exp` に複素数の配列を渡すと，各要素の複素指数関数を計算し，`complex128` 型（実部と虚部がそれぞれ `float64` の複素数）の配列を返す。
`x.real` と `x.imag` は，それぞれ実部と虚部を並べた実数の配列である。
`ax.stem` などの描画関数は複素数の配列をそのまま描けないため，実部と虚部を分けて描く。
`x[10:]` と `x[:-10]` は，同じ位置の要素どうしが $x[n + 10]$ と $x[n]$ の組になるように，ずらした 2 つの配列である。
したがって，`np.allclose(x[10:], x[:-10])` は，周期 10 を持つかどうかを判定している。
$\omega \cdot 5 = 3\pi$ なので，5 サンプル後には符号が反転し，5 は周期ではない。

長さが $N$ であり，かつ周期 $N$ を持つ複素正弦波信号は，$\omega N$ が $2\pi$ の整数倍となる $\omega = 2\pi k / N$（$k$ は整数）のものに限られる。
$k$ と $k + N$ は同じ信号を表すので，異なるものは次の $N$ 個である。

$$
\phi_k[n] = e^{j 2 \pi k n / N}, \quad k, n \in \{0, 1, \cdots, N-1\}
$$

$\phi_k$ の基本周期は $N$ とは限らない（例えば，$\phi_0$ は定数である）が，いずれも $N$ を周期として持つ。
このとき，$\phi_0, \cdots, \phi_{N-1}$ は互いに直交し，

$$
\langle \phi_k, \phi_l \rangle = \sum_{n=0}^{N-1} e^{j 2\pi (l - k) n / N} =
\begin{cases}
N & k = l \\
0 & k \neq l
\end{cases}
$$

となる。
$k \neq l$ のとき，$r = e^{j 2\pi (l - k) / N} \neq 1$ とおくと，等比数列の和の公式から和は $(1 - r^N)/(1 - r)$ であり，$r^N = e^{j 2\pi (l - k)} = 1$ なので 0 になる。

#### 離散フーリエ変換 (discrete Fourier transform, DFT)

複素正弦波信号 $\phi_0, \cdots, \phi_{N-1}$ は互いに直交するので線形独立であり，$N$ 次元ベクトル全体の基底になる。
これらを基底として，長さ $N$ の離散時間信号 $x[n]$ を次のように分解できる。

$$
x[n] = \frac{1}{N} \left( X[0] \phi_0[n] + \cdots + X[N-1] \phi_{N-1}[n] \right)
$$

ここで，$\phi_k$ の係数を $X[k]/N$ と書いた。
$\phi_0, \cdots, \phi_{N-1}$ が互いに直交し，$\langle \phi_k, \phi_k \rangle = N$ であることを利用すると，「ベクトルの分解」と同様に係数は $\langle \phi_k, x \rangle / N$ となるので，

$$
X[k] = \langle \phi_k, x \rangle
$$

と表される。
$\frac{1}{N}$ は，$\langle \phi_k, \phi_k \rangle = N$ であることを考慮した正規化係数である。

このとき，$x[n]$ から $X[k]$ への変換を **離散フーリエ変換 (discrete Fourier transform, DFT)** という。

$$
X[k] = \langle \phi_k, x \rangle = \boldsymbol{\phi}_k^* \boldsymbol{x} = \sum_{n=0}^{N-1} \overline{\phi_k[n]} x[n] = \sum_{n=0}^{N-1} x[n] e^{-j 2 \pi k n / N}
$$

$k$ を **周波数インデックス (frequency index)** という。
$X[k]$ は，$x[n]$ に正規化周波数 $k/N$ の複素正弦波 $\phi_k$ がどれだけ含まれるかを表す。
$X[k]$ を並べたベクトル $\boldsymbol{X} = (X[0], \cdots, X[N-1])^\top$ を考えると，DFT は，各行に $\boldsymbol{\phi}_k^*$ を並べた行列

$$
\boldsymbol{F}_N =
\begin{pmatrix}
\boldsymbol{\phi}_0^* \\
\boldsymbol{\phi}_1^* \\
\vdots \\
\boldsymbol{\phi}_{N-1}^*
\end{pmatrix},
\quad
[\boldsymbol{F}_N]_{k,n} = e^{-j 2 \pi k n / N}
$$

を使って，

$$
\boldsymbol{X} = \boldsymbol{F}_N \boldsymbol{x}
$$

と表される。
この行列 $\boldsymbol{F}_N$ を $N$ 点の **DFT 行列 (DFT matrix)** という。
$[\boldsymbol{F}_N]_{k,n}$ は $\boldsymbol{F}_N$ の $k$ 行 $n$ 列の要素を表し，ここでは行と列の番号を，NumPy の添字と同じく 0 から数える。

また，$X[k]$ から $x[n]$ への変換を **逆離散フーリエ変換 (inverse discrete Fourier transform, IDFT)** という。

$$
x[n] = \frac{1}{N} \left( X[0] \phi_0[n] + \cdots + X[N-1] \phi_{N-1}[n] \right) = \frac{1}{N} \sum_{k=0}^{N-1} X[k] e^{j 2 \pi k n / N}
$$

IDFT も，DFT と同様に行列を使って表すことができる。

$$
\boldsymbol{x} = \boldsymbol{F}_N^{-1} \boldsymbol{X} = \frac{1}{N} \boldsymbol{F}_N^* \boldsymbol{X}
$$

ただし，DFT 行列の逆行列は，DFT 行列の複素共役転置を $1/N$ 倍した行列に一致することを利用した。
実際，$\boldsymbol{F}_N \boldsymbol{F}_N^*$ の $k$ 行 $l$ 列の要素は $\langle \phi_k, \phi_l \rangle$ なので，直交性から $\boldsymbol{F}_N \boldsymbol{F}_N^* = N\boldsymbol{I}$ が成り立つ。
NumPy では，DFT を `np.fft.fft`，IDFT を `np.fft.ifft` で計算する（計算方法は第3節で説明する）。

```python
x = np.array([2.0, 1.0, 0.0, 1.0, -1.0, 0.5])
N = len(x)
n = np.arange(N)
X1 = np.sum(x * np.exp(-2j * np.pi * 1 * n / N))  # 定義式で k = 1 を計算
X = np.fft.fft(x)
print(X.shape, X.dtype)      # (6,) complex128
print(np.isclose(X1, X[1]))  # True
print(np.round(X, 3))
x_back = np.fft.ifft(X)
print(np.allclose(x_back, x))       # True
print(np.max(np.abs(x_back.imag)))  # 0.0
```

```text
[ 3.5 +0.j     2.25-1.299j  2.75+0.433j -1.5 +0.j     2.75-0.433j
  2.25+1.299j]
```

`np.fft.fft(x)` は，長さ $N$ の配列 `x` の DFT を，同じ長さの `complex128` 型の配列として返す。
`X[0]` は，$e^{0} = 1$ なので $\sum_n x[n] = 3.5$ であり，信号の平均値の $N$ 倍に等しい。
`np.isclose(a, b)` は，2 つの値が丸め誤差程度の差の範囲で等しいかを判定する。
`np.fft.fft` は DFT の定義と同じく $1/N$ を掛けず，`np.fft.ifft` は IDFT の定義と同じく $1/N$ を掛ける。
`np.fft.ifft` の結果は，入力が実数の信号でも `complex128` 型であり，一般には丸め誤差による小さな虚部を含む（この例では 0 になった）。
虚部が無視できることを確かめてから `x_back.real` で実部を取り出して使う。

#### 振幅スペクトルと位相スペクトル

DFT の結果 $X[k]$ は複素数となる。
このとき，$X[k]$ の大きさ $|X[k]| = \sqrt{\mathrm{Re}(X[k])^2 + \mathrm{Im}(X[k])^2}$ を **振幅スペクトル (amplitude spectrum)** といい，$X[k]$ の偏角 $\angle X[k] = \mathrm{atan2}(\mathrm{Im}(X[k]), \mathrm{Re}(X[k]))$ を **位相スペクトル (phase spectrum)** という。
$\mathrm{atan2}$ は，偏角を $-\pi$ から $\pi$ の範囲で返す関数である。
NumPy では，振幅スペクトルを `np.abs(X)`，位相スペクトルを `np.angle(X)` で計算する。

サンプリング周波数 $F_s$ で標本化した $N$ 点の信号では，$\phi_k$ の正規化周波数が $k/N$ なので，$X[k]$ は次の周波数の成分に対応する。

$$
F_k = \frac{k}{N} F_s \ [\mathrm{Hz}]
$$

隣り合う周波数インデックスに対応する周波数の間隔は，$F_s / N$ である。
$k > N/2$ の成分は，第2節の周期性 $X[k] = X[k - N]$ により，負の周波数 $(k - N)F_s/N$ の成分とみなすこともできる。
`np.fft.fftfreq(N, d=1 / Fs)` は，各 $k$ に対応する周波数を，$k < N/2$ では $kF_s/N$，$k \ge N/2$ では $(k-N)F_s/N$ として返す。
`np.fft.fftshift` は，配列の後半を前に移し，周波数の小さい順に並べ替える。

```python
Fs = 20  # サンプリング周波数 [Hz]
N = 20
n = np.arange(N)
x = 1.0 + 2 * np.exp(1j * (2 * np.pi * 3 * n / Fs + np.pi / 4))
X = np.fft.fft(x)
amp = np.abs(X)
phase = np.angle(X)
phase[amp < 1e-6 * amp.max()] = 0.0  # 振幅がほぼ 0 の成分の位相は 0 とする
freq = np.arange(N) * Fs / N         # F_k = k Fs / N
print(freq[:5])                      # [0. 1. 2. 3. 4.]
print(np.round(amp[[0, 3]], 6))      # [20. 40.]
print(round(phase[3], 4))            # 0.7854
print(np.fft.fftfreq(N, d=1 / Fs)[[0, 1, 9, 10, 11, 19]])  # [  0.   1.   9. -10.  -9.  -1.]

fig, axes = plt.subplots(2, 1, sharex=True)
axes[0].stem(freq, amp)
axes[0].set_ylabel("Amplitude")
axes[1].stem(freq, phase)
axes[1].set_ylabel("Phase [rad]")
axes[1].set_xlabel("Frequency [Hz]")
fig.savefig(figure_dir / "session08_example_spectrum.png")
plt.show()
plt.close(fig)
```

この例の信号は，値 1 の定数（周波数 0 の成分）と，振幅 2，周波数 3 Hz，位相 $\pi/4$ の複素正弦波の和である。
周波数 3 Hz の複素正弦波は $\phi_3$ を $2e^{j\pi/4}$ 倍したものなので，直交性により $X[3] = 2e^{j\pi/4}\langle \phi_3, \phi_3 \rangle = 40e^{j\pi/4}$ となり，振幅は 40，位相は $\pi/4 \approx 0.7854$ になる。
同様に $X[0] = 20$ であり，それ以外の $X[k]$ は 0 になる。
振幅が 0 に近い成分では，丸め誤差だけで偏角が大きく変わるため，`np.angle` が返す値に意味はない。
このため，例では振幅が最大値の $10^{-6}$ 倍未満の成分の位相を 0 に置き換えている。
`phase[amp < 1e-6 * amp.max()] = 0.0` は，比較で得た真偽値の配列を添字に使った代入（第3回）である。
`np.fft.fftfreq` の結果では，$k = 10$ 以降が負の周波数として表されている。

### 2. DFT の性質

信号 $x[n], x_1[n], x_2[n]$ の $N$ 点 DFT をそれぞれ $X[k], X_1[k], X_2[k]$ とすると，DFT は次の性質を満たす。
以下では，$x[n]$ と $X[k]$ を，添字を $N$ で割った余りで読む周期的な列とみなす。
例えば，$X[-k]$ は $X[N-k]$ を，$x[n - n_0]$ は $x[(n - n_0) \bmod N]$ を表す。

#### 線形性

$$
a_1 x_1[n] + a_2 x_2[n] \overset{\mathrm{DFT}}{\longleftrightarrow} a_1 X_1[k] + a_2 X_2[k]
$$

DFT は行列とベクトルの積 $\boldsymbol{F}_N\boldsymbol{x}$ で表されるので，信号の線形結合の DFT は，それぞれの DFT の線形結合になる。

#### 周期性

$$
X[k + N] = X[k]
$$

$e^{-j 2\pi (k + N) n / N} = e^{-j 2\pi k n / N}$ なので，$k = 0, \ldots, N-1$ 以外の $k$ で DFT の式を計算しても，同じ値の繰り返しになる。
IDFT の式からも同様に $x[n + N] = x[n]$ が得られるので，DFT は長さ $N$ の信号を，それを周期 $N$ で繰り返した信号の 1 周期分として扱っている。

#### 共役性

$$
\overline{x[n]} \overset{\mathrm{DFT}}{\longleftrightarrow} \overline{X[-k]}
$$

信号の複素共役をとると，その DFT は，周波数インデックスの符号を反転して複素共役をとったものになる。

#### 対称性

$x[n]$ が実数値信号であるとき，$\overline{x[n]} = x[n]$ と共役性から，$X[k]$ は共役対称となる。
すなわち，

$$
X[k] = \overline{X[-k]}
$$

が成り立つ。
言い換えると，振幅スペクトルは偶対称となり，位相スペクトルは奇対称となる。

$$
|X[k]| = |X[-k]|, \quad \angle X[k] = -\angle X[-k]
$$

ただし，$X[k]$ が負の実数のとき，`np.angle` は $\pi$ を返すので，位相の等式は $2\pi$ の整数倍の違いを除いて成り立つ。
実数値信号の振幅スペクトルは $k$ と $N - k$ で等しいので，$k = 0, 1, \ldots, \lfloor N/2 \rfloor$ の範囲を見れば十分である。
第9回で使う `np.fft.rfft` は，この範囲の値だけを返す。

#### 時間シフト

$$
x[n - n_0] \overset{\mathrm{DFT}}{\longleftrightarrow} e^{-j 2 \pi k n_0 / N} X[k]
$$

ここでの $x[n - n_0]$ は，添字を $N$ で割った余りで読む巡回シフト（第7回）であり，`np.roll(x, n0)` にあたる。
$|e^{-j 2 \pi k n_0 / N}| = 1$ なので，時間シフトは振幅スペクトルを変えず，位相スペクトルに $k$ に比例する $-2\pi k n_0 / N$ を加える。
先頭を 0 で埋める遅延（第7回）は巡回シフトと異なるため，この式は一般には成り立たない。

#### 周波数シフト（変調）

$$
e^{j 2 \pi k_0 n / N} x[n] \overset{\mathrm{DFT}}{\longleftrightarrow} X[k - k_0]
$$

信号に複素正弦波 $\phi_{k_0}$ を掛けると，スペクトルは周波数インデックスの方向に $k_0$ だけ巡回シフトする。
信号に正弦波を掛けてスペクトルを移動させる操作を **変調 (modulation)** という。

#### 性質の数値的な確認

```python
rng = np.random.default_rng(0)
x = rng.standard_normal(8)  # 実数値の信号
N = len(x)
k = np.arange(N)
X = np.fft.fft(x)
X_minus = X[(-k) % N]       # X[-k] = X[N - k]
print((-k) % N)                                    # [0 7 6 5 4 3 2 1]
print(np.allclose(X, np.conj(X_minus)))            # True
n0 = 3
Y = np.fft.fft(np.roll(x, n0))                     # x[n - 3]（巡回シフト）の DFT
print(np.allclose(Y, np.exp(-2j * np.pi * k * n0 / N) * X))  # True
print(np.allclose(np.abs(Y), np.abs(X)))           # True
```

`(-k) % N` は，$-k$ を $N$ で割った余りであり，$X[-k]$ の添字を $0, \ldots, N-1$ の範囲で表したものである。
`X[::-1]` は $X[N-1-k]$ を並べたものであり，$X[-k]$ とは 1 つずれることに注意する。
1 つ目の `True` は実数値信号の対称性を，2 つ目と 3 つ目の `True` は時間シフトの性質と，時間シフトで振幅スペクトルが変わらないことを確かめている。
`np.exp(-2j * np.pi * k * n0 / N) * X` は，配列 `k` の各要素に対する係数と `X` の要素ごとの積である。

### 3. 高速フーリエ変換 (fast Fourier transform, FFT)

DFT を定義に従って直接計算すると，$N$ 個の $X[k]$ のそれぞれに $N$ 回の積と和が必要なので，$N$ 点の信号に対して $O(N^2)$ の計算量が必要となる。
しかし，計算を工夫することで，$O(N \log N)$ の計算量で同じ結果を得ることができる。
このように DFT を高速に計算するアルゴリズムの総称を **高速フーリエ変換 (fast Fourier transform, FFT)** という。
FFT は DFT を計算するためのアルゴリズムであるため，FFT を使って得られる結果は，丸め誤差を除いて DFT と同じである。
`np.fft.fft` と `np.fft.ifft` は，FFT を使って DFT と IDFT を計算する。
FFT は $N$ が 2 のべき乗のときに特に効率よく計算できるが，`np.fft.fft` は任意の $N$ で計算できる。

```python
import time

N = 2**16
x = np.random.default_rng(1).standard_normal(N)
start = time.perf_counter()
X = np.fft.fft(x)
elapsed = time.perf_counter() - start
print(X.shape)                    # (65536,)
print(N**2 / (N * np.log2(N)))    # 4096.0
print(f"{elapsed:.6f} s")         # 実行環境によって異なる
```

`time.perf_counter()` は，時間を測るための時計の値を秒単位で返す，Python の標準ライブラリ `time` の関数である。
処理の前後で呼び出した値の差が，その処理にかかった時間になる。
計算時間は PC や実行のたびに変わるため，比較するときは同じ処理を何回か測り，最小値などをまとめて使う。
$N = 2^{16}$ のとき，$N^2$ は $N\log_2 N$ の 4096 倍であり，$N$ が大きいほど FFT による計算量の削減の効果が大きくなる。

### 4. 有限長の信号と窓関数

#### 周波数分解能とゼロ埋め

第1節で見たように，$N$ 点 DFT の周波数の間隔は $F_s/N$ であり，これは観測時間 $NT_s$ の逆数 $1/(NT_s)$ に等しい。
周波数がこの間隔より近い 2 つの成分は，DFT では区別しにくい。
この意味で，周波数の間隔 $F_s/N$ を DFT の **周波数分解能 (frequency resolution)** という。
周波数分解能を細かくするには，観測時間を長くして $N$ を増やす必要がある。

`np.fft.fft(x, n=M)` のように $M > N$ を指定すると，信号の末尾に $M - N$ 個の 0 を加えてから $M$ 点 DFT を計算する。
これを **ゼロ埋め (zero padding)** という。
ゼロ埋めをすると周波数の間隔が $F_s/M$ に細かくなり，スペクトルの形を細かく描けるが，観測時間は変わらないので，近い 2 つの成分を区別する能力は向上しない。
逆に $M < N$ を指定すると，信号の先頭の $M$ 点だけを使う。

#### スペクトル漏れ

周波数 $F$ が $F_s/N$ の整数倍のとき，標本化した正弦波は $N$ 点の中にちょうど整数個の周期を含み，その DFT は対応する $k$ だけに値を持つ。
$F$ が $F_s/N$ の整数倍でないとき，$N$ 点の中に整数個の周期が収まらない。
第2節の周期性のとおり，DFT は $N$ 点を 1 周期として繰り返した信号を扱うので，繰り返しのつなぎ目で波形が不連続になり，その成分が多くの $k$ に広がって現れる。
この現象を **スペクトル漏れ (spectral leakage)** またはリーケージという。
無限に続く信号から $N$ 点を切り出すことは，$0 \le n < N$ で 1，それ以外で 0 となる **矩形窓 (rectangular window)** を掛けることに相当する。

#### 窓関数

切り出した信号に，両端で滑らかに 0 に近づく関数 $w[n]$ を掛けてから DFT を計算すると，つなぎ目の不連続が小さくなり，スペクトル漏れを抑えられる。
このように信号に掛ける関数を **窓関数 (window function)** という。
代表的な窓関数に，次の **ハン窓 (Hann window)** がある。

$$
w[n] = 0.5\left(1 - \cos\frac{2\pi n}{N - 1}\right), \quad 0 \le n < N
$$

NumPy では，ハン窓を `np.hanning(N)` で計算できる。
振幅スペクトルのピークを中心とする山を **メインローブ (main lobe)**，その周りに並ぶ小さな山を **サイドローブ (side lobe)** という。
ハン窓を掛けると，サイドローブが小さくなり，ピークから離れた周波数への漏れは大きく減る。
その代わりに，メインローブの幅（ピークの両側で最初に 0 になる周波数の間隔）は，矩形窓の約 $2F_s/N$ から約 $4F_s/N$ に広がる。
また，ハン窓の値の和 $\sum_n w[n]$ は約 $N/2$ なので，ピークの高さも約半分になる。
窓関数が異なる振幅スペクトルを比べるときは，$|X[k]|$ を $\sum_n w[n]$ で割って正規化する。
矩形窓では $\sum_n w[n] = N$ なので，正規化した振幅は $|X[k]|/N$ である。
第9回では，短時間フーリエ変換で信号を短い区間に区切るときに窓関数を使う。

```python
Fs, N = 64, 64                            # 周波数の間隔は Fs / N = 1 Hz
n = np.arange(N)
freq = n * Fs / N
x_on = np.cos(2 * np.pi * 8 * n / Fs)     # 8 Hz：1 Hz の整数倍
x_off = np.cos(2 * np.pi * 8.5 * n / Fs)  # 8.5 Hz：1 Hz の整数倍でない
w = np.hanning(N)

amp_on = np.abs(np.fft.fft(x_on)) / N
amp_off = np.abs(np.fft.fft(x_off)) / N
amp_hann = np.abs(np.fft.fft(x_off * w)) / np.sum(w)
print(np.round(amp_on[[8, 9, 20]], 4))    # [0.5 0.  0. ]
print(np.round(amp_off[[8, 9, 20]], 4))   # [0.3112 0.3254 0.0208]
print(np.round(amp_hann[[8, 9, 20]], 4))  # [4.266e-01 4.266e-01 1.000e-04]
half = N // 2 + 1                         # k = 0, ..., N/2
print(np.sum(amp_on[:half] > 0.01), np.sum(amp_off[:half] > 0.01), np.sum(amp_hann[:half] > 0.01))  # 1 33 6

fig, ax = plt.subplots()
ax.semilogy(freq[:half], amp_off[:half], "o-", label="8.5 Hz, rectangular")
ax.semilogy(freq[:half], amp_hann[:half], "s-", label="8.5 Hz, Hann")
ax.set_xlabel("Frequency [Hz]")
ax.set_ylabel("Normalized amplitude")
ax.legend()
ax.grid(True)
fig.savefig(figure_dir / "session08_example_window.png")
plt.show()
plt.close(fig)
```

8 Hz の余弦波は 64 点の中にちょうど 8 周期を含むので，$k = 0, \ldots, 32$ の範囲では $k = 8$ だけが値 0.5 を持つ。
実数の余弦波は正と負の周波数の 2 つの複素正弦波に分かれるため，正規化した振幅は余弦波の振幅 1 の半分になる。
8.5 Hz の余弦波では，最も近い $k = 8, 9$ の値が 0.5 より小さくなり，$k = 20$（20 Hz）のように離れた周波数にも値が漏れている。
正規化した振幅が 0.01 を超える成分の数は，矩形窓では 33 個すべてだが，ハン窓では 6 個に減っている。
片対数グラフでは，ピークから離れるにつれて，ハン窓の振幅が矩形窓の振幅より速く小さくなっている。
この例では周波数の間隔が 1 Hz と粗いため，メインローブの幅の違いは図から読み取りにくい。
メインローブの形を細かく調べるには，ゼロ埋めをして周波数の間隔を細かくした DFT を使う。
`np.sum(amp_on[:half] > 0.01)` は，真偽値の配列の和が `True` の個数になることを使って，条件を満たす要素を数えている。

## 演習

次の表を参考に，基礎・標準・発展から**一つのレベル**を選んでください。
大問1から大問3まで，**同じレベルの問題**に取り組みます。
各大問では，冒頭の説明を読んでから，選んだレベルの3小問に答えてください（計9小問）。

| レベル | 大問1 | 大問2 | 大問3 |
| --- | --- | --- | --- |
| 基礎 | 直流成分だけを残した波形 | 1点のシフトと位相 | 窓ごとの振幅の比較 |
| 標準 | 直流成分と平均値 | シフト前後のDFTの比 | 波形のつなぎ目の影響 |
| 発展 | 複素共役な成分と波形 | 位相から分かるシフト量 | ゼロ埋めと窓関数の効果 |

**解答の書き方**

[作業リポジトリ](README.md#作業場所と保存先)の `exercise/` に，大問ごとに解答ファイルを一つ作成してください。
ファイル名は，大問1が `exec08_01.py`，大問2が `exec08_02.py`，大問3が `exec08_03.py` です。
各ファイルの先頭に `# 基礎` のように選んだレベルをコメントで書いてください。
各ファイルには，選んだレベルの3小問の解答を書きます。
準備用のコードも，大問の冒頭と選んだレベルの指示に従って，同じファイルに書いてください。

- **手計算**　コードを実行する前に，計算の過程と答えをコメントに書きます。
- **実装**　Pythonで計算し，実行結果を手計算の答えと比べます。ただし，手計算で求めた値を入力に使う場合は，出力が設問の条件を満たすかを確かめます。
- **考察**　計算結果や図を根拠に，問いへの答えを1〜2文のコメントにまとめます。

図は作業リポジトリの `outputs/exec08/` に保存します。

### 大問1　DFTの成分と逆変換後の波形

次の4点の信号 `x` をDFTで周波数成分に分け，一部の成分だけを残して逆変換します。
サンプル番号 $n$ と周波数インデックス $k$ はどちらも0から数え，$x[n]$ のDFTを $X[k]$ とします。
DFTには `np.fft.fft` を，逆変換には `np.fft.ifft` を使ってください。

```python
import numpy as np

x = np.array([3., 2., 1., 0.])
```

#### 基礎　直流成分だけを残した波形

`x` のDFTのうち，直流成分 $X[0]$ だけを残し，ほかの3成分を0にします。

1. **手計算**　$X[0]$ は `x` の4点の合計です。$X[0]/4$ を計算し，逆変換した波形の先頭の値を求めてください。
2. **実装**　`X = np.fft.fft(x)` でDFTを計算し，`X[1:]` に0を代入してください。次に，`np.fft.ifft(X)` で逆変換し，得られた4点の値を表示してください。
3. **考察**　逆変換後の波形がどの時刻でも同じ値をとるのはなぜですか。$k=0$ のとき，逆変換の式に含まれる $e^{j2\pi kn/4}$ がどんな値をとるかに注目してください。

#### 標準　直流成分と信号の平均値

`x` のDFTのうち，直流成分以外をすべて0にします。

1. **手計算**　DFTと逆変換の定義式を使い，逆変換後の信号が $n=2$ でとる値を求めてください。
2. **実装**　入力信号 `values` のDFTを計算し，直流成分だけを残して逆変換した配列を返す関数 `keep_dc(values)` を書いてください。`keep_dc(x)` の返り値を表示してください。
3. **考察**　逆変換後の信号がどの時刻でも元の信号の平均値に等しくなるのはなぜですか。直流成分の値と逆変換の式に含まれる係数を使って説明してください。

#### 発展　複素共役な二つの成分を残したときの波形

`x` のDFTのうち，$k=1,3$ の2成分だけを残し，ほかの成分を0にします。

1. **手計算**　$X[1]=2-2j$ です。実数値信号のDFTが共役対称であることを使い，逆変換後の信号が $n=1$ でとる値を求めてください。
2. **実装**　`x` のDFTを計算し，指定した2成分だけを残して逆変換してください。得られた4点の値を複素数のまま表示してください。
3. **考察**　$k=1$ と $k=3$ の成分を対にして残すと，逆変換の結果が実数になるのはなぜですか。逆変換の式に含まれる二つの項の虚部に注目してください。

### 大問2　巡回シフトと位相の変化

次の4点の信号 `x` を右に巡回シフトし，指定した周波数成分の位相をシフトの前後で比べます。
末尾からはみ出した値は元の順序のまま先頭に戻します。
シフト前の信号のDFTを $X[k]$ とし，周波数インデックス $k$ は0から数えます。
DFTの計算には `np.fft.fft` を使ってください。

```python
import numpy as np

x = np.array([3., 2., 1., 0.])
```

#### 基礎　右に1点巡回シフトしたときの位相の変化

`x` の各要素を右に1点ずらし，末尾の値を先頭に戻します。巡回シフト後の信号のDFTを $Y[k]$ とします。

1. **手計算**　右に1点巡回シフトすると，位相は $-2\pi k/4$ だけ変化します。$k=1$ のとき，位相が何ラジアン変化するかを求めてください。
2. **実装**　`x` と `np.roll(x, 1)` のDFTをそれぞれ `X` と `Y` に代入してください。`np.angle` を使って `Y[1] / X[1]` の偏角を求め，表示してください。
3. **考察**　巡回シフトで位相が変わっても，振幅が変わらないのはなぜですか。$X[1]$ に掛かる複素数 $e^{-j2\pi/4}$ の絶対値を使って説明してください。

#### 標準　巡回シフト前後のDFTの比

`x` を右に1点巡回シフトした信号のDFTを $Y[k]$ とします。

1. **手計算**　時間シフトの性質を使い，$k=1$ のとき，位相が何ラジアン変化するかを求めてください。
2. **実装**　シフト前後の信号についてそれぞれDFTを計算し，$Y[1]/X[1]$ の偏角を表示してください。
3. **考察**　シフト前後の振幅スペクトルを比べるだけで，信号を何点ずらしたか特定できますか。時間シフトの式で $X[k]$ に掛かる係数に注目してください。

#### 発展　一つの周波数成分の位相から分かるシフト量

`x` を右に $d$ 点巡回シフトした信号のDFTを $Y_d[k]$ とします。$d$ は0，1，2，3のいずれかです。

1. **手計算**　$Y_d[2]/X[2]=-1$ となる $d$ をすべて求めてください。
2. **実装**　$d=0,1,2,3$ のそれぞれについて，シフト後のDFTを計算してください。$Y_d[2]/X[2]$ が $-1$ に等しいかどうかを `np.isclose` で判定し，条件を満たす $d$ だけを表示してください。
3. **考察**　$k=2$ のとき，位相の変化だけからシフト量を一つに絞れないのはなぜですか。シフト量が2点異なる場合の位相を比べて説明してください。

### 大問3　窓関数とスペクトル漏れ

5.5 Hzの余弦波を64 Hzで1秒間標本化した信号を `tone` とします。
`tone` に矩形窓を掛けた場合とハン窓を掛けた場合の振幅スペクトルを比べます。
矩形窓では64点すべての値が1です。配列 `w` は64点のハン窓を表します。

```python
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

figure_dir = Path("outputs/exec08")
figure_dir.mkdir(parents=True, exist_ok=True)

tone = np.cos(2 * np.pi * 5.5 * np.arange(64) / 64)
w = np.hanning(64)

def save_spectra(R, H, name):
    freq = np.arange(len(R)) * 64 / len(R)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(freq, np.abs(R) / 64, "o", label="Rectangular")
    ax.semilogy(freq, np.abs(H) / w.sum(), "x", label="Hann")
    ax.axvline(5.5, color="gray", linestyle="--", label="5.5 Hz")
    ax.set(xlim=(-0.3, 16.3), ylim=(1e-5, 1),
           xlabel="Frequency [Hz]", ylabel="Normalized amplitude")
    ax.set_xticks(np.arange(17))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / name)
    plt.close(fig)
```

`save_spectra` には，矩形窓を掛けた信号のDFT `R`，ハン窓を掛けた信号のDFT `H`，ファイル名をこの順に渡してください。
この関数は，DFTの各成分の絶対値を窓関数の値の総和で割って正規化し，二つの振幅スペクトルを1枚の図にまとめます。
図の丸印は矩形窓（Rectangular），×印はハン窓（Hann）を使った結果です。
横軸は周波数（0〜16 Hz），縦軸は正規化した振幅です。縦軸は対数目盛りで，$10^{-5}$ より小さい振幅は表示しません。

#### 基礎　窓の種類とスペクトル漏れ

1. **手計算**　サンプリング周波数は $F_s=64$ Hz，信号の長さは $N=64$ 点です。DFTの各成分に対応する周波数は $kF_s/N$ です。5.5 Hzを挟んで隣り合う二つの周波数について，それぞれのインデックス $k$ を求めてください。
2. **実装**　`tone` と `w * tone` のDFTをそれぞれ `R` と `H` に代入し，`save_spectra(R, H, "exec08_03.png")` で図を保存してください。
3. **考察**　5.5 Hzから離れた12 Hzでは，矩形窓とハン窓のどちらでスペクトル漏れが小さくなりますか。図で二つの振幅を比べて答えてください。

#### 標準　波形のつなぎ目とスペクトル漏れ

1. **手計算**　DFTの各成分のうち，5.5 Hzを挟んで隣り合う二つの成分に注目します。サンプリング周波数と信号の長さから，それぞれの周波数インデックスを求めてください。
2. **実装**　`tone` に矩形窓を掛けた場合とハン窓を掛けた場合について，それぞれ64点のDFTを計算してください。`save_spectra` で二つの振幅スペクトルを1枚の図にまとめ，`exec08_03.png` として保存してください。
3. **考察**　矩形窓とハン窓で12 Hzの振幅に差が生じるのはなぜですか。窓を掛けた64点の信号を繰り返すと，波形の終わりと始まりがどうつながるかに注目して説明してください。

#### 発展　ゼロ埋めと窓関数がスペクトルに及ぼす影響

`tone` の64点に窓を掛けた後，末尾に0を加えて全体を $M$ 点とし，DFTを計算します。

1. **手計算**　$64$ より大きい整数のうち，5.5 Hzに対応する周波数インデックスが存在する最小の $M$ を求めてください。
2. **実装**　矩形窓とハン窓のそれぞれについて，`np.fft.fft` の引数 `n` に手計算で求めた $M$ を指定してDFTを計算してください。`save_spectra` で二つの振幅スペクトルを1枚の図にまとめ，`exec08_03.png` として保存してください。
3. **考察**　ゼロ埋めで振幅スペクトルの図に5.5 Hzの点が加わっても，矩形窓とハン窓で12 Hzの振幅に差が残るのはなぜですか。ゼロ埋めで観測時間が変わるかどうかに注目してください。

## 詰まったときに見る資料

- [第5回　内積とノルム](05-linear-algebra.md#2-内積とノルム)
- [第7回　時間シフトなどの信号に対する演算](07-signals-and-sampling.md#3-信号に対する演算)
- [第8回　有限長の信号と窓関数](#4-有限長の信号と窓関数)
- [NumPy　離散フーリエ変換と逆変換](https://numpy.org/doc/stable/reference/routines.fft.html)
