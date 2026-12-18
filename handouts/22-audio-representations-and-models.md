# 第22回 二つの音が鳴る順序をどう残すか

## この回の目標

低音と高音のどちらが先に鳴ったかを判定する。音の特徴を全体で平均するか，前半と後半に分けて平均するかによって，判定に使える情報がどう変わるかを説明できる。

## 解説

第21回では，線分の位置を変えても，正解は同じだった。
今回は，低音と高音の鳴る順序を入れ替えると正解も変わる。
順序を判定するには，音のどんな情報を残せばよいだろうか。

まず，第9回の時間周波数の図から，いつ，どの音が鳴ったかを読み取る。
次に，図の時間軸を反転させる前と後で，どの平均値が変わるかを手計算で確かめる。
最後に，平均の取り方だけが異なる二つの分類器を，同じ検証用の音で比べる。

次の準備と第1〜4節のコードを順に `exercise/audio_cnn.py` に書く。
このファイルは第24回でも使う。

```python
from pathlib import Path

import torch
from torch import nn
from torchaudio.transforms import AmplitudeToDB, MelSpectrogram

figure_dir = Path("outputs/exec22")
```

### 1. どの周波数の音がいつ鳴ったかを読み取る

1 秒間に低音と高音を 1 回ずつ鳴らす。
最初の音は 0.1 秒以上 0.4 秒未満，次の音は 0.6 秒以上 0.9 秒未満の区間で鳴り，それぞれの区間で周波数は一定とする。
低音，高音の順なら正解は 0，高音，低音の順なら 1 とする。
例えば 500 Hz の後に 3,000 Hz が鳴れば正解は 0 である。

#### 波形から時間と周波数の図を作る

第8回のように波形全体にフーリエ変換を 1 回だけ適用すると，振幅スペクトルの横軸は周波数になり，音が鳴った時刻を直接読み取れない。
そこで，第9回の **短時間フーリエ変換 (short-time Fourier transform, STFT)** を使い，短い区間ごとに周波数成分を求める。
この区間の一つ一つをフレームと呼ぶ。
1 秒間を 16,000 点で表し，次の順に処理する。

| 操作 | この演習で得られるもの |
| --- | --- |
| 512 点の窓を 128 点ずつ進める | 窓の長さは 32 ms，隣り合う窓の中心の時間差は 8 ms |
| 各フレームで 512 点のフーリエ変換の絶対値を 2 乗する | 実数信号の 0〜8,000 Hz に対応する $512/2+1=257$ 個のパワー |
| 周波数ごとのパワーに重みを付けて足す | 聴覚に合わせたメル尺度で区切った 64 帯域のパワー |
| 各帯域のパワーをデシベルで表す | 縦軸をメル帯域，横軸を時刻とする **対数メルスペクトログラム (log-mel spectrogram)** |

窓の中心を波形の端にも置けるように，両端で波形を折り返して 256 点ずつ補う。
補った後の標本数から窓の長さを引くと，窓を動かせる範囲が分かる。
128 点ずつ動かせる回数に最初の 1 フレームを加えると，フレーム数 $T$ は次のようになる。

$$
T=\left\lfloor\frac{16000+2\times256-512}{128}\right\rfloor+1
=125+1=126
$$

#### 図の縦軸と横軸をテンソルの軸に対応付ける

録音数を $N$，1 件の標本数を $L$ とし，`waves` に録音ごとの波形を 1 行ずつ格納する。テンソルの形は `(N, L)`，型は `torch.float32` である。
`waves[:, None, :]` でチャネルの軸を加えると，次の `log_mel` の出力は，録音，チャネル，帯域，時刻の順に `(N, 1, 64, T)` となる。

```python
mel = MelSpectrogram(sample_rate=16000, n_fft=512, win_length=512,
                     hop_length=128, n_mels=64, power=2.0,
                     center=True, pad_mode="reflect")
db = AmplitudeToDB(stype="power", top_db=80)


def log_mel(waves):
    return db(mel(waves[:, None, :]))
```

`db` はパワー $P$ の下限を $10^{-10}$ として $10\log_{10}P$ を計算する。
さらに，録音ごとにデシベル値の最大値を求め，そこから 80 dB を引いた値を下限として，それより小さい値を下限に置き換える。

図の横軸には，1 秒なら $T=126$，5 秒なら $T=626$ フレームが並ぶ。
フレーム番号 $t$ を 0 から数えると，窓の中心時刻は $128t/16000$ 秒である。
低い周波数帯を図の下に置けば，強い成分が左下から右上へ移るとき，低音が先に鳴ったと読める。
この場合の正解は 0 である。

### 2. 時間の順序を逆にすると，平均は変わるか

対数メルスペクトログラムの各行を時間方向に平均して，分類器に渡す値を作る。
方法 A では全体の平均を，方法 B では前半と後半それぞれの平均を使う。
2 帯域，4 フレームの例で，帯域ごとの平均を求めてみよう。
表の値の単位は dB である。

| 帯域 | 前半 2 点 | 後半 2 点 | 全体の平均 $m$ | 前半の平均 $a$ | 後半の平均 $b$ |
| --- | --- | --- | ---: | ---: | ---: |
| 低 | 8，6 | 0，2 | 4 | 7 | 1 |
| 高 | 0，2 | 6，8 | 4 | 1 | 7 |

各帯域で時間方向に求めた平均を，低い帯域，高い帯域の順に並べる。
全体の平均は $m=(4,4)$，前半の平均は $a=(7,1)$，後半の平均は $b=(1,7)$ となる。

- **方法 A**　$m$ を 2 回並べると $(4,4,4,4)$ になる。全フレームの順を逆にしてもこの値は変わらない。
- **方法 B**　$a$ の後に $b$ を並べると $(7,1,1,7)$ になる。全フレームの順を逆にすると，前半と後半が入れ替わり，$(1,7,7,1)$ になる。

A で同じ値を 2 回並べるのは，線形層への入力の個数を B とそろえるためである。
同じ値を繰り返しても情報は増えない。
B では前後半の違いが残るが，前半の中だけ，あるいは後半の中だけで順序を変えても平均は変わらない。

次の関数に渡す `h` の軸は録音，特徴，時刻の順とし，フレーム数は偶数とする。
表の例では，低い帯域と高い帯域の対数パワーが二つの特徴に当たる。
`split=False` のときは A，`split=True` のときは B を計算する。

```python
def summarize(h, split):
    # h の軸は録音，特徴，時刻。T は偶数とする。
    if split:
        a, b = h.chunk(2, dim=-1)
        return torch.cat([a.mean(-1), b.mean(-1)], dim=1)
    m = h.mean(-1)
    return torch.cat([m, m], dim=1)
```

`chunk(2, dim=-1)` は時刻の軸を前後半に分け，`mean(-1)` は時刻の軸に沿って平均する。
`torch.cat` は平均した結果を特徴の軸に沿ってつなぐ。
第1節の関数で `z = log_mel(waves)` とし，`h = z[:, 0]` でチャネル 0 を取り出す。
この `h` を `summarize` に渡すと，どちらの方法でも 1 件あたり $64\times2=128$ 個の値を得る。

### 3. 各時刻の特徴を学習で決めても，方法 A では順序が失われるか

ここまでは各帯域の対数パワーをそのまま平均した。
次は第21回の CNN を 1 段に減らし，平均する前に各時刻の特徴を取り出す。
時間のまとめ方だけを比較したいので，特徴を取り出す段階では，前後のフレームを参照せず，各フレームで同じ計算をする。

畳み込みの窓は縦 3 帯域，横 1 フレームとする。
4 チャネルの特徴マップを作り，帯域方向だけに 4 点ずつ最大プーリングを行うと，64 帯域が 16 帯域になる。
`flatten(1, 2)` でチャネルと帯域の軸をまとめれば，1 フレームに 64 個の特徴が残る。
畳み込み層に渡す値の大きさを抑えるため，両条件とも入力を 20 で割る。

```python
class OrderCNN(nn.Module):
    def __init__(self, split=False):
        super().__init__()
        self.split = split
        self.features = nn.Sequential(
            nn.Conv2d(1, 4, (3, 1), padding=(1, 0)),
            nn.ReLU(), nn.MaxPool2d((4, 1)),
        )
        self.head = nn.Linear(128, 2)

    def forward(self, z):
        h = self.features(z / 20).flatten(1, 2)
        return self.head(summarize(h, self.split))
```

各フレームを独立に処理するので，図の列の順を逆にすると，各列から取り出した特徴も逆順に並ぶ。
方法 A では，列の順序によらず各特徴の和が同じになり，平均も変わらない。
したがって，方法 A では，どのような重みを学習しても，元の図と時間軸を反転した図のスコアは数学的には一致する。

### 4. 別の録音でも同じ結果になるか

低音が先に鳴る録音と高音が先に鳴る録音を別々に作れば，周波数や雑音も異なりうる。
一方の図が他方の時間軸を反転しただけの図になるとは限らない。
そこで，同じ図の反転を使った検算と，別の録音を使った正解率の測定を分けて行う。

低音の周波数は 200〜1,000 Hz，高音の周波数は 2,000〜4,000 Hz の一様分布から選ぶ。
各音の振幅は 0.5 とし，波形に標準偏差 0.05 のガウス雑音を加える。
訓練用と検証用の波形を一度ずつ作り，A と B で共通に使う。

```python
def tones(n, seed):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(16000) / 16000
    low = 200 + 800 * torch.rand(n, generator=g)
    high = 2000 + 2000 * torch.rand(n, generator=g)
    y = torch.arange(n) % 2
    f1 = torch.where(y == 0, low, high)
    f2 = torch.where(y == 0, high, low)
    first = (0.1 <= t) & (t < 0.4)
    second = (0.6 <= t) & (t < 0.9)
    x = first * torch.sin(2 * torch.pi * f1[:, None] * t)
    x += second * torch.sin(2 * torch.pi * f2[:, None] * t)
    return 0.5 * x + 0.05 * torch.randn(n, 16000, generator=g), y
```

`torch.where` は，条件が真の位置で第2引数，偽の位置で第3引数を選ぶ。
`f1` と `f2` は，正解 `y` に応じて選んだ最初と次の音の周波数である。
`f1[:, None]` で録音ごとの周波数を 1 列に並べ，時刻を並べた `t` と掛けることで，全録音の波形を一度に計算できる。
`first` と `second` はそれぞれの音を鳴らす時間だけ 1 として働く。

## 演習

`exercise/` に基礎第1問を `exec22_01.py`，基礎第2問を `exec22_02.py`，発展第1問を `exec22_03.py` として保存する。
予想と手計算は実行前に，結果と理由は実行後にコメントに残す。
図の保存先は作業リポジトリの `outputs/exec22/` とする。

各ファイルの先頭に次のコードを書く。
訓練用 256 件の波形から `z`，検証用 256 件の波形から `val` を作る。
正解はそれぞれ `y`，`labels` である。

```python
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from audio_cnn import OrderCNN, figure_dir, log_mel, summarize, tones
from line_cnn import train_one_epoch

figure_dir.mkdir(parents=True, exist_ok=True)
waves, y = tones(256, 0)
v, labels = tones(256, 1)
z, val = log_mel(waves), log_mel(v)
```

### 基礎レベル（2問）

#### 1. 同じ図の時間軸を反転して比べる

1. 第2節の表で，低い帯域の最初の値を 8 から 4 に替える。時間軸を反転する前と後で，方法 A と B の出力をそれぞれ手計算する。変更後の表の 2 帯域，4 フレームを形 `(1, 2, 4)` の浮動小数点テンソルにし，`summarize` の結果と照合する。
2. `z.shape` を確認する。`z[0, 0]` と `z[1, 0]` を `imshow` で並べ，`origin="lower", aspect="auto"` を指定する。横軸をフレーム番号，縦軸をメル帯域番号として `exec22_01.png` に保存する。強い成分が現れた順序を正解と照合する。
3. 最初の録音の `h = z[:1, 0]` と，時間軸を反転した `h.flip([-1])` を `summarize` に渡す。A と B のそれぞれで，反転前後の差の絶対値の最大値を表示する。丸め誤差を考慮し，`torch.allclose` に `atol=1e-4, rtol=0` を指定して一致を調べる。

#### 2. 平均の取り方だけを変えて学習する

1. A と B で検証用データの正解率がどうなるか予想する。各条件の開始時に `torch.manual_seed(0)` を実行し，A では `OrderCNN(split=False)`，B では `OrderCNN(split=True)` を `model` とする。
2. 訓練例の順序をそろえるため，条件ごとに `g = torch.Generator().manual_seed(0)` と `ds = TensorDataset(z, y)` を用意し，`loader = DataLoader(ds, 32, shuffle=True, generator=g)` を作り直す。
3. 各条件で学習を始める前に `loss_fn = nn.CrossEntropyLoss()` と `optimizer = torch.optim.Adam(model.parameters(), lr=0.003)` を 1 回だけ用意する。`train_one_epoch(model, loader, loss_fn, optimizer)` を 10 回呼ぶ。
4. `model.eval()` の後，`with torch.no_grad():` の中で `model(val).argmax(1)` を `labels` と比べる。A では `(model(val) - model(val.flip(-1))).abs().max()` も表示し，時間軸を反転したときにスコアがどの程度変わるかを確かめる。
5. A と B について，検証用データ全体の正解率，低音が先の場合の誤り数，高音が先の場合の誤り数を表にする。第1問の反転結果だけから検証用データの正解率が決まらない理由を述べる。
6. 第25回の課題 1 では，1 秒間に 30 個しか値を送れないと仮定する。今回の二つの音が鳴る順序を伝えるなら，1 秒を 30 等分した各区間にどんな数値を一つ割り当てるか。その値からどう順序を読み取るかも書く。

### 発展レベル（1問）

#### 1. 時刻を順にたどるモデルと比べる

過去の情報をベクトルにまとめ，時刻ごとに更新する仕組みを **再帰型ニューラルネットワーク (recurrent neural network, RNN)** という。
**GRU (gated recurrent unit)** は，過去の値をどれだけ残すかも学習する再帰層である。
畳み込みと再帰層を組み合わせたモデルを **CRNN (convolutional recurrent neural network)** と呼ぶ。

1. **1 次元 CNN**　訓練用の波形 `waves[:, None, :]` に `nn.Conv1d(1, 8, 65, stride=32)`，ReLU，時間平均，`nn.Linear(8, 2)` を順に適用する。畳み込み層の出力の 1 点が参照する時間を ms で求める。検証用の入力は `v[:, None, :]` とする。
2. **CRNN**　訓練用の入力を `z`，検証用の入力を `val` とする。`OrderCNN` の `h` を `h.transpose(1, 2)` で録音，時刻，特徴の順に並べ，`nn.GRU(64, 16, batch_first=True)` に渡す。戻り値 `out, state` のうち，`out` は各時刻の状態，`state` は各層の最後の状態である。今回は 1 層なので，`state[0]` を `nn.Linear(16, 2)` で分類する。
3. 両モデルを基礎第2問と同じ分割・学習条件で比べる。検証用データの正解率の差を再帰層だけの効果と結論できるか，入力の違いに触れて答える。

## 詰まったときに見る資料

- [torchaudio の MelSpectrogram で窓の設定を確認する](https://docs.pytorch.org/audio/stable/generated/torchaudio.transforms.MelSpectrogram.html)
- [第21回で畳み込みの窓と学習関数を確認する](21-image-model-basics.md)
- [PyTorch の GRU で入力と最終状態の軸を確認する](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html)
