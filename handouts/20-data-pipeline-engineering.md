# 第20回 データの分割とミニバッチ学習

## この回の目標

同心円の点を座標とラベルの組で少しずつ取り出して分類器を学習し，検証用の点を分けて処理しても，一括で処理した場合と同じ平均損失を求められる。

## 解説

第19回では，重みを 1 回更新するたびに，訓練用の 280 点をまとめて使った。
画像や録音の数が増えると，すべてを同時にメモリに読み込むのは難しい。

今回は，二つの目的でデータを分ける。
まず，初めて見る例で性能を確かめるため，訓練用と検証用に分ける。
次に，一度に処理する件数を抑えるため，訓練用と検証用のそれぞれをさらに小分けにする。

訓練では何件かずつ取り出すたびに重みを更新する。
検証では重みを固定し，分け方によって平均損失が変わらないかを確かめる。
最後に，画像や音をまとめて扱うために，1 件分の配列の形を調べる。

以下のコードは `exercise/` 内の同じファイルに上から順に書いて実行する。
`circles.py` には第19回で作った二つの関数を保存してある。

```python
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from circles import make_circles, make_mlp

figure_dir = Path("outputs/exec20")
figure_dir.mkdir(parents=True, exist_ok=True)
```

### 1. 訓練用と検証用をなぜ前処理の前に分けるか

#### 同じ点が両方に入っていないか

第19回の `make_circles()` は，同心円の 400 点を並べ替え，座標，ラベル，元の行番号を同じ順で返す。
先頭 280 点を訓練用，残り 120 点を検証用に分け，元の行番号を各点の識別子（ID）として，重複を調べる。

```python
x, y, ids = make_circles()
xt, yt, it = x[:280], y[:280], ids[:280]
xv, yv, iv = x[280:], y[280:], ids[280:]
assert len(set(ids.tolist())) == 400
assert set(it.tolist()).isdisjoint(iv.tolist())
```

`set` は重複を除いた集合を作る。最初の `assert` で，400 点の ID がすべて異なることを確かめる。
次の `assert` で使う `isdisjoint` は，訓練用と検証用の ID に共通の要素がないときに真を返す。

録音の一部を切り出して使う場合には，区間の番号が違っても元の録音は同じかもしれない。
別の録音に対する性能を知りたいときは，区間を切り出す前に，元の録音の ID で訓練用と検証用を分ける。
同じ場面の一部を学習に使っていれば，新しい場面での性能を過大に見積もるおそれがある。
本来は検証のときにしか得られない情報を訓練に使ってしまうことを **データリーク (data leakage)** という。

#### 標準化の基準をどの値から求めるか

第6回の **標準化 (standardization)** では，各値から平均を引き，標準偏差で割った。
訓練用と検証用をまとめて平均や標準偏差を求めると，検証用の値を変えただけで訓練用の入力まで変わる。
これを防ぐため，訓練用の値だけから平均と標準偏差を求め，検証用にも同じ基準を使う。

例えば，訓練用の値が 1 と 3 なら，平均は 2 で，件数を分母とする分散も標準偏差も 1 である。
この基準で検証用の値 5 を標準化すると，$(5-2)/1=3$ になる。

同心円の例では，横座標と縦座標の列ごとに平均と標準偏差を求める。
`dim=0` は各列の値を行方向に集計する指定で，`correction=0` は分散を求めるときに訓練例の数で割る指定である。

```python
def standardize(train, val):
    mean = train.mean(dim=0)
    std = train.std(dim=0, correction=0)
    assert torch.all(std > 0)
    return (train - mean) / std, (val - mean) / std

xt, xv = standardize(xt, xv)
print(xt.mean(0), xt.std(0, correction=0))
```

`assert` で両列の標準偏差が正であることを確認し，0 での除算を防いでいる。
標準化後，訓練用の各列は平均がほぼ 0，標準偏差がほぼ 1 になる。
検証用の各列が同じ平均と標準偏差になるとは限らない。

### 2. 少しずつ取り出すとき，座標とラベルの対応をどう保つか

PyTorch では，番号を指定して 1 件ずつ取り出せるデータの集まりを **データセット (Dataset)** として扱う。
座標とラベルが既にテンソルに入っているので，両方を `TensorDataset` に渡して組にする。
`train[0]` で最初の点の座標とラベルを一緒に取り出せることを確かめよう。

```python
train = TensorDataset(xt, yt)
val = TensorDataset(xv, yv)
point, label = train[0]
assert torch.equal(point, xt[0]) and label.item() == yt[0].item()
print(len(train), point.shape, label.shape)
```

一度に取り出す例のまとまりを **ミニバッチ (mini-batch)**，その件数を **バッチサイズ (batch size)** と呼ぶ。
`DataLoader` はデータセットから複数の例を取り出し，座標とラベルをそれぞれ先頭の軸に沿ってまとめる。

訓練では，専用の乱数生成器 `g` を使って，取り出す例の番号を並べ替える（`shuffle=True`）。
同じ番号の座標とラベルは必ず一緒に動く。
検証では，元の順序で各点の予測を調べるため，並べ替えない（`shuffle=False`）。

```python
def make_loaders(size):
    g = torch.Generator().manual_seed(0)
    train_loader = DataLoader(train, batch_size=size, shuffle=True,
                              generator=g, drop_last=False)
    val_loader = DataLoader(val, batch_size=size, shuffle=False,
                            drop_last=False)
    return train_loader, val_loader

train_loader, val_loader = make_loaders(50)
print(len(train_loader), [len(yb) for xb, yb in val_loader])
```

`drop_last=False` は，最後のバッチが指定した件数に満たなくても残す指定である。
50 件ずつなら，訓練用の 280 件は $50\times5+30$ の 6 バッチ，検証用の 120 件は $50\times2+20$ の 3 バッチになる。
`len(train)` は訓練用の点の数，`len(train_loader)` はバッチ数である。

### 3. 訓練用の全例を使うと，何回更新するか

訓練用の例をひととおり使う 1 周を **エポック (epoch)** という。
第19回では 280 件を一括で使ったので，1 エポックで重みを 1 回更新した。
今回はバッチごとに更新する。50 件ずつ取り出すと，1 エポックの更新回数は 6 回になる。

```python
loss_fn = nn.CrossEntropyLoss()

def train_one_epoch(model, loader, opt):
    model.train()
    counts = []
    for xb, yb in loader:
        opt.zero_grad()
        loss_fn(model(xb), yb).backward()
        opt.step()
        counts.append(len(yb))
    return counts
```

最初のバッチの勾配で重みを更新すると，次のバッチでは更新後の重みで計算を始める。
同じ 280 件を使っても，1 エポック後の重みは一括で更新したときと同じになるとは限らない。

また，各バッチの損失は異なる重みで求めている。
途中の損失を平均しても，1 エポック終了時の性能は分からない。
そこで，`train_one_epoch` では各バッチの件数だけを記録する。
検証損失は，1 エポック分の更新を終えた重みで測る。

### 4. 最後のバッチが小さいとき，平均損失はどう求めるか

今度は，重みを固定して検証用の例を小分けにする。
第18回の `nn.CrossEntropyLoss()` は，今回の設定ではバッチ内の平均損失を返す。
各バッチの平均損失をそのまま平均すれば，全体の 1 件あたりの損失になるだろうか。

例えば 5 件の検証例を 3 件と 2 件に分け，バッチ内の平均損失が順に 1 と 4 だったとする。
単純に平均すると $(1+4)/2=2.5$ になる。
ところが，5 件の損失の合計は $3\times1+2\times4=11$ だから，1 件あたりの平均は $11/5=2.2$ である。
単純平均では，後半の 2 件だけで前半の 3 件と同じ重みを占めるため，後半の 1 件の影響が大きくなる。

そこで，各バッチの平均損失にそのバッチの実際の件数を掛け，損失の合計に戻す。
全バッチの合計を総件数で割った値 `by_batch` を，一括で計算した平均損失 `at_once` と比べよう。

```python
def evaluate(model, loader):
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for xb, yb in loader:
            total += loss_fn(model(xb), yb).item() * len(yb)
            n += len(yb)
    assert n == len(loader.dataset)
    return total / n

torch.manual_seed(0)
model = make_mlp()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
counts = train_one_epoch(model, train_loader, opt)
by_batch = evaluate(model, val_loader)
with torch.no_grad():
    at_once = loss_fn(model(xv), yv).item()
print(counts, by_batch, at_once)
assert np.isclose(by_batch, at_once, rtol=1e-5, atol=1e-7)
```

`evaluate` は重みを更新しない。今回の MLP は，評価時に各点をほかの点とは独立に処理する。
全点を 1 回ずつ使えば，二つの平均損失は丸め誤差の範囲で一致するはずである。
一括で求めた平均損失を $a$ とすると，ここでの `np.isclose` は，二つの平均損失の絶対差が $10^{-7}+10^{-5}a$ 以下かを確かめる。

### 5. 画像や録音をまとめるとき，どの軸に注目するか

座標をまとめたときは，先頭に点の数を表す軸が加わった。
画像や録音でも，1 件分のデータの形が分かれば，まとめたときの形を予想できる。

#### 画像の色はどの軸に並ぶか

カラー画像の赤・緑・青の各成分を **チャネル (channel)** と呼ぶ。
高さ $H$，幅 $W$ の画像を第12回のように読み込み，次回のモデルで使うために，チャネルの軸を先頭に移す。

```python
from PIL import Image

def read_image(path):
    with Image.open(path) as im:
        rgb = np.array(im.convert("RGB"))
    return torch.tensor(rgb).permute(2, 0, 1).float() / 255
```

`permute(2, 0, 1)` で画像の形を `(H, W, 3)` から `(3, H, W)` に替える。
画素値を 255 で割ると 0〜1 に収まる。この変換には，ほかの画像から求めた統計量は要らない。
同じ形の画像を $B$ 枚まとめると，形は `(B, 3, H, W)` になる。

#### 録音の長さはどの軸から分かるか

録音によって標本化周波数や標本数が違うことがある。まず，1 件分の標本数と長さを確かめる。
`soundfile` で `always_2d=True` を指定すると，モノラルでもチャネルの軸が残る。

```python
import soundfile as sf

def read_sound(path):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    print(samples.shape, rate, len(samples) / rate)
    return torch.from_numpy(samples.T), rate
```

`samples` の形は「標本数，チャネル数」の順である。
標本数を標本化周波数（1 秒あたりの標本数）で割れば，録音の長さが秒単位で分かる。
`read_sound` は，`samples.T` で軸を「チャネル数，標本数」の順に入れ替えたテンソルと，標本化周波数 `rate` を返す。
標本数が異なる録音はそのままでは一つのテンソルに積み重ねられない。
第22回では，まず標本化周波数と長さをそろえた音を扱う。

## 演習

[作業リポジトリ](README.md#作業場所と保存先)の `exercise/` に，基礎から順に `exec20_01.py` 〜 `exec20_04.py` を作る。発展は任意である。
各ファイルの先頭に解説冒頭の準備コードを置く。実行前に手計算の式と答え，予想をコメントに書き，実行後に比較した数値と考察を追記する。

### 基礎レベル（2問）

#### 1. バッチサイズを 32 に替えても検証損失を正しく集計できるか

第1〜4節のコードで `make_loaders(50)` を `make_loaders(32)` に替える。
データの分割，標準化，初期化，学習率は変えない。

1. 訓練用 280 件，検証用 120 件のそれぞれで，バッチの数と最後のバッチの件数を手計算する。最初の訓練バッチの `xb.shape` と `yb.shape` も予想する。
2. `train_one_epoch` のループ内で，`counts.append` より前に `if not counts:` を使い，最初の 1 回だけ両方の形を表示する。1 エポック実行し，表示した形，`counts`，検証用の各バッチの件数を予想と照合する。
3. 更新後のモデルで `by_batch` と `at_once` が一致するか確かめる。さらに，検証用の各バッチの平均損失を保存し，件数を掛けずに `np.mean` で求めた平均も表示する。一括で求めた平均と差が出る条件を，最後のバッチの件数と損失から説明する。

#### 2. 画像と音の軸を読み取れるか

第5節のコードを使う。作業リポジトリに画像や音がなければ，教材の [data フォルダ](../data/) から `cat.png` と `piano.wav` を `data/` に保存する。

1. `read_image("data/cat.png")` が返すテンソルで色を表す軸がどこに来るかを予想する。`read_sound("data/piano.wav")` が返す二つの値のうち，最初のテンソルで長さを表す軸がどこに来るかも予想する。
2. 各テンソルの形を表示し，予想と比べる。同じ形の画像を 4 枚まとめたときと，同じ形の録音を 4 件まとめたときの形を書く。音については，表示された秒数を標本数と標本化周波数から検算する。

### 発展レベル（2問）

#### 1. 画像を変換しても正解は変わらないか

訓練例を変形して入力の種類を増やすことを **データ拡張 (data augmentation)** という。
元のラベルをそのまま使うには，変換後も正解が変わらないことが条件になる。

1. `s = (torch.arange(16) % 4 < 2).float()`，`image = s.repeat(16, 1)` で，白と黒が 2 列ずつ交互に並ぶ縦縞を作る。右へ 1 列だけ巡回移動した場合と，90 度回転した場合のそれぞれについて，縞の向きが変わるか，周期が変わるかを別々に予想する。
2. `image.roll(1, dims=1)` と `torch.rot90(image, 1, (0, 1))` の結果について，先頭の行と列をそれぞれ表示する。縞の向きを分類する場合と，周期を分類する場合に，同じラベルのまま訓練に使える変換を答える。

#### 2. 長さの異なる音を一つのバッチにできるか

1. `a = torch.tensor([1., 3.])`，`b = torch.tensor([2., 4., 6.])` を 2 件のモノラル音とする。短い方の末尾に 0 を補って長さをそろえるとき，補う前後の平均値を手計算する。
2. `from torch.nn.utils.rnn import pad_sequence` を加え，`pad_sequence([a, b], batch_first=True)` を表示する。元の長さ 2 と 3 を使って，各行の有効な部分だけの平均を求め，全列を使った平均と比べる。元の長さも入力と一緒に残す理由を述べる。

## 詰まったときに見る資料

- [第19回　同心円を作る関数と検証時の重みの扱い](19-neural-network-regression-and-classification.md)
- [PyTorch　データを 1 件ずつ定義し，まとめて取り出す方法](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)
- [PyTorch　DataLoader の並べ替えと端数の扱い](https://docs.pytorch.org/docs/stable/data.html)
