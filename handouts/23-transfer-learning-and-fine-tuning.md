# 第23回 線分の分類で学んだ特徴を十字の分類に使えるか

## この回の目標

線分の分類器を「＋」と「×」の分類に転用する。更新する層の範囲と検証用の正解率の関係を，実際の重みの変化と併せて説明できる。

## 解説

「＋」は横線と縦線，「×」は斜めの線 2 本でできている。
第21回の CNN が線の向きに反応するなら，その反応を使って二つの図形を区別できるだろうか。

まず，線分の向きを判定するモデルのどの層を取り替えれば，「＋」と「×」の判定に使えるかを調べる。
次に，線分の分類で得た特徴をそのまま使う場合と，十字の画像に合わせて特徴も調整する場合を比べる。
どちらの場合も，学習前後で各層の重みを照合し，同じ画像で正解率を求める。

第21回の `exercise/line_cnn.py` と，学習した重みを保存した `outputs/exec21/source_cnn.pt` を用意する。
重みのファイルがなければ，第21回の基礎第2問を実行する。
各問のファイルには，次の準備に続けて，その問で使う箇所まで解説のコードを順に書く。

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from line_cnn import SmallCNN, draw_line, train_one_epoch

figure_dir = Path("outputs/exec23")
figure_dir.mkdir(parents=True, exist_ok=True)
source = Path("outputs/exec21/source_cnn.pt")
```

### 1. 線分の分類器のどこを使えるか

第21回の分類器に「＋」を入力しても，選べるのは横，縦，右下がり，右上がりの 4 方向だけである。
ただし，最後の線形層に入る特徴が線の向きによって変わるなら，その特徴から「＋」と「×」のスコアを計算することはできる。

例えば，特徴が 2 個だけで，横線への反応が 3，斜線への反応が 1 だったとする。
仮に「＋」の重みを $(1,-1)$，「×」の重みを $(-1,1)$ とし，どちらのバイアスも 0 とする。
すると，「＋」のスコアは $3-1=2$，「×」のスコアは $-3+1=-2$ となる。
実際のモデルには特徴が 16 個あり，それぞれに「横線への反応」などの名前は付いていない。
どの特徴にどれだけ重みを付けるかは，十字の画像と正解を使って学習する。

別の課題であらかじめ学習しておくことを **事前学習 (pretraining)**，そこで得た重みを新しい課題の出発点に使うことを **転移学習 (transfer learning)** という。
今回は線分の分類を事前学習とし，次のように十字の分類に転用する。

| 処理 | 画像 1 枚あたりの出力 | 十字の分類での扱い |
| --- | --- | --- |
| `features` で特徴マップを作る | $16\times8\times8$ | 第21回で学習した重みとバイアスを読み込む |
| `head[0]` でチャネルごとに平均し，`head[1]` で並べる | 16 個の特徴 | 同じ処理を使う。学習する係数はない |
| `head[2]` で特徴の重み付き和にバイアスを足す | 線分なら 4 個，十字なら 2 個のスコア | 出力が 2 個の線形層に取り替える |

### 2. 重みの読み込みと層の交換はどちらが先か

第21回の最後の線形層 `nn.Linear(16, 4)` では，重みの行列は 4 行 16 列で，1 行が 1 方向に対応する。
先に十字の分類用の層に取り替えると，重みの行列は 2 行 16 列になり，保存した 4 行分の重みを読み込めない。
そこで，出力が 4 個のモデルに保存した重みとバイアスを読み込んでから，最後の層だけを取り替える。

```python
saved = torch.load(source, map_location="cpu", weights_only=True)
model = SmallCNN()
model.load_state_dict(saved)
print(model.head[2].weight.shape)  # 予想は 4 行 16 列
torch.manual_seed(0)
model.head[2] = nn.Linear(16, 2)
print(model.head[2].weight.shape)  # 予想は 2 行 16 列
print(torch.equal(model.features[0].weight, saved["features.0.weight"]))
```

層の交換前後で `model.head[2].weight.shape` を比べると，最後の層の出力数を確認できる。
最後の `torch.equal` では，線形層を取り替えても最初の畳み込み層 `features.0` の重みが保存時と一致するかを確かめる。
このように，出力数を変えるための層の交換と，学習による重みの更新を区別する。

### 3. 十字の画像からどの層を学習し直すか

訓練画像は「＋」と「×」が各 2 枚，計 4 枚だけである。
畳み込み層を固定すれば，この 4 枚から決めるパラメータは最後の線形層の重みとバイアスだけで済む。
ただし，線分の分類で得た特徴だけでは二つの図形を十分に区別できないかもしれない。
そこで，畳み込み層も更新する場合と比べる。

学習済みの特徴を固定して線形層を学習する方法を **線形評価 (linear probing)**，学習済みの重みを新しい課題に合わせて調整する方法を **ファインチューニング (fine-tuning)** という。
今回は次の 2 条件で，学習する層の範囲を変える。

| 条件 | 畳み込み層 | 最後の線形層 | 確かめること |
| --- | --- | --- | --- |
| `probe` | 固定 | 更新 | 学習済みの特徴を線形層で組み合わせると，どこまで分類できるか |
| `full` | 更新 | 更新 | 特徴も調整すると，分類結果がどう変わるか |

#### 最後の線形層の初期値をそろえる

条件ごとにモデルを作り直し，線形層を取り替える直前に共通の乱数シード `1000 + seed` を指定する。
こうすると，両条件で新しい線形層の初期値をそろえながら，畳み込み層の初期化とは異なる乱数列を使える。

次の関数では，固定する層に `requires_grad_(False)` を指定し，その層のパラメータについて勾配を計算しないようにする。
`net.eval()` は評価時の動作に切り替えるだけで，パラメータは固定しない。
発展では，最初の畳み込み層だけを固定する `partial` と，事前学習した重みを読み込まない `scratch` も使える。

```python
def make_model(mode, seed):
    torch.manual_seed(seed)
    net = SmallCNN()
    if mode != "scratch":
        net.load_state_dict(saved)
    torch.manual_seed(1000 + seed)
    net.head[2] = nn.Linear(16, 2)
    if mode == "probe":
        net.features.requires_grad_(False)
    if mode == "partial":
        net.features[0].requires_grad_(False)
    return net
```

#### 更新する設定と，実際の変化を区別する

`requires_grad` から分かるのは，どのパラメータについて勾配を計算する設定かである。
例えば勾配がずっと 0 なら，更新の対象でも値が変わらない場合がある。
そこで，学習前の値を保存し，学習後の値と照合する。

```python
def snapshot(net):
    return {k: p.detach().clone() for k, p in net.named_parameters()}


def changes(net, before):
    return {k: (p - before[k]).detach().abs().max().item()
            for k, p in net.named_parameters()}
```

`snapshot` は `named_parameters()` で名前とパラメータを順に取り出し，`detach()` で勾配の計算から外して，`clone()` で別の記憶領域に複製する。
複製しないと，学習時に比較用の値まで変わることがある。
`changes` は，重みやバイアスの配列ごとに，学習前後での差の絶対値の最大値を返す。
配列の要素が一つでも変われば，この値は正になる。

### 4. 同じ画像で二つの条件を比べる

#### 訓練用 4 枚と検証用 200 枚を作る

第21回の `draw_line` で，中心をそろえて 2 本の線を描く。
横線と縦線を組み合わせた「＋」を 0，斜めの線 2 本を組み合わせた「×」を 1 とする。
交点の行と列はともに 4〜27 から選び，背景も含む全画素に標準偏差 0.3 の雑音を加える。
第21回より雑音が強いので，同じ線分を使った図形でも，学習済みの特徴がそのまま役立つかを確かめる必要がある。

```python
def crosses(n, seed):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(2), n)
    x = np.zeros((len(y), 1, 32, 32), dtype=np.float32)
    for i, label in enumerate(y):
        r, c = rng.integers(4, 28, size=2)
        for direction in ((0, 1) if label == 0 else (2, 3)):
            draw_line(x[i, 0], direction, r, c)
    x += rng.normal(0, 0.3, x.shape).astype(np.float32)
    return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


x, y = crosses(2, 10)
v, labels = crosses(100, 11)
loader = DataLoader(TensorDataset(x, y), batch_size=4)
```

`crosses(n, seed)` で各図形を `n` 枚ずつ作る。
`x, y` は訓練用 4 枚の画像と正解，`v, labels` は検証用 200 枚の画像と正解である。

#### 同じ回数だけ更新して正解数と変化量を求める

訓練用 4 枚を一つのバッチにまとめるので，1 エポックにつき更新は 1 回である。
全条件で 100 回更新し，最後の状態を比べる。

層を交換する前にオプティマイザを作ると，更新対象として登録されるのは交換前のパラメータである。
その後で線形層を取り替えても，新しい層のパラメータは更新されない。
そこで，`make_model` で層を交換してから，`requires_grad` が真のパラメータだけを Adam に渡す。

```python
def run(mode, seed):
    net = make_model(mode, seed)
    before = snapshot(net)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(100):
        train_one_epoch(net, loader, loss_fn, opt)
    net.eval()
    with torch.no_grad():
        train_ok = (net(x).argmax(1) == y).sum().item()
        val_ok = (net(v).argmax(1) == labels).sum().item()
    return train_ok, val_ok, changes(net, before)
```

`run` の戻り値は順に，訓練用 4 枚の正解数，検証用 200 枚の正解数，パラメータごとの変化量である。

### 5. 正解率の差から何が言えるか

`probe` と `full` では，どちらも畳み込み層の初期値に第21回で学習した重みを使う。
したがって，両者の比較から分かるのは，その重みを固定した場合と更新を許した場合の違いである。
ほかの違いを調べるには，比較する条件を次のように選ぶ。

- **事前学習の効果**　`full` と `scratch` を比べる。どちらも全層を更新し，`scratch` では畳み込み層の重みも乱数で初期化する。
- **最初の畳み込み層を更新する効果**　`full` と `partial` を比べる。どちらも事前学習した重みを使い，`partial` では 2 番目の畳み込み層と最後の線形層だけを更新する。

## 演習

作業リポジトリの `exercise/` に基礎第1問を `exec23_01.py`，基礎第2問を `exec23_02.py`，発展第1問を `exec23_03.py` として保存する。
基礎第1問では第4節の画像の準備まで，基礎第2問と発展第1問では第4節の `run` の定義までを使う。
予想と手計算は実行前に，結果と解釈は実行後にコメントに残す。
図の保存先は `outputs/exec23/` とする。

### 基礎レベル（2問）

#### 1. 訓練画像 4 枚から何個のパラメータを決めるか

1. 第4節で作った訓練画像 `x[i, 0]` を `plt.subplots(1, 4)` で並べ，正解の 0（＋）または 1（×）を添えて `exec23_01.png` に保存する。向きの異なる線が同じ中心で交わるかを確かめる。
2. `probe` と `full` のそれぞれで，更新対象のパラメータの個数を手計算する。1 番目の畳み込み層は入力 1，出力 8 チャネル，2 番目は入力 8，出力 16 チャネルである。畳み込み層ごとに入力チャネル数に $3\times3$ を掛け，バイアスの 1 を足してから出力チャネル数を掛ける。最後の線形層は 16 入力，2 出力で，バイアスもある。
3. 条件ごとに `net = make_model(mode, 0)` でモデルを作り，`sum(p.numel() for p in net.parameters() if p.requires_grad)` を表示して手計算と比べる。二つのモデルを別々の変数に残し，`head[2].weight` と `head[2].bias` の初期値がそれぞれ一致するかを `torch.equal` で照合する。

#### 2. 更新対象に指定した重みやバイアスは実際に変わったか

1. 訓練画像の枚数と更新対象のパラメータ数から，`probe` と `full` のどちらが検証用の画像で多く正解しそうか予想する。`run("probe", 0)` と `run("full", 0)` を実行し，変化量を表示する。固定したパラメータの変化量は 0 か，新しい線形層の値は変わったかを調べる。
2. シード 1，2 でも両条件を試す。画像の生成に使った乱数シードは変えない。訓練用の正解数を 4，検証用の正解数を 200 で割り，それぞれの正解率を求める。各シードについて両条件の訓練正解率と検証正解率，検証正解率の差（`full` − `probe`）を表に残す。
3. 検証正解率の差を 3 通りのシードで平均し，差の符号がそろうかも示す。訓練と検証の結果を踏まえ，どの層まで更新するか，理由とともに述べる。同じ訓練画像 4 枚を使ったことが結論の範囲をどう限るかにも触れる。

### 発展レベル（1問）

#### 1. 更新範囲と事前学習の効果を分ける

1. 事前学習の効果を調べるなら `full` と `scratch`，最初の畳み込み層を更新する効果を調べるなら `full` と `partial` を選ぶ。どちらか一組について，何が共通で何が違うかを実行前に書く。
2. 基礎第2問と同じ画像，シード 0，1，2，更新回数で `run` を使う。検証正解率の差と各層の変化量を示し，どの違いについて結論できるかを説明する。

## 詰まったときに見る資料

- [第21回で SmallCNN の構成と重みの保存先を確認する](21-image-model-basics.md)
- [PyTorch で分類層の交換と更新範囲の指定を確認する](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
