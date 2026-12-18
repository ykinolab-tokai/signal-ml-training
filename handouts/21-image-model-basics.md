# 第21回 画像のどこに線分があっても向きを分類できるか

## この回の目標

左半分に線分を描いた画像で分類器を学習させる。線分を右半分に移すと向きの判定が変わるかを，フィルタの計算と移動前後の分類結果から説明できる。

## 解説

画像の左側に描いた横線を右に動かしても，正解は「横」のままである。
分類器も，線分の位置によらず「横」と判定するだろうか。

第12回では，画像のどの位置でも同じフィルタを使って輪郭を検出した。
今回は，線分の向きを分類できるようにフィルタの係数を学習で決める。
まず，フィルタが各位置で何を計算し，分類器がその結果からどう向きを判定するかを調べる。
次に，学習した分類器を使い，同じ検証画像で線分を移す前と後の判定を比べる。

第23回でも使う関数とモデルは `exercise/line_cnn.py` にまとめる。
次の準備に続けて，第2〜4節で「追記」と示すコードを順に書く。
手計算の検算とモデルの学習には，それぞれ演習用のファイルを使う。

```python
from pathlib import Path

import numpy as np
import torch
from torch import nn

figure_dir = Path("outputs/exec21")
```

### 1. 同じフィルタで隣り合う画素を比べる

横に並ぶ 3 画素の明るさが左から 2，5，2 だとする。
左の 2 画素に係数 $(-1,1)$ を重ね，対応する値の積を足すと $-2+5=3$ になる。
係数を右に 1 画素ずらすと $-5+2=-3$ になる。
どちらも右の画素値から左の画素値を引いた値なので，符号からどちら側が明るいかが分かる。

フィルタの係数を並べた配列を **カーネル (kernel)** という。
第10回の畳み込みではカーネルを反転させた。
今の例のように，反転させずに位置をずらしながら積の和を求める計算を **相互相関 (cross-correlation)** という。
PyTorch の **畳み込み層 (convolutional layer)** `nn.Conv2d` が行うのは相互相関である。

学習でカーネルの係数を更新する前に，手計算と同じ係数を指定して動作を確かめよう。
`exercise/exec21_01.py` で，入力の軸を画像の枚数，チャネル数，高さ，幅の順に並べる。
白黒画像は明るさを表す 1 チャネルだけを持つ。ここでは 1 行 3 列の画像が 1 枚なので，入力の形は `(1, 1, 1, 3)` になる。

```python
import torch
from torch import nn

x = torch.tensor([[[[2., 5., 2.]]]])
layer = nn.Conv2d(1, 1, kernel_size=(1, 2), bias=False)
with torch.no_grad():
    layer.weight[0, 0] = torch.tensor([[-1., 1.]])
    print(layer(x)[0, 0])  # 手計算による予想は [[3, -3]]
```

`layer(x)[0, 0]` で，最初の画像の最初の出力チャネルを取り出す。
カーネルの幅が 2 画素なので，カーネルの左端を置けるのは画像の左端と中央の 2 か所である。
出力の 1 行 2 列に，手計算した 3 と −3 がこの順に並ぶかを確かめる。

このように，一つの出力チャネルのどの位置でも同じ係数を使うことを **重み共有 (weight sharing)** という。
出力を位置ごとに並べた配列が **特徴マップ (feature map)** である。
入力が複数のチャネルを持つ場合，各チャネルに対応するカーネルで積の和を求め，全チャネル分を足す。
上の例では `bias=False` としたが，通常はさらに出力チャネルごとに一つのバイアスを足す。

### 2. 各位置の反応から線分の向きをどう判定するか

線分の向きは，離れた画素の並びにも表れる。
近くの画素に対する反応を何段かに分けてまとめると，どこまで離れた画素を参照できるだろうか。
畳み込み層を使う **畳み込みニューラルネットワーク (convolutional neural network, CNN)** で，32 行 32 列の画像を処理する例を考える。

#### 一つの出力にどこまでの画素が影響するか

`nn.Conv2d(1, 8, 3, padding=1)` は，1 チャネルの入力に $3\times3$ のカーネルを使い，8 枚の特徴マップを作る。
画像の端にも窓の中心を置けるように，画像の周囲を 1 画素ずつ 0 で補う。
このように周囲に値を補う操作を **パディング (padding)**，窓を 1 回にずらす幅を **ストライド (stride)** という。
ここではストライドが 1 なので，上下を補った高さ 34 の画像で，高さ 3 の窓を下に 31 回ずらせる。
最初の位置を含めると，出力は $32+2-3+1=32$ 行になる。

次に ReLU で負の値を 0 にし，`nn.MaxPool2d(2)` で，重ならない $2\times2$ の領域ごとに最大値を取る。
この操作を **最大プーリング (max pooling)** という。
窓を 2 画素ずつずらすので，特徴マップの高さと幅はともに半分になる。

出力の 1 点に影響しうる入力の範囲を **受容野 (receptive field)** という。
横方向に着目し，受容野の幅を $r$，隣り合う出力 2 点の受容野の中心間隔を $j$ とする。
どちらも元画像の画素数で表す。

次の層で隣り合う $K$ 点をまとめるとき，最初の点から最後の点までは $K-1$ 区間ある。
したがって，両端の点の受容野の中心は $(K-1)j$ だけ離れている。
この間隔を最初の点の受容野の幅 $r$ に足すと，新しい受容野の幅が分かる。
ストライドが $S$ なら，隣の窓までの間隔も $S$ 倍になる。
新しい幅 $r'$ と間隔 $j'$ を式で表すと，次のようになる。

$$
r' = r+(K-1)j,\qquad j' = Sj
$$

| 処理 | 特徴マップの幅 | 受容野の幅 $r$ | 中心間隔 $j$ |
| --- | ---: | ---: | ---: |
| 入力 | 32 | 1 | 1 |
| 3 列の畳み込みと ReLU | 32 | $1+2\times1=3$ | 1 |
| 2 列の最大プーリング | 16 | $3+1\times1=4$ | 2 |
| 3 列の畳み込みと ReLU | 16 | $4+2\times2=8$ | 2 |
| 2 列の最大プーリング | 8 | $8+1\times2=10$ | 4 |

高さ方向にも同じ計算が成り立つ。
最後の特徴マップの 1 点が参照できるのは最大 $10\times10$ の領域で，画像の端ではこの範囲に補った 0 が含まれる。

#### 位置ごとの反応を平均すると何が残るか

表の計算をする部分を `features`，その出力から線分の向きを判定する部分を `head` とする。
それぞれを第19回の `nn.Sequential` で組み立て，次の定義を `line_cnn.py` に追記する。

```python
class SmallCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))
```

`class SmallCNN(nn.Module)` は，PyTorch のモデルに共通する機能を `nn.Module` から引き継ぐ。
`model = SmallCNN()` と書くと `__init__` が呼ばれ，`super().__init__()` で層を登録する準備をする。
続いて，作成中のモデル `self` に `features` と `head` を登録する。

`model(x)` を呼ぶと `forward` が実行される。
`features` は画像 `x` から 16 チャネルの特徴マップを作る。
`head` では `nn.AdaptiveAvgPool2d(1)` がチャネルごとに $8\times8$ 点の平均を取り，`nn.Flatten()` が画像 1 枚につき 16 個の平均値を 1 行に並べる。
最後の線形層がこの 16 個の値から，4 方向のスコアを求める。

各チャネルで値の並びだけが変わるなら，平均は変わらない。
では，画像を動かすと，特徴マップの値は並びが変わるだけだろうか。
画像の端に補った 0 や最大プーリングの窓の境界と線分の位置関係が変わると，反応の大きさも変わりうる。
そこで，移動前後で実際の判定を比べる。

### 3. 線分の位置以外の条件をどうそろえるか

画像の左半分に 9 画素からなる線分を 1 本描く。
正解は線分の向きで，横を 0，縦を 1，右下がりを 2，右上がりを 3 とする。
線分の画素だけが 1 で，ほかが 0 の配列を **マスク (mask)** という。
第25回で線の位置を求める課題では，このようなマスクを正解に使う。

行と列は 0 から数える。
線分の中心から前後に 4 画素ずつ進んでも左半分の列 0〜15 に収まるよう，中心の列を 4〜11 から選ぶ。
次の関数を `line_cnn.py` に追記する。

```python
def draw_line(mask, label, row, col):
    dr, dc = [(0, 1), (1, 0), (1, 1), (1, -1)][label]
    for t in range(-4, 5):
        mask[row + t * dr, col + t * dc] = 1


def lines(n, seed):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(4), n)
    mask = np.zeros((len(y), 1, 32, 32), dtype=np.float32)
    for i, label in enumerate(y):
        r, c = rng.integers(4, 28), rng.integers(4, 12)
        draw_line(mask[i, 0], label, r, c)
    noise = rng.normal(0, 0.1, mask.shape).astype(np.float32)
    x = torch.from_numpy(mask + noise)
    return x, torch.tensor(y, dtype=torch.long), torch.from_numpy(mask)
```

`lines(n, seed)` は，向きごとに `n` 枚ずつ作り，雑音を加えた画像，向き，マスクを返す。
位置を変えても同じ雑音で比べられるように，検証画像の左右半分を入れ替える。
画像のテンソルを `x` とすると，この操作は `x.roll(16, dims=-1)` と書ける。
線分と背景の雑音が一緒に右へ 16 列移動し，右端を越えた部分は左端に戻る。

第2節で求めたように，最後の特徴マップで隣り合う 2 点の中心間隔は，元画像の 4 列分である。
今回はその倍数の 16 列を動かすので，最大プーリングの窓の境界に対する線分の位置は保たれる。
ただし，画像の端に来る部分では隣り合う画素が変わる。
この実験で確かめられるのは，この 16 列の移動に対する判定の変化である。

### 4. 学習後の判定をどう比べるか

#### 1 エポックの平均損失を求める

第20回の `train_one_epoch` に損失関数を引数として加え，バッチごとの件数に代えて，学習中の画像 1 枚あたりの平均損失を返すようにする。
損失関数はバッチ内の平均を返すものとする。
最後のバッチに端数があっても，実際の枚数を掛けて各バッチの合計に戻し，全バッチで足してから総枚数で割ればよい。
次の関数を `line_cnn.py` に追記する。ここでは，1 エポックですべての訓練画像を 1 回ずつ使う。

```python
def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total = 0.0
    for x, y in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)
```

各バッチの損失は，そのバッチで重みを更新する直前に求める。
したがって，この平均損失は，1 エポック終了時の重みで全画像を評価し直したときの平均損失とは異なりうる。

今回は線分の 4 方向から一つを選ぶ。
第18回で 2 クラスに使ったソフトマックスを 4 クラスに広げる。
各方向のスコアに指数関数を適用し，得られた 4 個の値の和を求める。
それぞれの値をこの和で割ると，各方向の確率になる。
`nn.CrossEntropyLoss()` は 4 列のスコアから，正解の列に対応する確率の負の対数を求め，バッチ内で平均する。

#### 移動前後で同じ検証画像を比べる

次のコードは `exercise/exec21_02.py` に書く。
訓練用 1,000 枚だけを並べ替え，検証用 200 枚は移動前後で同じ画像を対応付けられるよう元の順で扱う。
`generator` は並べ替え専用の乱数生成器である。

```python
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from line_cnn import SmallCNN, lines, figure_dir, train_one_epoch

figure_dir.mkdir(parents=True, exist_ok=True)
x, y, mask = lines(250, 0)
v, labels, _ = lines(50, 1)
loader = DataLoader(TensorDataset(x, y), 32, shuffle=True,
                    generator=torch.Generator().manual_seed(0))
torch.manual_seed(0)
model = SmallCNN()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for epoch in range(5):
    mean_loss = train_one_epoch(model, loader, nn.CrossEntropyLoss(), opt)
    print(epoch + 1, mean_loss)  # 何周目かと，画像 1 枚あたりの平均損失
```

1,000 枚を 32 枚ずつに分けると，32 枚のバッチが 31 個と，最後に 8 枚のバッチが 1 個できる。
`len(loader)` で 1 エポックの更新回数が 32 回になるかを確かめ，平均損失が 5 エポックでどう変わるかを見る。

線分の向きをどう取り違えたかを調べるため，正解と予測の組ごとに枚数を数えた **混同行列 (confusion matrix)** を作る。
行を正解，列を予測として 0 から数えると，セル $(1,0)$ は縦を横と判定した枚数になる。

移動前と移動後のそれぞれについて，検証画像 200 枚のスコアを 200 行 4 列の `z` に並べる。
1 行が画像 1 枚，1 列が線分の 1 方向に対応する。
`pred = z.argmax(1)` で各行から最大値の列番号を取り出すと，画像ごとに予測した向きが分かる。
`4 * labels + pred` とすれば，例えば $(1,0)$ の組には $4\times1+0=4$ という番号が付く。
`torch.bincount(4 * labels + pred, minlength=16).reshape(4, 4)` で番号ごとの件数を数え，4 行 4 列に並べる。

左右で正解数が同じでも，ある画像で正解から誤りに，別の画像で誤りから正解に変わっているかもしれない。
両方とも誤りで，予測した向きだけが変わることもある。
そこで，同じ番号の画像を左右で対応付け，予測した向きと正誤の両方を比べる。

第23回で学習済みのモデルを使うため，重みとバイアスを名前ごとにまとめた `model.state_dict()` を保存する。
同じ構造のモデルに読み込み，同じ判定を再現できるかも確かめる。

## 演習

作業リポジトリのルートから実行する。
`exercise/` に基礎第1問を `exec21_01.py`，基礎第2問を `exec21_02.py`，発展第1問を `exec21_03.py` として保存する。
実行前に予想と手計算，実行後に確認した値とその解釈をコメントに残す。
図，マスク，重みの保存先は `outputs/exec21/` とする。

### 基礎レベル（2問）

#### 1. カーネルの向きを確かめる

1. `torch.arange(25.).reshape(1, 1, 5, 5)` に，行が上から順に `[1,0,-1]`，`[2,0,-2]`，`[1,0,-1]` のカーネルを重ねる。周囲に 0 を補わないとき，出力の形と左上の値を手計算する。
2. 第1節の層を `nn.Conv2d(1, 1, 3, bias=False)` に替えて係数を指定する。出力を表示し，手計算と照合する。カーネルを上下にも左右にも反転した場合，出力の符号がどうなるかを説明する。

#### 2. 線分を右へ 16 列移すと判定は変わるか

1. 第4節の学習例で，学習を始める前に `mask.sum((1, 2, 3))` が各画像で 9 になることを確認する。移動前後で正解率が変わるかを予想し，根拠を書く。学習後，`torch.save(mask, figure_dir / "masks.pt")` でマスクを保存する。
2. `model.eval()` の後，`with torch.no_grad():` の中で，移動前の `v` と移動後の `v.roll(16, dims=-1)` のスコアを求める。予測をそれぞれ `pred_left`，`pred_right` に入れる。左右それぞれの正解率と混同行列を表示し，各行の和が 50 か確かめる。
3. `(pred_left != pred_right).sum()` で，予測した向きが変わった枚数を求める。さらに `a = pred_left == labels`，`b = pred_right == labels` として，両方正解，左だけ正解，右だけ正解，両方誤りの 4 通りを数える。例えば左だけ正解した枚数は `(a & ~b).sum()` である。合計は 200 になるか。
4. 右側で誤った画像を 1 枚選び，正解と予測から混同行列のセルを特定する。右側ですべて正解した場合は，右側のスコアを `z` として，正解の確率 `z.softmax(1)[torch.arange(len(labels)), labels]` が最小の画像を選ぶ。
5. 選んだ画像の番号を `i` とする。`v[i]` はチャネルを含む 3 次元なので，チャネル 0 を取り出して 2 次元の画像を描く。`fig, ax = plt.subplots(1, 2)` とし，左に `ax[0].imshow(v[i, 0], cmap="gray")`，右に `ax[1].imshow(v.roll(16, dims=-1)[i, 0], cmap="gray")` で同じ画像の移動前後を示す。予測を添えて `exec21_02.png` に保存し，今回の移動について何が言えるかを述べる。
6. `path = figure_dir / "source_cnn.pt"` として `torch.save(model.state_dict(), path)` で重みを保存する。`other = SmallCNN()` を作り，`other.load_state_dict(torch.load(path, weights_only=True))` で読み込む。`other` を評価モードに切り替え，`torch.allclose(model(v), other(v))` で両モデルの出力を照合する。

### 発展レベル（1問）

#### 1. 入力を足す経路は何を残すか

層の出力 $F(x)$ と入力 $x$ の形をそろえて足し合わせる **残差接続 (residual connection)** を調べる。

1. `torch.manual_seed(0)` の後で `x = torch.randn(2, 8, 16, 16)` と `F = nn.Conv2d(8, 8, 3, padding=1)` を作る。重みとバイアスを `nn.init.zeros_` で 0 にしたときの `F(x)` と `x + F(x)` を予想し，`torch.equal` で確認する。
2. $F(x)$ を 16 チャネルに変えると，どの軸の長さが入力と合わなくなるか。$F(x)$ に足す側の $x$ に `nn.Conv2d(8, 16, 1)` を適用すると，何が可能になり，何が保証されなくなるかを説明する。

## 詰まったときに見る資料

- [PyTorch の Conv2d で係数と出力の形を確認する](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)
- [第20回でミニバッチの作成と評価時の設定を確認する](20-data-pipeline-engineering.md)
- [PyTorch で重みを保存して読み込む](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
