"""第24〜27回で使うCPU用の学習処理。入力はすべて torch.Tensor。"""

import torch
from torch.utils.data import DataLoader, TensorDataset


def standardize(x_train, x):
    """2次元の特徴量を，訓練例から求めた列ごとの平均と標準偏差で変換する。"""
    if x_train.ndim != 2 or x.ndim != 2 or x_train.shape[1] != x.shape[1]:
        raise ValueError("訓練用と変換対象を，同じ列数の2次元配列にしてください。")
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0, correction=0)
    return (x - mean) / torch.where(std == 0, torch.ones_like(std), std)


def fit(make_model, x, y, loss_fn, *, lr, batch_size, epochs, seed):
    """引数なしの関数 make_model でモデルを新しく作り，最終エポックの重みを返す。"""
    if len(x) != len(y) or len(x) == 0:
        raise ValueError("入力と正解は同じ件数で，1件以上必要です。")
    if lr <= 0 or epochs < 1 or batch_size < 1:
        raise ValueError("学習率，エポック数，バッチサイズを正にしてください。")
    torch.manual_seed(seed)
    model = make_model()
    # 重みの初期化とは独立に，訓練例の並び順を再現できるようにする。
    order = torch.Generator().manual_seed(seed)
    batches = DataLoader(TensorDataset(x, y), batch_size=batch_size,
                         shuffle=True, generator=order)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for inputs, targets in batches:
            optimizer.zero_grad()
            loss = loss_fn(model(inputs), targets)
            loss.backward()
            optimizer.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, x):
    """入力順にモデルの出力を返す。確率への変換は課題に合わせて行う。"""
    model.eval()
    return torch.cat([model(batch) for batch in x.split(32)])
