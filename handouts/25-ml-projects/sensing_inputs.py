"""第25〜28回の演習で使う入力と正解を作る。

このファイルを演習のスクリプトと同じフォルダに置いて使う。
例として、音の検証用データは次のように作る。

    from sensing_inputs import tone_pair
    a, b, labels, amplitudes = tone_pair("val")

split は "train"（学習用）、"val"（検証用）、"test"（テスト用）から選ぶ。
同じ split を指定すると同じデータを再生成できる。配列の先頭の軸は
場面または画像の番号を表す。学習時は入力と正解の対応を保って並べ替える。

NumPy を使う。環境音には SciPy と展開済みの ESC-50、数字には scikit-learn も必要。
ESC-50 の入手先は https://github.com/karolpiczak/ESC-50 。
音声を読み込む場合は、audio と meta が入ったフォルダのパスを指定する。

    from sensing_inputs import load_esc50, split_audio
    waves, labels, ids = load_esc50("../ESC-50-master", "train")
    blocks = split_audio(waves[0])
"""

import numpy as np


_SEEDS = {"train": 10, "val": 11, "test": 12}


def _generator(split):
    if split not in _SEEDS:
        raise ValueError('split は "train", "val", "test" のいずれかです。')
    return np.random.default_rng(_SEEDS[split])


def load_esc50(root, split, classes=("rooster", "chainsaw")):
    """ESC-50 の2種類の音を読み、16 kHz の波形、正解、元録音IDを返す。

    課題1は既定の2種類を使い、第24回は classes=("dog", "rain") を指定する。
    classes の順に正解を 0、1 とする。波形は (N, 80000) の float32、
    正解は (N,) の int64、元録音IDは (N,) の文字列配列。
    N は train、val、test の順に 48、16、16。音声を自動取得する処理は含まない。
    """
    import csv
    from pathlib import Path
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    folds = {"train": (1, 2, 3), "val": (4,), "test": (5,)}
    if split not in folds:
        raise ValueError('split は "train", "val", "test" のいずれかです。')
    if len(classes) != 2 or classes[0] == classes[1]:
        raise ValueError("異なる2クラスを指定してください。")
    root = Path(root)
    waves, labels, ids = [], [], []
    with (root / "meta" / "esc50.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["category"] not in classes or int(row["fold"]) not in folds[split]:
                continue
            path = root / "audio" / row["filename"]
            sr, x = wavfile.read(path)
            if sr != 44100 or x.shape != (5 * sr,):
                raise ValueError(f"{path} は 44.1 kHz、5秒のモノラル音声ではありません。")
            if x.dtype.kind == "i":
                x = x.astype(np.float32) / float(-np.iinfo(x.dtype).min)
            elif x.dtype == np.uint8:
                x = (x.astype(np.float32) - 128) / 128
            waves.append(resample_poly(x.astype(np.float32), 160, 441))
            labels.append(classes.index(row["category"]))
            ids.append(row["src_file"])
    if any(labels.count(k) != 8 * len(folds[split]) for k in (0, 1)):
        raise ValueError("件数が想定と異なります。クラス名と meta/esc50.csv を確認してください。")
    return np.stack(waves), np.asarray(labels, dtype=np.int64), np.asarray(ids)


def split_audio(x, rate=30):
    """16 kHz、5秒のモノラル波形を毎秒 rate 個のブロックに分ける。

    x は長さ 80000 の1次元配列。戻り値は時間順に並ぶ配列のリスト。
    rate=30 では先頭の50個が534点、残りの100個が533点になる。
    """
    x = np.asarray(x)
    if x.shape != (80000,):
        raise ValueError("x には長さ 80000 の1次元配列を指定してください。")
    if not isinstance(rate, (int, np.integer)) or not 1 <= rate <= 16000:
        raise ValueError("rate は 1 以上 16000 以下の整数です。")
    return np.array_split(x, 5 * int(rate))


def tone_pair(split):
    """1秒の音を2回観測し、a, b, labels, amplitudes を返す。

    a と b は同じ原波形に別々の雑音を加えた配列で、形は (N, 16000)。
    labels と amplitudes は (N, 2) で、列の順は 500 Hz、3000 Hz。
    labels は音の有無（1 があり）、amplitudes は抽選した振幅を表す。
    音がないときの実際の振幅は 0 なので、両者の積で求める。
    すべて float32 で、N は train、val、test の順に 256、64、128。
    """
    rng = _generator(split)
    count = {"train": 64, "val": 16, "test": 32}[split]
    patterns = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
    labels = np.repeat(patterns, count, axis=0)
    amplitudes = rng.choice([0.01, 0.1], size=labels.shape).astype(np.float32)
    phases = rng.uniform(0, 2 * np.pi, size=labels.shape)

    t = np.arange(16000) / 16000
    clean = np.zeros((len(labels), len(t)))
    for j, frequency in enumerate((500, 3000)):
        # 各場面の振幅と位相を、その場面の全時刻に適用する。
        amplitude = labels[:, j] * amplitudes[:, j]
        clean += amplitude[:, None] * np.sin(2 * np.pi * frequency * t + phases[:, j, None])

    a = clean + rng.normal(0, 0.1, size=clean.shape)
    b = clean + rng.normal(0, 0.1, size=clean.shape)
    return a.astype(np.float32), b.astype(np.float32), labels, amplitudes


def dark_digits(split):
    """手書き数字の画像を作り、clean, obs, labels, ids を返す。

    この関数には scikit-learn を使う。clean は元画像を 16 で割った配列。
    obs は利得 g をキーとする辞書で、obs[0.25] などで観測画像を取り出す。
    画像は float32 で形は (N, 1, 8, 8)。labels は 5 が 0、6 が 1 で、
    ids は load_digits() 内の元の行番号。両者とも int64 で形は (N,)。
    N は train、val、test の順に 200、60、103。
    """
    from sklearn.datasets import load_digits

    noise_rng = _generator(split)
    digits = load_digits()
    # 全区分で同じ順番を作り、重ならない範囲を選ぶ。
    order_rng = np.random.default_rng(0)
    part = {"train": slice(0, 100), "val": slice(100, 130), "test": slice(130, None)}
    selected = []
    for digit in (5, 6):
        original_ids = np.flatnonzero(digits.target == digit)
        shuffled = order_rng.permutation(original_ids)
        selected.append(shuffled[part[split]])
    ids = np.concatenate(selected).astype(np.int64)
    labels = (digits.target[ids] - 5).astype(np.int64)

    clean = digits.images[ids, None].astype(np.float32) / 16
    # 同じ画像の3条件で雑音を共有し、利得だけを変える。
    noise = noise_rng.normal(0, 0.06, size=clean.shape)
    obs = {}
    for g in (1.0, 0.25, 0.125):
        obs[g] = np.clip(g * clean + noise, 0, 1).astype(np.float32)
    return clean, obs, labels, ids


def exposure_pair(split):
    """同じ線分を短露出と長露出で観測し、short, long, mask, side, direction を返す。

    short と long は観測画像、mask は線分の画素だけが 1 の正解画像。
    いずれも float32 で形は (N, 1, 32, 32)。side は左が 0、右が 1。
    direction は横、縦、右下がり、右上がりを順に 0〜3 とする。
    両ラベルは int64 で形は (N,)。N は train、val、test の順に 256、64、128。
    """
    rng = _generator(split)
    count = {"train": 32, "val": 8, "test": 16}[split]
    # 行は下向き、列は右向きに増える。各組は（行の変化、列の変化）。
    steps = [(0, 1), (1, 0), (1, 1), (-1, 1)]
    n = 8 * count
    clean = np.empty((n, 1, 32, 32))
    clean[:, :, :, :16] = 0.04
    clean[:, :, :, 16:] = 0.55
    mask = np.zeros_like(clean, dtype=np.float32)
    side = np.empty(n, dtype=np.int64)
    direction = np.empty(n, dtype=np.int64)

    offsets = np.arange(-4, 5)
    i = 0
    for s, brightness in enumerate((0.10, 0.85)):
        for d, (dr, dc) in enumerate(steps):
            for _ in range(count):
                row = rng.integers(4, 28)
                col = rng.integers(4, 12) + 16 * s
                rows = row + dr * offsets
                cols = col + dc * offsets
                clean[i, 0, rows, cols] = brightness
                mask[i, 0, rows, cols] = 1
                side[i] = s
                direction[i] = d
                i += 1

    short = np.clip(clean + rng.normal(0, 0.045, size=clean.shape), 0, 1)
    long = np.clip(6 * clean + rng.normal(0, 0.045, size=clean.shape), 0, 1)
    return short.astype(np.float32), long.astype(np.float32), mask, side, direction
