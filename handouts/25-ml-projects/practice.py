"""第24回の演習用。作業リポジトリの直下で python exercise/practice.py digits run1 を実行。
audio を選ぶ場合は，先に作業リポジトリの隣に ESC-50-master を用意する。
出力は outputs/exec24/ の指定したサブフォルダに保存する。
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn

from sensing_inputs import load_esc50
from training import fit, predict


def digits_data(split):
    """3 と 8 を元画像の番号で分ける。別々の分割でも同じ順を使う。"""
    ds = load_digits()
    rng = np.random.default_rng(0)
    slices = {"train": slice(100), "val": slice(100, 130),
              "test": slice(130, None)}
    ids = np.concatenate([
        rng.permutation(np.flatnonzero(ds.target == digit))[slices[split]]
        for digit in (3, 8)
    ])
    x = torch.tensor(ds.images[ids, None], dtype=torch.float32) / 16
    y = torch.tensor(ds.target[ids] == 8, dtype=torch.long)
    return x, y, ids


def audio_data(split):
    from audio_cnn import log_mel

    waves, labels, ids = load_esc50("../ESC-50-master", split, ("dog", "rain"))
    x = log_mel(torch.from_numpy(waves))
    return x, torch.from_numpy(labels), ids


def check_split(train_ids, eval_ids):
    """同じ元画像や元録音の一部が両方に含まれる場合は処理を止める。"""
    common = set(train_ids) & set(eval_ids)
    if common:
        raise ValueError(f"元データが {len(common)} 件重複しています。")


def run(task, name, seed=0, final=False):
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("保存先は1個の新しいフォルダ名で指定してください。")
    out = Path("outputs/exec24") / name
    if out.exists():
        raise FileExistsError(f"別の名前を指定してください。既存の保存先は {out} です。")
    # 同じCPU環境での比較に使う。異なる環境での一致は保証しない。
    torch.set_num_threads(1)
    if task == "digits":
        from line_cnn import SmallCNN
        read = digits_data

        def make_model():
            return SmallCNN(num_classes=2)
    elif task == "audio":
        from audio_cnn import OrderCNN
        read = audio_data

        def make_model():
            return OrderCNN(split=False)
    else:
        raise ValueError("digits または audio を指定してください。")

    x, y, ids = read("train")
    xv, yv, ids_v = read("val")
    check_split(ids, ids_v)
    split = "test" if final else "val"
    if final:
        xe, ye, ids_e = read("test")
        check_split(ids, ids_e)
        check_split(ids_v, ids_e)
    else:
        xe, ye, ids_e = xv, yv, ids_v

    params = {"lr": 0.003, "batch_size": 16, "epochs": 10, "seed": seed}
    config = dict(params, task=task, split=split, torch=str(torch.__version__),
                  numpy=np.__version__, optimizer="Adam", threads=1)
    out.mkdir(parents=True)
    logging.basicConfig(filename=out / "run.log", level=logging.INFO,
                        format="%(message)s", force=True, encoding="utf-8")
    logging.info("config=%s", config)
    print("train", tuple(x.shape), "first 16", tuple(x[:16].shape))
    print(split, tuple(xe.shape), "classes", torch.bincount(ye).tolist())
    model = fit(make_model, x, y, nn.CrossEntropyLoss(), **params)
    scores = predict(model, xe)
    if scores.shape != (len(ye), 2) or not torch.isfinite(scores).all():
        raise ValueError("出力の形または数値を確認してください。")
    pred = scores.argmax(1)
    correct = int((pred == ye).sum())
    print(split, "correct", correct, "/", len(ye))
    logging.info("correct=%d total=%d", correct, len(ye))
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    np.savez(out / "results.npz", ids=ids_e, truth=ye.numpy(),
             scores=scores.numpy(), pred=pred.numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["digits", "audio"])
    parser.add_argument("name")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--final", action="store_true")
    run(**vars(parser.parse_args()))
