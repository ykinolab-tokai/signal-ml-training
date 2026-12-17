# 画像・音響信号処理と深層学習の技術基盤ゼミ

このリポジトリは、前提知識のない学生が 1 年で画像・音響信号処理と深層学習の技術基盤を身につけ、
自力で実装できるようにするための教材集です。
複数年にわたって繰り返し取り組むことで、基礎を定着させ、理解と実装の精度を高めることも狙います。

扱う範囲は、数学、信号処理、機械学習の理論とそれらの Python 実装です。
研究設計、研究評価、文章作法、発表作法を体系的に学ぶことは目的としていません。
第 13・14 回では、信号処理プロジェクトの実験結果をスライドで説明する方法も扱います。

全28回の構成で設計します。

# 全 28 回の内容

### 第 1〜14 回

| 回 | 主題 | 内容 | 資料 |
| -- | -- | -- | -- |
| 1 | 環境構築とワークフロー | ターミナル，ファイルパス，ディレクトリ操作，Python 仮想環境，VS Code, Git | [01 環境構築とワークフロー](handouts/01-environment-and-workflow.md) |
| 2 | Python 基礎 | 変数、関数，条件分岐，繰り返し，list、dict、スライス | [02 Python 基礎](handouts/02-python-basics.md) |
| 3 | 数学基礎とNumpy, Matplotlib | 初等関数とグラフ，グラフの平行移動，Numpy配列，Matplotlibによるグラフの描画 | [03 数学基礎とNumpy, Matplotlib](handouts/03-math-basics-numpy-matplotlib.md) |
| 4 | 微分と積分 | 傾き，数値微分，関数の極値，区分求積法，定積分と数値積分 | [04 微分と積分](handouts/04-differentiation-and-integration.md) |
| 5 | 線形代数 | ベクトル・行列の和，内積，行列積，ノルム，射影，線形変換，逆行列，固有値・固有ベクトル，対角化 | [05 線形代数](handouts/05-linear-algebra.md) |
| 6 | 確率 | 平均，分散，共分散，一様分布，正規分布 | [06 確率](handouts/06-probability.md) |
| 7 | 信号とサンプリング | 連続時間と離散時間，サンプリング周波数，サンプリング定理，信号に対する演算，量子化 | [07 信号とサンプリング](handouts/07-signals-and-sampling.md) |
| 8 | Fourier 変換 | DFT, 振幅スペクトルと位相スペクトル，窓関数 | [08 Fourier 変換](handouts/08-fourier-transform.md) |
| 9 | 音響信号 | 音の再生，収録，読み込み，書き込み，STFT，メルスペクトログラム | [09 音響信号](handouts/09-audio-signals.md) |
| 10 | 線形時不変システムと畳み込み | 線形時不変システム，畳み込み，畳み込み定理，フィルタと周波数応答 | [10 線形時不変システムと畳み込み](handouts/10-lti-systems-and-convolution.md) |
| 11 | ノイズと信号復元 | 加法性ノイズ，信号とノイズのスペクトル，Wiener フィルタ | [11 ノイズと信号復元](handouts/11-noise-and-signal-restoration.md) |
| 12 | 画像信号 | 2次元信号，画像の読み込み，表示，幾何変換，2次元DFT，2次元フィルタ | [12 画像信号](handouts/12-image-signals.md) |
| 13 | 信号処理プロジェクト | 音声区間検出，クリッピングで失われた波形の復元，連写画像のノイズ除去，位相相関による画像位置合わせから 1 つを選び，ベースラインを実装して改良前後の結果を比較する | [13 信号処理プロジェクト](handouts/13-sp-projects.md) |
| 14 | 信号処理プロジェクトの発表 | 第 13 回のプロジェクトの課題，手法，結果，失敗例の発表と質疑 | [14 信号処理プロジェクトの発表](handouts/14-sp-project-presentation.md) |

### 第 15〜28 回

| 回 | 主題 | 内容 | 資料 |
| -- | -- | -- | -- |
| 15 | 年間方針と機械学習の流れ | 年間方針，役割分担，生成 AI 運用，教師あり学習の流れ（データ，モデル，損失，最適化，評価），train・validation・test | [15 年間方針と機械学習の流れ](handouts/15-annual-policy-and-ml-overview.md) |
| 16 | 連続最適化 | 偏微分と勾配，勾配降下法，学習率，局所解，最小二乗法，確率的勾配降下法 | [16 連続最適化](handouts/16-continuous-optimization.md) |
| 17 | PyTorch の基礎 | tensor，自動微分，勾配の確認，optimizer，scheduler，学習ループ | [17 PyTorch の基礎](handouts/17-pytorch-basics.md) |
| 18 | 最尤推定と MAP 推定 | 尤度，最尤推定と損失関数，sigmoid と softmax，MAP 推定と正則化 | [18 最尤推定と MAP 推定](handouts/18-mle-and-map-estimation.md) |
| 19 | ニューラルネットワークによる回帰と分類 | 多層パーセプトロン，活性化関数，回帰と二乗誤差，分類と交差エントロピー，誤差逆伝播法，学習曲線，過学習と early stopping | [19 ニューラルネットワークによる回帰と分類](handouts/19-neural-network-regression-and-classification.md) |
| 20 | データパイプライン | Dataset，DataLoader，前処理，augmentation | [20 データパイプライン](handouts/20-data-pipeline-engineering.md) |
| 21 | 画像のための CNN | 畳み込み層，receptive field，画像分類の baseline，residual block | [21 画像のための CNN](handouts/21-image-model-basics.md) |
| 22 | 音響表現とモデル | STFT，mel，1D CNN，CRNN | [22 音響表現とモデル](handouts/22-audio-representations-and-models.md) |
| 23 | transfer learning と fine-tuning | freeze，linear probe，partial fine-tuning | [23 transfer learning と fine-tuning](handouts/23-transfer-learning-and-fine-tuning.md) |
| 24 | 実験コードの整備 | config，CLI，logging，乱数シード，test，PR と code review | [24 実験コードの整備](handouts/24-experiment-code-engineering.md) |
| 25 | 年度別発展テーマ 第 1 回 | 選択テーマの問題設定、最小実装、評価観点 | [25 年度別発展テーマ：問題設定](handouts/25-advanced-theme-framing.md) |
| 26 | 年度別発展テーマ 第 2 回 | 選択テーマの比較実験、失敗分析、改善 | [26 年度別発展テーマ：比較実験](handouts/26-advanced-theme-comparison.md) |
| 27 | 年度別発展テーマ 第 3 回 | 選択テーマの整理、再利用可能な実装資産化、共有 | [27 年度別発展テーマ：整理](handouts/27-advanced-theme-wrapup.md) |
| 28 | 統合デモ | 技術デモ、code walkthrough、共通資産反映 | [28 技術デモと walkthrough](handouts/28-technical-demo-and-walkthrough.md) |

第 25〜27 回は、その年度に選んだ 1 つの発展テーマを 3 回に分けて扱う枠です。画像、音響、共通基盤を同じ年度にすべて扱う枠ではありません。候補テーマ別 handout は [`handouts/advanced/`](handouts/advanced/) に記録として残し、学生は 25〜27 の入口 handout から順に作業します。

## 配布資料とテンプレート

ゼミでは，授業時間の都合上，要点のみの最小限の説明とその理解を確認する演習のみを扱い，それらはhandoutsで管理する．詳細な説明や補足説明等を含めた完全な資料はtextbookとして用意し，必要に応じて確認できるようにする

初めてこのゼミに参加する学生には，演習全問の実施を求めません。2回目の参加となるB4・M1・M2の学生は，昨年度取り組まなかった，または解けなかった演習に取り組みます。

- 学生に直接配布する資料は、すべて Markdown ファイルとして [`handouts/`](handouts/) に配置します。
- HTML版は `python3 scripts/build_handouts.py` で生成できます。各回は `build/handouts/` 内の対応するHTMLファイル1つで配布でき、CSSなどの別添は不要です。全資料の確認には `build/handouts/index.html`、一括配布には `build/handouts.zip` を使います。詳細は [HTML生成の説明](scripts/README.md) を参照してください。
- 第 25〜27 回の発展テーマ枠は、年度ごとに画像・音響・共通基盤のうち 1 テーマだけを選び、3 回に分けて扱います。各回の入口 handout は `handouts/25-...md` から `handouts/27-...md` に置き、候補テーマ別 handout は [`handouts/advanced/`](handouts/advanced/) に置きます。
- 学生用の作業リポジトリは，[第1回の作成手順](handouts/01-environment-and-workflow.md#自分用作業リポジトリの作成)で [作業用テンプレート](https://github.com/ykinolab-tokai/signal-ml-work-template)から作ります。保存先と作業リポジトリ内のPython環境の使い方は [共通手順](handouts/README.md#作業場所と保存先)に従います。説明・結果はコードコメントや既存の結果ファイルに残し，別レポートは必要な課題で指定された場合だけ作ります。
- 配布資料を執筆するための雛形は [`templates/session-template.md`](templates/session-template.md) に置きます。学生の解答用リポジトリを作るテンプレートとは別のものです。
- README から各資料へのリンクは相対リンクで統一します。GitHub 上でも clone 後でも追いやすい構成を保つためです。

## 4. 各回の標準的な時間配分

100 分は原則として次の配分で固定します。

1. 0〜10 分：冒頭小テストと前回内容の再確認。原則として生成 AI は使用しない。
2. 10〜20 分：前回の要点と典型的な詰まりを共有する。担当学生が短く報告する。
3. 20〜40 分：中核概念に関する mini lecture。教員の説明はここに集中する。
4. 40〜55 分：guided exercise。配布済みの `.py` script や最小コードを使い、その概念を自分で確かめる。前半は原則として生成 AI を使用しない。
5. 55〜80 分：レイヤ別演習。B3 は基礎課題、B4 は extension task、M は extension の遂行と mentor を担当する。生成 AI は利用可とするが、利用時は必ず申告する。
6. 80〜95 分：2〜3 組の short demo または口頭確認。スライドは不要とし、コード・図・出力のみを使う。
7. 95〜100 分：exit ticket の記入と次回課題の確認。

第 14 回と第 28 回のような統合回だけは、demo の比重を増やし、60 分程度を確保してよいものとします。
第 14 回のプロジェクト発表ではスライドを使います。持ち時間と構成例は[第 13 回の共通資料](handouts/13-sp-projects.md)を参照してください。
