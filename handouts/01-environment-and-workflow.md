# 第01回 環境構築とワークフロー

## この回の目標

自分の PC で Python を使って図を作り，プログラムと図を Git で記録して GitHub に送ることができる。

## 解説

第1〜7節では全員が授業で使う環境を整え，第8・9節ではプログラムの実行方法と変更の記録方法を学ぶ。
初めての人は第1節から順に進む。
途中から再開する人は，次の表でどこまで準備できたかを確かめる。

| 手順 | ここまでできれば次に進める |
| --- | --- |
| [第1〜3節　操作の準備](#1-どの画面で何をするか) | ターミナルで作業場所を確認し，別のフォルダへ移動できる |
| [第4・5節　GitHub との接続](#4-github-に接続して-git-の著者情報を設定する) | 自分の非公開リポジトリを PC にコピーし，接続先を確認できる |
| [第6・7節　Python と VS Code の準備](#6-授業用の-python-を準備する) | 授業用の Python 3.12 が動き，VS Code で自分のファイルを開ける |
| [第8・9節　実行と記録](#8-python-で図を作り保存先を確かめる) | 図の保存先と，GitHub に送るファイルの確認方法が分かる |

**図を保存するための準備**

次のコードは，Python で計算や作図に使う機能を読み込み，図を保存するフォルダを用意する。
**ここではまだ入力しない。** 第8節の作図例と演習の大問2で使う。

```python
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

figure_dir = Path("outputs/exec01")
figure_dir.mkdir(parents=True, exist_ok=True)
```

### 1. どの画面で何をするか

この授業では，プログラムを書き，実行して結果を確かめ，変更を記録する。
作業に応じて，次の三つの画面を使い分ける。

| 使う画面 | ここで行うこと |
| --- | --- |
| VS Code（Visual Studio Code） | プログラムを書いて保存する。作成した図を開く |
| ターミナル | コマンドを入力して，Python を実行したり，Git で変更を記録したりする |
| ブラウザ | GitHub にログインし，送ったファイルを確認する |

**Python** はプログラムを書くための言語である。
この資料では，そのプログラムを実行するソフトウェアも Python と呼ぶ。
**Git** はファイルの変更履歴を記録するツールで，ファイルと履歴をまとめて管理する単位を **リポジトリ (repository)** という。
**GitHub** はリポジトリをインターネット上に保存し，共有できるサービスである。

#### コマンドの読み方

コンピュータへの指示を文字で入力する方法を **CLI (command line interface)** という。
**ターミナル (terminal)** に指示（**コマンド**）を入力して Enter キーを押すと，**シェル (shell)** がその指示を読み取って実行する。

例えば，次のコマンドは Git のバージョンを表示する。
第2節で Git を準備した後に使う。

```bash
git --version
```

`git` はツールの名前で，空白の後の `--version` はバージョンの表示を指示する。
コマンドは一つずつ実行し，次の入力を待つ表示に戻ったら結果を確認する。
何も表示せずに終わるコマンドもある。

- `sudo` は管理者の権限でコマンドを実行する。ソフトウェアをインターネットから取得して実行するときも，入力内容と配布元を確認してから実行する。
- 予期しないエラーが出たら，そこで止める。解決できないときは，実行したコマンドとエラーメッセージを担当教員に伝える。パスワードや認証コードなどは共有しない。

#### 自分の PC に合う手順を選ぶ

Windows や macOS など，PC 全体を管理する基本ソフトウェアを **OS (operating system)** という。
第2節では，自分の OS に合う手順だけを行う。

- **Windows** では，まず PowerShell で [Ubuntu を準備する](#環境構築-windows)。Ubuntu は Linux の一種で，この授業では Windows 上で動かす。第3節以降は Ubuntu のターミナルを使う。
- **Mac** では，[ツールの準備](#環境構築-mac)から演習まで，macOS の「ターミナル」を使う。

### 2. OS に合わせてツールを準備する

すでに使えるツールは，動作を確認してインストールを省く。

#### 環境構築 (Windows)

Windows では，**WSL2**（Windows Subsystem for Linux 2）で Ubuntu 24.04 LTS を動かし，その中で Git と Python を使う。
手順1と2では Windows のシェルである PowerShell にコマンドを入力し，手順3で Ubuntu に切り替える。

**1. 管理者の PowerShell で WSL を準備する**

スタートメニューで「PowerShell」を検索し，「管理者として実行」を選ぶ。
VS Code，Windows Terminal，WSL 本体の順に，未導入のものだけをインストールする。

```powershell
winget install --id Microsoft.VisualStudioCode --exact
winget install --id Microsoft.WindowsTerminal --exact
wsl --install --no-distribution
```

再起動を求められたら，PC を再起動して管理者の PowerShell を開き直し，`wsl --update` から再開する。

```powershell
wsl --update
wsl --version
```

WSL 本体が [2.4.10 以上](https://ubuntu.com/wsl/docs/stable/howto/install-ubuntu-wsl2/)なら手順2 へ進む。
古ければ再度更新し，PowerShell を開き直して確認する。

**2. 通常の PowerShell で Ubuntu をインストールする**

管理者の PowerShell を閉じ，Windows Terminal で通常の PowerShell を開く。
まず Windows 側の VS Code に WSL 拡張機能を追加する。
`code` が見つからなければ，Windows Terminal を開き直して再度実行する。

```powershell
code --install-extension ms-vscode-remote.remote-wsl
```

`wsl -l -v` の一覧に `Ubuntu-24.04` があれば，次の2行を省く。
新しく入れる場合は，1行目の一覧に `Ubuntu-24.04` があることを確認してから 2行目を実行する。

```powershell
wsl --list --online
wsl --install -d Ubuntu-24.04
```

Ubuntu の初回起動時に，ユーザー名とパスワードを設定する。
`sudo` にも同じパスワードを使う。
入力中は画面に文字が表示されない。

次のコマンドは **PowerShell** で実行する。
Ubuntu が開いていれば，別のタブで PowerShell を開く。

```powershell
wsl -l -v
```

`Ubuntu-24.04` の `VERSION` が `2` なら手順3 へ進む。
`1` なら `wsl --set-version Ubuntu-24.04 2` を実行し，`wsl -l -v` で再確認する。

**3. Ubuntu のターミナルに切り替える**

`Ubuntu-24.04` を既定にする場合だけ，PowerShell で `wsl --set-default Ubuntu-24.04` を実行する。
次のコマンドで，PowerShell から Ubuntu を起動する。

```powershell
wsl -d Ubuntu-24.04
```

**ここからは Ubuntu で実行する。** 次回は Windows Terminal で `Ubuntu-24.04` を選んで再開する。

```bash
cd ~
cat /etc/os-release
```

`VERSION_ID="24.04"` を確認し，Python と Git などをインストールする。
`[Y/n]` が表示されたら `Y` を入力して Enter キーを押す。

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip git curl wget
```

**4. Ubuntu で GitHub CLI と VS Code を確認する**

GitHub を操作する **GitHub CLI**（`gh`）を用意する。
`gh --version` でバージョンが表示されれば，下のインストールは省く。
初めて使う場合は，GitHub CLI の配布元と，配布元の署名を確かめるための鍵を登録してから，`gh` をインストールする。
`\` で終わる行は，次の行と合わせて実行する。

```bash
sudo mkdir -p -m 755 /etc/apt/keyrings
wget -qO- https://cli.github.com/packages/githubcli-archive-keyring.gpg \
  | sudo tee /etc/apt/keyrings/githubcli-archive-keyring.gpg > /dev/null
sudo chmod go+r /etc/apt/keyrings/githubcli-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
  | sudo tee /etc/apt/sources.list.d/github-cli.list > /dev/null
sudo apt update
sudo apt install gh
```

次の三つのコマンドでバージョンが表示されたら，Mac の手順を飛ばして第3節へ進む。

```bash
git --version
gh --version
code --version
```

`code` が見つからなければ，Windows 側の VS Code と WSL 拡張機能を確認し，Ubuntu を開き直す。

#### 環境構築 (Mac)

Apple メニューの「この Mac について」で「チップ」が Apple M シリーズであることを確認する。
後の授業で使う PyTorch 2.7.1 は Intel Mac に対応していない。
Intel Mac を使っている場合は，作業を始める前に担当教員に相談する。

**1. ターミナルで Homebrew を準備する**

Mac では，ソフトウェアのインストールに Homebrew を使う。
「ターミナル」を開き，`brew --version` でバージョンが表示されたら手順2 へ進む。
初めて使う場合は，次のコマンドで [Homebrew](https://brew.sh/ja/) をインストールする。

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

求められたら Mac のパスワードを入力する。
入力中は文字が表示されない。
`PATH` は，シェルがコマンドを探す場所を指定する設定である。
`Next steps` に `PATH` の設定コマンドが表示されたら実行し，次のコマンドでバージョンを確認する。

```bash
brew --version
```

**2. VS Code，Git，GitHub CLI を準備する**

Mac のターミナルで次を実行する。
1行目で VS Code を，2行目で Git と GitHub を操作する GitHub CLI（`gh`）をインストールする。
Python 3.12 は第6節で `uv` を使って準備する。

```bash
brew install --cask visual-studio-code
brew install git gh
```

続いて，各ツールのバージョンを確認する。

```bash
git --version
gh --version
code --version
```

`code` が見つからなければ，VS Code で `Cmd+Shift+P` を押し，`Shell Command` と入力する。
`code` を `PATH` に追加する項目を選び，ターミナルを開き直して `code --version` を再実行する。

### 3. ターミナルで作業場所を確かめる

ファイルを入れるフォルダを **ディレクトリ (directory)**，ファイルやディレクトリの場所を表す文字列を **パス (path)** という。
ターミナルには，操作の基準になるディレクトリが一つある。
これを **カレントディレクトリ (current directory)** といい，ここでは「現在地」と呼ぶ。

#### 現在地を確かめて別のディレクトリへ移動する

Ubuntu または Mac のターミナルで，次のコマンドを上から順に実行する。
ここでは自分のファイルを置く場所（**ホームディレクトリ**）に，授業で使う `workspace` を用意する。

```bash
cd ~
pwd
mkdir -p workspace
cd workspace
pwd
ls -a
```

`cd` は現在地を移す。
`cd ~` の `~` は自分のホームディレクトリを表す。
`mkdir -p workspace` は `workspace` がなければ作り，すでにあればそのまま使う。
`pwd` は現在地を表示する。
2回目の表示が，1回目の末尾に `/workspace` を加えた形になっていることを確かめる。

`ls` は現在地の中身を一覧で表示する。
`ls -a` は `.` で始まる名前も表示する。
`ls` の後にディレクトリのパスを指定すると，現在地を変えずにその中身を確認できる。
ファイルのパスを指定した場合は，そのファイルがあればパスが表示される。

#### 同じファイルを二つの書き方で指定する

先頭の `/` はファイルシステムの最上位を，途中の `/` は名前の区切りを表す。
`/` から始まる **絶対パス (absolute path)** は，現在地が変わっても同じ場所を指す。
**相対パス (relative path)** は，現在地を出発点として目的のファイルまでの経路を表す。
`.` は現在地，`..` は一つ上のディレクトリである。

例えば，Ubuntu でユーザー名が `taro` の人が `/home/taro/workspace/data.csv` を指定するとき，相対パスは次のように変わる。
これはパスの読み方の例なので，ファイルを作る必要はない。

| 現在地 | 同じファイルを指す相対パス |
| --- | --- |
| `/home/taro` | `workspace/data.csv` |
| `/home/taro/workspace` | `data.csv` |
| `/home/taro/workspace/exercise` | `../data.csv` |

Mac ではホームディレクトリは通常 `/Users/taro` のようになる。
ターミナルで `~/workspace` と書くと，シェルが先頭の `~` を自分のホームディレクトリのパスに置き換えるので，どこからでも同じ場所を指定できる。

### 4. GitHub に接続して Git の著者情報を設定する

個人用の GitHub アカウントがなければ，[公式ガイド](https://docs.github.com/ja/account-and-profile/how-tos/account-management/creating-an-account-on-github)に従って無料で作成する。
ブラウザでサインインし，自分のユーザー名を確認する。
メールアドレスが未確認なら，GitHub から届いたメールに従って確認を済ませる。

#### GitHub CLI の認証

Git で GitHub とファイルをやり取りする際は，通信を暗号化する **SSH** を使う。
認証には 二つの鍵を使う。
PC が **秘密鍵** で電子署名を作り，GitHub は対になる **公開鍵** で署名を確かめる。
GitHub に登録するのは公開鍵だけである。**秘密鍵，パスワード，認証コード，トークンは他人に見せず，提出物にも含めない。**

Ubuntu（WSL）または Mac のターミナルで `gh auth status` を実行する。
自分のユーザー名と `Git operations protocol: ssh` が表示されたら「SSH 接続の確認」へ進む。
それ以外の場合は，次の手順でログインする。

1. `gh auth login` を実行し，接続先に **GitHub.com**，通信方式に **SSH** を選ぶ。
2. 鍵の登録を求められたら自分の公開鍵を選ぶ。鍵がなければ，作成するかどうかを尋ねる画面で **Yes** を選ぶ。
3. **Login with a web browser** を選び，ターミナルに表示されたコードを GitHub の認証画面に入力する。ブラウザが開かなければ，表示された URL を開く。
4. `gh auth status` でユーザー名と通信方式を確かめる。

#### SSH 接続の確認

次のコマンドをそのまま実行する。
初回に接続先を信頼するか聞かれたら，鍵の識別値（fingerprint）を[GitHub 公式の一覧](https://docs.github.com/ja/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints)と照合する。
同じ種類の鍵の値と一致した場合だけ `yes` と入力する。

```bash
ssh -T git@github.com
```

認証に成功すると，次のように `Hi` に続いて自分のユーザー名が表示される。

```text
Hi taro-lab! You've successfully authenticated, but GitHub does not provide shell access.
```

コマンドが処理結果を示すために返す整数を **終了コード** といい，直後に `echo $?` を実行すると確認できる。
通常は 0 が成功を表す。
ただし，GitHub はシェルを提供しないため，この[接続テスト](https://docs.github.com/ja/authentication/connecting-to-github-with-ssh/testing-your-ssh-connection)では認証に成功しても 1 が返る。
`Permission denied (publickey)` と表示されたら，自分のアカウントに使用中の公開鍵を登録したか確かめる。

#### Git の著者情報

Git は変更履歴に著者の名前とメールアドレスを残す。
GitHub はこのアドレスで著者とアカウントを対応付ける。
引用符の中を自分の名前と GitHub に登録したアドレスに置き換える。
普段のアドレスを履歴に残したくない場合は，[メール設定](https://github.com/settings/emails)にある自分の `noreply` アドレスを使う。

`--global` で設定した値は，この環境で自分が使う全リポジトリの既定値になる。
設定済みなら最後の2行で値を確認するだけでよい。

```bash
git config --global user.name "Taro Yamada"
git config --global user.email "taro@example.com"
git config --global user.name
git config --global user.email
```

### 5. 自分の作業リポジトリを用意する

**教材リポジトリ**（`signal-ml-training`）には，授業で読む資料がある。
演習のコードや図は，自分用に作る非公開の **作業リポジトリ** に保存する（[作業場所と保存先](README.md#作業場所と保存先)）。

<a name="自分用リポジトリの作成"></a>

#### 自分用作業リポジトリの作成

作成済みなら GitHub で自分の作業リポジトリを開き，次の小節へ進む。
初めて作る場合は次の手順に従う。

1. [作業用テンプレート](https://github.com/ykinolab-tokai/signal-ml-work-template)を開き，**Use this template** → **Create a new repository** を選ぶ。
2. **Owner**（所有者）に `ykinolab-tokai` を選ぶ。**Repository name** には，`signal-ml-work-` の後に自分の GitHub ユーザー名を続けて入力する。例えば `taro-lab` なら `signal-ml-work-taro-lab` とする。
3. 公開範囲を **Private**（非公開）にして作成し，所有者，名前，**Private** の表示を確認する。

テンプレートを開けない，指定の所有者を選べないなどの理由で作成できない場合は，担当教員に連絡する。

#### 作業ディレクトリの作成とリポジトリの clone

GitHub 上のリポジトリ（**リモートリポジトリ**）を変更履歴ごと PC にコピーする操作を **clone** という。
すでに `~/workspace/signal-ml-work` に取得してあれば，再度 clone せず「作業場所の確認」へ進む。

自分の作業リポジトリで **Code** → **SSH** を選び，URL をコピーする。
例えば `taro-lab` なら `git@github.com:ykinolab-tokai/signal-ml-work-taro-lab.git` となる。
次のコマンドでは，`REPOSITORY_URL` だけをコピーした URL に置き換える。
末尾の `signal-ml-work` は PC 上のディレクトリ名である。

```bash
mkdir -p ~/workspace
cd ~/workspace
git clone REPOSITORY_URL signal-ml-work
```

#### 作業場所の確認

作業リポジトリの最上位のディレクトリ（**ルート**）に移動し，保存先と接続先を確かめる。

```bash
cd ~/workspace/signal-ml-work
pwd
ls
git remote -v
git status
```

- `pwd` の末尾が `/workspace/signal-ml-work` で，`ls` に `pyproject.toml` と `uv.lock` がある。
- `git remote -v` でコピー元（`origin`）を確認する。取得用（`fetch`）と送信用（`push`）の URL がどちらも自分の作業リポジトリの SSH 用 URL と一致する。
- clone 直後なら，`git status` に `On branch main` と `nothing to commit, working tree clean` が表示される（第9節）。

この資料では Git の表示例を英語で示す。
日本語で表示される場合は，`LC_ALL=C git status` と入力すると，そのときだけ英語で確認できる。

### 6. 授業用の Python を準備する

#### Python 環境の構築

授業で使う Python と，数値計算や作図に使う追加のソフトウェア（パッケージ）を一緒に管理する。
ほかの授業や研究で使う環境と分けるため，この作業リポジトリ専用の **仮想環境 (virtual environment)** を `.venv` に作る。

インストールと環境の管理には **uv** を使う。
`uv --version` でバージョンが表示される場合は，次のインストールを省く。
初めて使う場合は，[uv の公式手順](https://docs.astral.sh/uv/getting-started/installation/)に従い，Ubuntu または Mac のターミナルで次を実行する。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

インストール後の案内に従い，ターミナルを開き直すか，画面に表示された `source` コマンドを実行する。
`uv --version` でバージョンが表示されたら，作業リポジトリに移動して設定ファイルを確認する。

```bash
cd ~/workspace/signal-ml-work
ls pyproject.toml uv.lock
```

`pyproject.toml` には必要な Python やパッケージの条件が，`uv.lock` にはその条件に合うパッケージのバージョンが記録されている。
両方のファイル名が表示されたら，次のコマンドで Python 3.12 を用意し，`.venv` に必要なパッケージをそろえる。

```bash
uv python install 3.12
uv sync --locked
```

`--locked` を付けると，設定が食い違っている場合に `uv.lock` を書き換えずに停止する。
その場合は，現在地と二つのファイルが授業で指定されたものかを確認する。

#### 仮想環境を有効にする

仮想環境を作っただけでは，`python` と入力したときにその環境が使われるとは限らない。
ここで一度，次の手順で仮想環境を有効にし，どの Python が使われるかを確認する。

```bash
cd ~/workspace/signal-ml-work
source .venv/bin/activate
pwd
which python
python --version
```

| 確認すること | コマンド | 表示の目安 |
| --- | --- | --- |
| 現在地 | `pwd` | 末尾が `/workspace/signal-ml-work` |
| 使用する Python | `which python` | 末尾が `/signal-ml-work/.venv/bin/python` |
| Python のバージョン | `python --version` | `Python 3.12.` で始まる |

シェルは，`python` のようなコマンドを探すとき，`PATH` という設定に並んだディレクトリを先頭から順に調べる。
`source .venv/bin/activate` は，このターミナルの `PATH` の先頭に仮想環境の `.venv/bin` を加える。
この操作を仮想環境の**有効化**という。
`cd` で現在地を変えても，有効にした仮想環境は変わらない。

普段は新しいターミナルを開くたびに，この手順で仮想環境を有効にする。
今回の演習では，有効にする前の状態も調べられるように，別のターミナルを開き，大問1で指定した時点で有効にする。

`.venv` は毎回作り直す必要がない。
授業で設定ファイルの更新が案内されたときは，[共通手順](README.md#python環境の準備更新と演習の実行)に従って再び `uv sync --locked` を実行する。

### 7. VS Code で作業リポジトリを開く

第6節で使ったターミナルで，次のコマンドを実行する。
`.` は現在地を表すので，その場所が VS Code で開く。

```bash
cd ~/workspace/signal-ml-work
code .
```

Windows で初めて Ubuntu から開くときは，VS Code Server のインストールが終わるまで待つ。
ウィンドウの左下に `WSL: Ubuntu-24.04` と表示されていれば，Ubuntu 側のファイルを開いている。

どちらの OS でも，左側のファイル一覧（エクスプローラー）に `exercise`，`pyproject.toml`，`uv.lock` があることを確認する。

#### 実行ボタンを使う場合の設定（任意）

この回の演習はすべてターミナルで実行できる。
VS Code を編集だけに使う場合は第8節に進む。

1. VS Code の拡張機能の画面で，Microsoft の「Python」をインストールする。Windows では WSL 側でも有効にする。
2. Windows では `Ctrl+Shift+P`，Mac では `Cmd+Shift+P` でコマンドパレットを開き，`Python: Select Interpreter` を選ぶ。
3. 作業リポジトリ内の `.venv/bin/python`（Python 3.12）を選ぶ。候補にないときは第6節の確認を行い，`Developer: Reload Window` で再読み込みする。

[実行ボタン](https://code.visualstudio.com/docs/python/run)（`Run Python File in Terminal`）では，ここで選んだ Python を使う。
どの Python が動いたか，どこを基準に図が保存されたかは，次の節で紹介する方法で確認できる。

### 8. Python で図を作り，保存先を確かめる

#### ファイルに書く内容とターミナルに入力する内容

この節では，例を読んで実行方法と図の保存先を確かめる。**例のファイルは作らなくてよい。**

Python のプログラムを書いた `.py` ファイルを，ここでは **スクリプト (script)** と呼ぶ。
VS Code のファイル一覧で `exercise` を選び，「新しいファイル」からスクリプトを作る。
編集したら，Windows では `Ctrl+S`，Mac では `Cmd+S` で保存する。

例えば，`exercise` に `example.py` を保存したときは，作業リポジトリのルートで `python exercise/example.py` と入力して実行する。

#### 図を保存する例

解説の冒頭のコードに続けて次のように書くと，余弦波（$y=\cos x$）のグラフを保存できる。
Python はコードを上から順に実行する。
`=` の右側で求めた値に，左側の名前を付ける。
後の行では，その名前で値を参照できる。
`#` から行末までは **コメント (comment)** で，Python はこの部分を実行しない。

```python
print(sys.executable)  # 実行中の Python の場所
print(Path.cwd())      # 実行時の現在地

x = np.linspace(0, 2 * np.pi, 201)
y = np.cos(x)
print(x.shape)  # => (201,)

fig, ax = plt.subplots()
ax.plot(x, y)
ax.set_xlabel("x")
ax.set_ylabel("cos(x)")
saved_path = figure_dir / "example_cosine.png"
fig.savefig(saved_path, dpi=150)
plt.close(fig)
print(saved_path.resolve())
```

`print` は括弧の中の値を表示する。
最初の2行を見れば，実行した Python と現在地を別々に確認できる。

冒頭の `import` は必要な機能を読み込む。
`np` は計算に使う NumPy，`plt` は作図に使う Matplotlib の機能を呼び出すための名前である。
`np.linspace` で 0 から $2\pi$ までを等間隔に区切り，両端を含む201個の数を `x` にまとめる。
このように値を順に並べたものを **配列 (array)** という。
`x.shape` の表示 `(201,)` は，201個の値からなる1次元の配列を表す。
`np.cos(x)` は，それぞれの点で余弦の値を求める。

`plt.subplots()` で図 `fig` とグラフを描く領域 `ax` を用意し，`ax.plot` で点を線で結ぶ。
横軸と縦軸に名前を付け，`fig.savefig` で図を保存してから，`plt.close` で閉じる。
図は VS Code のファイル一覧から開ける。

#### 図が見つからないとき

冒頭の `Path("outputs/exec01")` は相対パスである。
`mkdir` は，途中の `outputs` も含め，必要なディレクトリを作る。
`figure_dir / "example_cosine.png"` はその中のファイルを指し，`resolve()` で絶対パスを確かめられる。

例えば，作業リポジトリのルートで実行すると，図は `outputs/exec01/` に保存される。
一方，ターミナルで `cd exercise` を実行し，そこから同じスクリプトを起動すると，図は作業リポジトリの `exercise/outputs/exec01/` に保存される。
保存先が予想と違ったら，`Path.cwd()` の表示を確認する。

### 9. 変更を Git で記録し，GitHub に送る

VS Code でファイルを保存した段階では，変更は PC にしかない。
Git で変更を選び，ひとまとまりの記録として履歴に残す。
この記録を **コミット (commit)** という。
演習の大問3で記録する内容を選び，最後の共通手順でコミットを作って GitHub に送る。

#### 保存してから送るまでの流れ

| 操作 | 何が変わるか |
| --- | --- |
| VS Code で保存する | 手元で編集するファイルの集まり（**作業ツリー**）に変更が残る |
| `git add` | 次のコミットに含める変更を選ぶ。Git は指定したファイルの内容を **ステージングエリア** に保存する |
| `git commit` | ステージングエリアの内容が，変更を説明するメッセージとともに手元の履歴に残る |
| `git push origin main` | 手元のコミットを GitHub 上の自分の作業リポジトリに送る |

`git add` の後で同じファイルを編集しても，すでに選んだ内容は自動では変わらない。
最後の編集も含めたいときは，保存してからもう一度 `git add` を実行する。

#### 次のコミットに何が入るか

`git status` は変更を状態ごとに分けて表示する。
ファイル名の上にある見出しを確認する。

| 表示 | ファイルの状態 | 次のコミットに入る内容 |
| --- | --- | --- |
| `Untracked files` | Git がまだ管理していない | なし |
| `Changes not staged for commit` | 保存した後，その変更をまだ選んでいない | ここに表示された変更は入らない |
| `Changes to be committed` | `git add` で変更を選んだ | 選んだ時点の内容 |

例えば，`memo.md` を作って `git add memo.md` を実行し，その後で1行書き足して保存すると，二つの見出しに同じファイル名が現れる。
`git diff` は，Git が管理するファイルについて，ステージングエリアと作業ツリーの差を示す。
`git diff --cached` は，直前のコミットとステージングエリアの差，つまり次のコミットに入る変更を示す。
行頭の `+` は追加，`-` は削除を表す。
`git diff --cached --stat` なら，対象ファイルと変更量を一覧で確認できる。
表示が長くなったら `q` で戻る。

`git status --untracked-files=all` を使うと，新しいディレクトリの中のファイルも一つずつ表示できる。
ただし，テンプレートの `.gitignore` には `.venv/` や `/data/` が指定されている。
これらの中に新しく作ったファイルは通常の一覧に出ない。

#### GitHub に届いたかどうか

Git では，作業の流れごとに名前を付けて履歴を分けられる。
これを **ブランチ (branch)** といい，この回では `main` を使う。
`origin` は第5節でコピーしたリポジトリの接続先で，`origin/main` は，手元の Git が最後に確認した接続先の `main` を表す。

`git status` に `ahead of 'origin/main' by 1 commit` とあれば，手元のほうが1コミット先に進んでいる。
`git push origin main` が成功した後は，通常 `up to date with 'origin/main'` と表示される。
`git status` は GitHub に問い合わせないので，送信後はブラウザでもファイルを開いて確かめる。

## 演習

環境の準備は全員共通です。第7節までの確認を済ませ，第8・9節の例を読んでください。
次の表を参考に，基礎・標準・発展から**一つのレベル**を選んでください。
大問1から大問3まで，**同じレベルの問題**に取り組みます。
各大問では，冒頭の説明を読んでから，選んだレベルの3小問に答えてください（計9小問）。
最後に，解答ファイル3本と図1枚を GitHub 上の自分の作業リポジトリに送ります。

| レベル | 大問1 | 大問2 | 大問3 |
| --- | --- | --- | --- |
| 基礎 | Python の場所の確認 | 図の保存と確認 | 記録するファイルの選択 |
| 標準 | 仮想環境の有効化前後の比較 | 相対パスの比較 | 図を追加する前後の比較 |
| 発展 | Python の直接指定 | 現在地に依存しない保存先 | `git diff` と `git diff --cached` の比較 |

**解答の書き方**

[作業リポジトリ](README.md#作業場所と保存先)の `exercise/` に，大問ごとに解答ファイルを一つ作成してください。
ファイル名は，大問1が `exec01_01.py`，大問2が `exec01_02.py`，大問3が `exec01_03.py` です。
すでにあるファイルは開いて続きから作業し，まだないファイルだけを作成してください。
各ファイルの先頭に `# 基礎` のように選んだレベルをコメントで書き，次の順に解答してください。

- **予想**　実行する前に，何が表示されるか，どこに保存されるかなど，問いに対する予想をコメントに書きます。
- **実行**　ファイルを保存してからコマンドを実行し，予想と結果を比べます。結果のうち，判断の根拠になった部分をコメントに残します。
- **考察**　結果をもとに，問いへの答えを1〜2文のコメントにまとめます。予想と違った場合は，その理由も説明します。書き終えたら，解答ファイルを保存します。

**作業を始める前に**

第7節の手順で作業リポジトリを VS Code で開きます。
VS Code とは別に，Ubuntu または Mac のターミナルを新しく開き，次のコマンドを実行してください。
大問1から始める場合は，問題文の指示があるまで仮想環境を有効にしません。

```bash
cd ~/workspace/signal-ml-work
git remote -v
git status
```

`origin` が自分の作業リポジトリを指し，`git status` に `On branch main` と `up to date with 'origin/main'` が表示されることを確認します。
未送信のコミットがある場合や，`Changes to be committed` に今回の提出と関係のないファイルがある場合は，先に担当教員に相談してください。

**途中から再開するとき**

選んだレベルの手順と手元のファイルを見比べ，中断したところから再開してください。
すでに書いたコードを重ねて書いたり，完了した手順を最初からやり直したりする必要はありません。

ターミナルを開き直した場合は，作業リポジトリのルートで上の確認を済ませ，仮想環境と現在地を中断時と同じ状態に戻します。
仮想環境を有効にした後で中断した場合は，ルートで `source .venv/bin/activate` を実行してください。
中断時の現在地が `exercise` だった場合は，続いて `cd exercise` を実行してください。

提出済みの考察だけを直す場合は，該当するファイルのコメントを修正して保存し，最後の「GitHub に送る手順」に進んでください。
図を作り直す必要はありません。

### 大問1　Pythonの実行環境

ターミナルでスクリプトを実行し，授業用の仮想環境にある Python が使われたかどうかを確かめます。
VS Code で `exercise/exec01_01.py` に次のコードを書いて保存してください。
`print(sys.executable)` は実行中の Python の場所を，`print(Path.cwd())` は実行時の現在地を表示します。

```python
import sys
from pathlib import Path

print(sys.executable)
print(Path.cwd())
```

#### 基礎　どの Python が動いているか

1. **予想**　仮想環境を有効にした後，`which python` とスクリプトの `print(sys.executable)` が表示するパスは一致しますか。
2. **実行**　次のコマンドを順に実行し，スクリプトが最初に表示したパスを `which python` の結果と比べてください。

    ```bash
    source .venv/bin/activate
    which python
    python --version
    python exercise/exec01_01.py
    ```

3. **考察**　授業用の仮想環境で Python 3.12 を使ったと判断するには，パスのどこに注目し，どのコマンドでバージョンを確認すればよいですか。

#### 標準　仮想環境を有効にする前後を比べる

1. **予想**　`source .venv/bin/activate` の前後で，`which python` と `python --version` はそれぞれ何を表示しますか。見つからないと予想する場合も，そのように書いてください。
2. **実行**　次のコマンドを順に実行してください。最初の2行では Python が見つからなくても，3行目に進めます。最後に，スクリプトを実行した Python のパスを，有効化後の `which python` の結果と比べてください。

    ```bash
    which python
    python --version
    source .venv/bin/activate
    which python
    python --version
    python exercise/exec01_01.py
    ```

3. **考察**　同じ `python` というコマンドで授業用の Python を起動できるようになる仕組みを，`PATH` の検索順序から説明してください。

#### 発展　仮想環境の Python を直接指定する

1. **予想**　仮想環境を有効にする前は `.venv/bin/python` で，有効にした後は `python` で同じスクリプトを実行します。どちらも同じ Python が使われますか。
2. **実行**　次のコマンドを順に実行し，2回の `sys.executable` の表示と `which python` の結果を比べてください。

    ```bash
    .venv/bin/python exercise/exec01_01.py
    source .venv/bin/activate
    which python
    python exercise/exec01_01.py
    ```

3. **考察**　二つの実行方法のうち，`PATH` の検索順序に依存するのはどちらですか。コマンドの書き方をもとに説明してください。

### 大問2　正弦波の図と保存先

正弦波の図を保存し，ターミナルの現在地と図の保存先の関係を調べます。
大問2の最初のコマンドは，仮想環境を有効にした状態で，作業リポジトリのルートから実行してください。

`exercise/exec01_02.py` に次のコードを書いてください。
`np.sin` は各点で正弦の値を求めます。実行すると，現在地，配列の形，図の絶対パスがこの順に表示されます。
**実行前に，選んだレベルの手順を読んでください。** 発展では保存先の指定方法を変更します。

```python
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

figure_dir = Path("outputs/exec01")
figure_dir.mkdir(parents=True, exist_ok=True)
print(Path.cwd())

x = np.linspace(0, 2 * np.pi, 400)
y = np.sin(x)
print(x.shape)

fig, ax = plt.subplots()
ax.plot(x, y)
ax.set_xlabel("x")
ax.set_ylabel("sin(x)")
saved_path = figure_dir / "exec01_02.png"
fig.savefig(saved_path, dpi=150)
plt.close(fig)
print(saved_path.resolve())
```

実行すると，保存先にある同名の図が上書きされます。
残しておきたい図は，**実行前に作業リポジトリの外にコピー**してください。

選んだレベルの「実行」で図を保存したら，VS Code で開いてください。横軸の0から $2\pi$（約6.28）までに正弦波の1周期が描かれているかを確認します。
グラフは高さ0から始まり，山と谷を一つずつ描いて高さ0に戻ります。

#### 基礎　図を保存して開く

1. **予想**　`pwd` で現在地を確認してください。現在地と `figure_dir` をもとに，図のファイル名を含む絶対パスを予想して書いてください。
2. **実行**　`python exercise/exec01_02.py` を実行し，`(400,)` と図の絶対パスを確認してください。`outputs/exec01/exec01_02.png` を開き，図を確かめてください。
3. **考察**　スクリプトがある `exercise` の下に図が保存されなかったのはなぜですか。現在地と相対パスの関係から説明してください。

#### 標準　別のディレクトリから同じ図を探す

1. **予想**　作業リポジトリのルートでスクリプトを実行して図を保存するとします。その図をルートと `exercise` のそれぞれから指定するには，どのような相対パスを使いますか。
2. **実行**　ルートで `python exercise/exec01_02.py` を実行して図を開いてください。そのまま `ls` の後にルートからの相対パスを指定します。次に `cd exercise` で移動し，`ls` の後に `exercise` からの相対パスを指定します。どちらでもエラーなく図のパスが表示されたら，`cd ..` でルートに戻ってください。
3. **考察**　同じ図を指すのに相対パスが変わるのはなぜですか。二つの現在地から図までの経路を比べて説明してください。

#### 発展　現在地が変わっても保存先を同じにする

`__file__` は実行中のスクリプトのパスです。`Path(__file__).resolve()` で絶対パスを求め，`.parent` で一つ上のディレクトリをたどれます。

`exec01_02.py` にある `figure_dir = Path("outputs/exec01")` の1行を，次の2行に置き換えてください。直後の `mkdir` の行は残します。

```python
repository_dir = Path(__file__).resolve().parent.parent
figure_dir = repository_dir / "outputs" / "exec01"
```

1. **予想**　書き換えたスクリプトをルートと `exercise` から実行すると，図の保存先はそれぞれどのような絶対パスになりますか。
2. **実行**　次のコマンドを順に実行し，1回目と2回目で，現在地と図の絶対パスがそれぞれ変わったかどうかを確かめてください。保存した図も開いて確認してください。

    ```bash
    python exercise/exec01_02.py
    cd exercise
    python exec01_02.py
    cd ..
    ```

3. **考察**　書き換えたコードでは，どの場所を基準に保存先が決まりますか。`.parent` を2回使う理由と，元の相対パスを使う場合との違いを説明してください。

### 大問3　Gitで記録するファイルの選択

解答ファイル3本と大問2の図1枚を使って，`git add` で次のコミットに何が入るかを確かめます。
大問3の解答は `exercise/exec01_03.py` に書きます。このファイルには予想，実行結果，考察をすべて `#` で始まるコメントとして書いてください。
ターミナルで作業リポジトリのルートに移動してから，Git のコマンドを実行します。

各レベルの設問は，解答ファイル3本と図1枚を初めて提出する場合を想定しています。
初めて取り組むときは，設問で指示されるまで `git add` を実行しないでください。
再提出では，直前のコミットと内容が同じファイルは，`git add` を実行しても変更として表示されません。初回と同じ表示にするためにファイルを書き換える必要はありません。

まず，選んだレベルの「予想」に対する答えを書いて保存してください。
考察まで書き終えたら，どのレベルでも最後の「GitHub に送る手順」に進んでください。

#### 基礎　記録するファイルを選ぶ

1. **予想**　解答ファイル3本，図，`.venv` 内のファイルのうち，`git status --untracked-files=all` に表示されるのはどれですか。
2. **実行**　次のコマンドを順に実行し，`git add` の前後で解答ファイルと図がどの見出しの下に表示されるかを確かめてください。

    ```bash
    git status --untracked-files=all
    git add exercise/exec01_01.py exercise/exec01_02.py exercise/exec01_03.py outputs/exec01/exec01_02.png
    git status
    ```

3. **考察**　`.venv` 内のファイルが一覧に表示されない理由を，`.gitignore` の記述から説明してください。

#### 標準　解答ファイルだけを選ぶと何が記録されるか

1. **予想**　解答ファイル3本だけを `git add` すると，`git diff --cached --stat` に図の名前も表示されますか。
2. **実行**　次のコマンドを順に実行し，`git status` と `git diff --cached --stat` の両方で，図を追加する前後の表示を比べてください。

    ```bash
    git add exercise/exec01_01.py exercise/exec01_02.py exercise/exec01_03.py
    git status --untracked-files=all
    git diff --cached --stat
    git add outputs/exec01/exec01_02.png
    git status
    git diff --cached --stat
    ```

3. **考察**　図のファイル名が `git status` に表示されても，次のコミットに含まれるとは限りません。どの表示から判断できるかを説明してください。

#### 発展　同じファイルの二つの状態を比べる

1. **予想**　`exec01_03.py` を `git add` した後でコメントを1行書き足して保存した場合，その行は `git diff` と `git diff --cached` のどちらに表示されますか。
2. **実行**　まず，次のコマンドで解答ファイルと図を選んでください。

    ```bash
    git add exercise/exec01_01.py exercise/exec01_02.py exercise/exec01_03.py outputs/exec01/exec01_02.png
    ```

    `exec01_03.py` の末尾に `# 保存先を確認した` を1行書き足して保存し，次の三つの表示を比べてください。二つの `git diff` コマンドでは，`--` の後に差分を調べるファイルを指定しています。

    ```bash
    git status
    git diff -- exercise/exec01_03.py
    git diff --cached -- exercise/exec01_03.py
    ```

3. **考察**　この時点でコミットすると，どこまでの編集が記録されますか。`git status` で同じファイル名が二つの見出しの下にそれぞれ表示される理由と結び付けて説明してください。

### GitHub に送る手順

**どのレベルでも，最後にこの手順を行ってください。**
大問1〜3の解答ファイルと図を開き，最後に書いた考察と図の内容を確かめてください。
大問3で `git add` した後の編集も含めるため，作業リポジトリのルートで次のコマンドを実行します。

```bash
git add exercise/exec01_01.py exercise/exec01_02.py exercise/exec01_03.py outputs/exec01/exec01_02.png
```

次のコマンドで，ブランチが `main` であることと，次のコミットに入るファイルを確認します。

```bash
git status
git diff --cached --stat
```

- **初めて提出する場合**　`git diff --cached --stat` に，解答ファイル3本（`exec01_01.py`，`exec01_02.py`，`exec01_03.py`）と図1枚（`exec01_02.png`）の計4点だけが表示されます。
- **再提出する場合**　`git add` で選んだ内容が直前のコミットと異なるファイルだけが表示されます。例えば，大問2の考察だけを直した場合，表示されるのは `exec01_02.py` だけです。図を作り直しても，内容が変わらなければ一覧には出ません。

提出したい変更が `Changes not staged for commit` に残っていたら，ファイルを保存してから上の `git add` をもう一度実行してください。
その後，`git status` と `git diff --cached --stat` で，提出したい変更が次のコミットに含まれることを確認してください。
必要な変更が見当たらない場合は，ファイルを保存した場所と `git add` で指定したパスが合っているかを確かめてください。
今回の提出と関係のないファイルが `Changes to be committed` に含まれている場合は，コミットせずに担当教員に相談してください。
再提出で変更が一つもなく，GitHub に最新の解答と図がそろっている場合は，ここで完了です。

次のコマンドで変更をコミットし，手元の `main` が `origin/main` より何コミット進んでいるかを確認します。

```bash
git commit -m "第1回の実行環境と図の保存先を確認"
git status
```

`ahead of 'origin/main' by 1 commit` と表示されたら，そのコミットを GitHub に送ります。

```bash
git push origin main
git status
```

最後の `git status` で `up to date` と表示され，今回の解答ファイルと図に未記録の変更がないことを確認してください。
ブラウザで自分の非公開リポジトリの `main` を開き，解答ファイル3本と図1枚を確認してください。
最後に書いた考察まで反映されていれば完了です。
送信に失敗した場合は，ファイルを消したり作り直したりせず，表示されたメッセージを確認して担当教員に相談してください。

## 詰まったときに見る資料

- [第1回　ターミナルで作業場所を確かめる](#3-ターミナルで作業場所を確かめる)
- [作業場所と保存先](README.md#作業場所と保存先)
- [uv でプロジェクトの環境を管理する](https://docs.astral.sh/uv/guides/projects/)
- [Pro Git 日本語版](https://git-scm.com/book/ja/v2)
