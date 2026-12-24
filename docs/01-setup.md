# 1. Isaac Lab を入れる

Isaac Lab 3.1.0 を Windows 11 に入れて、GPU が使えることを確かめるまでの手順。
所要時間は 10 分ほど（回線の速さによる）。

## 登場するもの

| 名前 | 役割 |
|---|---|
| Isaac Lab | ロボットの強化学習の土台。「環境」（ロボット、報酬、終わる条件）を書くと、学習と再生を引き受ける |
| Newton | 物理エンジン。関節や接触の動きを GPU で計算する。Isaac Lab 3 の標準 |
| MuJoCo Warp（MJWarp） | Newton の中で、実際に運動方程式を解くソルバの 1 つ。コマンドの `newton_mjwarp` がこれ |
| RSL-RL | 強化学習のライブラリ。PPO という方法でニューラルネットを育てる |
| PyTorch | ニューラルネットの計算 |
| Isaac Sim | NVIDIA のシミュレータ。**今回は入れない**。Isaac Lab 3.1 では、これを使う経路が非推奨になった |
| uv | Python の環境を作る道具。Python 本体と依存を、フォルダごとに分けて入れる |

関係はこうなる。

```
Isaac Lab（環境の定義、コマンド）
 ├── Newton → MJWarp    1 ステップ先のロボットの状態を計算する
 └── RSL-RL → PyTorch   状態を見て、次の動作を決めるネットワークを育てる
```

## 必要なもの

| もの | 条件 | 確かめ方 |
|---|---|---|
| OS | Windows 11（64 bit） | |
| GPU | NVIDIA。Turing 世代（RTX 20 番台）以降 | `nvidia-smi` |
| GPU ドライバ | 595.97 以上 | `nvidia-smi` の `Driver Version` |
| ディスク | 空き 10 GB 以上（実際に減ったのは約 5 GB） | |
| git | | `git --version` |
| uv | | `uv --version` |

uv が無いときは、PowerShell で入れる。

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 長いパスを有効にする

Isaac Lab には、パスが 260 文字を超えるファイルがある。Windows の設定が `1` かを確かめる。

```powershell
(Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem').LongPathsEnabled
```

`0` のときは、管理者の PowerShell で有効にして、PowerShell を開き直す。

```powershell
New-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
```

## 手順

以下は普通の PowerShell で行う。

### 1. フォルダを作り、リポジトリを取る

```powershell
mkdir rabbits_sim_ws
cd rabbits_sim_ws
git clone https://github.com/rabbits-robotics/rabbits_lab.git
git clone -c core.longpaths=true --depth 1 --branch v3.1.0 https://github.com/isaac-sim/IsaacLab.git
```

- `-c core.longpaths=true`: git でも、260 文字を超えるパスを扱えるようにする
- `--branch v3.1.0`: 版を固定する。新しい版で動きが変わっても、影響を受けない
- `--depth 1`: 履歴を取らない。128 MB で済む
- `detached HEAD` という案内が出るが、タグを指定したためで、問題ない

### 2. 依存を入れる

```powershell
cd IsaacLab
uv sync --frozen
```

- Python 3.12、PyTorch、Newton などが、`IsaacLab/.venv` に入る。PC にもとからある Python には触らない
- `--frozen`: リポジトリに書いてある版（`uv.lock`）を、そのまま入れる
- PyTorch だけで約 1.9 GB をダウンロードする。`.venv` は約 4 GB になる

### 3. GPU が見えるかを確かめる

```powershell
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

次のように、`True` と GPU の名前が出ればよい。

```
2.11.0+cu130 True NVIDIA GeForce RTX 4070 Ti SUPER
```

`uv run` は、「`.venv` の中の Python で動かす」という意味。Isaac Lab のコマンドは、いつも `IsaacLab` フォルダで、頭に `uv run` を付けて動かす。

## うまくいかないとき

| 症状 | 見るところ |
|---|---|
| `False` と出る | GPU ドライバの版。595.97 より古ければ更新する |
| `Filename too long` | 上の「長いパスを有効にする」 |
| 途中で止まった | もう一度 `uv sync --frozen`。取得済みのものは使い回される |

次は [2. 見本を学習させる](02-cartpole.md)。

## 参考

- [Isaac Lab のインストール（公式）](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/isaaclab/installation.html)
- [Isaac Lab 3.1 のリリースノート](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.1.0)
