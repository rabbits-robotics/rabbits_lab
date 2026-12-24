# 2. 見本を学習させる（倒立振子）

付属の見本 `Isaac-Cartpole-Direct` を学習させて、強化学習の流れをつかむ。
左右に動く台車に棒が付いていて、台車を押す力だけで棒を立てる。

コマンドは、すべて `IsaacLab` フォルダの PowerShell で動かす。

## まず動かす

### 学習する

```powershell
uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct --num_envs 4096 physics=newton_mjwarp
```

RTX 4070 Ti SUPER で、30〜45 秒で終わる。初回は、GPU 用のプログラムを作る時間が加わって長くなる。

- `--task`: 学習させる環境
- `--num_envs 4096`: 同じ環境を 4096 個並べて、同時に動かす
- `physics=newton_mjwarp`: 物理の計算に Newton の MJWarp を使う

### 学習した結果を見る

```powershell
uv run isaaclab play --rl_library rsl_rl --task Isaac-Cartpole-Direct --num_envs 16 --viz newton physics=newton_mjwarp
```

`Newton Visualizer` というウィンドウが開き、16 台が動く。いちばん新しい学習の結果が使われる（選び方は[できるファイル](#できるファイル)）。終わるときはウィンドウを閉じる。

## 何が起きているか

強化学習は、次の 1 周を何度も繰り返す。

```
      観測（いまの状態）
環境 ───────────────→ ポリシー（ニューラルネット）
 ↑                          │
 └───── 行動（押す力）─────┘
 │
 └→ 報酬（どれだけ良かったか）→ ポリシーを少し直す
```

「こう動け」とは教えない。良し悪しを点数（報酬）で返すだけで、点数の高い動きを自分で見つける。

この見本の中身は、次のとおり。

| 言葉 | この見本では |
|---|---|
| 観測 | 4 つの数字。台車の位置、棒の角度、台車の速度、棒の角速度 |
| 行動 | 1 つの数字。100 倍して、台車を押す力 [N] にする |
| ポリシー | 4 → 32 → 32 → 1 の小さなニューラルネット |
| 物理の計算 | 1 秒に 120 回 |
| 行動を決める回数 | 1 秒に 60 回（物理 2 回ごとに 1 回） |
| 1 回の挑戦（エピソード） | 最長 5 秒 = 300 ステップ |
| 始まり方 | 棒の角度は ±45° の範囲でばらばら。台車の位置と速度もばらばら |
| 途中で終わる条件 | 台車が中央から 3 m を超えたとき。**棒が倒れても終わらない** |

### 報酬

毎ステップ、次の合計に 1/60 秒を掛けた点数が入る。

| 項 | 点数 | ねらい |
|---|---|---|
| 続いている | +1 | 長く続ける |
| 台車が範囲を出た | −2 | 出ないようにする |
| 棒の角度 | −1 × 角度²（ラジアン） | まっすぐ立てる |
| 台車の速さ | −0.01 × 速さ | 動き回らない |
| 棒の回る速さ | −0.005 × 速さ | 揺らさない |

5 秒間ずっと完璧なら、合計は 5 点。これが満点の目安になる。

### 学習の 1 回（イテレーション）

この見本は、PPO という方法で学習する。1 回の中身は次のとおり。

1. **集める**: いまのポリシーで 4096 台を 16 ステップずつ動かし、65,536 件の経験を集める
2. **直す**: 集めた経験を 4 つに分けて 5 周使い、報酬が増える向きにポリシーを少しだけ直す

これを 150 回繰り返す。全部で約 983 万ステップ、1 台で動かしたとすると約 45 時間分の練習になる。

行動には、わざとばらつきを入れている。いろいろ試さないと、もっと良い動きが見つからないため。ばらつきは、学習が進むと自然に小さくなる。

### どこに書いてあるか

`IsaacLab/source/isaaclab_tasks/isaaclab_tasks/core/cartpole/` の下にある。

| ファイル | 役割 |
|---|---|
| `cartpole_direct_env.py` | 環境の動き。観測、行動、報酬の計算 |
| `cartpole_direct_env_cfg.py` | 環境の数値。時間、範囲、報酬の重み |
| `agents/rsl_rl_ppo_cfg.py` | 学習のしかた。ポリシーの形、PPO の設定 |
| `__init__.py` | `--task` の名前と、上の 3 つを結び付ける |

知りたいものから探すときは、次の表を見る。

| 知りたいもの | ファイル | 見るところ |
|---|---|---|
| 観測 | `cartpole_direct_env.py` | `_get_observations` |
| 行動 | `cartpole_direct_env.py` | `_pre_physics_step`（100 倍する）、`_apply_action`（力をかける） |
| 報酬の式 | `cartpole_direct_env.py` | `compute_rewards` |
| 報酬の重み | `cartpole_direct_env_cfg.py` | `rew_scale_…` |
| 途中で終わる条件 | `cartpole_direct_env.py` | `_get_dones` |
| 始まり方 | `cartpole_direct_env.py` | `_reset_idx`。範囲は `cartpole_direct_env_cfg.py` の `initial_…` |
| 物理の計算と行動の回数、挑戦の長さ | `cartpole_direct_env_cfg.py` | `sim` の `dt`、`decimation`、`episode_length_s` |
| ポリシーの形 | `agents/rsl_rl_ppo_cfg.py` | `actor` の `hidden_dims` |
| 学習の回数、保存の間隔 | `agents/rsl_rl_ppo_cfg.py` | `max_iterations`、`save_interval` |

- `agents` は、強化学習の「エージェント」（環境の中で行動し、学習する側）のこと。フォルダには、その設定が、学習ライブラリや手法ごとに分かれて入っている。ここで使うのは `rsl_rl_ppo_cfg.py` だけ
- コードにあるのはポリシーの形だけ。どう押すかを決める数値は学習で決まり、`model_149.pt` などに入る
- 始めに読むなら、`_get_observations` と `compute_rewards`。どちらも短い

## 数字の見方

学習中は、1 回ごとに次のような表が出る（最後の回の例）。

```
Steps per second: 602872
Mean value loss: 0.0002
Mean reward: 4.90
Mean episode length: 297.73
Mean policy std: 0.07326
Metrics/success_rate: 1.0000
```

| 表示 | 意味 |
|---|---|
| `Mean reward` | 1 エピソードの報酬の平均。**いちばん大事**。満点の目安は 5 |
| `Mean episode length` | 続いた長さ。最長 300 |
| `Mean policy std` | 行動のばらつき。始めは 1.0 で、自信がつくと小さくなる |
| `Metrics/success_rate` | 最後まで続いた割合 |
| `Steps per second` | 1 秒間に計算したステップ数（全部の台の合計） |
| `Mean value loss` | 「この先どれだけ点が取れるか」の予想の外れ具合 |

変わり方をグラフで見るには、別の PowerShell で次を動かし、ブラウザで <http://localhost:6006> を開く。止めるときは `Ctrl+C`。

```powershell
uv run tensorboard --logdir logs/rsl_rl
```

手元での結果はこうなった。

| 回 | 0 | 10 | 20 | 30 | 40 | 60 | 80 | 149 |
|---|---|---|---|---|---|---|---|---|
| 報酬 | 0.13 | −2.75 | 1.95 | 3.47 | 3.97 | 4.82 | 4.90 | 4.90 |
| 長さ | 13 | 107 | 137 | 221 | 246 | 295 | 298 | 298 |
| 成功率 | 1.00 | 0.06 | 0.00 | 0.33 | 0.71 | 0.91 | 1.00 | 1.00 |

- 報酬は、いったん下がってから上がる。始めのうちは、棒が大きく傾いたまま続く分だけ減点がたまるため
- 80 回あたりで頭打ちになっている。この見本は、半分の回数でも足りる
- **成功率だけを見てはいけない**。0 回目が 1.00 なのは、まだ何も学んでいない時点の値で、当てにならない。しかも、この「成功」は台車が範囲を出なかったことだけを見ていて、棒が立っているかは見ていない。報酬の値と、画面での動きも合わせて判断する

## できるファイル

`train` を動かすたびに、始めた日時のフォルダが 1 つ増え、結果はその中に残る。前の結果は上書きされない。

```
IsaacLab/logs/rsl_rl/
└── cartpole_direct/             タスクごと
    └── 2026-12-24_21-25-34/     学習を始めた日時
        ├── model_0.pt、model_50.pt、model_100.pt、model_149.pt
        ├── params/
        ├── events.out.tfevents.…
        └── exported/
```

| ファイル | 中身 |
|---|---|
| `model_0.pt`、`model_50.pt`、… | 50 回ごとのポリシー。学習を再開するための情報も入っている |
| `params/env.yaml`、`params/agent.yaml` | 使った設定の全部。あとで「何を変えたか」を確かめられる |
| `events.out.tfevents.…` | TensorBoard のグラフの元 |
| `exported/policy.onnx`、`policy.onnx.data` | `play` を動かすとできる。ポリシーの計算だけを取り出したもので、Isaac Lab も Python も無しで使える。ロボットに載せるときはこれを使う |
| `exported/policy.pt` | 同じものを、PyTorch 用の形（TorchScript）にしたもの |

最後が `model_149.pt` なのは、0 から数えて 150 回学習したため。

### `play` が読むファイル

何も指定しなければ、次の順で自動で選ばれる。

1. `--task` の名前から、タスクのフォルダ（`cartpole_direct`）が決まる
2. その中で、いちばん新しい日時のフォルダを選ぶ
3. その中で、いちばん番号の大きい `model_○○.pt` を読む

読んだファイルは、起動したときの `Loading model checkpoint from:` の行に出る。
別の結果を見るときは、`--checkpoint` でファイルを指定する（下の「試してみる」の 1）。

### ロボットに載せるときの注意

ロボットでは、`policy.onnx` を C++ から読んで動かす（ONNX Runtime などのライブラリを使う）。この見本の入出力は次のとおり。

| | 名前 | 形 | 中身 |
|---|---|---|---|
| 入力 | `obs` | 1 × 4 | 台車の位置 [m]、棒の角度 [rad]、台車の速度 [m/s]、棒の角速度 [rad/s] |
| 出力 | `actions` | 1 × 1 | 換算する前の行動 |

- **`policy.onnx.data` も一緒にコピーする**。ネットワークの重みは、こちらに入っている。`policy.onnx` だけでは読み込めない
- **`play` を動かし直すと上書きされる**。`model_0.pt` を指定して再生すると、中身も `model_0.pt` のものになる。載せる前に、使いたいポリシーでもう一度 `play` を動かす
- **観測の並びと単位を、学習のときと同じにする**。並びは `_get_observations` のとおり。違っていてもエラーにはならず、おかしな動きになる
- **行動の換算は、C++ 側に書く**。この見本では、出力を 100 倍したものが力 [N] になる。この 100 倍は環境の側（`_pre_physics_step`）にあり、ONNX には入っていない
- **観測の正規化は、書かなくてよい**。`agents/rsl_rl_ppo_cfg.py` の `obs_normalization` を使った場合は、ONNX の中に入る（この見本では使っていない）。環境の側で自分で割ったり引いたりした分は入らないので、C++ 側にも書く
- **学習のときと同じ周期で動かす**。この見本では 1 秒に 60 回
- 行動のばらつきは、学習のときだけのもの。ONNX は、ばらつきの無い値を出す

## 試してみる

先に結果を予想してから動かすと、身につきやすい。

### 1. 学習の途中を見る

始めのポリシーと、途中のポリシーを見比べる。`<日時>` は、自分のフォルダの名前にする。

```powershell
uv run isaaclab play --rl_library rsl_rl --task Isaac-Cartpole-Direct --num_envs 16 --viz newton --checkpoint logs/rsl_rl/cartpole_direct/<日時>/model_0.pt physics=newton_mjwarp
```

`model_50.pt` と `model_149.pt` でも動かす。

### 2. 台数を減らす

```powershell
uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct --num_envs 64 --run_name env64 physics=newton_mjwarp
```

手元では、40 回目の報酬が 3.97 → 1.83 に下がり、満点に近づくまでに 100 回ほどかかった。1 回に集まる経験が 64 分の 1 になるため。

### 3. 報酬を 1 つ消す

棒の角度の減点を 0 にする。**動きがどう変わるかを、先に予想してみる。**

```powershell
uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct --num_envs 4096 --run_name angle0 env.rew_scale_pole_pos=0.0 physics=newton_mjwarp
```

終わったら `play` で見る。手元では、報酬は 4.85、成功率は 1.00 まで上がった。数字だけなら大成功に見えるが、棒は立っているだろうか。

<details>
<summary>答え</summary>

立っていない。1024 台で動かして終わり近くの角度を測ると、±0.2 rad（約 11°）に入っていた台は 0 だった。元の報酬で学習したポリシーでは、全部の台が入っていた。

</details>

ここで分かるのは、**ポリシーは、報酬に書いたことだけを目指す**ということ。ロボットの学習でいちばん頭を使うのは、報酬の設計になる。

## 参考

- [Isaac Lab のクイックスタート（公式）](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/isaaclab/quickstart.html)
- [PPO の論文](https://arxiv.org/abs/1707.06347)
