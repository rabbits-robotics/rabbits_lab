# rabbits_lab

[Isaac Lab](https://github.com/isaac-sim/IsaacLab) を使った、機体のシミュレーションと強化学習。

## ドキュメント

上から順に読む。

| ドキュメント | 内容 |
|---|---|
| [docs/01-setup.md](docs/01-setup.md) | Isaac Lab を入れて、GPU が使えることを確かめる |
| [docs/02-cartpole.md](docs/02-cartpole.md) | 付属の見本（倒立振子）を学習させて、強化学習の流れをつかむ |
| [docs/03-fivebar-leg.md](docs/03-fivebar-leg.md) | 倒立二輪の脚に使う 5 節リンクを動かし、正しく計算できるかを確かめる |
| [docs/04-wheeled-biped.md](docs/04-wheeled-biped.md) | 脚 2 本の機体を、学習なしのバランス制御で立たせる |

## フォルダ構成

`rabbits_sim_ws` は、2 つのリポジトリを並べて置くだけのフォルダ。

```
rabbits_sim_ws/
├── IsaacLab/      外部のリポジトリ。v3.1.0 に固定し、中身は変えない
└── rabbits_lab/   このリポジトリ
```

## ライセンス

MIT。[LICENSE](./LICENSE) を参照。
