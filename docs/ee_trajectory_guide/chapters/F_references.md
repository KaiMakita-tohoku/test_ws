# 付録F　文献と、一般理論・独自部分の区別

## F.1 文献

**表F.1　文献**

| 内容 | 文献 |
|---|---|
| ジャーク最小軌道 | T. Flash and N. Hogan, "The coordination of arm movements: an experimentally confirmed mathematical model," *J. Neurosci.* 5(7), 1688–1703, 1985. [doi:10.1523/JNEUROSCI.05-07-01688.1985](https://doi.org/10.1523/JNEUROSCI.05-07-01688.1985) |
| REINFORCE | R. J. Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning," *Machine Learning* 8, 229–256, 1992. [doi:10.1007/BF00992696](https://doi.org/10.1007/BF00992696) |
| PPO | J. Schulman et al., "Proximal policy optimization algorithms," 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) |
| GAE（V8では使わない） | J. Schulman et al., "High-dimensional continuous control using generalized advantage estimation," 2015. [arXiv:1506.02438](https://arxiv.org/abs/1506.02438) |
| 複数の標本を基準にする方法 | W. Kool, H. van Hoof and M. Welling, "Buy 4 REINFORCE samples, get a baseline for free!," ICLR Workshop, 2019. [mlanthology.org](https://mlanthology.org/iclrw/2019/kool2019iclrw-buy/) |
| Adam | D. P. Kingma and J. Ba, "Adam: a method for stochastic optimization," 2014. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980) |
| LayerNorm | J. L. Ba, J. R. Kiros and G. E. Hinton, "Layer normalization," 2016. [arXiv:1607.06450](https://arxiv.org/abs/1607.06450) |
| SiLU（Swish） | P. Ramachandran, B. Zoph and Q. V. Le, "Searching for activation functions," 2017. [arXiv:1710.05941](https://arxiv.org/abs/1710.05941) |
| Normalizing Flow（不採用） | L. Dinh, J. Sohl-Dickstein and S. Bengio, "Density estimation using Real NVP," 2016. [arXiv:1605.08803](https://arxiv.org/abs/1605.08803) |
| Wilsonの区間 | E. B. Wilson, "Probable inference, the law of succession, and statistical inference," *J. Am. Stat. Assoc.* 22(158), 209–212, 1927. [doi:10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953) |
| Sobol列 | I. M. Sobol', "On the distribution of points in a cube and the approximate evaluation of integrals," *USSR Comput. Math. Math. Phys.* 7(4), 86–112, 1967. [doi:10.1016/0041-5553(67)90144-9](https://doi.org/10.1016/0041-5553%2867%2990144-9) |

**表F.2　ソフトウェアと機器**

| 内容 | 出典 | 注意 |
|---|---|---|
| Isaac Lab | [公式文書](https://isaac-sim.github.io/IsaacLab/main)、[arXiv:2511.04831](https://arxiv.org/abs/2511.04831) | |
| LiDAR Mid-360 | [Livoxの仕様](https://www.livoxtech.com/mid-360/specs) | 点のばらつきの値は後継機の公式ページで確認したもの。実機は未測定 |
| モータ AK40-10 | [販売店のページ](https://openelab.io/products/cubemars-ak40-10-v3-actuator) | 製造元のページでは確認できていない |

## F.2 一般理論と、本研究の部分

**表F.3　一般理論と本研究の区別**

| 一般に知られた理論 | 本研究で決めたもの |
|---|---|
| 5次多項式がジャーク最小であること | 把持点の加速度を0にして切る。時間を16個の倍率から選ぶ |
| 方策勾配、PPO、KL、エントロピー | 1回の行動で軌道全体を決める。KL 0.1での停止と、0.15超での縮小 |
| 同じ条件の標本の平均を基準にする | 512条件×8本という分け方 |
| ロジスティック回帰、Sobol列 | 16変数の選び方、境界への重点配分、物理的な特徴量 |
| 射影、剛体変換 | 横の狙い $42\sin\alpha$ 、高さの範囲 |
| 信頼区間、対応のある比較 | 主評価の定義、合格条件の値 |
| ピンホールモデル、ニュートン法 | 補正の時刻と上限、画像とLiDARの使い分け |

右の列の数値の多くは、試験から選んだ設計値です。**最適であることは証明していません。**
