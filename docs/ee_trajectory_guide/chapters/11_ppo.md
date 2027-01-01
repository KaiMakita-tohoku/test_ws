# 第11章　軌道単位の強化学習とPPO

この章は、強化学習の予備知識を前提にせずに、V8の学習則を最初から組み立てます。一般的なPPOと、本研究の実装の違いも明確にします。

## 11.1 強化学習の最小限の用語

犬に芸を教える場面を考えます。犬（**エージェント**）は状況（**状態・観測** $s$ ）を見て動作（**行動** $a$ ）を選び、ごほうび（**報酬** $R$ ）をもらいます。うまくいった動作を、次は少し選びやすくします。これをくり返すのが強化学習です。

**方策** $\pi_\theta(a\mid s)$ は、状況 $s$ で行動 $a$ を選ぶ確率（連続なら確率密度）です。 $\theta$ はネットワークの重みです。目標は、報酬の**期待値**を最大にすることです。

$$
L(\theta)=\mathbb E_{s}\,\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}\big[R(s,a)\big]
\tag{11.1}
$$

## 11.2 逐次の強化学習と、軌道単位の強化学習

![図11.1　ふつうの逐次的な方策と、本研究の方策](../figures/f11_one.svg)

*図11.1　ふつうの逐次的な方策と、本研究の方策*

一般のロボットの強化学習では、刻みごとに観測して行動し、数百回の行動の後に結果が出ます。このとき「どの行動が良かったのか」を見分ける仕組みが必要です。代表的な道具が次の3つです。

- **割引** $\gamma$ ：遠い将来の報酬を小さく数える。
- **価値関数** $V(s)$ ：状態 $s$ から先に得られる報酬の予測。別のネットワーク（Critic）で学習する。
- **GAE**：価値関数を使って、各行動の良さを推定する方法（Schulman et al., 2015）。

**本研究はこのどれも使いません。** 方策は開始時に1回だけ行動し、その行動が軌道全体を決めます。

> **1回の方策出力で軌道全体を決め、物理シミュレーションを最後まで実行して、1つの報酬を受け取る。**

次の状態がないので、将来の報酬を分配する必要がありません。このような「1手で終わる」問題を**文脈付きバンディット**（contextual bandit）と呼びます。「文脈」は開始条件のことです。

**表11.1　2つの方式の比較**

| | 逐次的なPPO | 本研究 |
|---|---|---|
| 行動の回数 | 1エピソードに数百回 | 1回 |
| 行動の中身 | その刻みの目標や速度 | 軌道全体を決める数と、経由点の数 |
| 割引・価値関数・GAE | 使う | **使わない** |
| 良さの基準 | 価値関数の予測 | 同じ開始条件の、ほかの7本の平均 |
| 長所 | 途中の変化に反応できる | 接近と離脱を一体で決められる。どの行動が効いたかの曖昧さがない |
| 短所 | 遠い結果と行動を結び付けにくい | 途中で反応できない。1本の報酬を得るのに動作を最後まで実行する |

## 11.3 確率の道具

### カテゴリ分布

$k\in\{0,1,2\}$ の確率を $q_k$ とします。引いた $k$ の対数確率は $\ln q_k$ です。softmaxの式 (6.1) から、

$$
\ln q_k=\ell_k-\ln\sum_{m}e^{\ell_m}
\tag{11.2}
$$

### ガウス分布

1次元のガウス分布の**確率密度**は、

$$
\mathcal N(x;\mu,\sigma^2)=\frac1{\sigma\sqrt{2\pi}}\exp\!\Big(-\frac{(x-\mu)^2}{2\sigma^2}\Big)
\tag{11.3}
$$

密度は確率そのものではなく、幅を掛けて（積分して）初めて確率になります。そのため1を超えることもあります。

### 多次元・独立の場合

独立な成分の同時の密度は積、対数を取れば和です。

$$
\ln\mathcal N(\boldsymbol x;\boldsymbol\mu,\operatorname{diag}\boldsymbol\sigma^2)=\sum_i\Big[-\frac{(x_i-\mu_i)^2}{2\sigma_i^2}-\ln\sigma_i-\frac12\ln2\pi\Big]
\tag{11.4}
$$

対数を使う理由は2つあります。小さい数を何十個も掛けると計算機では0になってしまうこと、微分が簡単になることです。

### 本研究の同時確率

$$
\ln\pi_\theta(a\mid s)=\ln q_k+\sum_im_{k,i}\ln\mathcal N(x_i;\mu_{k,i},\sigma_i^2),\qquad a=(k,\boldsymbol x)
\tag{11.5}
$$

離散と連続が混ざっていますが、「先に $k$ を選び、次に $\boldsymbol x$ を選ぶ」確率の積なので問題ありません。

## 11.4 方策勾配の導出

式 (11.1) を $\theta$ で微分したいのですが、 $\theta$ は「どの行動が出るか」の確率の中にあり、報酬 $R$ （物理シミュレーションの結果）は微分できません。1つの $s$ について、

$$
\nabla_\theta\int\pi_\theta(a)R(a)\,da=\int\nabla_\theta\pi_\theta(a)\,R(a)\,da
\tag{11.6}
$$

ここで $\nabla\pi=\pi\,\nabla\ln\pi$ （対数の微分 $\nabla\ln\pi=\nabla\pi/\pi$ の変形）を使うと、

$$
=\int\pi_\theta(a)\,\nabla_\theta\ln\pi_\theta(a)\,R(a)\,da=\mathbb E_{a\sim\pi_\theta}\big[R(a)\,\nabla_\theta\ln\pi_\theta(a)\big]
\tag{11.7}
$$

期待値の形になったので、**方策から実際に引いた動作の平均**で推定できます。報酬を微分する必要はありません。これがREINFORCE（Williams, 1992）の考え方です。

**意味**　$\nabla\ln\pi(a)$ は「行動 $a$ を出やすくする重みの動かし方」です。それを報酬の大きさで重み付けして足します。

![図11.2　1次元の説明用の例（仮の報酬）。よかった標本の方へ平均が動く](../figures/f11_gradient.svg)

*図11.2　1次元の説明用の例（仮の報酬）。よかった標本の方へ平均が動く*

ガウス分布の平均について具体的に計算すると、

$$
\frac{\partial\ln\mathcal N}{\partial\mu}=\frac{x-\mu}{\sigma^2}
\tag{11.8}
$$

平均より右にある標本の報酬が高ければ、平均は右へ動きます。

### ベースライン：引き算しても平均は変わらない

行動によらない数 $b$ を報酬から引いても、勾配の期待値は変わりません。

$$
\mathbb E\big[b\,\nabla\ln\pi(a)\big]=b\int\nabla\pi(a)\,da=b\,\nabla\!\int\pi(a)\,da=b\,\nabla1=0
\tag{11.9}
$$

しかし推定の**ばらつき**は大きく減ります。報酬がすべて1.3〜1.4のとき、そのままでは全部の動作を「出やすくする」信号になりますが、平均を引けば、平均より良いものだけが正になります。 $A=R-b$ を**Advantage**（優位性）と呼びます。本研究の $b$ の作り方は次章で扱います。

## 11.5 重点サンプリングと確率の比

1回の収集には約140秒の物理シミュレーションが必要なので、集めた4,096本を1歩の更新だけで捨てるのはもったいない話です。しかし1歩更新すると方策が変わり、手元の動作は「古い方策」から引いたものになります。

古い方策 $\pi_{\mathrm{old}}$ で引いた標本から、新しい方策 $\pi_\theta$ の期待値を求めるには、確率の比を掛けます。

$$
\mathbb E_{a\sim\pi_\theta}[A(a)]=\int\pi_{\mathrm{old}}(a)\frac{\pi_\theta(a)}{\pi_{\mathrm{old}}(a)}A(a)\,da=\mathbb E_{a\sim\pi_{\mathrm{old}}}\big[r_\theta(a)\,A(a)\big]
\tag{11.10}
$$

$$
r_\theta(a)=\frac{\pi_\theta(a\mid s)}{\pi_{\mathrm{old}}(a\mid s)}=\exp\big(\ln\pi_\theta(a\mid s)-\ln\pi_{\mathrm{old}}(a\mid s)\big)
\tag{11.11}
$$

$r>1$ は「新しい方策では、この動作が出やすくなった」ことを表します。更新の最初は $r=1$ で、 $r_\theta A$ の勾配は方策勾配と一致します。

2つの方策が離れすぎると、比が極端になり、少数の標本だけで決まる不安定な推定になります。

## 11.6 範囲への変換とヤコビアン

6.4節で、引いた $\boldsymbol x$ を切って折り返し、 $\boldsymbol y$ にしました。軌道は $\boldsymbol y$ で決まるのに、なぜ $\boldsymbol x$ の確率でよいのでしょうか。

一般に、可逆で滑らかな変換 $y=h(x)$ のもとで、密度は次のように変わります。

$$
p_y(y)=p_x(x)\left|\frac{dh}{dx}\right|^{-1}
\tag{11.12}
$$

確率（密度×幅）が保存されるので、幅が2倍に伸びれば密度は半分になる、ということです。この $|dh/dx|$ を**ヤコビアン**と呼びます。

確率の比を作ると、変換 $h$ は $\theta$ によらないので、

$$
\frac{p_{y,\theta}(y)}{p_{y,\mathrm{old}}(y)}=\frac{p_{x,\theta}(x)\,|h'(x)|^{-1}}{p_{x,\mathrm{old}}(x)\,|h'(x)|^{-1}}=\frac{p_{x,\theta}(x)}{p_{x,\mathrm{old}}(x)}
\tag{11.13}
$$

**打ち消し合って消えます。** 可逆な変換なら、 $\boldsymbol x$ の比でも $\boldsymbol y$ の比でも同じです。

では、端で切る変換や折り返しのように**可逆でない**場合はどうでしょう。この場合は「行動は $\boldsymbol x$ である」と考えます。切る処理は、行動を受け取った後の**環境の一部**とみなします。報酬は $\boldsymbol x$ の関数 $R(\operatorname{to\_plan}(\boldsymbol x))$ であり、方策勾配の導出(11.6)〜(11.7) は $\boldsymbol x$ についてそのまま成り立ちます。よって推定に偏りはなく、ヤコビアンも不要です。

ただし副作用があります。 $x=1.1$ と $x=3$ は同じ動作なのに、別の行動として扱われます。はみ出した標本では報酬に差がなくても、平均を外へ動かす信号が残り、**端に張り付きやすくなります**。V8の学習の最後のラウンドでは、使われた数のうち8.7 %が範囲の外でした。

> Conditional Normalizing Flow（第15章で扱う不採用の方式）では、 $\boldsymbol x$ 自体を可逆変換で作るため、(11.12) のヤコビアンの計算が必要でした。

## 11.7 PPO：比を切る

比 $r$ が1から離れすぎないようにするのがPPO（Proximal Policy Optimization, Schulman et al., 2017）です。最大化する量は、

$$
L^{\mathrm{clip}}(\theta)=\mathbb E\Big[\min\big(r_\theta A,\;\operatorname{clip}(r_\theta,\,1-\epsilon,\,1+\epsilon)\,A\big)\Big],\qquad\epsilon=0.2
\tag{11.14}
$$

![図11.3　Advantageの符号ごとの、切る前と後](../figures/f11_clip.svg)

*図11.3　Advantageの符号ごとの、切る前と後*

- $A>0$ ： $r$ を大きくすると得をするが、1.2を超えるとそれ以上増えない。
- $A<0$ ： $r$ を小さくすると得をするが、0.8より小さくしてもそれ以上増えない。
- $\min$ なので、**悪くなる側には切らない**。 $A>0$ なのに $r$ が0.5に下がっていれば、元に戻す勾配が残る。

切るのは勾配の側だけで、比が必ず0.8〜1.2に収まるわけではありません。V8の最後の更新後、比が範囲の外にある動作は66 %でした。これほど多いのは、1つの行動が12〜26個の数の積でできているので、各成分の小さなずれが掛け合わさるためです。比の暴走を最終的に止めているのは、次のKLの上限です。

## 11.8 KL：2つの方策の離れ具合

**KLダイバージェンス**は、2つの分布の違いを測る量です。

$$
D_{\mathrm{KL}}(p\,\Vert\,q)=\mathbb E_{x\sim p}\Big[\ln\frac{p(x)}{q(x)}\Big]\ge0
\tag{11.15}
$$

同じ分布なら0です。1次元ガウス $p=\mathcal N(\mu_1,\sigma_1^2)$ 、 $q=\mathcal N(\mu_2,\sigma_2^2)$ の場合、式 (11.3) を代入し、 $\mathbb E_p[(x-\mu_1)^2]=\sigma_1^2$ 、 $\mathbb E_p[(x-\mu_2)^2]=\sigma_1^2+(\mu_1-\mu_2)^2$ を使うと、

$$
D_{\mathrm{KL}}=\ln\frac{\sigma_2}{\sigma_1}+\frac{\sigma_1^2+(\mu_1-\mu_2)^2}{2\sigma_2^2}-\frac12
\tag{11.16}
$$

**例**　標準偏差が同じ0.4で、平均が0.1ずれたとき、 $0.01/(2\times0.16)=0.031$ 。12個の数がすべてそれだけずれると約0.38です。

2段階の方策全体では、

$$
D_{\mathrm{KL}}(\pi_{\mathrm{old}}\Vert\pi_\theta)=\sum_kq_k^{\mathrm{old}}\Big[\ln\frac{q_k^{\mathrm{old}}}{q_k}+\sum_im_{k,i}D_{\mathrm{KL},i}^{(k)}\Big]
\tag{11.17}
$$

標本の平均で推定せず、式で正確に計算しています。

## 11.9 エントロピー：探索をやめさせない

**エントロピー**は分布の広がりを測ります。

$$
H_{\mathrm{kind}}=-\sum_kq_k\ln q_k,\qquad
H_{\mathrm{num}}=\sum_kq_k\sum_im_{k,i}\Big(\ln\sigma_i+\tfrac12\ln(2\pi e)\Big)
\tag{11.18}
$$

ガウス分布の式は、 $-\mathbb E[\ln\mathcal N]=\tfrac12\ln2\pi+\ln\sigma+\tfrac{\mathbb E[(x-\mu)^2]}{2\sigma^2}$ の最後の項が $\tfrac12$ になることから出ます。

更新では、分布が早く狭まりすぎないよう、エントロピーに小さな加点をします。最小化する損失は次の形です。

$$
\mathcal L(\theta)=-L^{\mathrm{clip}}-0.02\,\overline{H_{\mathrm{kind}}}-0.001\,\overline{H_{\mathrm{num}}}
\tag{11.19}
$$

## 11.10 Adamで重みを動かす

勾配 $\boldsymbol g_t$ をそのまま使わず、重みごとに、勾配の移動平均と2乗の移動平均で調整します（Kingma and Ba, 2014）。

$$
\boldsymbol m_t=\beta_1\boldsymbol m_{t-1}+(1-\beta_1)\boldsymbol g_t,\quad
\boldsymbol v_t=\beta_2\boldsymbol v_{t-1}+(1-\beta_2)\boldsymbol g_t^2,\quad
\theta\leftarrow\theta-\eta\,\frac{\boldsymbol m_t/(1-\beta_1^t)}{\sqrt{\boldsymbol v_t/(1-\beta_2^t)}+\varepsilon}
\tag{11.20}
$$

学習率 $\eta=3\times10^{-4}$ 、ほかはPyTorchの既定値（ $\beta_1=0.9,\beta_2=0.999,\varepsilon=10^{-8}$ ）です。その前に、全体の勾配の長さが1を超えたら1に縮めます。

## 11.11 更新の止め方

1ラウンドの更新は、4,096本を1,024本ずつの4つに分け、最大20周、つまり**最大80歩**です。1歩ごとに4,096本全部で式 (11.17) のKLの平均を計算します。

1. 平均KLが0.1を超えたら、そのラウンドの更新を終える。
2. 終えたときのKLが0.15を超えていたら、重みの変化を半分にする。0.15以下になるまでくり返す。

$$
\theta\leftarrow\theta_{\mathrm{start}}+\tfrac12(\theta-\theta_{\mathrm{start}})
\tag{11.21}
$$

2番は、最後の1歩で大きく跳んだ場合の安全装置です。V8の25回の更新では、縮める処理は一度も働きませんでした（記録の `step_shrunk_to` がすべて1）。「更新前の重みへ完全に戻す」処理は、V8が使う関数にはありません。

## 11.12 一般的なPPOと本研究の違い

**表11.2　一般的なPPOとV8**

| 項目 | 一般的なPPO | V8の実装 |
|---|---|---|
| Critic | あり | **なし** |
| GAE、割引 | あり | **なし** |
| Advantage | GAE | 自分の報酬 − 同じ条件のほか7本の平均 |
| Advantageの正規化 | 平均を引いて標準偏差で割る | **標準偏差で割るだけ** |
| 行動 | 連続または離散 | 離散＋連続（使う数が離散の結果で変わる） |
| 比の切り方 | ε=0.2が多い | ε=0.2 |
| KLによる停止 | 任意 | 平均KL 0.1で停止、0.15超で縮小 |
| KLの計算 | 標本からの近似が多い | 式で正確に |

## 11.13 コードとの対応

**表11.3　式とコードの対応**

| 式 | 場所 |
|---|---|
| (11.5) | [`ee_motion/actor5.py:90`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L90) |
| (11.11)、(11.14)、(11.19) | [`ee_motion/actor5.py:171`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L171)、[`ee_motion/actor5.py:173`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L173) |
| (11.17) | [`ee_motion/actor5.py:101`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L101) |
| (11.18) | [`ee_motion/actor5.py:96`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L96) |
| 勾配の長さ、Adam | [`ee_motion/actor5.py:175`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L175) |
| KLでの停止、(11.21) | [`ee_motion/actor5.py:178`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L178)、[`ee_motion/actor5.py:183`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L183) |
| 学習率などの値 | [`ee_geometry_rl/config.py:30`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_geometry_rl/config.py#L30) |

式 (11.5)、(11.17)、(11.18) は、PyTorchの分布の関数で計算した値と $2\times10^{-6}$ 以内で一致することを確かめました。

## 11.14 要点

- 方策は1回の行動で軌道全体を決めるので、割引・価値関数・GAEは不要。
- 方策勾配は「良かった動作の対数確率を上げる」。報酬を微分する必要がない。
- 確率の比で古い標本を使い回し、切ることとKLの上限で、動きすぎを防ぐ。
- 確率は変換前の数で計算する。可逆な変換ならヤコビアンは比で消え、切る処理は環境の一部とみなす。

## 11.15 演習

1. 古い方策で $\mu=0,\sigma=0.5$ 、新しい方策で $\mu=0.1,\sigma=0.5$ のとき、 $x=0.5$ の確率の比を求めよ。
2. $A=-1$ 、 $r=1.5$ のとき、式 (11.14) の中身はいくらか。このとき勾配は残るか。
3. 経由点0個の動作の比を計算するとき、誤って37個全部の数を使うと、比の期待値やばらつきはどうなるか。
4. すべての動作の報酬に10を足すと、V8の学習は変わるか。REINFORCE（ベースラインなし）ではどうか。
5. [`ee_motion/actor5.py:154`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_motion/actor5.py#L154) で、KLの確認を1歩ごとではなく1周ごとに変えると、何が起こりうるか。
