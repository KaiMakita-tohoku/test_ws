# 第8章　行動からEE軌道への変換

Actorが出した37個の数を、節点（軌道が通るべき点の位置と速度）に変えるまでを、`trajectory.py` の関数の順に追います。節点を結ぶ曲線の数学は次章です。

## 8.1 全体の流れ

```
plans(s, kind, x, f)                 引いた数 x から軌道へ（入口）
 ├ to_plan(x)                        範囲に収める                         式 (6.3)
 └ curve(...)                        動く開始か、止まった開始か で分けて処理
    ├ pitch_asked(x, f)              把持のPitch                          式 (8.5)
    ├ level(...)
    │   ├ knots(...)                 節点の位置・速度・時間のゆとり        8.3〜8.6節
    │   │   ├ heights(...)           把持の高さの下限と上限                式 (8.6)、(8.7)
    │   │   └ grasp_place(...)       把持点と進行方向                      式 (8.3)
    │   └ build(...)                 時間を決めて5次曲線で結ぶ             第9章
    └ pitch_of(...)                  Pitchだけの時系列を重ねる             9.9節
```

## 8.2 V8の形の設定

**表8.1　`FREE` と `LEAVE`**（[`ee_field_rl/config.py:20`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/config.py#L20)）

| 名前 | 値 | 意味 |
|---|---|---|
| `ALPHA` | 50 | α の最大値 [度] |
| `AIM` | 0.042 | 横の狙いの係数 [m] |
| `ACROSS` | 0.010 | 横の狙いの補正の幅 [m] |
| `FAST` | (0.2, 1.5) | 把持の速さの範囲 [m/s] |
| `PITCH` | (0, 30) | 把持のPitchの範囲 [度] |
| `CLEAR` | (0.003, 0.020) | グリッパの最下点と天板の隙間 [m] |
| `VZ` | 0 | 把持の瞬間の上下の速度 |
| `FLAT` | 0 | 把持の前後で高さを固定する旧方式（使わない） |
| `LEAVE` | `'single'` | 離脱は経由点なしの1本 |

## 8.3 接近の経由点

$k$ 個の経由点は、対象物を中心とする極座標で順に置きます。最初の方位は開始位置の方位 $\vartheta_0=b$ です。

$$
\vartheta_i=\vartheta_{i-1}+\pi\,y_{i,\mathrm{angle}},\qquad
\boldsymbol w_i=\boldsymbol o+r_i(\cos\vartheta_i,\sin\vartheta_i),\qquad
r_i=0.3\,(2/0.3)^{(y_{i,\mathrm{radius}}+1)/2}
\tag{8.1}
$$

角度は**累積**なので、2個の経由点で対象物のまわりを大きく回り込めます。距離を対数で変えるのは、0.3 m付近の細かい差を、2 m付近と同じ割合で扱うためです。

経由点での進行方向は、「前の点から来る向き」と「次の点へ行く向き」の中間を基準に、±90°ずらします。

## 8.4 把持点：4つの数で決まる姿勢

まず爪の向きを決めます。最後の場所（経由点がなければ開始位置）から対象物へ向かう方向を $\gamma$ とし、

$$
\psi_g=\gamma+90°\cdot y_{27},\qquad \alpha=50°\cdot y_{34},\qquad \chi_g=\psi_g+\alpha
\tag{8.2}
$$

次に、進行方向 $\boldsymbol e$ と左 $\boldsymbol e_L$ を使って把持点を決めます。

$$
\boldsymbol g_{xy}=\boldsymbol o+u\,\boldsymbol e+s\,\boldsymbol e_L,\qquad
u=0.015\,y_{24},\qquad s=0.042\sin\alpha+0.010\,y_{25}
\tag{8.3}
$$

$u$ は前後のずれです。前後にずらしても通り道は変わらず、把持点を通過する時刻の基準が変わるだけなので、影響は小さい量です。

![図8.1　左：1936番の把持点。右：αごとの狙い。進行方向はすべて上向き](../figures/f08_grasp.svg)

*図8.1　左：1936番の把持点。右：αごとの狙い。進行方向はすべて上向き*

速さと、時間のゆとりは次のとおりです。

$$
v_g=\min\!\Big(0.2+1.3\,\frac{y_{29}+1}{2},\;v_{\mathrm{cap}}\Big),\qquad
v_{\mathrm{cap}}=\min(1.5,\,0.9\,v_{\max})
\tag{8.4}
$$

把持点での速度は $(v_g\boldsymbol e,\,0)$ 、つまり**水平**です。Yawの角速度も0にします。把持の瞬間に回転や上下動が混ざると、物が指の間からずれるためです。

### 1936番での計算

$$
\begin{aligned}
\gamma&=-0.4522,\quad \psi_g=-0.4522+\tfrac{\pi}{2}(-0.5374)=-1.2963\ \mathrm{rad}\\
\alpha&=50°\times0.7249=36.2°=0.6326\ \mathrm{rad},\quad \chi_g=-0.6637\ \mathrm{rad}\\
s&=0.042\times\sin36.2°+0.010\times0.0344=0.02483+0.00034=0.02518\ \mathrm m\\
u&=0.015\times0.1229=0.00184\ \mathrm m\\
v_{\mathrm{cap}}&=\min(1.5,\,0.9\times1.4745)=1.327,\quad
v_g=0.2+1.3\times\tfrac{1.4262}{2}=1.127\ \mathrm{m/s}
\end{aligned}
$$

把持点は $(0.2866,\,0.7832)$ mになり、コードの値と一致します。

## 8.5 把持の高さ

Pitchは次の式です。

$$
\theta_g=30°\cdot\frac{y_{28}+1}{2}
\tag{8.5}
$$

グリッパの最も低い点とTCPの高さの差を $\lambda(\theta)$ とします。グリッパの外形の点をPitch $\theta$ で回し、最小の $z$ を取った表です。TCPの高さの下限は、最下点が天板から3 mm上にある高さです。

$$
z_{\mathrm{lo}}=\lambda(\theta_g)+0.003
\tag{8.6}
$$

上限は、最下点の隙間が20 mmになる高さと、**IRの光線が物の上端から12 mm下を通る高さ**の低い方です（下限より下にはならない）。

$$
z_{\mathrm{hi}}=\min\!\big(\lambda+0.020,\;\max(h-0.012+x_{\mathrm{IR}}\sin\theta_g,\;\lambda+0.003)\big)
\tag{8.7}
$$

光線はTCPの12.4 mm前にあるので、Pitchを付けると $x_{\mathrm{IR}}\sin\theta$ だけ下がります。その分TCPを上げられます。最後に、

$$
z_g=z_{\mathrm{top}}+z_{\mathrm{lo}}+(z_{\mathrm{hi}}-z_{\mathrm{lo}})\frac{y_{26}+1}{2}
\tag{8.8}
$$

![図8.2　Pitchと、選べるTCPの高さ。左は低い物、右は高い物](../figures/f08_heights.svg)

*図8.2　Pitchと、選べるTCPの高さ。左は低い物、右は高い物*

Pitchを0°から約19°まで増やすと、グリッパ後部の下側の角が上がって、TCPを低くできます。さらに傾けると、今度は指先が最も低くなるので再び上がります。

**1936番**： $\theta_g=9.94°$ 、 $\lambda=31.6$ mm、 $z_{\mathrm{lo}}=34.6$ mm、 $z_{\mathrm{hi}}=51.6$ mm、 $y_{26}=-0.306$ から $z_g-z_{\mathrm{top}}=40.5$ mm。

Pitchの変化が時間内に間に合わないほど接近が短い場合は、実際に届くPitchで高さを計算し直します（最大4回くり返す）。

## 8.6 出口

出口の位置は課題で決まっています。方策は、通過の向き・速さ・高さ・Yawを選びます。把持点から出口への方位を $\eta$ として、

$$
\chi_e=\eta+90°y_{32},\quad v_e=v_{\mathrm{cap}}\Big(0.15+0.85\frac{y_{31}+1}{2}\Big),\quad
z_e=z_{\mathrm{top}}+0.12+0.33\frac{y_{35}+1}{2},\quad \psi_e=\psi_g+\pi y_{33}
\tag{8.9}
$$

Yawの目標は、把持のYawから近い方へ回ります（式 (3.6)）。

**1936番**： $\eta=-0.9063$ 、 $\chi_e=-0.9063+\tfrac\pi2(-0.1944)=-1.2117$ rad、 $v_e=0.754$ m/s、 $z_e=0.986$ m、 $\psi_e=-1.7626$ rad。

## 8.7 経由点0・1・2個の比較

![図8.3　1936番の同じ開始条件で、経由点の数だけを強制的に変えた軌道。左は学習前、右は学習後。数は各重みの平均値](../figures/f08_vias.svg)

*図8.3　1936番の同じ開始条件で、経由点の数だけを強制的に変えた軌道。左は学習前、右は学習後。数は各重みの平均値*

学習前（u0）は3つの確率がほぼ等しく、学習後（u25）は0個が0.983です。この条件の学習後の時間は、0個で5.5秒、1個で10.4秒、2個で11.0秒でした。1個・2個の軌道がぎこちないのは、学習の後半でほとんど選ばれず、十分に練習していないためと考えられます（確かめた因果関係ではありません）。

## 8.8 経由点なしで曲がれる理由

![図8.4　始点の状態を固定し、把持の進行方向だけを変えた5本。経由点はない](../figures/f08_curved.svg)

*図8.4　始点の状態を固定し、把持の進行方向だけを変えた5本。経由点はない*

2点を結ぶだけなら直線になりそうですが、両端で**速度の向き**も指定しているので、曲線は途中で曲がります。自動車が車線変更するとき、始点と終点の位置だけでなく「最後は前を向く」ことを決めれば、S字の経路が自然に決まるのと同じです。このため、回り込みの多くは経由点0個で表せます。

## 8.9 離脱に経由点を置かない理由

V7より前は、離脱の途中に経由点を1つ置き、時間のゆとりも方策が選びました。V7はその両方をやめ、把持点と出口を1本の曲線で結びます。

理由は、把持後の急な減速です。調べると、減速の主な原因は離脱の**曲線の形**でした。経由点を通るために曲がるほど、加速度の制限を守るには速度を落とすしかありません。離脱の作り方だけを変えて40本ずつ乱数で引く計算では、「出口まで0.5 m/s以上、かつ遠回り0.5 m未満」の計画が1本でも見つかる条件の割合が、経由点ありの10 %から、経由点なし・ゆとりなしで59 %に増えました。経緯は第15章、数値の条件は[付録D](D_conditions.md)を見てください。

代わりに失ったのは、離脱の途中で障害物を避けるような表現力です。現在の課題では障害物がないため、問題になっていません。

## 8.10 止まった状態からの開始

速さが0.05 m/s未満で始まるときは、進行方向が決まりません。そこで最初に、爪の向きへまっすぐ0.25 m/sまで加速する短い区間を足します。時間は0.3、0.45、0.6秒の順に試し、限界の95 %以内に収まる最初のものを使います（どれも収まらなければ最も余裕のあるもの）。学習の開始条件では2.8 %が該当しました。

## 8.11 計画が「成立しない」とき

次のどれかに当たると、その計画は**不成立**（コードの `fine` が偽）です。

- 時間を延ばしても、速度・加速度・ジャークのどれかが限界の1.001倍を超える。
- 動作が16秒以上かかる。
- 数値が有限でない。

不成立の計画は実行せず、報酬は最低値−1.51になります。推論でもそのまま「計画なし」となり、代わりの動作は用意していません。最終評価では2,048条件中46件（2.2 %）でした。

## 8.12 コードとの対応

**表8.2　式とコードの対応**

| 式 | 場所 |
|---|---|
| (8.1) | [`ee_field_rl/trajectory.py:69`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L69) |
| (8.2) | [`ee_field_rl/trajectory.py:71`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L71) |
| (8.3) | [`ee_field_rl/trajectory.py:40`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L40) |
| (8.5) | [`ee_field_rl/trajectory.py:46`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L46) |
| (8.6)、(8.7) | [`ee_field_rl/trajectory.py:50`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L50) |
| (8.4)、(8.8) | [`ee_field_rl/trajectory.py:85`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L85) |
| (8.9) | [`ee_field_rl/trajectory.py:88`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L88) |
| 止まった開始 | [`ee_field_rl/trajectory.py:108`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L108) |

## 8.13 要点

- 37個の数は、節点の位置・向き・速さに変わる。間の曲線は数式が決める。
- 把持点は「対象物＋前後のずれ＋横の狙い」。速度は水平で、上下動と回転は0。
- 高さは、グリッパの最下点と天板の隙間3〜20 mm、かつIRが物に当たる範囲。
- 速度の向きを指定するので、経由点がなくても曲がれる。
- 離脱は把持点から出口までの1本の曲線。

## 8.14 演習

1. $v_{\max}=1.2$ m/s、 $y_{29}=1$ のとき、把持の速さを求めよ。
2. 対象物が原点にあり、開始位置は $(-2,0)$ 、経由点なし、 $y_{27}=0$ 、 $y_{34}=0.6$ 、 $y_{24}=y_{25}=0$ とする。 $\psi_g$ 、 $\chi_g$ 、把持点を求めよ。
3. 高さ60 mmの対象物で、 $\lambda=41$ mm（Pitch 0）のとき、 $z_{\mathrm{lo}}$ と $z_{\mathrm{hi}}$ を求めよ。
4. αの上限を50°から40°に変えるには、どのファイルのどの値を変えるか。学習済みのV8にその変更だけを加えると、何が起きるか。
