# 第3章　問題設定と座標系

軌道の式を読むときに最も間違えやすいのは、「どの座標系の、どの向きを正とする量か」です。この章で約束を固定します。

## 3.1 使う座標系

![図3.1　上から見た座標系。左は場面全体、右は把持の瞬間の拡大。最終評価の1936番の条件](../figures/f03_frames_top.svg)

*図3.1　上から見た座標系。左は場面全体、右は把持の瞬間の拡大。最終評価の1936番の条件*

**表3.1　座標系の一覧。「実装」は、コードで実際に計算に使うもの**

| 座標系 | 原点と軸 | 実装 |
|---|---|---|
| **世界座標系** | 床に固定。 $z$ は上向き | 使う。開始条件も軌道もこの系で表す |
| **机の座標系** | 原点は机の中心、 $x_b$ ・ $y_b$ は矩形の辺に平行。世界座標系に対する角度は `tyaw` | 使う。縁までの距離、近道、後端の向きの計算 |
| **観測の座標系** | 原点は対象物の中心、 $x$ 軸は対象物から開始位置へ向かう方向 | 使う。Actorの入力（第5章） |
| **グリッパ座標系（TCP座標系）** | 原点はTCP、 $x$ は指先の向き、 $y$ は左、 $z$ は上 | 使う。IR、接触、把持の狙い |
| **進行方向の座標系** | 原点はTCP、軸は進行方向 $\boldsymbol e$ と左 $\boldsymbol e_L$ | 使う。横の狙い、補正の向き |
| **カメラ座標系** | 原点はレンズ、前・左・上 | 第17章だけで使う |
| **地図座標系・車体座標系** | LiDARと台車に固定 | 第17章の誤差の計算だけで使う。V8本体には現れない |

**TCP**（tool center point）は、把持の中心とみなす点です。この研究では、グリッパの根元のリンクから指先方向へ107.6 mmの位置にあります（[`ee_trajectory_isaac/gripper.py:23`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_trajectory_isaac/gripper.py#L23)）。「手先の位置」と書いたら、常にTCPの位置を指します。

世界座標系の原点に特別な意味はありません。開始条件を作るとき、机の位置と向きは乱数で決めます。方策の観測は対象物を基準に作るので、場面全体を平行移動・回転しても同じ入力になります（第5章）。

## 3.2 手先の5つの成分

手先の位置と向きを、次の5個で表します。

$$
\boldsymbol p = (x,\; y,\; z,\; \psi,\; \theta)
\tag{3.1}
$$

- $x, y, z$ ：TCPの位置 [m]。 $z$ は床からの高さで上が正。
- $\psi$ ：**Yaw**（ヨー角）[rad]。指先の向きを上から見た角度。 $x$ 軸から反時計回りが正。
- $\theta$ ：**Pitch**（ピッチ角）[rad]。**指先が下を向く方向が正**。

3つ目の回転である**Roll**（指先の軸まわりのねじれ）は常に0に固定しています。対象物は机に立つ円柱で、2本の指は左右から水平に挟みます。Rollを変えると一方の指が下がって机に当たりやすくなる一方、この対象物では把持の利点がありません。行動の次元を減らし、学習を易しくする狙いもあります。Rollを使うと有利になる対象物があるかは調べていません。

手先の姿勢の回転行列は、Yawの後にPitchを掛けたものです。

$$
R(\psi,\theta) = R_z(\psi)\,R_y(\theta) =
\begin{pmatrix}
\cos\psi\cos\theta & -\sin\psi & \cos\psi\sin\theta\\
\sin\psi\cos\theta & \cos\psi & \sin\psi\sin\theta\\
-\sin\theta & 0 & \cos\theta
\end{pmatrix}
\tag{3.2}
$$

第1列が指先の向きです。 $\theta>0$ で第3成分 $-\sin\theta$ が負、すなわち指先が下を向くことを確かめてください。順序が大切で、先に $R_y$ を世界座標で掛ける定義とは異なる姿勢になります。

![図3.2　グリッパの姿勢と座標軸を立体で見た図](../figures/f03_3d.svg)

*図3.2　グリッパの姿勢と座標軸を立体で見た図*

## 3.3 混同しやすい5つの「向き」

![図3.3　左：Pitchの正の向き。右：角度の折り返し](../figures/f03_pitch_wrap.svg)

*図3.3　左：Pitchの正の向き。右：角度の折り返し*

図3.1の右側に、把持の瞬間の向きをまとめました。次の5つは**すべて違う量**です。

**表3.2　向きの区別**

| 記号 | 名前 | 意味 |
|---|---|---|
| $\boldsymbol f=(\cos\psi,\sin\psi)$ | 爪の向き | 指先がどちらを向いているか |
| $\boldsymbol e=(\cos\chi,\sin\chi)$ | 進行方向 | TCPの水平速度の向き。 $\chi$ を**進行方位**と呼ぶ |
| $\alpha=\chi-\psi$ | 進行方向のずれ | 爪の向きから見て、進む方向が左へ何度ずれているか |
| $\boldsymbol n$ | 机の縁の外向き法線 | 最も近い縁に垂直で、机の外を向く |
| 接近方向 | 開始位置（または最後の経由点）から対象物へ向かう方向 | 把持のYawを決める基準に使う |

自動車で考えると、爪の向きは車体の向き、進行方向は実際に進む向き、 $\alpha$ は横滑り角に当たります。初期の方式では $\alpha=0$ 、つまり指先の向きにまっすぐ進むしかありませんでした。V8は $|\alpha|\le 50°$ の範囲で、斜めに滑り込むように取れます。

$$
\chi = \psi + \alpha
\tag{3.3}
$$

進行方向の左を表すベクトルも定義しておきます。

$$
\boldsymbol e_L = (-\sin\chi,\;\cos\chi)
\tag{3.4}
$$

「横に何mm」という量は、 $\boldsymbol e_L$ の向きを正とします。

### 数値例

1936番の把持では、 $\psi=-1.2963$ rad（−74.3°）、 $\alpha=+0.6326$ rad（+36.2°）です。式 (3.3) より $\chi=-0.6637$ rad（−38.0°）。速さ1.127 m/sなので、速度は $(0.888,\,-0.694)$ m/sになります。

## 3.4 角度の折り返し

角度は $2\pi$ の周期を持ちます。たとえば179°と−179°は2°しか違いませんが、引き算すると358°になります。そこで、角度の差は常に $-\pi$ 以上 $\pi$ 未満に**折り返し**ます。

$$
\operatorname{wrap}(a) = \big((a+\pi)\bmod 2\pi\big)-\pi
\tag{3.5}
$$

軌道の節点でYawの目標が決まったら、直前の節点のYawに $\operatorname{wrap}$ した差を足して、連続した値にします。

$$
\psi_k \leftarrow \psi_{k-1}+\operatorname{wrap}(\psi_k-\psi_{k-1})
\tag{3.6}
$$

これで、各区間の回転は必ず近回り（180°以内）になります。

**例**　$\psi_{k-1}=170°$ 、目標 $-170°$ のとき、差は $-340°$ 、折り返すと $+20°$ 。よって $\psi_k=190°$ となり、20°だけ左へ回ります。

実装は [`ee_field_rl/trajectory.py:93`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L93) です。

## 3.5 机の縁までの距離と法線

机の座標系での点 $\boldsymbol q$ は、世界座標の点 $\boldsymbol p_{xy}$ から次で求めます。 $\boldsymbol c_b$ は机の中心、 $\beta_b$ は机の向き（`tyaw`）です。

$$
\boldsymbol q = R(-\beta_b)\,(\boldsymbol p_{xy}-\boldsymbol c_b),\qquad
R(-\beta_b)=\begin{pmatrix}\cos\beta_b&\sin\beta_b\\-\sin\beta_b&\cos\beta_b\end{pmatrix}
\tag{3.7}
$$

半分の辺の長さを $(h_x,h_y)$ とすると、**符号付き距離**（外が正、内が負）は次のとおりです。

$$
e_i=|q_i|-h_i,\qquad
d(\boldsymbol p)=\sqrt{\max(e_x,0)^2+\max(e_y,0)^2}+\min\big(\max(e_x,e_y),0\big)
\tag{3.8}
$$

第1項は外にいるときの最短距離、第2項は内側にいるときの「いちばん近い縁までの深さ」に負号を付けたものです。

**例**　$h=(0.57,0.48)$ 、 $\boldsymbol q=(0.50,0.10)$ なら $e=(-0.07,-0.38)$ 。内側なので第1項は0、第2項は $\max(-0.07,-0.38)=-0.07$ 。縁から7 cm内側にいます。

把持に使う対象物は机の縁の近くにあり、グリッパの本体は机の外側に残るのが望ましい姿勢です。この「望ましさ」は $\boldsymbol f$ と $\boldsymbol n$ の内積で測ります（10.5節）。

## 3.6 コードとの対応

**表3.3　第3章の式とコード**

| 式 | 変数 | 場所 |
|---|---|---|
| (3.1) | `p0`（4成分。Pitchの初期値は0）、`R[0]`（5成分） | [`ee_field_rl/trajectory.py:186`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L186) |
| (3.3) | `head = yaw + alpha` | [`ee_field_rl/trajectory.py:42`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/trajectory.py#L42) |
| (3.5) | `wrap` | [`ee_geometry_rl/trajectory.py:19`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_geometry_rl/trajectory.py#L19) |
| (3.7)、(3.8) | `local`、`board` | [`ee_geometry_rl/geometry.py:7`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_geometry_rl/geometry.py#L7)、[`ee_geometry_rl/geometry.py:14`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_geometry_rl/geometry.py#L14) |
| (3.7)、(3.8) 任意形状 | `Outline.sdf` | [`ee_field_rl/outline.py:68`](https://github.com/KaiMakita-tohoku/test_ws/blob/efd3e81c142d16e19f82ccd16628b4d690f1a95b/src/ee_field_rl/outline.py#L68) |

## 3.7 要点

- 手先の状態はTCPの位置・Yaw・Pitchの5成分。Rollは0に固定。
- 爪の向き $\boldsymbol f$ と進行方向 $\boldsymbol e$ は別の量で、差が $\alpha$ 。 $\alpha=\chi-\psi$ 、左が正。
- Pitchは指先が下がる向きが正。
- 角度の差は必ず折り返してから使う。

## 3.8 演習

1. $\psi=30°$ 、進行方位 $\chi=-10°$ のとき、 $\alpha$ は何度か。手先は爪の向きに対して左右どちらへ進むか。
2. 式 (3.2) で $\psi=0$ 、 $\theta=30°$ のとき、指先の向きの単位ベクトルを求めよ。
3. 直前のYawが $-3.05$ rad、次の目標が $+3.00$ radのとき、式 (3.6) の結果を求めよ。
4. 式 (3.8) で、 $\boldsymbol q=(0.60,0.50)$ 、 $h=(0.57,0.48)$ の $d$ を求めよ。
