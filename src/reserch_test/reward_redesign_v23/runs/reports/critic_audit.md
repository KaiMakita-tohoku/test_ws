# critic audit

v22はFlatten、Actor/Critic別の64×64 tanh MLP（直交初期化）、4出力でCriticのMLPを共有。最終層は1 Headあたり65パラメータ。共通Adam（1e-4、eps 1e-5）、4つのMSE平均×0.5、共有勾配クリップ0.5。Head別勾配ノルムの旧値はActor側の256点一次近似とCritic出力層で別々。旧EVは更新前・収集rollout上のGAE Return。対応する更新後CheckpointをCPUで再評価した。V22-Dの更新前→後の全16 rolloutのEV中央値はApproach 0.00120→0.00209、Safety/Time −0.00307→−0.00031。最終Grasp/TransportのReturn分散は2.50e-6 / 3.66e-6で、RMSEは0.00400 / 0.00458。負のEVは小さな分母にも拡大された。Dの各rolloutで保存されたミニバッチ合算勾配平均は1.79〜6.65（クリップ閾値0.5）。因果の切り分けはv23比較で行う。全64 rolloutのRMSE、MAE、分散、分位点と保存ログをv22_audit.jsonに収録。各グループの旧クリップ率や未使用データのEVは原ログでは取得不能。
