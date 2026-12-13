# executive summary

全条件でV22-D報酬を固定し、再現対照、Critic安定化、Head正規化、勾配射影を順に比較する。CPU実行状態

- V23-A completed, 4,096遷移, 182.30422532599914秒
- V23-B completed, 4,096遷移, 204.96177205799904秒
- V23-C completed, 4,096遷移, 233.34913904199857秒
- V23-D completed, 4,096遷移, 231.44398812999862秒

GPU実行状態

- V23-A completed, 65,536遷移, 所要秒 4342.173600164999, 評価 {"evaluation_0": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 20, "grasp": 0}}, "evaluation_16384": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 19, "grasp": 0}}, "evaluation_32768": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 20, "grasp": 0}}, "evaluation_49152": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 17, "grasp": 0}}, "evaluation_65536": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 15, "grasp": 0}, "stochastic": {"episodes": 20, "success": 0, "unsafe": 12, "grasp": 0}}}
- V23-B completed, 65,536遷移, 所要秒 5910.223848080997, 評価 {"evaluation_0": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 20, "grasp": 0}}, "evaluation_16384": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 20, "grasp": 0}}, "evaluation_32768": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 19, "grasp": 0}}, "evaluation_49152": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 0, "grasp": 0}}, "evaluation_65536": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 0, "grasp": 0}, "stochastic": {"episodes": 20, "success": 0, "unsafe": 18, "grasp": 0}}}
- V23-C completed, 65,536遷移, 所要秒 4234.009730898993, 評価 {"evaluation_0": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 20, "grasp": 0}}, "evaluation_16384": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 20, "grasp": 0}}, "evaluation_32768": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 20, "grasp": 0}}, "evaluation_49152": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 20, "grasp": 0}}, "evaluation_65536": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 2, "grasp": 0}, "stochastic": {"episodes": 20, "success": 0, "unsafe": 19, "grasp": 0}}}
- V23-D completed, 65,536遷移, 所要秒 3833.0061010349964, 評価 {"evaluation_0": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 20, "grasp": 0}}, "evaluation_16384": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 17, "grasp": 0}}, "evaluation_32768": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 20, "grasp": 0}}, "evaluation_49152": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 20, "grasp": 0}}, "evaluation_65536": {"deterministic": {"episodes": 20, "success": 0, "unsafe": 6, "grasp": 0}, "stochastic": {"episodes": 20, "success": 0, "unsafe": 18, "grasp": 0}}}
