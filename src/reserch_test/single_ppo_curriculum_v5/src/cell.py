RUN_V4_STANDARD_COMPARISON = False
RUN_V5_SMOKE = False
RUN_V5_COMPARISON = False
RUN_V5_POLICY_DIAGNOSTICS = False
ALLOW_FAST_COMPARISON = False
V5_BANK_PATH = None  # None: verified densification of original five trajectories.
V5_ALLOCATION = 'lanes'  # 'length' for probability correction.
V5_SEED = 42
V5_COMPARISON_SETTINGS = dict(minimum_rollouts=8,consecutive=2,target_interval=4,
                              mastered_interval=8,normal_interval=8,full_interval=16)
V5_SMOKE_SETTINGS = dict(minimum_rollouts=2,consecutive=1,target_interval=2,
                         mastered_interval=4,normal_interval=4,full_interval=8)
V5_DIAGNOSTIC_CHECKPOINTS = []  # Explicit paths to trusted local checkpoint zips.
V5_DIAGNOSTIC_REPEATS = 4

if RUN_V4_STANDARD_COMPARISON or RUN_V5_SMOKE or RUN_V5_COMPARISON or RUN_V5_POLICY_DIAGNOSTICS:
    import hashlib
    import uuid
    from single_pickplace.experiment_logs import export_results
    from single_pickplace.adaptive import run_adaptive, load_checkpoint
    from single_pickplace.pickup_curriculum import validate_bank
    from single_pickplace.v5 import Settings, run_fine, compare_policy, policy_summary
    branch=Path(OUTPUT)/f'v5_{uuid.uuid4().hex[:8]}'
    branch.mkdir()
    try:
        if RUN_V5_SMOKE and RUN_V5_COMPARISON:
            raise ValueError('Enable smoke or comparison separately')
        if RUN_V4_STANDARD_COMPARISON:
            run_adaptive(CONFIG,ARCHIVE['pickup_bank'],branch/'v4_standard',device=DEVICE,seed=V5_SEED,
                         settings=dict(minimum_rollouts=4,consecutive=2,interval=4))
        if RUN_V5_SMOKE or RUN_V5_COMPARISON:
            bank=ARCHIVE['fine_bank'] if V5_BANK_PATH is None else json.loads(Path(V5_BANK_PATH).read_text())
            if bank is None:
                raise ValueError('Generate and embed a verified fine bank')
            if V5_BANK_PATH is not None:
                dump(branch/'bank_validation.json',validate_bank(CONFIG,PHASES[0],bank,DEVICE))
            options=V5_SMOKE_SETTINGS if RUN_V5_SMOKE else V5_COMPARISON_SETTINGS
            run_fine(CONFIG,bank,branch/'fine',device=DEVICE,seed=V5_SEED,
                     settings=Settings(**options,allocation=V5_ALLOCATION),
                     smoke=RUN_V5_SMOKE,allow_fast=ALLOW_FAST_COMPARISON)
        if RUN_V5_POLICY_DIAGNOSTICS:
            if not V5_DIAGNOSTIC_CHECKPOINTS:
                raise ValueError('Provide checkpoint paths for paired diagnostics')
            for idx,path in enumerate(V5_DIAGNOSTIC_CHECKPOINTS):
                model,config=load_checkpoint(path,DEVICE)
                records=compare_policy(model,config,PHASES[0],ARCHIVE['pickup_bank'],DEVICE,repeats=V5_DIAGNOSTIC_REPEATS)
                dump(branch/f'policy_pair_{idx}.json',dict(checkpoint=str(path),
                     sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),summary=policy_summary(records),records=records))
    finally:
        export_results()
