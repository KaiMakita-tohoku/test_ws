RUN_ADAPTIVE_CURRICULUM = False
RUN_ADAPTIVE_SMOKE = False
RUN_V3_PHASE_REEVALUATION = False
V3_RUN = None  # Directory containing the v3 control/ and curriculum/ results.
USE_EMBEDDED_EXPANDED_BANK = False
ADAPTIVE_BANK_PATH = None  # None uses exactly the original v3 bank.
ADAPTIVE_SETTINGS = dict(up=.8,hold=.5,down=.3,minimum_rollouts=4,consecutive=2,interval=4)
ADAPTIVE_SEED = 42

if RUN_ADAPTIVE_CURRICULUM or RUN_ADAPTIVE_SMOKE or RUN_V3_PHASE_REEVALUATION:
    from single_pickplace.adaptive import run_adaptive, assess_phase_models
    from single_pickplace.pickup_curriculum import validate_bank
    from single_pickplace.experiment_logs import export_results
    import uuid
    bank=ARCHIVE['pickup_bank'] if ADAPTIVE_BANK_PATH is None else json.loads(Path(ADAPTIVE_BANK_PATH).read_text())
    if USE_EMBEDDED_EXPANDED_BANK and ADAPTIVE_BANK_PATH is None:
        bank=ARCHIVE['expanded_pickup_bank']
    if V3_RUN is not None:
        EXPERIMENT_LOGS.include_directory(Path(V3_RUN))
    try:
        if RUN_V3_PHASE_REEVALUATION:
            assess_phase_models(Path(V3_RUN)/'curriculum',ARCHIVE['pickup_bank'],Path(OUTPUT)/'v3_phase_reevaluation.json',
                                DEVICE,range(20000,20020))
        if RUN_ADAPTIVE_CURRICULUM or RUN_ADAPTIVE_SMOKE:
            if ADAPTIVE_BANK_PATH is not None or USE_EMBEDDED_EXPANDED_BANK:
                dump(Path(OUTPUT)/'expanded_bank_validation.json',validate_bank(CONFIG,PHASES[0],bank,DEVICE))
            if RUN_ADAPTIVE_CURRICULUM and RUN_ADAPTIVE_SMOKE:
                raise ValueError('Select either full adaptive comparison or smoke')
            smoke_seeds=dict(selection_seeds=range(20000,20002),confirmation_seeds=range(100000,100002)) if RUN_ADAPTIVE_SMOKE else {}
            run_adaptive(CONFIG,bank,Path(OUTPUT)/f'adaptive_{uuid.uuid4().hex[:8]}',device=DEVICE,
                         seed=ADAPTIVE_SEED,settings=ADAPTIVE_SETTINGS,rollouts=2 if RUN_ADAPTIVE_SMOKE else 97,**smoke_seeds)
    finally:
        export_results()
