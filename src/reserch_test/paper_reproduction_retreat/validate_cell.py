import torch

retreat = RetreatConfig(RETREAT_DISTANCE,RETREAT_CLEARANCE,W_RETREAT,R_RETREAT_SUCCESS)
validation = {'cuda_available':torch.cuda.is_available(),'full_gpu_environment':False,
              'training_started':False,'task_mode':TASK_MODE}

if RUN_TASK_VALIDATION:
    def task_test(device):
        retreat = RetreatConfig()
        xy = torch.tensor([[0.,0.],[.75,0.],[.75,0.],[.75,0.],[.5,0.],[.3,0.],[0.,0.]],
                          dtype=torch.float64,device=device)
        t = lambda x: torch.tensor(x,device=device)
        _, success, term, trunc, shaping, bonus, _ = transition(
            xy, torch.zeros_like(xy), xy.new_tensor([.9,.2,.2,.2,.2,.1,.8]),
            t([True,True,True,False,True,True,True]),t([True]*6+[False]),
            t([False,False,True,False,False,False,False]),
            t([False,False,False,False,True,False,False]), xy.new_full((7,),.2),retreat)
        assert success.tolist()==[False,True,False,False,False,False,False]
        assert term.tolist()==[False,True,True,True,False,False,False]
        assert trunc.tolist()==[False,False,False,False,True,False,False]
        assert float(bonus.sum())==retreat.bonus
        assert abs(float(shaping[1])+retreat.weight*.2)<1e-12
        assert abs(float(shaping[4])-retreat.weight*(retreat.gamma*2/3-.2))<1e-7
        assert float(shaping[-1])==0
        square=xy.new_tensor([[0,0],[1,0],[1,1],[0,1]])
        parts=(square+xy.new_tensor([[[1.2,0]],[[1.1,1.2]],[[.5,.5]]])).unsqueeze(-3)
        expected=xy.new_tensor([.2,np.hypot(.1,.2),0.])
        torch.testing.assert_close(clearance_to_table(parts,square),expected)
        return {'cases':7,'clearance_cases':3}
    validation['torch_cpu_task']=task_test('cpu')
    if torch.cuda.is_available():
        validation['cuda_task_kernels_only']=task_test(DEVICE)

if RUN_EQUIVALENCE_TESTS:
    original = make_reference('C_ORIGINAL')
    extended = make_reference('C_RETREAT')
    try:
        x,_ = original.reset(seed=31000)
        y,_ = extended.reset(seed=31000)
        np.testing.assert_array_equal(x,y[:13])
        rng=np.random.default_rng(31)
        count=0
        for _ in range(12):
            action=rng.uniform(-.5,.5,original.action_space.shape)
            x,r,term,trunc,info=original.step(action)
            y,s,new_term,new_trunc,new_info=extended.step(action)
            np.testing.assert_array_equal(x,y[:13])
            np.testing.assert_array_equal(y[13:],0.)
            assert (r,term,trunc,info['reason']) == (s,new_term,new_trunc,new_info['reason'])
            count+=1
            if term or trunc:
                break
        validation['reference_pregrasp']={'matched_steps':count,'cpu_gpu_comparison':False}
    finally:
        original.close()
        extended.close()

print(json.dumps(validation,indent=2))
