"""CPU regressions and 64-lane observation timing."""
from dataclasses import replace
import time
import numpy as np
import torch
from runner25 import *
from diagnostics25 import table,RESULTS,scan
from risk25 import radial,point_cloud,static,signed_distance,prediction,features

def validate(legacy=False):
    torch.set_num_threads(1)
    _,c,r,s,_=load()
    e=env_for('V22-D',c,r,s,2,'cpu',False,SPEC)
    g=geometry(e)
    try:
        assert g.centers[0,1]>0>g.centers[1,1]
        assert abs(signed_distance(g.centers[:1],g)[0,0]+g.half[0].min())<1e-6
        hit=signed_distance(g.polygons[0,:1],g)
        assert abs(hit[0,0])<1e-6
        rays=np.full((2,len(g.beams)),g.range_max,np.float32)
        rays[1,0]=np.nan
        assert not point_cloud(rays,g)[1].any()
        assert np.isnan(radial(rays,g)).all()
        zero=np.zeros((2,2),np.float32)
        goal=features(rays,zero,zero,g,True,True)
        assert (goal==0).all()
        rays[0,0]=.8
        offset=replace(g,origin=np.array([.1,.2],np.float32))
        np.testing.assert_allclose(point_cloud(rays,offset)[0][0,0],[.9,.2],atol=1e-6)
        rays[0,1]=4.5
        assert not point_cloud(rays,g,'P1')[1][0,len(g.beams)]
        rays[0,1]=.81
        assert point_cloud(rays,g,'P1')[1][0,len(g.beams)]
        velocity=np.array([[.5,0],[.5,1e-8]],np.float32)
        expected=prediction(rays,velocity,zero,g,candidate=False)[-1]['pose'][:,0]
        exact=e.geometry.predict(e.geometry.tensor(np.zeros((2,3))),e.geometry.tensor(velocity),1.).cpu().numpy()
        np.testing.assert_allclose(expected,exact,atol=2e-6)
        turn=velocity.copy()
        turn[:,1]=.7
        estimated=prediction(rays,turn,zero,g,candidate=False)[-1]['pose'][:,0]
        exact=e.geometry.predict(e.geometry.tensor(np.zeros((2,3))),e.geometry.tensor(turn),1.).cpu().numpy()
        np.testing.assert_allclose(estimated,exact,atol=2e-6)
        commanded=np.tile([1.,.3],(2,1)).astype(np.float32)
        rows=prediction(rays,zero,commanded,g,candidate=False,horizons=(.2,))
        assert rows[0]['pose'][0,1,0]<.2*.2
        wall=scan(e,np.zeros((1,3)),[(.34,0)],[0],[(.015,1)])
        assert np.isnan(radial(wall,g)).any()
        assert .18<static(wall,g)[0,0]<.22
        p=prediction(wall,np.array([[1.,0.]],np.float32),zero[:1],g,candidate=False)
        assert np.isfinite(p[-1]['first'][0,0])
    finally: e.close()
    a,e0=setup('V25-A',c,r,s,2,'cpu',42,32)
    b,e1=setup('V25-D',c,r,s,2,'cpu',42,32)
    try:
        x,z=e0.reset(),e1.reset()
        np.testing.assert_array_equal(x,z[:,:147])
        tensors=[m.policy.obs_to_tensor(o)[0] for m,o in ((a,x),(b,z))]
        policies=[a.policy,b.policy]
        outputs=[]
        for pp,obs in zip(policies,tensors):
            torch.manual_seed(91)
            pp.reset_noise(2)
            dist=pp.get_distribution(obs)
            outputs.append((dist.distribution.mean,dist.distribution.stddev,dist.sample(),pp.component_values(obs)))
        for u,v in zip(*outputs): torch.testing.assert_close(u,v,atol=1e-6,rtol=1e-5)
        norm=b.policy.mlp_extractor.policy_net[0].weight[:,147:]
        assert (norm==0).all()
        oo=tensors[1].clone()
        oo[:,147:]=torch.linspace(-1,1,len(oo[0,147:]))
        b.policy.get_distribution(oo).distribution.mean.sum().backward()
        assert b.policy.mlp_extractor.policy_net[0].weight.grad[:,147:].norm()>0
        b.policy.zero_grad()
        for action in (np.zeros((2,5)),np.array([[-1,0,0,0,0]]*2)):
            u,w=e0.step(action),e1.step(action)
            np.testing.assert_array_equal(u[0],w[0][:,:147])
            np.testing.assert_array_equal(u[1],w[1])
            np.testing.assert_array_equal(u[2],w[2])
            assert np.isfinite(w[0]).all()
        out=dict(passed=True,baseline_physics_equal=True,actor_mean_std_and_draw_equal=True,critic_equal=True,
            added_inputs_trainable=True,masked_scans_and_sectors=True,transforms_and_oriented_rectangles=True,
            stable_zero_yaw=True,acceleration_limited=True,swept_motion_checks=True,
            feature_api='ranges, velocity, previous command, fixed body/sensor geometry')
    finally:
        e0.close();e1.close()
    if legacy:
        from notebook_workflow import regression
        out['legacy_tests']=regression(ROOT)
    write(RESULTS/'regression_tests.json',out)
    return out

def benchmark():
    torch.set_num_threads(1)
    _,c,r,s,_=load()
    rows=[]
    for condition in CONDITIONS:
        env=augmented(env_for('V22-D',c,r,s,64,'cpu',True,SPEC),condition)
        try:
            env.reset()
            action=np.zeros((64,5))
            env.step(action)
            t=time.perf_counter()
            for _ in range(8): env.step(action)
            seconds=(time.perf_counter()-t)/8
            g=geometry(env)
            v,cmd=proprio(env,g)
            rays=env.rays.cpu().numpy()
            t=time.perf_counter()
            for _ in range(5): features(rays,v,cmd,g,*CONDITIONS[condition])
            feature_ms=(time.perf_counter()-t)*200
            rows.append(dict(condition=condition,envs=64,steps=8,step_ms=seconds*1000,
                             transitions_per_s=64/seconds,feature_ms=feature_ms))
        finally: env.close()
    base=rows[0]['step_ms']
    for row in rows: row['overhead_vs_baseline']=(row['step_ms']/base)-1
    table('performance_benchmark',rows)
    write(RESULTS/'performance_benchmark.json',rows)
    return rows

if __name__=='__main__':
    import sys
    print(validate(legacy=True) if sys.argv[-1]!='benchmark' else benchmark())
