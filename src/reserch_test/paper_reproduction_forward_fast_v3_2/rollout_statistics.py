"""Independent, rollout-boundary checks on captured statistics."""
TRACE_NAMES=('done','reason','new_normal_grasp','grasped','collision_after_grasp',
             'phase','pick_speed','stopped_seconds','time','fault','reset_failed')


def check_rollout_statistics(adapter,storage):
    """Use the optimizer buffer as the independent count of episode ends."""
    s=adapter.stats
    done=(storage['terminated']|storage['truncated']).sum()
    starts=adapter.gripper_counts[1]
    checks=torch.stack((s[:10].sum()==done,s[17]==done,
                        adapter.histogram.sum()==starts,s[5]<=s[10],
                        adapter.events[0]+adapter.events[1]==s[1],
                        s[20]<=s[19],s[0]==0))
    if not bool(checks.all()):
        names=('reasons_vs_rollout','completed_vs_rollout','histogram_vs_grasps',
               'success_vs_grasped','collision_split','stopped_seconds','running_reason')
        failed=[key for key,ok in zip(names,checks.cpu().tolist()) if not ok]
        raise RuntimeError(f'Inconsistent rollout statistics: {failed}')


def check_event_tape(graph,storage):
    """Recount individual events independently of the hot-path reductions."""
    check_rollout_statistics(graph.adapter,storage)
    trace=graph.event_tape.cpu()
    data=dict(zip(TRACE_NAMES,trace.unbind(-1)))
    done=data['done'].bool()
    reason=data['reason'].long()
    starts=data['new_normal_grasp'].bool()
    held=data['grasped'].bool()
    phase=data['phase'].bool()
    after=data['collision_after_grasp'].bool()
    torch.testing.assert_close(done,(storage['terminated']|storage['truncated']).cpu())
    stats=graph.adapter.stats.cpu()
    expected=torch.bincount(reason[done],minlength=10)
    torch.testing.assert_close(stats[:10].long(),expected)
    torch.testing.assert_close(stats[10].long(),(held&done).sum())
    speed=data['pick_speed'][starts].abs()
    hist=torch.bincount(torch.bucketize(speed,speed.new_tensor([.05,.2,.5,.8]),right=True),minlength=5)
    torch.testing.assert_close(graph.adapter.histogram.cpu(),hist)
    torch.testing.assert_close(graph.adapter.events[:4].cpu(),torch.stack((
        ((reason==1)&~after).sum(),after.sum(),((reason==4)&phase).sum(),((reason==6)&phase).sum())))
    torch.testing.assert_close(stats[20],data['stopped_seconds'][done].sum(),atol=1e-8,rtol=0)
    torch.testing.assert_close(stats[19],data['time'][done].sum(),atol=1e-8,rtol=0)
    # The first fault in each lane survives subsequent steps and partial resets.
    fault=data['fault'].long()
    for lane in range(fault.shape[1]):
        steps=fault[:,lane].nonzero().flatten()
        first=int(steps[0]) if len(steps) else -1
        assert int(graph.adapter.fault_step[lane])==first
        assert int(graph.adapter.fault_code[lane])==(int(fault[first,lane]) if first>=0 else 0)
    return dict(completed=int(done.sum()),grasps=int(starts.sum()),success=int(expected[5]),
                faults=int((fault!=0).sum()))
