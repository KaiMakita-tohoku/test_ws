def graph_position_command(kin, q, local_yaw, action):
    """The same clipped finite difference DLS, with an FP64 2x2 solve."""
    eye=kin.dls_eye
    hi=(q[:,None]+eye*1e-5).clamp(kin.u_lower,kin.u_upper)
    lo=(q[:,None]-eye*1e-5).clamp(kin.u_lower,kin.u_upper)
    samples,valid=kin.constrained_angles(torch.stack((hi,lo)))
    xy=kin(samples.nan_to_num())[1][...,:2]
    span=(hi-lo).diagonal(dim1=-2,dim2=-1).clamp_min(1e-12)
    jac=torch.where(valid.all(0)[...,None],(xy[0]-xy[1])/span[...,None],0).transpose(-1,-2)
    x,y=action[:,2:4].unbind(-1)
    c,s=local_yaw.cos(),local_yaw.sin()
    dx,dy=(c*x-s*y)*.04,(s*x+c*y)*.04
    jac_x,jac_y=jac.unbind(-2)
    xx=jac_x.square().sum(-1)+.045**2
    yy=jac_y.square().sum(-1)+.045**2
    cross=(jac_x*jac_y).sum(-1)
    # Regularization makes the normal matrix positive definite even at singular poses.
    det=xx*yy-cross.square()
    u=(yy*dx-cross*dy)/det
    v=(xx*dy-cross*dx)/det
    target=(q+jac_x*u[:,None]+jac_y*v[:,None]).clamp(kin.u_lower,kin.u_upper)
    return torch.cat((action[:,:2],2*(target-kin.u_lower)/(kin.u_upper-kin.u_lower)-1),-1)


def prepare_v2_physics(env,backend):
    if backend in ('CUDA_GRAPH','COMPILE_GRAPH','FULL_GRAPH'):
        env.arm.command_solver=graph_position_command
    if backend in ('COMPILE','FUSED','COMPILE_GRAPH','FULL_GRAPH'):
        # Reset consumes exactly the original proposals; randomness stays outside the compiled kernel.
        env.reset_candidates=torch.compile(env.reset_candidates,fullgraph=True,dynamic=False,
            options={'triton.cudagraphs':False})
