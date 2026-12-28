"""Jointly backtrack a 14-joint command against conservative geometry guards.

These guards bound the *model* surfaces, not an unmeasured real robot. Pending
RMP/reference/delay states remain part of the risk buffer when input is zero.
"""

import jax
import jax.numpy as jnp
import mujoco as mj
from mujoco import mjx
import numpy as np


def segment_distance(a0, a1, b0, b1):
    u, v, w = a1-a0, b1-b0, a0-b0
    dot = lambda x, y: jnp.sum(x*y, axis=-1)
    aa, bb, cc, dd, ee = dot(u,u), dot(u,v), dot(v,v), dot(u,w), dot(v,w)
    sa, sc = jnp.maximum(aa, 1e-20), jnp.maximum(cc, 1e-20)
    zeros, ones = jnp.zeros_like(aa), jnp.ones_like(aa)
    choices = []
    for s,t in ((zeros,jnp.clip(ee/sc,0,1)), (ones,jnp.clip((ee+bb)/sc,0,1)),
                (jnp.clip(-dd/sa,0,1),zeros), (jnp.clip((bb-dd)/sa,0,1),ones)):
        choices.append(dot(w+s[...,None]*u-t[...,None]*v, w+s[...,None]*u-t[...,None]*v))
    det = aa*cc-bb*bb
    s, t = (bb*ee-cc*dd)/jnp.maximum(det,1e-20), (aa*ee-bb*dd)/jnp.maximum(det,1e-20)
    valid = (det>1e-16)&(s>=0)&(s<=1)&(t>=0)&(t<=1)
    interior = w+s[...,None]*u-t[...,None]*v
    choices.append(jnp.where(valid,dot(interior,interior),jnp.inf))
    return jnp.sqrt(jnp.maximum(jnp.min(jnp.stack(choices),axis=0),0))


def relative_roll_pitch(reference,rotation):
    """ZYX roll/pitch relative to the prepared frame; yaw remains free."""
    relative=jnp.einsum('aji,ajk->aik',reference,rotation)
    roll=jnp.arctan2(relative[:,2,1],relative[:,2,2])
    pitch=jnp.arctan2(-relative[:,2,0],jnp.sqrt(relative[:,0,0]**2+relative[:,1,0]**2))
    return jnp.stack((roll,pitch),axis=-1)


class GeometryGuard:
    def __init__(self, model, ids, settings):
        self.ids, self.cfg = ids, settings["control"]
        self.nominal = jnp.asarray([settings["task"]["nominal_right_site_m"],
                                  np.array(settings["task"]["nominal_right_site_m"])*[-1,1,1]])
        selected, arm_sides = [], {"left":[], "right":[]}
        for g in range(model.ngeom):
            name = mj.mj_id2name(model,mj.mjtObj.mjOBJ_BODY,int(model.geom_bodyid[g])) or ""
            if model.geom_group[g] != 0 or g == ids["ball"]:
                continue
            if model.geom_type[g] not in (mj.mjtGeom.mjGEOM_MESH,mj.mjtGeom.mjGEOM_CYLINDER,mj.mjtGeom.mjGEOM_BOX):
                continue
            selected.append(g)
            for side in arm_sides:
                if name.startswith(side):
                    arm_sides[side].append(len(selected)-1)
        arrays = [[] for _ in range(6)]
        for g in selected:
            typ = model.geom_type[g]
            if typ == mj.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                adr = model.mesh_vertadr[mesh]
                vertices = model.mesh_vert[adr:adr+model.mesh_vertnum[mesh]].astype(float)
                lo,hi = vertices.min(0),vertices.max(0)
                center,half = (lo+hi)/2,(hi-lo)/2+1e-6
                _,axes = np.linalg.eigh(np.cov(vertices.T))
                axis = axes[:,-1]
                projection = (vertices-center)@axis
                a,b = center+projection.min()*axis, center+projection.max()*axis
                radius = np.linalg.norm(vertices-center-projection[:,None]*axis,axis=1).max()+1e-6
                sphere = np.linalg.norm(vertices-center,axis=1).max()+1e-6
                u=b-a
                t=np.clip((vertices-a)@u/max(u@u,1e-30),0,1)
                if np.max(np.linalg.norm(vertices-(a+t[:,None]*u),axis=1)-radius)>1e-9:
                    raise ValueError("Collision capsule does not enclose mesh vertices")
            elif typ == mj.mjtGeom.mjGEOM_CYLINDER:
                r,h=model.geom_size[g,:2]
                center=np.zeros(3); half=np.array([r,r,h])+1e-6
                a=np.array([0.,0.,-h]); b=-a; radius=r+1e-6; sphere=np.hypot(r,h)+1e-6
            else:
                half=model.geom_size[g]+1e-6; center=np.zeros(3)
                axis=int(np.argmax(half)); a=np.zeros(3); a[axis]=-half[axis]; b=-a
                radius=np.linalg.norm(np.delete(half,axis))+1e-6; sphere=np.linalg.norm(half)
            for array,value in zip(arrays,(center,half,a,b,radius,sphere)):
                array.append(value)
        self.geoms=jnp.asarray(selected)
        self.center,self.half,self.a,self.b,self.radius,self.sphere=map(jnp.asarray,arrays)
        self.left=jnp.asarray([l for l in arm_sides["left"] for r in arm_sides["right"]])
        self.right=jnp.asarray([r for l in arm_sides["left"] for r in arm_sides["right"]])
        self.wrist=jnp.asarray([i for side in ("right","left") for i in arm_sides[side]
                                if (mj.mj_id2name(model,mj.mjtObj.mjOBJ_BODY,int(model.geom_bodyid[selected[i]])) or "") in (side+"07",side+"_racket")])
        self.wrist_sign=jnp.asarray([-1. if (mj.mj_id2name(model,mj.mjtObj.mjOBJ_BODY,int(model.geom_bodyid[selected[int(i)]])) or "").startswith("right") else 1. for i in np.asarray(self.wrist)])
        self.ball_guard_indices=jnp.asarray([i for i,g in enumerate(selected) if g not in (*ids["rackets"],*ids["wood"])])
        # Consecutive two-link motor/housing assemblies intentionally overlap.
        # Beyond those assemblies, guard same-arm and arm/torso contact too.
        labels=[mj.mj_id2name(model,mj.mjtObj.mjOBJ_BODY,int(model.geom_bodyid[g])) or "" for g in selected]
        self_pairs=[]
        def arm_link(name):
            for side in ("right","left"):
                if name.startswith(side):
                    return side,(8 if name==side+"_racket" else int(name[-2:]))
            return None,0
        for i,name in enumerate(labels):
            side,link=arm_link(name)
            if side is None:continue
            for j,other in enumerate(labels):
                other_side,other_link=arm_link(other)
                if side==other_side and i>j and abs(link-other_link)>=3:
                    self_pairs.append((i,j))
                elif other_side is None and link>=3:
                    self_pairs.append((i,j))
        self.self_left=jnp.asarray([a for a,b in self_pairs],dtype=jnp.int32)
        self.self_right=jnp.asarray([b for a,b in self_pairs],dtype=jnp.int32)
        if self.cfg.get('startup_orientation_limit_deg',0.) > 0:
            prepared=mj.MjData(model)
            right=np.deg2rad(settings['task']['right_prepare_degrees'])
            prepared.qpos[ids['q']]=np.r_[right,right*np.asarray(settings['task']['mirror_joint_signs'])]
            mj.mj_forward(model,prepared)
            self.prepare_rotations=jnp.asarray(prepared.site_xmat[ids['sites']].reshape(2,3,3))
            startup=settings['task'].get('startup_right_prepare_degrees',[])
            if startup:
                prepared.qpos[np.asarray(ids['q'])[:7]]=np.deg2rad(startup)
                mj.mj_forward(model,prepared)
                self.startup_prepare_rotations=jnp.asarray(prepared.site_xmat[ids['sites']].reshape(2,3,3))
            else:
                self.startup_prepare_rotations=self.prepare_rotations

    def world(self,data):
        R,p=data.geom_xmat[self.geoms],data.geom_xpos[self.geoms]
        rotate=lambda x:jnp.einsum("gij,gj->gi",R,x)
        center=p+rotate(self.center)
        span=jnp.einsum("gi,gi->g",jnp.abs(R[:,0,:]),self.half)
        return center,p+rotate(self.a),p+rotate(self.b),center[:,0]-span,center[:,0]+span

    def distances(self,data):
        return self.pair_distances(data,self.left,self.right)

    def _pair_distances(self,data,world,l,r):
        c,a,b,_,_=world
        capsule=segment_distance(a[l],b[l],a[r],b[r])-self.radius[l]-self.radius[r]
        sphere=jnp.linalg.norm(c[l]-c[r],axis=-1)-self.sphere[l]-self.sphere[r]
        R=data.geom_xmat[self.geoms]
        span=jnp.einsum("gij,gj->gi",jnp.abs(R),self.half)
        gap=jnp.abs(c[l]-c[r])-span[l]-span[r]
        aabb=jnp.linalg.norm(jnp.maximum(gap,0),axis=-1)+jnp.minimum(jnp.max(gap,axis=-1),0)
        return jnp.maximum(jnp.maximum(capsule,sphere),aabb)

    def pair_distances(self,data,l,r):
        return self._pair_distances(data,self.world(data),l,r)

    def workspace_margins(self,data,world=None):
        _,_,_,lo,hi=self.world(data) if world is None else world
        w=self.wrist
        middle=jnp.where(self.wrist_sign>0,lo[w],-hi[w])-self.cfg["midline_margin_m"]
        sites=data.site_xpos[self.ids["sites"]]
        zmin=sites[:,2]-self.cfg["workspace_z_min_m"]
        zmax=self.cfg["workspace_z_max_m"]-sites[:,2]
        xy=self.cfg["workspace_xy_radius_m"]-jnp.linalg.norm(sites[:,:2]-self.nominal[:,:2],axis=-1)
        return middle,zmin,zmax,xy

    def valid(self,data,buffer):
        world=self.world(data)
        middle,zmin,zmax,xy=self.workspace_margins(data,world)
        return (jnp.all(self._pair_distances(data,world,self.left,self.right)>=buffer)
                &jnp.all(self._pair_distances(data,world,self.self_left,self.self_right)>=0)
                &jnp.all(middle>=0.)&jnp.all(xy>=0.)&jnp.all(zmin>=0.)&jnp.all(zmax>=0.))

    def startup_height_valid(self,data,*,lower=None):
        """Check actual paddle heights separately from reference projection."""
        if not self.cfg.get('startup_height_termination_enabled',False):
            return jnp.asarray(True)
        heights=data.site_xpos[self.ids['sites'],2]
        minimum=self.cfg['startup_reference_z_min_m'] if lower is None else lower
        return (jnp.all(heights>=minimum)
                &jnp.all(heights<=self.cfg['startup_reference_z_max_m']))

    def ball_forbidden(self,data,ball,radius):
        c,a,b,_,_=self.world(data)
        # Intersection of enclosing capsule and sphere remains an enclosure.
        capsule=segment_distance(a,b,jnp.broadcast_to(ball,a.shape),jnp.broadcast_to(ball,a.shape))-self.radius-radius
        sphere=jnp.linalg.norm(c-ball,axis=-1)-self.sphere-radius
        # V321's wood is noncolliding. The calibrated compliant rubber pair can
        # penetrate its visual wood by millimetres during a perfectly legal hit.
        # The local box encloses the same geometry. Intersect its sphere
        # clearance too: long thin boxes otherwise grow a large false capsule.
        R=data.geom_xmat[self.geoms]
        local=jnp.einsum("gji,gj->gi",R,ball-c)
        gap=jnp.abs(local)-self.half
        box=jnp.linalg.norm(jnp.maximum(gap,0.),axis=-1)+jnp.minimum(jnp.max(gap,axis=-1),0.)-radius
        return jnp.any(jnp.maximum(jnp.maximum(capsule,sphere),box)[self.ball_guard_indices]<0)


def project_joint_command(model,data,guard,qref,rmp,delay_ring,action,vmax,qmin,qmax,dt,*,startup=False,startup_z_min_m=None,startup_orientation_reference=None):
    """One scale for both arms; no independent corrections that close the gap."""
    ids,cfg=guard.ids,guard.cfg
    measured=data.qpos[ids["q"]].reshape(2,7)
    velocity=data.qvel[ids["dq"]].reshape(2,7)
    def pose(q):
        return mjx.kinematics(model,data.replace(qpos=data.qpos.at[ids["q"]].set(q.ravel())))
    data_world=guard.world(data)
    distances=guard._pair_distances(data,data_world,guard.left,guard.right)
    future=pose(measured+velocity*cfg["clearance_stopping_s"])
    closing=jnp.maximum((distances-guard.distances(future))/cfg["clearance_stopping_s"],0)
    # Include unresolved references, accepted target, moving average and queued output.
    # Per-joint delays differ. Reconstruct every queued application time rather
    # than looking only at the ring endpoints, which can miss an interior peak.
    delay=jnp.asarray(cfg["rmp_output_delay_ticks"])
    offsets=jnp.arange(delay_ring.shape[0])[:,None]
    queued_targets=delay_ring[(offsets-delay[None,:])%delay_ring.shape[0],:,jnp.arange(7)[None,:]]
    queued_targets=jnp.transpose(queued_targets,(0,2,1))
    reference_pose=pose(qref)
    reference_world=guard.world(reference_pose)
    ref_distances=guard._pair_distances(reference_pose,reference_world,guard.left,guard.right)
    ws_margin=cfg.get("workspace_projection_margin_m",0.)
    ws_lookahead=cfg.get("workspace_projection_lookahead_s",0.)
    ws_guard=ws_margin>0 or ws_lookahead>0
    pending=jnp.concatenate([jnp.stack([rmp.accepted_target,rmp.command_q,rmp.q,
                            jnp.mean(rmp.output_q_buffer,axis=-2)]),queued_targets],axis=0)
    queued=jax.vmap(lambda q:guard.distances(pose(q)))(pending)
    if ws_guard:
        cur_margins=guard.workspace_margins(data,data_world)
        ref_margins=guard.workspace_margins(reference_pose,reference_world)
        if ws_lookahead>0:
            fut_ws_pose=pose(measured+velocity*ws_lookahead)
            fut_margins=guard.workspace_margins(fut_ws_pose)
        else:
            fut_margins=cur_margins
        # Reserve an inward braking margin on reference targets without
        # penalizing normal RMP tracking lag away from the boundary.
        ws_required=tuple(
            jnp.maximum(0.,jnp.minimum(ws_margin+jnp.maximum(cur-fut,0.),ref))
            for cur,ref,fut in zip(cur_margins,ref_margins,fut_margins))
    else:
        ws_required=None
    pending_min=jnp.minimum(ref_distances,jnp.min(queued,axis=0))
    pending_closure=jnp.maximum(distances-pending_min,0)
    buffer=cfg["clearance_failure_m"]+cfg["clearance_margin_m"]+jnp.maximum(
        cfg["clearance_min_buffer_m"],jnp.maximum(cfg["clearance_stopping_s"]*closing,pending_closure))
    horizon=cfg["reference_error_horizon_s"]*vmax
    proposed=jnp.clip(qref+dt*action.reshape(2,7)*vmax,jnp.maximum(qmin,measured-horizon),jnp.minimum(qmax,measured+horizon))
    delta=proposed-qref
    orientation_limit=cfg.get('startup_orientation_limit_deg',0.)
    if orientation_limit > 0:
        reference_rotations=guard.prepare_rotations if startup_orientation_reference is None else startup_orientation_reference
        limit=jnp.deg2rad(orientation_limit-cfg.get('startup_orientation_margin_deg',.1))
        def angles(d):
            return relative_roll_pitch(reference_rotations,d.site_xmat[ids['sites']])
        reference_angles=angles(reference_pose)
        def constrain(change):
            axes=reference_pose.xaxis[ids['joints']].reshape(2,7,3)
            local_axes=jnp.einsum('aji,akj->aki',reference_rotations,axes)
            relative=jnp.einsum('aji,ajk->aik',reference_rotations,reference_pose.site_xmat[ids['sites']])
            row_derivative=local_axes[:,:,0:1]*relative[:,None,1,:]-local_axes[:,:,1:2]*relative[:,None,0,:]
            roll=(relative[:,None,2,2]*row_derivative[:,:,1]-relative[:,None,2,1]*row_derivative[:,:,2]) / jnp.maximum(relative[:,None,2,1]**2+relative[:,None,2,2]**2,1e-8)
            pitch=-row_derivative[:,:,0]/jnp.sqrt(jnp.maximum(1-relative[:,None,2,0]**2,1e-8))
            rows=jnp.stack((roll,pitch),axis=-1)
            rows=jnp.swapaxes(rows,1,2)
            anchors=reference_pose.xanchor[ids['joints']].reshape(2,7,3)
            lever=reference_pose.site_xpos[ids['sites'],None,:]-anchors
            linear=jnp.swapaxes(jnp.cross(axes,lever),1,2)
            transpose=jnp.swapaxes(linear,1,2)
            nullspace=jnp.eye(7)-transpose@jnp.linalg.solve(linear@transpose+1e-8*jnp.eye(3),linear)
            gain=jnp.minimum(cfg.get('startup_orientation_cbf_gain_s',20.)*dt,1.)
            # Keep a small inward reserve below the unchanged nonlinear FK
            # acceptance bound. At that bound, float32 FK curvature/roundoff
            # otherwise rejects feasible vertical strokes and repeatedly
            # backtracks them toward zero. This tightens the linear set;
            # it does not relax the orientation or collision boundaries.
            linear_limit=limit-jnp.minimum(jnp.asarray(1e-4,dtype=qref.dtype),.01*limit)
            lower=gain*(-linear_limit-reference_angles)
            upper=gain*(linear_limit-reference_angles)
            # Project the requested velocity into the pose tangent constraints.
            # Scaling the entire request alone would stall vertical strokes at
            # an angular boundary. Geometry still uses one common backtrack.
            def sweep(_,value):
                for axis in range(2):
                    row=rows[:,axis,:]
                    amount=jnp.sum(row*value,axis=-1)
                    excess=amount-jnp.clip(amount,lower[:,axis],upper[:,axis])
                    # Change orientation within the translational null space:
                    # leveling a paddle must not inject a sideways stroke.
                    direction=jnp.einsum('aij,aj->ai',nullspace,row)
                    value=value-direction*(excess/jnp.maximum(jnp.sum(row*direction,axis=-1),1e-8))[:,None]
                return value
            change=jax.lax.fori_loop(0,cfg.get('startup_orientation_projection_sweeps',24),sweep,change)
            target=jnp.clip(qref+change,jnp.maximum(jnp.maximum(qmin,measured-horizon),qref-dt*vmax),
                            jnp.minimum(jnp.minimum(qmax,measured+horizon),qref+dt*vmax))
            return target-qref
        delta=jax.lax.cond(jnp.asarray(startup),constrain,lambda change:change,delta)
    startup_z=cfg.get('startup_reference_z_max_m',0.)
    startup_z_min=cfg.get('startup_reference_z_min_m',0.)
    if startup_z>0 or startup_z_min>0:
        height_margin=cfg.get('startup_reference_z_margin_m',.0005)
        height_limit=startup_z-height_margin if startup_z>0 else jnp.inf
        height_lower=startup_z_min+height_margin if startup_z_min>0 else -jnp.inf
        if startup_z_min_m is not None:
            height_lower=jnp.where(startup_z_min_m>0,startup_z_min_m+height_margin,-jnp.inf)
        height_origin=reference_pose.site_xpos[ids['sites'],2]
        def constrain_height(change):
            axes=reference_pose.xaxis[ids['joints']].reshape(2,7,3)
            anchors=reference_pose.xanchor[ids['joints']].reshape(2,7,3)
            lever=reference_pose.site_xpos[ids['sites'],None,:]-anchors
            linear=jnp.swapaxes(jnp.cross(axes,lever),1,2)
            angular=jnp.swapaxes(axes,1,2)
            # Remove only the out-of-range Z component. Preserve the requested XY
            # and angular motion rather than scaling every joint to a standstill.
            preserve=jnp.concatenate((linear[:,:2,:],angular),axis=1)
            transpose=jnp.swapaxes(preserve,1,2)
            nullspace=jnp.eye(7)-transpose@jnp.linalg.solve(
                preserve@transpose+1e-8*jnp.eye(5),preserve)
            row=linear[:,2,:]
            direction=jnp.einsum('aij,aj->ai',nullspace,row)
            gain=jnp.minimum(cfg.get('startup_orientation_cbf_gain_s',20.)*dt,1.)
            upper=gain*(height_limit-height_origin)
            lower=gain*(height_lower-height_origin)
            amount=jnp.sum(row*change,axis=-1)
            excess=amount-jnp.clip(amount,lower,upper)
            change=change-direction*(excess/jnp.maximum(jnp.sum(row*direction,axis=-1),1e-8))[:,None]
            target=jnp.clip(qref+change,jnp.maximum(jnp.maximum(qmin,measured-horizon),qref-dt*vmax),
                            jnp.minimum(jnp.minimum(qmax,measured+horizon),qref+dt*vmax))
            return target-qref
        delta=jax.lax.cond(jnp.asarray(startup),constrain_height,lambda change:change,delta)
    # If risk expands around an already-close reference, permit outward recovery
    # without demanding an impossible one-step jump to the whole buffer.
    required=jnp.maximum(cfg["clearance_failure_m"],jnp.minimum(buffer,ref_distances))
    max_attempts=cfg["projection_backtracks"]+1
    def backtrack_cond(carry):
        attempt,_,found=carry
        return (attempt<max_attempts)&~found
    def backtrack_body(carry):
        attempt,scale,_=carry
        candidate=pose(qref+scale*delta)
        cand_world=guard.world(candidate)
        cand_margins=guard.workspace_margins(candidate,cand_world)
        good=(jnp.all(guard._pair_distances(candidate,cand_world,guard.left,guard.right)>=required)
              &jnp.all(guard._pair_distances(candidate,cand_world,guard.self_left,guard.self_right)>=0)
              &jnp.all(cand_margins[0]>=0.)&jnp.all(cand_margins[3]>=0.)
              &jnp.all(cand_margins[1]>=0.)&jnp.all(cand_margins[2]>=0.))
        if ws_guard:
            for cm,rm in zip(cand_margins,ws_required):
                good=good&jnp.all(cm>=rm-2e-7)
        if orientation_limit > 0:
            # Exact FK catches curvature ignored by the differential projection.
            # A pre-existing deviation may recover, but must not grow.
            recovery=jnp.minimum(cfg.get('startup_orientation_cbf_gain_s',20.)*dt*.5,1.)
            bound=limit+jnp.maximum(jnp.abs(reference_angles)-limit,0.)*(1-recovery)
            angular_safe=jnp.all(jnp.abs(angles(candidate))<=bound+2e-7)
            good=good&(~jnp.asarray(startup)|angular_safe)
        if startup_z>0 or startup_z_min>0:
            recovery=jnp.minimum(cfg.get('startup_orientation_cbf_gain_s',20.)*dt*.5,1.)
            bound=height_limit+jnp.maximum(height_origin-height_limit,0.)*(1-recovery)
            lower_bound=height_lower-jnp.maximum(height_lower-height_origin,0.)*(1-recovery)
            candidate_height=candidate.site_xpos[ids['sites'],2]
            height_safe=jnp.all(candidate_height<=bound+2e-7)&jnp.all(candidate_height>=lower_bound-2e-7)
            good=good&(~jnp.asarray(startup)|height_safe)
        return attempt+1,jnp.where(good,scale,scale*.5),good
    _,scale,found=jax.lax.while_loop(backtrack_cond,backtrack_body,(jnp.asarray(0),jnp.asarray(1.),jnp.asarray(False)))
    scale=jnp.where(found,scale,0.)
    target=qref+scale*delta
    executed=(target-qref)/(dt*vmax)
    near=jnp.max(jnp.clip((buffer-distances)/(buffer-cfg["clearance_failure_m"]),0,1)**2)
    self_gap=jnp.min(guard._pair_distances(data,data_world,guard.self_left,guard.self_right))
    return target,executed.ravel(),near,jnp.min(distances),self_gap
