"""Single-frame, read-only approach to a registered B74 grasp.

No simulator or control state is written. A geometric proposal is never an
approval. The original IK, workspace, view and actuation checks are mandatory.
"""
from copy import copy
from time import monotonic

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from rsi_agent_hand.common import frame
if __package__=='rsi3_harness':
    # Byte-identical local implementation for offline, robot-only geometry.
    from rsi_demo1222 import palm_geometry as kernel
else:
    from . import palm_geometry as kernel
_SIGNS=kernel._SIGNS
_arc_margin=kernel._arc_margin
_path_margin=kernel._path_margin
first_hit=kernel.first_hit
from .entry_fit_rank import rank_entries, fingerprint, current
from .contact import inspect_contact, contact_intent

VERSION='registered_entry/2'


class Limit(TimeoutError):
    pass


class HandCloud:
    """Robot CAD for just the requested hand and a private FK workspace."""
    def __init__(self,source,workspace=None):
        self.hand=copy(source)
        h=self.hand
        m=h.model
        h.data=mj.MjData(m)
        ids=np.flatnonzero((m.geom_contype!=0)|(m.geom_conaffinity!=0))
        self.bodies=m.geom_bodyid[ids]
        g=m.geom_aabb[ids]
        rot=Rotation.from_quat(np.roll(m.geom_quat[ids],-1,axis=1)).as_matrix()
        self.local=(g[:,None,:3]+_SIGNS*g[:,None,3:])@rot.swapaxes(-1,-2)+m.geom_pos[ids,None,:]
        self.names=[m.body(int(i)).name.split('/')[-1] for i in self.bodies]
        self.geometry='standalone_candidate_only'
        if workspace is not None:
            # B74's isolated hand and the full G1 have different mesh AABBs.
            # Bind the preview's actual vertices to the matching link FK.
            indices=workspace.groups[source.side,'hand']
            robot=workspace.ik.m
            ordered=[robot.body(int(robot.geom_bodyid[workspace.geom_ids[i]])).name.split('/')[-1]
                     for i in indices]
            if len(set(self.names))!=len(self.names) or not set(ordered).issubset(self.names):
                raise ValueError('incompatible hand and full-arm CAD links')
            self.bodies=np.array([self.bodies[self.names.index(label)] for label in ordered])
            self.names=ordered
            self.local=np.array(workspace.vertices[workspace.links[indices]],copy=True)
            if self.local.shape!=(len(ordered),8,3) or not np.isfinite(self.local).all():
                raise ValueError('missing preview geometry')
            self.geometry='preview_link_vertices/1'

    def points(self,q):
        d=self.hand.fk(q)
        return self.local@d.xmat[self.bodies].reshape(-1,3,3).swapaxes(-2,-1)+d.xpos[self.bodies,None,:]

    def span(self,begin,end,t):
        return np.stack([self.points(begin+u*(end-begin) if u<=.5 else end+(1.-u)*(begin-end)) for u in t])

    def world(self,hand,source='encoder_rad'):
        pose=np.asarray(hand['fk'],float)
        return self.points(np.asarray(hand[source],float))@pose[:3,:3].T+pose[:3,3]


def gap_faces(boxes,limits):
    return np.concatenate((boxes.min(-2)-limits[1],limits[0]-boxes.max(-2)),axis=-1)


def poses(start,goal,t):
    spin=Rotation.from_matrix(goal[:3,:3]@start[:3,:3].T).as_rotvec()
    track=np.tile(np.eye(4),(len(t),1,1))
    track[:,:3,:3]=Rotation.from_rotvec(t[:,None]*spin).as_matrix()@start[:3,:3]
    track[:,:3,3]=start[:3,3]+t[:,None]*(goal[:3,3]-start[:3,3])
    return track


def boxes(hand,track):
    return hand@track[:,None,:3,:3].swapaxes(-2,-1)+track[:,None,None,:3,3]


def search(candidate,source,hand_now,reg,patch,shoulder,limits,deadline,*,hand,collision,seed):
    """Optimize six task-space variables only. Never tune a finger or the final grasp."""
    def clock():
        if monotonic()>deadline:
            raise Limit()

    T=np.asarray(reg['world_T_object'],float)
    bound=np.asarray(reg['profile']['bounds'],float)
    normal=np.asarray(patch['normal_object'])
    z0=float(patch['offset_m'])
    start=np.linalg.inv(T)@np.asarray(hand_now['fk'])
    goal=frame(candidate['squeeze'][-1])
    original=frame(candidate['pregrasp'][-1])
    shift=original[:3,3]-goal[:3,3]
    h=hand
    if h.geometry!='preview_link_vertices/1':
        raise ValueError('unbound preview geometry')
    local=np.linalg.inv(collision)@T
    opening=np.asarray(hand_now['command_rad'],float)
    pre=source.profile.vector(candidate['pregrasp'][-1]['joints_rad'])
    closed=source.profile.vector(candidate['squeeze'][-1]['joints_rad'])
    mount=np.linalg.inv(hand_now['fk'])@np.asarray(hand_now['wrist_fk'])
    upper,fore=limits
    def waypoint(v):
        e=goal.copy()
        e[:3,3]+=v[:3]
        e[:3,:3]=Rotation.from_rotvec(v[3:]).as_matrix()@goal[:3,:3]
        return e

    # Use a reverse opening for the terminal contact and a forward free
    # approach for the preceding segment. Each finger must leave its near
    # surface without travelling through the opposite side.
    t=np.linspace(0,1,27)
    u=np.linspace(0,1,19)
    end_cloud=h.span(closed,pre,t)
    open_cloud=h.span(opening,pre,u)
    end_faces=gap_faces(boxes(end_cloud[:1],(local@goal)[None]),bound)[0]
    face=end_faces.argmax(-1)
    fingers=np.arange(len(face))
    closing=end_faces.max(-1)<=0.
    def residual(v):
        clock()
        target=waypoint(v)
        track=poses(goal,target,t)
        final=boxes(end_cloud,track)
        faces=gap_faces(final@local[:3,:3].T+local[:3,3],bound)
        nearest=faces[:,fingers,face]
        gap=faces.max(-1)
        contact=np.clip((.002-nearest[:-1])/.002,0.,1.)*closing
        separation=np.minimum(np.diff(nearest,axis=0)-4.*_arc_margin(final)-.00005,0.)*contact
        competing=np.minimum(nearest-gap+.000001,0.)*closing*np.clip((.006-nearest)/.006,0.,1.)
        reentry=np.minimum(nearest[1:]-.00025,0.)*((nearest[:-1]>=.0003)&closing)
        other=np.minimum(gap-.00045,0.)*(~closing)
        last=np.minimum(nearest[-1]-.0025,0.)*closing
        wrist=T@track@mount
        arm=wrist[:,:3,3]-shoulder
        vertical=np.minimum((final@normal).min(axis=(1,2))-z0-.007,0.)
        reach=np.minimum(upper+fore-.0003-np.linalg.norm(arm,axis=1),0.)
        bend=np.minimum(.109-abs(np.linalg.norm(arm-fore*wrist[:,:3,0],axis=1)-upper),0.)
        approach=boxes(open_cloud,poses(start,target,u))
        free=np.minimum(gap_faces(approach@local[:3,:3].T+local[:3,3],bound).max(-1)-.002,0.)
        surface=np.minimum((approach@normal).min(axis=(1,2))-z0-.010,0.)
        return np.concatenate([separation.ravel(),reentry.ravel(),competing.ravel(),last,
                               other.ravel(),np.minimum(gap[-1]-.0018,0.),vertical,reach,bend,
                               .0006*np.r_[v[:3]-shift,.1*v[3:]],.12*free.ravel(),.20*surface,
                               [min(0.,np.linalg.norm(target[:3,3]-start[:3,3])-.10)]])

    def check(v):
        aim=waypoint(v)
        t=np.linspace(0,1,65)
        minimum=float('inf')
        for a,b,f0,f1,terminal in ((start,aim,opening,pre,False),(aim,goal,pre,closed,True)):
            clock()
            track=poses(a,b,t)
            cloud=boxes(h.span(f0,f1,t),track)
            margin=np.maximum(_arc_margin(cloud),_path_margin(t,track,{})(cloud))
            if first_hit(cloud@local[:3,:3].T+local[:3,3],bound,terminal=terminal,margin=margin) is not None:
                return None
            minimum=min(minimum,float((cloud@normal).min())-z0)
        if minimum<.003:
            return None
        world=T@aim
        return dict(xyz=world[:3,3].tolist(),xyzw=Rotation.from_matrix(world[:3,:3]).as_quat().tolist(),
                    joints_rad=pre.tolist(),table_gap_m=minimum,reference='candidate_pregrasp',
                    samples_per_segment=len(t))

    clock()
    guess=np.r_[seed[:3,3]-goal[:3,3],Rotation.from_matrix(seed[:3,:3]@goal[:3,:3].T).as_rotvec()]
    bounds=np.array([.145]*3+[1.15]*3)
    if not np.all(np.isfinite(guess)) or np.any(abs(guess)>bounds):
        return None
    opt=least_squares(residual,guess,max_nfev=14,bounds=(-bounds,bounds))
    return check(opt.x) if np.isfinite(opt.x).all() else None


def entry_seed(raw,direction,normal,extent):
    """A registered start, a tangent alternative, or a different wrist/opening approach."""
    seed=frame(raw['pregrasp'][-1]).copy()
    goal=frame(raw['squeeze'][-1])
    axis=seed[:3,3]-goal[:3,3]
    side=np.cross(normal,axis)
    if np.linalg.norm(side)<1.e-6:
        side=seed[:3,1]
    side=side/np.linalg.norm(side)
    radius=min(.04,max(.008,.35*extent))
    step=radius*(direction.get('rise',0.)*normal+direction.get('lateral',0.)*side)
    seed[:3,3]+=step
    seed[:3,:3]=Rotation.from_rotvec(direction.get('turn',0.)*side).as_matrix()@seed[:3,:3]
    return seed


def snapshot(hand,measured,other,source,ws,reg,shoulder,limits,patch,side):
    """One calculation scope. No cross-query mutable or approval cache."""
    prescribed=np.asarray(measured['command_rad'],float)
    hand_now=np.asarray(measured['fk'],float)
    transform=np.asarray(reg['world_T_object'],float)
    surface=np.asarray(patch['normal_object'],float) if patch else None
    if surface is not None and (surface.shape!=(3,) or not np.isfinite(surface).all()
            or abs(np.linalg.norm(surface)-1.)>.01 or not np.isfinite(float(patch['offset_m']))):
        raise ValueError('invalid measured support')
    return dict(measured=measured,cloud=hand,start=hand_now,initial=hand.world(measured),other=other,
                prescribed=prescribed,source=source,workspace=ws,reg=reg,side=side,
                pose=transform,collision=ws._collision_pose(reg),
                mounting=np.linalg.inv(hand_now)@measured['wrist_fk'],shoulder=shoulder,limits=limits,
                normal=surface,patch=patch,spans={})


def check_entry(context,raw,seed,intent,deadline,adjustment=None):
    """Cheap necessary conditions, separately accounting for the two path segments.
    Full-body IK, visibility, both moving arms, every obstacle and the wrist
    and terminal hand checks remain the original preview's responsibility.
    """
    h=context['cloud']
    reg=context['reg']
    source=context['source']
    pose=context['pose']
    collision=context['collision']
    ws=context['workspace']
    opening=source.profile.vector(raw['pregrasp'][-1]['joints_rad'])
    closed=source.profile.vector(raw['squeeze'][-1]['joints_rad'])
    uid=raw['id']
    start=context['start']
    pre=pose@seed
    end=pose@frame(raw['squeeze'][-1])
    samples=np.linspace(0.,1.,17)
    features=dict(view=[],registered=[],other_hand=[],contacts=[],minimum_support_m=None,
                  max_wrist_fraction=0.,wrist_turn_deg=0.,unknown=['moving_elbows','pelvis','whole_body_clearance'])
    other=context['other']
    gap_surface=[]
    reasons=[]
    endpoint=dict(candidate=uid,xyz=pre[:3,3].tolist(),
                  xyzw=Rotation.from_matrix(pre[:3,:3]).as_quat().tolist(),
                  joints_rad=opening.tolist(),reference='candidate_pregrasp')
    path_sha=fingerprint({k:endpoint[k] for k in ('candidate','xyz','xyzw','joints_rad')})
    if adjustment is not None:
        pre[:3,3]+=adjustment
        end[:3,3]+=adjustment
    for n,(begin,goal,u,v) in enumerate(((start,pre,context['prescribed'],opening),(pre,end,opening,closed)),1):
        if monotonic()>=deadline:
            raise Limit()
        track=poses(begin,goal,samples)
        key=(u.tobytes(),v.tobytes(),len(samples))
        if key not in context['spans']:
            context['spans'][key]=h.span(u,v,samples)
        world=boxes(context['spans'][key],track)
        pivot=_path_margin(samples,track,{})(world)
        if n==1:
            world=np.concatenate([context['initial'][None],world])
            pivot=np.pad(pivot,((1,0),(0,0)))
        pad=np.maximum(_arc_margin(world),pivot)
        relative=(world-collision[:3,3])@collision[:3,:3]
        wrist=track@context['mounting']
        fraction=np.linalg.norm(wrist[:,:3,3]-context['shoulder'],axis=1)/sum(context['limits'])
        features['max_wrist_fraction']=max(features['max_wrist_fraction'],float(fraction.max()))
        angle=float(np.degrees(Rotation.from_matrix(goal[:3,:3]@begin[:3,:3].T).magnitude()))
        features['wrist_turn_deg']=max(features['wrist_turn_deg'],angle)
        if context['normal'] is not None:
            plane=(world-pose[:3,3])@pose[:3,:3]
            gap_surface.append(float((plane@context['normal']).min()-context['patch']['offset_m']))
            if gap_surface[-1]<.003:
                reasons.append('support_clearance')
        lo,hi=kernel.sweep_bounds(world,pad)
        from .opposite import per_link
        overlap=per_link(kernel,lo,hi,other)
        if overlap.any():
            features['other_hand'].append(dict(segment=n,first_interval=int(np.argwhere(overlap)[0,0])))
            reasons.append('other_hand_envelope')
        gap=ws.visibility.gap(world,pad,measured=world[0] if n==1 else None)
        if gap:
            features['view'].append(dict(gap,segment=n))
            reasons.append('visibility_unverified')
        hit=first_hit(relative,reg['profile']['bounds'],margin=pad,terminal=n==2)
        if hit is not None:
            features['registered'].append(dict(segment=n,interval=hit[0],part=h.names[hit[1]],object_id=reg['object_id']))
            reasons.append('original_object_sweep')
        if n==2:
            shape={k:reg[k] for k in ('object_id','instance_id','frame_id','observation_id')}
            shape.update(kernel=kernel,bounds=reg['profile']['bounds'],region=raw['object_region'],
                         region_bounds=(reg.get('regions',{}).get(raw['object_region']) or {}).get('bounds_object_m'))
            detail=inspect_contact(intent,shape,dict(frame_id=reg['frame_id'],boxes=relative,margin=pad,
                        side=raw['side'],phase='squeeze',segment=n,names=h.names,
                        candidate_id=uid,hand_profile=source.spec['profile_sha256'],
                        terminal=True,geometry_version=h.geometry,
                        surfaces={s:'pad' for s in h.names if s.endswith('_touch_link')}))
            features['contacts']=[dict(part=p['part'],relation=p['relation'],first_interval=p['first_interval'])
                                   for p in detail['parts'] if p['first_interval'] is not None]
            if detail['first_unexpected'] is not None:
                reasons.append('check_contact_part')
    if gap_surface:
        features['minimum_support_m']=min(gap_surface)
        endpoint['table_gap_m']=features['minimum_support_m']
    if features['max_wrist_fraction']>1.:
        reasons.append('shoulder_shift')
    if monotonic()>deadline:
        raise Limit()
    cost=features['max_wrist_fraction']+features['wrist_turn_deg']/180.+float(
              np.linalg.norm(pre[:3,3]-start[:3,3]))+len(set(reasons))
    return dict(status='screened_out' if reasons else 'proposed',reasons=sorted(set(reasons)),
                proposal=None if reasons else endpoint,cost=cost,features=features,path_sha256=path_sha)


def guide_entry(host,answer,args):
    """One synchronous geometric screening during the original tool budget."""
    begin=monotonic()
    deadline=begin+1.6
    def finish(status,**kw):
        return dict(schema=VERSION,status=status,motion_authorized=False,
                    elapsed_s=monotonic()-begin,full_preview_required=True,**kw)
    side=args.get('side')
    key=args.get('object_id')
    if side not in ('left','right') or not key:
        return finish('unbound')
    other='left' if side=='right' else 'right'
    reg=host.registrations.get(key) or {}
    view=host.latest or {}
    current_id=host.frame
    request=args.get('contact_intent') or {}
    required_support=request.get('role')=='lift'
    patch=host.planes.get(key)
    scene=dict(frame_id=current_id,registration=reg,stale=view.get('stale'),invalidated=view.get('invalidated'),
               support_bound=bool(patch and patch.get('id')=='visible_surface_'+str(current_id)),
               geometry_version='preview_link_vertices/1')
    if (not current(scene) or view.get('frame_id')!=current_id or view.get('source')!='sam3_wapr_rgbd'
            or view.get('calibration')!='current' or reg.get('observation_id')!=args.get('observation_id')
            or host.workspace.frame!=current_id or host.workspace.visibility is None):
        return finish('unbound')
    if required_support and not scene['support_bound']:
        return finish('unregistered_support')
    if not any(c.get('feasible') is True for c in answer.get('candidates',[])):
        return finish('no_reachable_candidate')
    measured=host.sense()
    now=measured['hands'][side]
    ws=host.workspace
    source=host.solver.hands[side]
    hand=HandCloud(source,ws)
    inactive=HandCloud(host.solver.hands[other],ws).world(measured['hands'][other])
    span=host.walker.native.tracking.span
    i=('left','right').index(side)
    limits=float(span.upper_from_pitch[i]),float(span.fore[i])
    context=snapshot(hand,now,inactive,source,ws,reg,np.asarray(host.records()['shoulders'][side]).copy(),
                     limits,patch if scene['support_bound'] else None,side)
    return evaluate_candidates(scene,context,answer.get('candidates',[]),host.grasps,host.solver.verify,
                               request,measured,begin,deadline)


def evaluate_candidates(scene,context,candidates,registry,verify,request,measured,begin,deadline):
    """Bound entry into the solver. Offline evidence can use the same calculation."""
    reg=context['reg']
    source=context['source']
    hand=context['cloud']
    side=context['side']
    other='left' if side=='right' else 'right'
    now,limits=context['measured'],context['limits']
    required_support=request.get('role')=='lift'
    patch=context['patch']
    scene=dict(scene)
    scene['state_version']=fingerprint(dict(time=float(measured['time_s']),
                    hands={s:{k:np.asarray(h[k]).tolist() for k in ('fk','wrist_fk','command_rad','encoder_rad')}
                           for s,h in measured['hands'].items()}))
    normal=context['normal']
    extent=float(np.max(np.ptp(reg['profile']['bounds'],axis=0)))
    verified={}
    open_options=[]
    from .support_offset import registered_options
    pending=registered_options(registry,request,candidates,reg,patch,context['workspace'],reserve_fraction=0.6,source=source,hand=hand)
    delta_for={o['candidate']:np.asarray(o['delta_m']) for o in pending}
    def evaluate(c,variant,until):
        cid=c['id']
        raw=registry.get(cid)
        if not raw:
            return dict(status='unverified',reasons=['missing_candidate'])
        if cid not in verified:
            verify(raw,raw['binding'])
            verified[cid]=contact_intent(raw,reg,request.get('role'),request.get('required'))
        normal_axis=normal if normal is not None else frame(raw['pregrasp'][-1])[:3,2]
        start=entry_seed(raw,variant,normal_axis,extent)
        if variant.get('optimize'):
            from .compact_entry import choose as refit_opening
            offer=refit_opening(search,raw,reg,source,now,patch,context['shoulder'],limits,until,
                         hand,context['collision'],start,delta_for.get(cid,np.zeros(3)),context['workspace'])
            if offer is None:
                return dict(status='screened_out',reasons=['no_path_in_local_search'])
            world=np.eye(4)
            world[:3,3]=offer['xyz']
            world[:3,:3]=Rotation.from_quat(offer['xyzw']).as_matrix()
            start=np.linalg.inv(context['pose'])@world
        result=check_entry(context,raw,start,verified[cid],until,delta_for.get(cid))
        if variant.get('optimize'):
            from .open_path import propose
            candidate=propose(raw,side,reg,offer,result)
            if candidate is not None:open_options.append(candidate)
        return result
    directions=[dict(name='registered'),dict(name='elevated',rise=1.,lateral=.65),
                dict(name='tangent',rise=.5,lateral=-.85,turn=.16)]
    if normal is not None:
        directions.insert(1,dict(name='local_fit',rise=.65,lateral=-.9,turn=.15,optimize=True))
    rank=rank_entries(candidates,scene,
                     dict(side=side,evaluate=evaluate,directions=directions,requires_support=required_support,
                          digits=[z['digit'] for z in request.get('required',[]) if 'digit' in z]),
                     dict(deadline=deadline,max_evaluations=12,max_recommendations=3))
    rank.update(elapsed_s=monotonic()-begin,state_version=scene['state_version'],
                other_side=other,geometry_version=hand.geometry)
    from .fit_budget import completed
    rank['open_hypotheses']=completed(rank,open_options)
    rank['wrist_hypotheses']=pending
    if rank['suggestions']:
        rank.update(rank['suggestions'][0])
    return rank
