"""Simulation-only witnesses and measured-depth narrow phase for empty forearms.
This module has no execution or sensor API. Its inputs are already observed.
"""
from copy import copy, deepcopy
import hashlib

import numpy as np

if __package__=='rsi3_harness':
    from rsi_demo1222 import palm_geometry as kernel
else:
    from . import palm_geometry as kernel
from .contact import contact_intent, inspect_contact, cad_mesh
from .visibility import exposure_objects, inspect_visibility
from .forearm_witness import prove

VERSION='rsi3-diagnostics/1'


class ExposureShells:
    """Read-only, lazily indexed visual meshes, captured at the exposure FK only."""

    def __init__(self,ws):
        self.frame=ws.frame
        self.model=ws.ik.m
        d=ws.ik.scratch
        self.transforms=[]
        for body,pos,rot,box,mesh in ws.shells:
            matrix=d.xmat[body].reshape(3,3)
            self.transforms.append((int(body),matrix@rot,d.xpos[body]+matrix@pos,box.copy(),mesh))
        self.cache={}
        self.surfaces={}

    def witness(self,frame,pixel,origin,ray,depth,near,far):
        if frame!=self.frame or depth<=0:
            return None
        token=(frame,tuple(pixel),tuple(origin),tuple(ray),float(depth),float(near),float(far))
        if token in self.cache:
            return deepcopy(self.cache[token])
        m=self.model
        end=origin+(max(far,depth)+kernel._SHELL_TOL/np.linalg.norm(ray))*ray
        low,high=np.minimum(origin,end),np.maximum(origin,end)
        candidates={}
        for k,(body,rotation,t,box,mesh) in enumerate(self.transforms):
            center=t+rotation@box[:3]
            extent=abs(rotation)@box[3:]
            if (center+extent<low).any() or (center-extent>high).any():
                continue
            if k not in self.surfaces:
                v,f=m.mesh_vertadr[mesh],m.mesh_faceadr[mesh]
                points=m.mesh_vert[v:v+m.mesh_vertnum[mesh]]@rotation.T+t
                rows=slice(f,f+m.mesh_facenum[mesh])
                self.surfaces[k]=(points,m.mesh_face[rows],m.mesh_facenormal[rows],points.min(0),points.max(0))
            candidates[k]=self.surfaces[k]
        matches=sorted(kernel._shell_hits(candidates,origin,ray,depth,near))
        reply=dict(source='visual_mesh_at_exposure_fk',count=len(matches),correspondence_confirmed=False,
                   test_tolerance_m=kernel._SHELL_TOL)
        # A farther intersection does not corroborate the actual depth reading.
        # It only locates where this ray would meet the measured CAD silhouette.
        full=matches or sorted(kernel._shell_hits(candidates,origin,ray,far,near))
        if full:
            z,key,face,sign=full[0]
            body=self.transforms[key][0]
            reply.update(nearest_link=m.body(body).name.rsplit('/',1)[-1],triangle=int(face),
                         farther_than_return=bool(z>depth),within_original_window=bool(matches),
                         optical_z_m=float(z),front_face=bool(sign<0),
                         return_minus_surface_mm=float(1000*(depth-z)*np.linalg.norm(ray)))
        if len(self.cache)<512:
            self.cache[token]=deepcopy(reply)
        return reply


def names_for(ws,side):
    m=ws.ik.m
    indices=ws.groups[side,'hand']
    return [m.body(int(m.geom_bodyid[ws.geom_ids[i]])).name.split('/')[-1] for i in indices]


def geometry_for(host,ws,reg,candidate):
    """A mesh can be associated only via the signed candidate CAD digest."""
    request=getattr(host,'diagnostic_intents',{}).get(candidate['id'],{})
    intent=contact_intent(candidate,reg,request.get('role'),request.get('required'))
    mesh=None
    # Explicit registration lookup. No object/scene pose is loaded from a mesh.
    for path in sorted((host.base/'vision').glob('*.obj')):
        if path.is_symlink() or not path.is_file():
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest()==intent['object_mesh_sha256']:
            mesh=cad_mesh(path,intent['object_mesh_sha256'])
            break
    region=intent['region']
    shape={k:reg[k] for k in ('frame_id','instance_id','observation_id','object_id')}
    shape.update(kernel=kernel,region=region,bounds=reg['profile']['bounds'],
                 region_bounds=(reg.get('regions',{}).get(region) or {}).get('bounds_object_m'),mesh=mesh)
    return intent,shape


class _GapWitness:
    """Forward exactly one coverage query. Save the raw gap before tick renumbering."""
    def __init__(self,original):
        self.original=original
        self.gap_row=None
        self.pad=None
        self.anchor=None

    def gap(self,boxes,pad,*,measured=None):
        result=self.original.gap(boxes,pad,measured=measured)
        self.anchor=measured
        self.pad=pad
        self.gap_row=deepcopy(result)
        return result


class Workspace(kernel.Workspace):
    active_review=None

    def sample(self,d,*,whole=False):
        result=super().sample(d,whole=whole)
        review=self.active_review
        if review is not None and not whole and review['initial'] is None:
            review['initial']={s:result[self.groups[s,'hand']] for s in ('left','right')}
        return result

    def capture(self,p,q,names):
        super().capture(p,q,names)
        self.exposure_shells=ExposureShells(self)
        self.registered_native=(self.visibility.depth>0) if not self.visibility.error else None
        self.bound_masks=None

    def frame_data(self,p,target):
        if self.bound_masks is None:
            self.bound_masks=exposure_objects(p.image.parent,self,p.registrations)
        return dict(frame_id=self.frame,coverage=self.visibility,target=target,
                    stale=self.frame!=p.frame or p.latest.get('stale') is not False,
                    calibration=p.latest.get('calibration'),objects=self.bound_masks,
                    registered_native=self.registered_native,shell_query=self.exposure_shells.witness)

    def assess(self,p,rows,parts,bindings,assessment):
        if self.active_review is not None:
            raise RuntimeError('nested preflight')
        knots=[note[-1].pop('_arm_knots',None) for note in parts]
        free=not getattr(p,'executed',None) and getattr(p,'holder',None) is None
        for s in ('left','right'):
            hand=p.host.hands[s]
            command=np.asarray(hand.profile.vector(parts[0][1][s]))
            encoder=self.start[hand.qadr[hand.active_rows]]
            if not (np.isfinite(command-encoder).all() and np.max(abs(command))<=.15 and
                    np.max(abs(command-encoder))<=.085):
                free=False
        data=dict(host=p,state_version=hashlib.sha256(np.asarray(self.start,dtype='<f8').tobytes()).hexdigest(),
                  free=free,
                  knots=knots,
                  rows=rows,bindings=bindings,evidence=[],initial=None)
        self.active_review=data
        try:
            super().assess(p,rows,parts,bindings,assessment)
            assessment['environment']['inspection']=data['evidence']
        finally:
            self.active_review=None

    def check(self,report,segment,side,link,boxes,objects,**options):
        ctx=self.active_review
        if (ctx is not None and link=='forearm' and ctx.get('free') and segment==1 and len(ctx['rows'])==1
                and not report.get('stale') and report.get('frame_id')==self.frame and self.frame
                and ctx['host'].latest.get('calibration')=='current' and not any(ctx['bindings'])
                and ctx['knots'][0] is not None and options.get('origin') is True and
                not any(set(ctx['rows'][0].get(s,{}))-{'use_measured','express','delta_m','rotvec'}
                        for s in ('left','right'))):
            # Preserve original broad-phase evidence. Evaluate all measured
            # returns with the same knots, before the ordinary feasibility
            # decision. The certificate cannot erase a registered-object hit.
            broad=dict(report,hits=[],first_depth=[])
            super().check(broad,segment,side,link,boxes,objects,**options)
            depth=[r for r in broad['hits'] if r['obstacle']=='depth']
            cert=dict(separated=False,motion_authorized=False)
            if depth:
                try:
                    states=np.vstack([self.start,*ctx['knots'][0]])
                    cert=prove(self,kernel,side,boxes,states,options['pivot_margin'])
                except (KeyError,ValueError,TypeError,IndexError,ArithmeticError,np.linalg.LinAlgError) as err:
                    cert['failure']=type(err).__name__
                ctx['evidence'].append(dict(version='forearm-depth/1',stage='forearm',side=side,
                            segment=segment,original=depth,witness=broad['first_depth'],certificate=cert,
                            motion_authorized=False))
            report['hits'].extend(v for v in broad['hits']
                                  if v['obstacle']!='depth' or cert['separated'] is not True)
            if broad['first_depth']:
                report.setdefault('first_depth',[]).extend(broad['first_depth'])
            return
        if ctx is None or link!='hand':
            return super().check(report,segment,side,link,boxes,objects,**options)
        # Shadow shares the exact original mesh cache and no decision state.
        # The gap object and all clearance verdicts returned by the kernel
        # reach the original code unchanged, including the displayed ticks.
        observer=_GapWitness(self.visibility) if self.visibility is not None else None
        shadow=copy(self)
        shadow.visibility=observer
        previous=len(report['hits'])
        kernel.Workspace.check(shadow,report,segment,side,link,boxes,objects,**options)
        original_hits=report['hits'][previous:]
        if report.get('stale') or self.frame is None:
            return
        try:
            self._record(ctx,segment,side,boxes,objects,options,observer,original_hits)
        except (KeyError,ValueError,TypeError,OSError,IndexError,np.linalg.LinAlgError) as exc:
            # Diagnostic uncertainty must never change the raw feasibility flag.
            ctx['evidence'].append(dict(stage='unavailable',segment=segment,side=side,
                reason=type(exc).__name__,missing=['bound_geometry'],motion_authorized=False))

    def _record(self,ctx,segment,side,boxes,objects,options,observer,hits):
        host=ctx['host']
        spec=ctx['rows'][segment-1].get(side) or {}
        bound=ctx['bindings'][segment-1].get(side,{})
        key=bound.get('object_id')
        cid=bound.get('candidate',spec.get('candidate'))
        names=names_for(self,side)
        origin=options.get('origin') is True
        base=dict(frame_id=self.frame,state_version=ctx['state_version'],side=side,link='hand',
                  segment=segment,origin=origin,names=names)
        if observer is not None and observer.gap_row:
            frame=self.frame_data(host,key)
            snapshot=dict(frame_id=self.frame,state_version=ctx['state_version'],hands=ctx['initial'])
            ctx['evidence'].append(inspect_visibility(frame,snapshot,dict(base,boxes=boxes,
                      margin=observer.pad,original_gap=observer.gap_row)))
        if not cid or key not in objects or key==options.get('payload'):
            return
        raw=host.grasps[cid]
        reg=objects[key]
        intent,shape=geometry_for(host,self,reg,raw)
        rot=self._collision_pose(reg)
        local=(boxes-rot[:3,3])@rot[:3,:3]
        margin=kernel._arc_margin(boxes)
        if options.get('pivot_margin') is not None:
            margin=np.maximum(margin,options['pivot_margin'])
        sweep=dict(base,boxes=local,margin=margin,phase=spec.get('stage','grasp'),
             terminal=options.get('contact')==key,geometry_version='preview_link_vertices/1',
             candidate_id=cid,hand_profile=host.solver.hands[side].spec['profile_sha256'],
             surfaces={s:'pad' for s in names if s.endswith('_touch_link')})
        detail=inspect_contact(intent,shape,sweep)
        prior=next((v for v in hits if v['obstacle']==key),None)
        hit=detail['original_first_hit']
        if bool(hit)!=bool(prior) or (hit and hit['display_tick']!=prior['tick']):
            raise ValueError('part witness disagrees with original')
        detail['source']='actual_preflight_samples'
        ctx['evidence'].append(detail)


def reference_sample(trace,index,side,desired,hand,ref,controls,band,arm,raw,submitted,blocked):
    """After native commit, report existing observations and per-arm saturation flags only."""
    rows=np.asarray(controls)
    limits=np.asarray(band)
    ids=np.asarray(arm,dtype=int)
    limited=np.all(rows<=limits[:,0],0)|np.all(rows>=limits[:,1],0)
    clipped=np.asarray(raw)[ids]!=np.asarray(submitted)[ids]
    # The trace includes the start FK at position zero, before any issued tick.
    return dict(control_tick=len(trace['samples'])-1,segment=int(trace['started']),tick=int(index),side=side,
                pre_fk_s=ref.get('pre_fk_s'),world_T_goal=np.asarray(desired).tolist(),
                world_T_fk=np.asarray(hand['fk']).tolist(),bias=deepcopy(ref.get('bias')),
                position_limit=ref.get('position_limit'),rotation_limit=ref.get('rotation_limit'),
                joint_limit_axes=ids[clipped].tolist(),effort_limit_axes=ids[limited].tolist(),
                arm_axes=ids.tolist(),reason=blocked.get('reason') if blocked else None)


def segment_evidence(samples,envelope,ticks,obstruction):
    """Report only boundaries attested by every committed tick. Never infer the stopped segment completed."""
    unknown=dict(completed_segments=None,confirmed_ticks=None,reconciled=False,
                 prefix_status='incomplete_tick_evidence')
    if type(ticks) is not int or ticks<1 or not samples or not envelope:
        return unknown
    ends=[]
    for n,row in enumerate(envelope,1):
        duration=row.get('duration_s')
        if type(duration) not in (int,float) or not 0.<duration<60:
            return unknown
        count=round(duration/.02)
        if abs(count*.02-duration)>1.e-7:
            return unknown
        ends.append(count+(ends[-1] if ends else 0))
    expected={}
    last=0
    for sample in samples:
        k=sample['control_tick']
        side=sample['side']
        if type(k) is not int or k<1 or k<last or k>last+1 or k>ends[-1] or side not in ('left','right'):
            return unknown
        last=k
        n=int(np.searchsorted(ends,k))+1
        local=k-(ends[n-2] if n>1 else 0)
        if ((k,side) in expected or sample['segment']!=n or sample['tick']!=local
                or sample.get('reason') and not (obstruction and k==ticks)):
            return unknown
        expected[k,side]=sample
    if last!=ticks:
        return unknown
    done=len(ends)
    if obstruction:
        row=expected.get((ticks,obstruction.get('side')))
        if not row or any(obstruction.get(k)!=row.get(k) for k in ('segment','tick','reason')):
            return unknown
        done=row['segment']-1
    elif ticks!=ends[-1]:
        return unknown
    return dict(completed_segments=done,confirmed_ticks=ticks,reconciled=True,
                prefix_status='stopped_after_submit' if obstruction else 'complete')
