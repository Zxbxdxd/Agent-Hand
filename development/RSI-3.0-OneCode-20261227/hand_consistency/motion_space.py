"""Count newly occluded lens intervals at the *first* stage only.

Geometry diagnostic, not a preflight. The current pixel's range, the measured
opening and the outward motion are reported without treating gaps as free.
"""
import numpy as np
from . import columns,rays,shells
from .sensors import bind
from time import monotonic


def merged(intervals):
    out=[]
    for lo,hi in sorted(intervals):
        if not np.isfinite(lo+hi) or lo>hi:raise ValueError("invalid interval")
        if out and lo<=out[-1][1]:
            out[-1]=(out[-1][0],max(hi,out[-1][1]))
        else:
            out.append((lo,hi))
    return out


def run(root,allow,oven):
    from scipy.spatial.transform import Rotation
    screen,d,counts,provider,upper,fore,shoulders=bind(root,allow,oven)
    from rsi_oven2.visibility import exposure_objects
    t=monotonic()
    host=screen.p
    ws=host.workspace
    view=ws.visibility
    labels=exposure_objects(host.image.parent,ws,host.registrations)
    own,extra=rays.shell_support(screen,d)
    ws.ik.poses(screen.body())
    measured=ws.sample(ws.ik.scratch)[ws.groups["right","hand"]]
    raw=columns.opening_grid(view,measured)
    canonical={k:merged(x) for k,x in raw.items()}
    p=np.asarray(d["observation"]["robot"]["hands"]["right"]["fk"])
    probes=[]
    # Every vector is defined by this shutter and the optical frame.
    for n in [(-1.,0.,0.),(1.,0.,0.),(0.,1.,0.),(0.,-1.,0.),(0.,0.,1.),(0.,0.,-1.),
              (.66,.52,-1.),(-.66,-.52,-1.),(.66,-.52,-1.),(-.66,.52,-1.)]:
        axis=view.sensor[:3,:3]@np.asarray(n)
        axis/=np.linalg.norm(axis)
        for step,turn in ((.002,0.),(.005,0.),(.0,.04)):
            goal=(measured-p[:3,3])@Rotation.from_rotvec(axis*turn).as_matrix().T+p[:3,3]+axis*step
            by=own,extra,labels["cup"]["mask"]
            entry=dict(direction=n,step=step,turn=turn)
            for name,intervals in (("single",raw),("union",canonical)):
                data=columns.coverage(ws,"right",goal,intervals,by)
                entry[name]=data["totals"]
            probes.append(entry)
            if monotonic()-t>150:break
        if monotonic()-t>150:break
    return dict(frame=counts,comparison=probes,policy_changed=False,scope="single_pose_simulated_hypotheses",
                elapsed_s=monotonic()-t,motion_authorized=False,physics_steps=0)
