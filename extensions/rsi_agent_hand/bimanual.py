"""Read-only simultaneous closure and support-loss tests on one observed object."""
from itertools import pairwise

import numpy as np

from . import PHASES,SIDES
from .catalog import active
from .common import canonical,digest,frame,interpolate,require,scalar
from .load import joint_envelope


def samples(h,c):
    rows=[(r["time_s"],frame(r),active(h.profile,r["joints_rad"]))
          for k in PHASES for r in c[k]]
    return rows


def aabb(h,steps,t):
    T,q=steps[-1][1:]
    if t<=steps[0][0]:
        T,q=steps[0][1:]
    else:
        for (t0,a,x),(t1,b,y) in pairwise(steps):
            if t<=t1:
                u=(t-t0)/(t1-t0)
                T,q=interpolate(a,b,u),x+(y-x)*u
                break
    h.fk(q)
    cloud=h.support(0)@T[:3,:3].T+T[:3,3]
    return cloud.min(0),cloud.max(0)


def supporting(parts,release):
    out=[]
    seen=set()
    for h,T,q,rows in parts:
        keep=[]
        for row in rows:
            key=(h.side,row["digit"])
            if key in release:seen.add(key)
            else:keep.append(row)
        if keep:out.append((h,T,q,keep))
    require(set(release)==seen,"unknown_release_digit")
    return out


def pair_preview(provider,scenes,plans,*,release=(),clearance_m=.006,loads=("gravity",)):
    """Check the requested pair. Never select a substitute or change the live binding.

    release lists (side,digit) tuples. Treat unresolved bounds as unknown. A
    positive estimate never authorizes automatic unloading without feedback.
    """
    require(set(scenes)==set(plans)==set(SIDES),"paired_sides")
    clearance=scalar(clearance_m,"clearance_m",.001,.2)
    first=scenes[SIDES[0]]
    parts=[]
    steps=[]
    def shared(s):
        return canonical(dict(binding={k:v for k,v in s.binding.items() if k!="side"},
            supports=s.support_planes,loads=s.loads,frame_time_s=s.frame_time_s))
    for side in SIDES:
        scene,c=scenes[side],plans[side]
        h=provider.hands[side]
        provider.verify(c,scene.binding)
        require(side==c["side"] and shared(first)==shared(scene) and
                digest(scene.evidence())==c["evidence"]["input_sha256"],
                "paired_observations_changed","stale_observation")
        row=c["grasp"][-1]
        parts.append((h,frame(row),active(h.profile,row["joints_rad"]),c["contacts"]))
        steps.append((h,samples(h,c)))
    intent=dict(loads=list(loads))
    from .intent import LOADS
    require(len(loads)>0 and set(loads)<=set(LOADS),"unknown_pair_load")
    combined=joint_envelope(first,parts,intent)
    single={p[0].side:joint_envelope(first,[p],intent) for p in parts}
    release={tuple(r) for r in release}
    rest=supporting(parts,release)
    if not release:remaining=combined
    elif rest:remaining=joint_envelope(first,rest,intent)
    else:remaining=dict(relative_capacity=0.,reason="no_remaining_contact")
    times={float(t) for h,rows in steps for t,*_ in rows}
    times.update(np.arange(0.,max(times),.02).tolist())
    margins=[]
    for t in sorted(times):
        (lo,hi),(a,b)=[aabb(h,rows,t) for h,rows in steps]
        gap=float(np.linalg.norm(np.maximum(0,np.maximum(lo-b,a-hi))))
        margins.append((gap,t))
    gap,t=min(margins)
    def status(result):
        capacity=result["relative_capacity"]
        if capacity is None:return "unknown"
        if capacity<1.:return "insufficient_estimate"
        if result.get("unknown"):return "nominal_only"
        return "sufficient_estimate"
    return dict(status="preview_only",physics_advanced=False,auto_release=False,
                selected={side:plans[side]["id"] for side in SIDES},
                hand_bounds=dict(method="sampled_collision_hull_AABB",min_distance_bound_m=gap,
                    worst_time_s=t,num_samples=len(times),clearance_m=clearance,
                    clearance_certified_at_samples=gap>=clearance),
                combined=combined,combined_status=status(combined),single=single,
                released=sorted([list(x) for x in release]),remaining=remaining,remaining_status=status(remaining),
                unverified=["actual_contact","body_reach","arm_sweep","support_after_open","dynamic_balance",
                            "motion_between_samples"])
