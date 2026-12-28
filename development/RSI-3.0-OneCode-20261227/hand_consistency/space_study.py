"""Evaluate foreground risk against sealed link sweeps, including the measured support spread."""
from time import monotonic
import numpy as np

from . import geometry_projection as projection
from .sealed_sweep import checked
from .clear_space import decline_on_error
from .support_offset import proposal


def run(root,allow,oven,*,accelerated=False):
    screen,d,counts,rec,arrays,request=checked(root,allow,oven)
    from rsi_oven2.palm_geometry import _box_axes,_arc_margin
    ws=screen.p.workspace
    view=ws.visibility
    item=screen.p.registrations["cup"]
    proposal_row=proposal(item,d["patch"],view.sensor[:3,3],limit=.009)
    if not proposal_row:return dict(frame=counts,reason="no_measured_patch")
    spec=request["args"]["segments"][-1]["right"]
    bound=float(proposal_row["offset_m"])
    axis=np.array(proposal_row["delta_m"])/bound
    residual=float(d["patch"]["p90_m"])
    uncertainty=residual*bound/proposal_row["residual_m"]
    original=np.array(spec.get("delta_m",[0.,0.,0.]))
    end=rec["segments"]
    key="right_hand_"+str(end)
    strip=arrays[key+"_boxes"]
    pad=np.maximum(_arc_margin(strip),np.maximum(arrays[key+"_fingers"],arrays[key+"_pivot"]))
    ratios=[None,0.,.30,.6,1.]
    tests=[]
    begin=monotonic()
    for ratio in ratios:
        delta=original.copy() if ratio is None else (bound+uncertainty*ratio)*axis
        if np.linalg.norm(delta)>.009:continue
        boxes=strip+(delta-original)
        t0=monotonic()
        if accelerated:
            from .block_bounds import certify
            verdict=certify(ws,view,"right",boxes,pad,deadline=monotonic()+28.,
                            projection=projection,axis=_box_axes)
        else:
            verdict=decline_on_error(ws,view,"right",boxes,pad,deadline=monotonic()+28.,
                                     projection=projection,axis=_box_axes)
        verdict["elapsed_ms"]=(monotonic()-t0)*1000.
        tests.append(dict(shift_m=delta.tolist(),extra_p90=ratio,certificate=verdict))
    # Explicit negative controls: the sensor field remains unchanged. Moving
    # the diagnostic copy of the link envelope behind or beyond view must fail.
    negative=[]
    for axis_number in (0,1,2):
        shifted=strip+view.sensor[:3,axis_number]*(1.5 if axis_number!=2 else -.8)
        result=(certify if accelerated else decline_on_error)(ws,view,"right",shifted,pad,deadline=monotonic()+2.,
                                    projection=projection,axis=_box_axes)
        if result["certified"]:raise ValueError("unsafe out-of-view classification")
        negative.append(result["reason"])
    return dict(frame=counts,source_file=rec["file"],sequence=request["sequence"],
            sensor_offset=proposal_row,scale_m=uncertainty,unchanged_offset=original.tolist(),
            tests=tests,negative_controls=negative,elapsed_s=monotonic()-begin,physics_steps=0,
            approved=False,scope="recorded_closing_sweep_at_hypothetical_wrist_offsets")


def fast(root,allow,oven):return run(root,allow,oven,accelerated=True)
