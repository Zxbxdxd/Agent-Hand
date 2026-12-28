"""Exercise the exact proposed digit-aware callback on archived original inputs."""
import numpy as np
from time import monotonic
from .nominal import solve
from .digit_screen import from_request,check
from .free_sweep_rank import measure


def run(root,allow,oven):
    screen,d,note,engine,c,command,evaluate=solve(root,allow,oven)
    p=screen.p
    ws=p.workspace
    parent=ws.assess
    palm=np.asarray(screen.robot["hands"]["right"]["fk"])
    base=np.asarray(screen.robot["base_T"])
    result=[]
    t=monotonic()
    def watch(host,rows,parts,bindings,assessment):
        ws.ik.poses(ws.start)
        initial=ws.sample(ws.ik.scratch)
        parent(host,rows,parts,bindings,assessment)
        commanded=from_request(ws,host,parts,palm,initial)
        digits=host.host.hands["right"].profile.vector(parts[0][1]["right"])
        raw=screen.robot["hands"]["right"]
        index=ws.groups["right","hand"]
        actual_command=np.asarray(raw["command_rad"])
        if not np.allclose(digits,actual_command,rtol=0.,atol=1.e-9):
            raise ValueError("initial planned fingers differ from starting command")
        comparison=[]
        for r in [[-.026,.087,.016,-.45,-.17,.245],[-.026,.087,.016,-.48,-.15,.25],
                  [-.030,.072,.057,-.49,-.12,.065]]:
            for bend in (False,True) if r[2]>.05 else (False,):
                old=measure(ws,initial,base,palm,r,bend)
                revised=check(ws,initial,base,palm,r,bend,commanded)
                comparison.append(dict(request=r,bent=bend,original=old,revised=revised))
        result.append(dict(command_mismatch_rad=float(max(abs(digits-actual_command))),
              max_shape_shift_mm=float(1000*np.max(np.linalg.norm(commanded-initial[index],axis=2))),
              estimates=comparison))
    ws.assess=watch
    try:
        baseline=evaluate(command)
    finally:
        ws.assess=parent
    return dict(frame=note["frame"],reported=baseline["issues"],candidate_verified=note['matched_id'],
       callbacks=result,elapsed_s=monotonic()-t,physics_steps=0,robot_output=False,
       motion_authorized=False,exposure_calls=0,scope="new callback on closed preview only")
