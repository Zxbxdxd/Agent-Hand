"""Host bridge from trusted same-frame registrations to B74. No simulated object state."""
from pathlib import Path
import hashlib
import numpy as np
from .task import ROOT, read

def provider(destination):
    # The MAIN host owns provider imports, scratch/archive storage and all decisions.
    from rsi_agent_hand.provider import AgentHand
    return AgentHand(ROOT/"hands",Path(destination))

def scene_for(host, solver, reg, request):
    """Called by the host after SAM3 + WAPR, never as an Agent-supplied pose API."""
    from rsi_agent_hand.geometry import Scene, Surface, cylinder
    from rsi_agent_hand.intent import normalized
    from rsi_agent_hand.common import rigid
    if host.failure or host.last_id is None or host.capture_time!=host.d.time:
        raise ValueError("no current exposure")
    if reg.get("source")!="sam3_wapr_rgbd" or reg.get("observation_id")!=host.last_id:
        raise ValueError("stale registration or unsupported source")
    key,side=request["object_id"],request["side"]
    if key not in ("bottle","cap") or reg.get("object_id")!=key or side not in ("left","right"):
        raise ValueError("side or object")
    if request.get("observation_id")!=host.last_id or not reg.get("instance_id"):
        raise ValueError("unbound request")
    path=host.root/"cad"/(key+".obj")
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if reg.get("mesh_sha256")!=digest:raise ValueError("CAD identity")
    world=rigid(reg["world_T_object"])
    surfaces=read(host.root/"cad"/"surfaces.json")
    shape=surfaces[key]
    # Disjoint axial intervals describe the exposed surface of the bottle.
    parts=[cylinder(r,z1-z0,[0.,0.,(z1+z0)/2]) for r,z0,z1 in shape["segments"]]
    surface=Surface(np.vstack(parts),mesh_sha=digest,regions=shape["regions"],
                    components=[Surface(v) for v in parts] if len(parts)>1 else None)
    binding=dict(identity=dict(frame_id=host.last_id,object_id=key,
                    instance_id=reg["instance_id"],mesh_sha256=digest),
                 observation_id=host.last_id,world_T_object=world.tolist(),side=side,
                 source="sam3_wapr_rgbd",support_observations={},supports={})
    # Reserve the axial throat. Whole-arm, table and other-hand clearance are
    # evaluated by the calling MAIN planner against its registered scene.
    obstacles=[]
    if key=="cap":
        obstacles=[dict(id="neck_ring",bounds_object_m=[[-.017,-.017,-.045],[.017,.017,-.009]],cylinder=True)]
    hand=solver.hands[side]
    sample=host.sense()["hands"][side]
    loads=(dict(mass_kg=.16,center_object_m=[0.,0.,.038],mu_min=.5,mu_max=.65,
                torque_axis_object=[0.,0.,1.]) if key=="bottle" else
           dict(mass_kg=.0026,center_object_m=[0.,0.,.0014],mu_min=.7,mu_max=.9,
                torque_axis_object=[0.,0.,-1.]))
    scene=Scene(surface,binding,sample["shoulder_m"],sample["fk"],
          hand.named(np.array(sample["command_rad"])),obstacles=obstacles,
          loads=loads,frame_time_s=host.capture_time)
    return scene,normalized(request,binding,surface.regions)

