"""Compare only robot-body FK, collision pairs and wrist planning at recorded public states.

No world pose is loaded into the planner, no full scene collision queries or dynamics.
"""
import json
from pathlib import Path
import sys
import numpy as np

from rsi_code import disk_budget
from agent_hand_v2.common import check, digest, fingerprint, rigid, pose, inv
from agent_hand_v2.review.baseline import read
from agent_hand_v2.review.solver import install_paths
from agent_hand_v2.review.recorded_scene import mount


def cad_screen(root, oven, data, *, native):
    import mujoco as mj
    from lab import arm_screen
    from lab import static_g1
    from lab.robot_declarations import records, SIGNATURE
    if not native:
        return arm_screen.Screen(data["stages"][0],data["worktop"])
    p=oven/"room5.mjb"
    check(fingerprint(p)==SIGNATURE,"CAD source")
    model=mj.MjModel.from_binary_path(str(p))
    check(records(model)==read(root/"robot-only.json")["bodies"],"robot CAD changed")
    # The original collision hulls are available only in the compiled CAD. Use
    # the same body filter as the released planner and a neutral extra-DOF buffer.
    class Native(arm_screen.Screen):
        def body(self):
            from scipy.spatial.transform import Rotation
            q=np.zeros(self.model.nq)
            for index in np.flatnonzero(self.model.jnt_type==mj.mjtJoint.mjJNT_FREE):
                q[self.model.jnt_qposadr[index]+3]=1.
            state=self.robot
            base=pose(state["base_T"])
            q[:3]=base[:3,3]
            q[3:7]=np.roll(Rotation.from_matrix(base[:3,:3]).as_quat(),1)
            q[self.qpos]=state["q_rad"]
            for s,h in self.hands.items():
                q[h.qadr]=h.profile.expand(np.array(state["hands"][s]["encoder_rad"]))
            return q
    original=static_g1.static_model
    def signed_cad(_):
        return model
    static_g1.static_model=signed_cad
    try:
        scr=Native(data["stages"][0],data["worktop"])
    finally:
        static_g1.static_model=original
    root_id=model.body("robot_1/pelvis").id
    for hull in scr.planner.hulls:
        check(np.all(model.body_rootid[model.geom_bodyid[hull.geom]]==root_id),"non-robot collision")
    return scr


def evaluate(screen,state,segments,anchor,kind="cad",origin_hand=None):
    from rsi_sim2real.paired_reach import inspect
    from rsi_oven2.separation import inspect_free_start
    screen.robot=state
    p=screen.planner
    for side in ("left","right"):
        h=(origin_hand or state)["hands"][side]
        measured=inv(pose(h["wrist_fk"])) @ pose(h["fk"])
        check(np.allclose(screen.mounts[side],measured,atol=1.e-6,rtol=0.),"mount")
        p.mount[side]=screen.mounts[side].copy() if kind=="cad" else measured
        p.goal[side]=anchor.copy() if side=="left" else pose(state["hands"][side]["fk"])
    q=screen.body()
    p.solved=q.copy()
    parts=p.plan(segments,state,q,screen.edge)
    report=inspect_free_start(inspect,p.k.m,p.hulls,q,segments,state,parts)
    knots=np.stack(p.arm_knots)
    trace=knots[:,screen.qpos]
    witness=[]
    from .distance import certificate
    import mujoco as mj
    model=p.k.m
    for tick,sample in enumerate(parts[0][-1]["gap_samples"]):
        if not sample:
            continue
        for pair,gap in sample.items():
            if gap>=.0005 or len(witness)>=6:
                continue
            i,j=map(int,pair)
            p.k.poses(knots[tick])
            for hull in p.hulls:
                hull.close_pairs(p.k.scratch)
            coords=p.k.scratch
            spec=certificate(model,coords,i,j)
            result={}
            for limit in (.006,.008,.02,.1,.3):
                for a,b,k in ((i,j,"ab"),(j,i,"ba")):
                    result[k+str(limit)]=mj.mj_geomDistance(model,coords,a,b,limit,None)
            witness.append(dict(tick=tick,raw_mm=gap*1000,ids=[i,j],certificate=spec,signed_queries=result,
                 links=[model.body(int(model.geom_bodyid[u])).name for u in (i,j)]))
    return dict(witness=witness,status=report["issues"],clearance=report["robot_gap_under_5mm"],
                first=(report.get("wrist_separation") or {}).get("first_pair"),
                wrist=report["wrist_mm"], tilt=report["max_tilt_deg"], q_hash=digest(trace.round(8).tolist()),
                samples=len(trace),peak=report["wrist_deg"]),trace


def forensic(root,allow,oven):
    install_paths(allow,oven)
    mount(root,allow)
    x=read(root/"fresh.json")
    x["initial"]=read(root/"extra.json")["initial"]
    stages=x["stages"]
    goal=rigid(x["left_goal"]["xyz"],x["left_goal"]["xyzw"])
    probes=[]
    for native in (False,True):
        screen=cad_screen(root,oven,x,native=native)
        for source in ("cad","frame","measured","initial"):
            results, paths=[],[]
            for r in stages:
                out,path=evaluate(screen,r,x["segments"],goal,source,x["proposal_origin"] if source=="frame" else x["initial"] if source=="initial" else None)
                results.append(out)
                paths.append(path)
            probes.append(dict(native=native,mount=source,results=results,
                          max_change=float(np.max(np.abs(paths[0]-paths[1])))))
    return dict(physics_steps=0,new_exposures=0,robot_output=False,request=digest(x["segments"]),probes=probes)


# Explicit read-only methods dispatched in a temporary A4 work area.
# Caller input can select an entry, never an import path or arbitrary code.
STUDIES = {
    "study-angles": "angles",
    "study-outside": "sight_search:away",
    "study-menu": "menu_bench",
    "study-wide": "menu_bench:wide",
    "study-pair": "menu_bench:pair",
    "study-steady": "menu_bench:steady",
    "study-adaptive": "menu_bench:adaptive",
    "study-comfortable": "menu_bench:comfortable",
    "study-shape": "shape_check",
    "study-screenaudit": "screen_audit",
    "study-screenedge": "screen_audit:remaining",
    "study-digitprobe": "opening_probe",
    "study-nearprior": "shape_check:near_prior",
    "study-recent": "menu_bench:recent",
    "study-posthold": "menu_bench:posture_match",
    "study-fingergrid": "menu_bench:fingers",
    "study-opposite": "other_check",
    "study-bendmenu": "menu_bench:twostep",
    "study-gaps": "gap_types",
    "study-shellgap": "material_gap",
    "study-heading": "dorsal_bearing",
    "study-volume": "volume_comparison",
    "study-closest": "optical_residual",
    "study-beams": "ray_audit",
    "study-exit": "departure_bench",
    "study-palm": "dorsal_bearing:palm",
    "study-blend": "transit_bench",
    "study-width": "transit_bench:left",
    "study-shoulder": "shoulder_room",
    "study-lead": "lead_scout",
    "study-leadarm": "lead_scout:arm",
    "study-grade": "lead_scout:grade",
    "study-dualturn": "lead_scout:dual",
    "study-freeroll": "lead_scout:decomposed",
    "study-lateaxis": "lead_scout:late",
    "study-elbowroom": "lead_scout:elbow_room",
    "study-reduced": "lead_scout:reduced",
    "study-tilt": "lead_scout:tilt",
    "study-spread": "lead_scout:spread",
    "study-both": "lead_scout:both",
    "study-reverse": "lead_scout:reverse",
    "study-newaxes": "lead_scout:independent_axes",
    "study-axisbend": "lead_scout:reverse_bend",
    "study-central": "lead_scout:central",
    "study-centerturn": "lead_scout:center_turn",
    "study-masksight": "target_overlap",
    "study-columnshift": "column_bench",
    "study-reproject": "reprojection_risk",
    "study-recheck": "recheck_case",
    "study-identity": "source_identity",
    "study-wristpair": "source_identity:compare",
    "study-timegrid": "replan_grid",
    "study-gradients": "gradient_bench",
    "study-timing": "time_rehearsal",
    "study-law": "time_rehearsal:single",
    "study-pairrays": "witness_depth",
    "study-future": "bearing_bank",
    "study-spatialrank": "spatial_rank",
    "study-curve": "curve_study",
    "study-bends": "curve_study:reviewed",
    "study-qualified": "lead_scout:qualified",
    "study-after": "shoulder_room:after",
    "study-delayed": "transit_bench:delayed",
    "study-early": "transit_bench:early",
    "study-ingress": "transit_bench:ingress",
    "study-strictwalk": "stance_grid",
    "study-angled": "stance_grid:angled",
    "study-aislecheck": "stance_grid:reach",
    "study-lateral": "stance_grid:lateral",
    "study-narrower": "stance_grid:narrower",
    "study-yawheading": "stance_grid:yaw_heading",
    "study-yawingress": "stance_grid:yaw_ingress",
    "study-yawpair": "stance_grid:paired_ingress",
    "study-recordwalk": "stance_archive",
    "study-stanceindex": "stance_archive:inventory",
    "study-unsentwalk": "stance_archive:proposal",
    "study-rapid": "transit_bench:rapid",
    "study-avoid": "transit_bench:avoid",
    "study-late": "transit_bench:late",
    "study-travel": "transit_bench:angles",
    "study-radial": "escape_study:radial",
    "study-bound": "opening_bound",
    "study-originmotion": "origin_motion",
    "study-toward": "origin_motion:toward",
    "study-rayroutes": "ray_routes",
    "study-foldroute": "ray_routes:compressed",
    "study-gripcheck": "grip_recheck",
    "study-compact": "grip_recheck:shorter",
    "study-quick": "opening_bound:quick",
    "study-segments": "phase_study",
    "study-references": "phase_study:verify_all",
    "study-additional": "phase_study:verify_extra",
    "study-strict": "space_study",
    "study-fast": "space_study:fast",
    "study-tangent": "tangent_study",
    "study-sidecheck": "tangent_recheck",
    "study-aperture": "aperture",
    "study-bearing": "aisle:bearing",
    "study-arrival": "arrival_sight",
    "study-stationoptics": "arrival_sight:adjusted",
    "study-clear": "clearance_study",
    "study-coherent": "coherent_study",
    "study-cone": "fingertips:cone",
    "study-optarcs": "fingertips:measured_offset",
    "study-window": "surface_bench",
    "study-focusarcs": "fingertips:windowed",
    "study-shortturn": "fingertips:small",
    "study-softarcs": "fingertips:soft",
    "study-corridor": "corridor_study",
    "study-digits": "articulated",
    "study-dorsal": "aisle:dorsal",
    "study-pose": "clearance_study:dorsal",
    "study-entry": "entry_fit",
    "study-escape": "escape_study",
    "study-fingers": "fingertips",
    "study-flexbase": "fingertips:baseline",
    "study-flexion": "fingertips:straight",
    "study-focus": "fingertips:dense",
    "study-follow": "escape_study:follow",
    "study-forward": "aisle:sweep",
    "study-incline": "aisle:open_hand",
    "study-intervals": "intervals",
    "study-material": "contact_lens",
    "study-nominal": "nominal",
    "study-obstacle": "obstacles",
    "study-hull": "hull_audit",
    "study-elbow": "elbow_check",
    "study-elbowguard": "elbow_check:rigorous",
    "study-offset": "offset_study",
    "study-order": "ranking_study",
    "study-overlay": "nominal:overlay",
    "study-optics": "nominal:optics",
    "study-passage": "passage",
    "study-priority": "aisle:rank",
    "study-raise": "clearance_study:face",
    "study-roll": "aisle:incline",
    "study-sealed": "sealed_sweep",
    "study-sealend": "sealed_sweep:last_reference",
    "study-sight": "sight_search",
    "study-space": "motion_space",
    "study-station": "angles:proposed",
    "study-steer": "clearance_study:posture",
    "study-surface": "surface_residual",
    "study-tightcone": "fingertips:tight",
    "study-yaw": "yaw_study"
}


def study(mode):
    from importlib import import_module
    entry=STUDIES[mode]
    name,_,symbol=entry.partition(":")
    return getattr(import_module("."+name,"hand_consistency"),symbol or "run")


if __name__=="__main__":
    root=Path.cwd()
    base=Path("/shared/zxb-1/runtime/rsi-code/checks")
    check(root.resolve()==root and root.parent==base and root.name.startswith(".agenthand-v2-review-"),"scratch")
    disk_budget._LOCK_ROOT=base
    with disk_budget.reserve(root) as admission:
        mode=sys.argv[1]
        check(mode in STUDIES or mode in ("forensic","witness","evidence","tight","sensor","stance","catalog","rays","postures","imaging","columns"),"unknown mode")
        if mode in ("evidence","tight"):
            from .evidence import run as forensic
        if mode=="sensor":
            from .sensors import run as forensic
        if mode=="stance":
            from .aisle import run as forensic
        if mode=="catalog":
            from .catalog import run as forensic
        if mode=="rays":
            from .rays import run as forensic
        if mode=="postures":
            from .postures import run as forensic
        if mode=="imaging":
            from .imaging import run as forensic
        if mode=="columns":
            from .columns import run as forensic
        if mode in STUDIES:
            forensic=study(mode)
        response=forensic(root,base/"onecode-mc23-chair24a",base/"onecode-mc23-oven2")
        print(json.dumps(dict(response,admission=admission),allow_nan=False))
