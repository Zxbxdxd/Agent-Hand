"""Host-side independent measurement. Never expose contact or object state as policy input."""
import math
import json
from pathlib import Path
import numpy as np
import mujoco as mj

GOAL=json.loads((Path(__file__).resolve().parents[1]/"goal-contract.json").read_bytes())


def verdict(stats, free):
    return {
        "passive_break_and_release": free and [e["name"] for e in stats["events"]]==GOAL["events_required_in_order"],
        "hand_turned_cap": stats["credited_deg"]>=GOAL["min_hand_credited_deg"],
        "thread_following": stats["peak_helix_mm"]<=GOAL["max_engaged_helix_error_mm"],
        "hand_removed_cap": stats["removed_with_hand"],
        "no_object_dropped_to_floor": not stats["floor_contact"],
        "stable_finish": stats["stable_s"]>=GOAL["min_final_time_s"]-1e-8,
    }


def separation(xyz, cosine):
    """Lower bounds on axial gap from the mouth or radial distance beyond the bottle."""
    tilt=math.sqrt(max(0.,1.-cosine*cosine))
    gap=float(xyz[2]-.21670-.0075*abs(cosine)-.0151*tilt)
    radial=math.hypot(*xyz[:2])-.030-.017
    return max(gap,radial)


class Evaluator:
    def __init__(self,m,cap):
        self.b=m.body("cola_bottle").id
        self.c=m.body("cola_cap").id
        self.table=m.geom("table").id
        self.floor=m.geom("ground").id
        self.foot={m.body("robot_1/"+s+"_ankle_roll_link").id:s for s in ("left","right")}
        self.hand={b:s for b in range(m.nbody) for s in ("left","right")
                   if m.body(b).name.startswith("robot_1/revo2_"+s+"/")}
        self.force=np.zeros(6)
        self.z=m.geom_pos[self.table,2]+m.geom_size[self.table,2]
        self.stats=dict(events=[],credited_deg=0.,peak_progress_deg=0.,peak_helix_mm=0.,
                        floor_contact=False,removed_with_hand=False,stable_s=0.,both_hands_s=0.,
                        max_height_m=0.,peak_contact_torque_Nm=0.,peak_cap_gap_m=0.)
        self.cap=cap

    def event(self,d,key):
        self.stats["events"].append(dict(name=key,time_s=float(d.time),
            angle_deg=math.degrees(d.qpos[self.cap.spin_q]),rise_mm=float(d.qpos[self.cap.z_q]*1000)))

    def sample(self,m,d):
        # Called after forward dynamics at the current position, every substep.
        S=self.stats
        p=d.xpos[self.b]
        lid=d.xpos[self.c]
        R=d.xmat[self.b].reshape(3,3)
        z=R[:,2]
        loads={self.b:set(),self.c:set()}
        table={self.b:0.,self.c:0.}
        shoes={"left":0.,"right":0.}
        torque=0.
        for i,c in enumerate(d.contact):
            if c.efc_address<0:continue
            g1,g2=map(int,c.geom)
            a,b=int(m.geom_bodyid[g1]),int(m.geom_bodyid[g2])
            if a not in loads and b not in loads and self.floor not in (g1,g2):continue
            mj.mj_contactForce(m,d,i,self.force)
            f=self.force[0]
            if f<=.002:continue
            if self.floor in (g1,g2):
                other=b if g1==self.floor else a
                if other in self.foot:shoes[self.foot[other]]+=f
                if other in loads:S["floor_contact"]=True
            if a not in loads and b not in loads:continue
            sign=1. if b in loads else -1.
            item,other,g=(b,a,g1) if b in loads else (a,b,g2)
            if g==self.table:table[item]+=f
            if other in self.hand and f>GOAL["hand_contact_min_N"]:
                loads[item].add(self.hand[other])
                if item==self.c:
                    world_force=sign*c.frame.reshape(3,3).T@self.force[:3]
                    torque+=float(z@np.cross(c.pos-lid,world_force))
        mech=self.cap
        angle=float(d.qpos[mech.spin_q])
        rise=float(d.qpos[mech.z_q])
        if mech.stage!="free":
            S["peak_helix_mm"]=max(S["peak_helix_mm"],1000.*abs(rise-angle*.0072/(2*math.pi)))
            S["peak_contact_torque_Nm"]=max(S["peak_contact_torque_Nm"],torque)
            # Never count another pass over a previously reached angle.
            progress=min(GOAL["release"]["disengage_deg"],math.degrees(angle))
            if progress>S["peak_progress_deg"]:
                if loads[self.c] and torque>0:
                    S["credited_deg"]+=progress-S["peak_progress_deg"]
                S["peak_progress_deg"]=progress
        dt=m.opt.timestep
        if any(a!=b for a in loads[self.c] for b in loads[self.b]):S["both_hands_s"]+=dt
        S["max_height_m"]=max(S["max_height_m"],float(p[2]-self.z))
        if mech.stage!="free":return
        gap=separation(R.T@(lid-p),float(z@d.xmat[self.c].reshape(3,3)[:,2]))
        S["peak_cap_gap_m"]=max(gap,S["peak_cap_gap_m"])
        clear=gap>GOAL["min_removed_surface_gap_m"]
        if clear and loads[self.c]:S["removed_with_hand"]=True
        def quiet(body):
            v=np.empty(6)
            mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,body,v,0)
            return np.linalg.norm(v[3:])<GOAL["max_linear_speed_m_s"] and np.linalg.norm(v[:3])<GOAL["max_angular_speed_rad_s"]
        def inside(point,r):
            return bool((np.abs(point[:2]-m.geom_pos[self.table,:2])+r<m.geom_size[self.table,:2]).all())
        bottle_ok=(inside(p,.030) and abs(p[2]-self.z)<GOAL["max_bottom_error_m"] and z[2]>math.cos(math.radians(GOAL["max_final_bottle_tilt_deg"]))
                   and table[self.b]>GOAL["min_bottle_support_N"] and not loads[self.b] and quiet(self.b))
        lid_ok=(clear and quiet(self.c) and
                (bool(loads[self.c]) or (table[self.c]>GOAL["min_lid_support_N"] and inside(lid,.017))))
        ok=bottle_ok and lid_ok and min(shoes.values())>GOAL["min_each_foot_N"]
        S["stable_s"]=S["stable_s"]+dt if ok else 0.

