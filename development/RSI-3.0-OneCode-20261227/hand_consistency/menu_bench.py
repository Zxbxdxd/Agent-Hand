"""Check the effect of advisory ordering on sealed geometry and unchanged previews."""
from time import monotonic
import numpy as np
from .sealed_sweep import checked
from .view_direction import compare
from .transport import read
from agent_hand_v2.common import rigid
from agent_hand_v2.review.solver import arms
from agent_hand_v2.review.recorded_scene import assess

OPTIONS=[[-0.025,0.082,0.044,-0.6,-0.04,0.08],[-0.028,0.092,0.011,-0.6,-0.04,0.08],[-0.012,0.087,0.041,-0.6,-0.04,0.08],[-0.01,0.055,0.08,-0.6,-0.04,0.08],[-0.04,0.089,0.005,-0.6,-0.04,0.08],[-0.01,0.035,0.082,-0.6,-0.04,0.08],[-0.038,0.055,0.079,-0.6,-0.04,0.08],[-0.014,0.073,0.061,-0.6,-0.04,0.08],[-0.04,0.073,0.045,-0.6,-0.04,0.08],[-0.063,0.052,0.061,-0.6,-0.04,0.08],[-0.027,0.016,0.092,-0.6,-0.04,0.08],[-0.027,0.035,0.08,-0.6,-0.04,0.08],[-0.04,0.052,0.072,-0.6,-0.04,0.08],[-0.063,0.016,0.072,-0.6,-0.04,0.08],[-0.04,0.016,0.08,-0.6,-0.04,0.08],[-0.04,0.035,0.08,-0.6,-0.04,0.08],[-0.04,0.052,0.08,-0.6,-0.04,0.08],[-0.063,0.035,0.072,-0.6,-0.04,0.08],[-0.012,0.023,0.092,-0.6,-0.04,0.08],[-0.012,0.046,0.089,-0.6,-0.04,0.08],[-0.012,0.072,0.075,-0.6,-0.04,0.08],[-0.013,0.064,0.065,-0.6,-0.04,0.08],[-0.038,0.077,0.024,-0.6,-0.04,0.08],[-0.04,0.058,0.055,-0.6,-0.04,0.08]]


def run(root,allow,oven,*,wide=False,pair=False,steady=False,custom=False,curves=False,optical=False,recent=False,posture=False,digits=False):
    screen,d,counts,rec,arrays,request=checked(root,allow,oven)
    from rsi_agent_hand.provider import AgentHand
    provider=AgentHand(allow/"hands",root/"free")
    ws=screen.p.workspace
    robot=request["robot"]
    screen.robot=robot
    base=np.asarray(robot["base_T"])
    palm=np.asarray(robot["hands"]["right"]["fk"])
    ws.ik.poses(screen.body())
    raw=ws.sample(ws.ik.scratch)
    via,end=raw.copy(),raw.copy()
    for name in ("hand","forearm","elbow"):
        ids=ws.groups["right",name]
        raw[ids]=arrays["right_"+name+"_1_boxes"][0]
        via[ids]=arrays["right_"+name+"_1_boxes"][-1]
        end[ids]=arrays["right_"+name+"_2_boxes"][-1]
    c=read(root/"robot-only.json")
    arm=arms(dict(robot=robot),c,read(root/"oven-static-axes.json"))
    sizes={o["name"].split("/")[-1]:float(np.linalg.norm(o["pos"])) for o in c["bodies"] if "parent" in o}
    def length(*names):return sum(sizes["right_"+k+"_link"] for k in names)
    upper=length("shoulder_roll","shoulder_yaw","elbow")
    fore=length("wrist_roll","wrist_pitch","wrist_yaw")
    left=request["idle_left"]
    anchors=dict(left=rigid(left["xyz"],left["xyzw"]),right=palm)
    options=OPTIONS
    t=monotonic()
    if wide:
        from itertools import product
        from scipy.spatial.transform import Rotation
        variants=[*OPTIONS,[ -.045,.075,.020],[-.052,.078,.021],[-.038,.084,-.021],
             [-.057,.076,.003],[-.056,.081,-.005],[-.045,.085,-.012],[-.061,.076,.012],
             [-.047,.067,.046],[-.043,.074,.066],[-.058,.077,.042],[-.032,.079,-.038],
             [-.021,.088,-.027],[-.032,.081,-.034]]
        options=[list(p[:3])+[r,s,y]for p,r,s,y in product(variants,(-.44,-.6,-.78,-.9),
                 (-.30,-.16,-.04,.11,.24),(-.41,-.24,-.10,.08,.245,.4))]
    if pair:options=[[-0.025,0.082,0.044,-0.6,-0.04,0.08],[-0.028,0.092,0.011,-0.6,-0.04,0.08],[-0.012,0.087,0.041,-0.6,-0.04,0.08],[-0.01,0.055,0.08,-0.6,-0.04,0.08],[-0.04,0.089,0.005,-0.6,-0.04,0.08],[-0.032,0.081,-0.034,-0.44,0.24,-0.24],[-0.032,0.079,-0.038,-0.44,0.24,-0.24],[-0.021,0.088,-0.027,-0.44,0.24,0.245],[-0.021,0.088,-0.027,-0.44,0.24,-0.41],[-0.021,0.088,-0.027,-0.6,0.24,-0.1],[-0.021,0.088,-0.027,-0.44,0.24,-0.24],[-0.045,0.075,0.02,-0.44,0.24,-0.24],[-0.038,0.084,-0.021,-0.44,0.24,-0.24],[-0.032,0.081,-0.034,-0.6,0.11,-0.1],[-0.032,0.079,-0.038,-0.6,0.11,0.08],[-0.021,0.088,-0.027,-0.6,0.11,-0.24],[-0.021,0.088,-0.027,-0.78,0.11,-0.24],[-0.032,0.079,-0.038,-0.6,0.11,-0.24],[-0.032,0.081,-0.034,-0.44,0.11,-0.24],[-0.021,0.088,-0.027,-0.44,0.11,0.08],[-0.01,0.035,0.082,-0.6,-0.04,0.08],[-0.038,0.055,0.079,-0.6,-0.04,0.08],[-0.014,0.073,0.061,-0.6,-0.04,0.08],[-0.04,0.073,0.045,-0.6,-0.04,0.08],[-0.012,0.046,0.089,-0.6,-0.04,0.08],[-0.013,0.064,0.065,-0.6,-0.04,0.08],[-0.038,0.077,0.024,-0.6,-0.04,0.08],[-0.04,0.058,0.055,-0.6,-0.04,0.08]]
    if steady:
        options=[list(x[:3])+list(w)for x in ((-.038,.077,.024),(-.040,.089,.005),(-.035,.085,.012),
                    (-.028,.092,.011),(-.025,.082,.044),(-.042,.070,.034))
                  for w in ((-.49,-.155,.3),(-.49,-.13,.28),(-.5,-.12,.25),(-.53,-.085,.235))]
    if custom:
        from itertools import product
        options=[list(x)+list(v)for x,v in product(
            ((-.038,.077,.024),(-.040,.089,.005),(-.035,.085,.012),(-.028,.092,.011),
             (-.025,.082,.044),(-.042,.070,.034),(-.019,.091,.011),(-.032,.09,-.018),
             (-.011,.093,.028),(-.011,.091,.004),(-.019,.09,-.014),(-.044,.079,-.02),
             (-.021,.075,.047),(-.030,.072,.057),(-.017,.067,.064),(-.004,.087,.022),
             (-.009,.096,.013),(-.049,.075,.016),(-.032,.079,-.029),(-.060,.074,.008)),
            ((-.47,-.085,.235),(-.5,-.12,.25),(-.52,-.06,.125),(-.42,-.02,-.045),
             (-.49,-.12,.065),(-.55,-.08,.025),(-.48,-.18,.005),(-.46,-.04,.15),
             (-.42,.04,.055),(-.43,.10,.18),(-.58,.135,.18),(-.47,-.13,-.065)))]
    if optical:options=[[-0.018,0.092,-0.011,-0.48,-0.19,0.015],[-0.018,0.092,-0.011,-0.53,0.035,0.08],[-0.01,0.091,0.021,-0.53,0.035,0.08],[-0.007,0.095,0.008,-0.53,0.035,0.08],[-0.01,0.091,0.021,-0.6,-0.04,0.08],[-0.01,0.091,0.021,-0.44,0.035,0.245],[-0.007,0.095,0.008,-0.59,-0.02,0.15],[-0.007,0.095,0.008,-0.48,-0.19,0.015],[-0.018,0.089,0.02,-0.6,0.005,0.225]]
    if recent:options=[[-0.04,0.089,0.005,-0.47,-0.085,0.235],[-0.046,0.079,0.021,-0.47,-0.085,0.235],[-0.042,0.078,0.012,-0.47,-0.085,0.235],[-0.035,0.085,0.012,-0.47,-0.085,0.235],[-0.028,0.092,0.011,-0.47,-0.085,0.235],[-0.038,0.077,0.024,-0.47,-0.085,0.235],[-0.018,0.092,0.011,-0.49,-0.105,0.235],[-0.01,0.091,0.021,-0.5,-0.12,0.25],[-0.023,0.085,0.018,-0.47,-0.085,0.235],[-0.029,0.083,0.019,-0.5,-0.12,0.25],[-0.033,0.081,0.019,-0.53,-0.085,0.235],[-0.023,0.086,0.012,-0.53,0.035,0.235],[-0.034,0.082,0.018,-0.47,-0.09,0.235]]
    if posture:options=[[-0.038,0.077,0.024,-0.46,-0.16,0.25],[-0.038,0.077,0.024,-0.45,-0.17,0.245],[-0.038,0.077,0.024,-0.48,-0.15,0.25],[-0.038,0.077,0.024,-0.5,-0.12,0.25],[-0.035,0.084,0.013,-0.46,-0.16,0.25],[-0.035,0.084,0.013,-0.45,-0.17,0.245],[-0.035,0.084,0.013,-0.48,-0.15,0.25],[-0.035,0.084,0.013,-0.5,-0.12,0.25],[-0.032,0.085,0.01,-0.46,-0.16,0.25],[-0.032,0.085,0.01,-0.45,-0.17,0.245],[-0.032,0.085,0.01,-0.48,-0.15,0.25],[-0.032,0.085,0.01,-0.5,-0.12,0.25],[-0.028,0.092,0.011,-0.46,-0.16,0.25],[-0.028,0.092,0.011,-0.45,-0.17,0.245],[-0.028,0.092,0.011,-0.48,-0.15,0.25],[-0.028,0.092,0.011,-0.5,-0.12,0.25],[-0.026,0.087,0.016,-0.46,-0.16,0.25],[-0.026,0.087,0.016,-0.45,-0.17,0.245],[-0.026,0.087,0.016,-0.48,-0.15,0.25],[-0.026,0.087,0.016,-0.5,-0.12,0.25],[-0.023,0.091,0.012,-0.46,-0.16,0.25],[-0.023,0.091,0.012,-0.45,-0.17,0.245],[-0.023,0.091,0.012,-0.48,-0.15,0.25],[-0.023,0.091,0.012,-0.5,-0.12,0.25],[-0.033,0.083,0.014,-0.46,-0.16,0.25],[-0.033,0.083,0.014,-0.45,-0.17,0.245],[-0.033,0.083,0.014,-0.48,-0.15,0.25],[-0.033,0.083,0.014,-0.5,-0.12,0.25]]
    scored=compare(ws,raw,base,palm,via,end,options,deadline=t+18.)
    if pair:
        scored=[a for a in scored if a["nominal_edge_px"]>=7. and a["orientation"]>=.88]
    cost=monotonic()-t
    if wide:
        out=[]
        seen=set()
        best=[]
        for entry in scored:
            vec=options[entry["index"]]
            rot=Rotation.from_rotvec(base[:3,:3]@vec[3:]).as_matrix()
            angle=float(-(rot@palm[:3,0])@base[:3,2])
            if angle<.83 or entry["orientation"]<.88:continue
            key=(round(vec[0]/.02),round(vec[1]/.02),round(vec[2]/.025),round(vec[5]/.22))
            if custom:key=(tuple(vec[:3]),round(vec[5]/.17))
            if key in seen:continue
            seen.add(key)
            entry.update(predicted_vertical=angle,params=vec)
            best.append(entry)
            if len(best)>=24:break
        scored=best
    if digits:
        from .digit_screen import estimate,check
        from .free_sweep_rank import measure
        from rsi_oven2.entry_geometry import HandCloud
        advisor=HandCloud(provider.hands["right"],ws)
        raw_hand=raw[ws.groups["right","hand"]]
        hand_state=robot["hands"]["right"]
        cmd=estimate(advisor,hand_state,palm,raw_hand)
        for row in scored:
            v=options[row["index"]]
            start=monotonic()
            row["old_estimate"]=measure(ws,raw,base,palm,v,False)
            row["old_ms"]=(monotonic()-start)*1000
            start=monotonic()
            row["new_estimate"]=check(ws,raw,base,palm,v,False,cmd)
            row["new_ms"]=(monotonic()-start)*1000
    if curves:
        from .lead_curve import choices,plan
        inputs=[dict(index=v["index"],delta=v["params"][:3],rotation_world=(base[:3,:3]@v["params"][3:]).tolist(),
                    cost=float(v["rank"])) for v in scored]
        paths=choices(ws,base,palm,raw,np.asarray(arm["right"]),inputs,deadline=t+18.,cap=24)
        trials=[]
        for trace in paths:
            if monotonic()>t+130:break
            if sum(r["original"]["index"]==trace["original"]["index"] for r in trials)>=2:continue
            sections=plan(base,trace)
            shift=base[:3,:3]@[-.010,.032,.012]
            for j,seg in enumerate(sections):
                seg["seconds"]=(.85,.97)[j]
                seg["left"]=dict(express="world",delta_m=(shift*(.47 if j==0 else .53)).tolist())
                if not j:seg["left"]["use_measured"]=True
            try:
                out=assess(screen,sections,provider,None,arm,upper,fore,origins=anchors)
                item={k:out[k] for k in ("feasible","motion_type","issues","wrist_mm","hits")}
                if out['feasible'] and out.get('motion_type')!="inward":raise ValueError("unexpected hand motion")
            except (ValueError,KeyError,ArithmeticError,RuntimeError) as exc:
                item=dict(failure=str(exc)[:112],feasible=False)
            trials.append(dict(trace,params=options[trace["original"]["index"]],**item))
            if len(trials)>=28:break
        return dict(scope="two-part unladen full preview only",frame=counts,ranked=trials,compared=len(paths),
                 requested=len(options),elapsed_s=monotonic()-t,motion_authorized=False,physics_steps=0)
    for item in scored:
        if monotonic()-t>121:break
        vector=options[item["index"]]
        right=dict(use_measured=True,express="world",delta_m=(base[:3,:3]@vector[:3]).tolist(),
                                            rotvec=(base[:3,:3]@vector[3:]).tolist())
        try:
            section=dict(seconds=1.58,settle_s=.36,right=right)
            if pair:
                section["left"]=dict(use_measured=True,express="world",
                                         delta_m=(base[:3,:3]@([-.010,.032,.012]if steady else [-.040,.060,.032])).tolist())
            report=assess(screen,[section],provider,None,arm,
                      upper,fore,origins=anchors)
            item.update({k:report[k] for k in ("feasible","motion_type","issues","wrist_mm","tilt_margin_deg","hits")})
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            item.update(feasible=False,error=str(exc)[:100])
    return dict(scope="empty_hand_only",frame=counts,options=[] if wide else options,ranked=scored,requested=len(options),rank_ms=cost*1000,
         local=((np.linalg.inv(base)@palm)[:3,3]).tolist(),elapsed_s=monotonic()-t,motion_authorized=False,physics_steps=0)


def wide(root,allow,oven):return run(root,allow,oven,wide=True)


def pair(root,allow,oven):return run(root,allow,oven,pair=True)


def steady(root,allow,oven):return run(root,allow,oven,pair=True,steady=True)

def adaptive(root,allow,oven):
    return run(root,allow,oven,wide=True,pair=True,steady=True,custom=True)

def twostep(root,allow,oven):
    return run(root,allow,oven,wide=True,pair=True,steady=True,custom=True,curves=True)

def comfortable(root,allow,oven):
    return run(root,allow,oven,pair=True,steady=True,optical=True)

def recent(root,allow,oven):
    return run(root,allow,oven,pair=True,steady=True,recent=True)

def posture_match(root,allow,oven):
    return run(root,allow,oven,pair=True,steady=True,posture=True)

def fingers(root,allow,oven):
    return run(root,allow,oven,pair=True,steady=True,posture=True,digits=True)
