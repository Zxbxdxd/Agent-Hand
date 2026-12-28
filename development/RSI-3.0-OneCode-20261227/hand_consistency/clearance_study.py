"""Offline test of empty palm clearance at an observed shoulder and support registration."""
from math import atan2
from time import monotonic
import numpy as np
from agent_hand_v2.common import pose,rigid
from agent_hand_v2.review.recorded_scene import assess
from agent_hand_v2.review.solver import arms
from .sensors import bind
from .transport import read


def family(local):
    # Gravity axis changes only after changing the elbow approach. Use
    # task-relative hypotheses and identical aperture. No historical pose.
    for dx,dy,z in ((-.047,.085,.015),(-.047,.085,-.018),(-.038,.093,-.038),
                    (-.03,.093,-.054),(-.078,.044,-.021),(-.081,.04,.014),
                    (-.065,.071,.046),(-.027,.077,.063),(-.034,.025,.092),
                    (-.013,.082,.073),(-.078,.015,.066),(-.083,.042,.042),
                    (-.056,.074,.0),(-.026,.096,.005),(-.012,.1,.015)):
        v=np.array([dx,dy,z])
        end=local+v
        if end[0]<.07 or end[1]>-.046 or end[2]>.275 or end[2]<.074:continue
        for style in ("natural","level"):
            if style=="natural":
                pitch=float(np.clip(-atan2(z,local[0]+.064),-.18,.14))
                yaw=float(np.clip(atan2(dy,local[0]+.21),0.,.23))
                rot=np.array([0.,pitch,yaw])
            else:
                rot=np.zeros(3)
            yield v,rot,style


def alternatives(local):
    # Preserve a lateral sightline to the grasp side. Positive roll turns
    # the right thumb side toward the lens, at a raised, empty reference.
    for dx,dy,z in ((-.066,-.025,.069),(-.07,.005,.058),(-.093,-.002,.02),(-.077,.035,.047),
                    (-.071,.026,.078),(-.04,-.014,.078),(-.062,.055,.043),
                    (-.062,-.05,.048),(-.091,.038,.015),(-.05,.065,-.031)):
        v=np.array([dx,dy,z])
        end=local+v
        if end[0]<.064 or end[1]>-.08 or not .073<end[2]<.267:continue
        for roll in (.0,.33,.57):
            rot=np.array([roll,-.05,float(np.clip(dy/.4,-.18,.18))])
            yield v,rot,"outward_roll"


def face_bank(local):
    for dx,dy,dz in ((0.,.055,.096),(-.016,.055,.096),(-.038,.055,.079),
                  (-.024,.067,.073),(-.032,.063,.081),(-.028,.079,.064),
                  (-.017,.052,.082),(-.013,.081,.056),(-.008,.065,.090)):
        if local[2]+dz>.27 or local[1]+dy>-.073:continue
        for a in (.22,.43,.62,.79):
            if abs(local[1]+dy)>.205:continue
            yield np.r_[dx,dy,dz],np.r_[a,-.09,.09],"face"


def dorsal_bank(local):
    # Right palm normal points down. Roll around the forward ray so the
    # dorsal surface faces the imager. Real FK and a fresh single exposure
    # would still have to verify both hand identity and visibility.
    for dx,dy,dz in ((-.046,.079,.021),(-.062,.055,.043),(-.034,.075,.051),
                  (-.025,.082,.044),(-.052,.070,.024),(-.028,.092,.011),
                  (-.012,.087,.041),(-.03,.076,-.022)):
        if local[2]+dz>.264 or local[1]+dy>-.06:continue
        for a in (-.38,-.6,-.84):
            yield np.r_[dx,dy,dz],np.r_[a,-.04,.08],"dorsal"


def run(root,allow,oven,*,oblique=False,face=False,dorsal=False):
    screen,data,count,provider,upper,fore,shoulders=bind(root,allow,oven)
    selected=next(x for x in data["calls"] if x.get("idle_left") and
             all("left" not in row for row in x["args"]["segments"]))
    state=selected["robot"]
    screen.robot=state
    shoulder=arms(dict(robot=state),read(root/"robot-only.json"),read(root/"oven-static-axes.json"))
    p=screen.p
    now=pose(state["hands"]["right"]["fk"])
    base=pose(state["base_T"])
    origin=selected["idle_left"]
    origins=dict(left=rigid(origin["xyz"],origin["xyzw"]),right=now)
    offset=(np.linalg.inv(base)@now)[:3,3]
    options=[]
    saved=[]
    ws=screen.p.workspace
    check=ws.check
    def capture(report,segment,side,link,boxes,objects,**kw):
        if side=="right" and link=="hand":
            saved.append(boxes[-1])
        return check(report,segment,side,link,boxes,objects,**kw)
    ws.check=capture
    begin=monotonic()
    for vector,turn,strategy in (dorsal_bank(offset) if dorsal else face_bank(offset) if face else alternatives(offset) if oblique else family(offset)):
        if monotonic()>begin+135:break
        row=dict(delta=vector.tolist(),rotvec=turn.tolist(),choice=strategy)
        sections=[dict(seconds=1.58,settle_s=.36,right=dict(use_measured=True,express="world",
                    delta_m=(base[:3,:3]@vector).tolist(),rotvec=(base[:3,:3]@turn).tolist()))]
        axis_turn=base[:3,:3]@turn
        saved.clear()
        try:
            report=assess(screen,sections,provider,None,shoulder,upper,fore,origins=origins)
            for k in ("feasible","motion_type","hits","issues","tilt_margin_deg","wrist_mm","clearance_mm"):
                row[k]=report[k]
            if saved:
                view=ws.visibility
                coords=[]
                for c,K,shape in [(view.sensor,view.k,view.depth.shape),(view.rgb,view.K,view.shape)]:
                    sensor=(saved[0].reshape(-1,3)-c[:3,3])@c[:3,:3]
                    uv=(sensor@K[:2].T)/sensor[:,2,None]
                    coords.append(np.min(np.r_[uv.min(0),shape[::-1]-uv.max(0)]))
                row["edges_px"]=np.round(coords,2).tolist()
                row["nominal_both_fov"]=bool(min(coords)>.5)
                from scipy.spatial.transform import Rotation as R
                normal=R.from_rotvec(axis_turn).apply(now[:3,0])
                optic=view.sensor[:3,3]-now[:3,3]-base[:3,:3]@vector
                row["dorsal_cosine"]=float(-normal@optic/np.linalg.norm(optic))
        except (ValueError,KeyError,ArithmeticError) as exc:
            row.update(feasible=False,error=str(exc))
        options.append(row)
    return dict(frame=count,local_palm=offset.tolist(),forecasts=options,elapsed_s=monotonic()-begin,
            stroke="unchanged opening",motion_authorized=False,robot_output=False,physics_steps=0)


def posture(root,allow,oven):return run(root,allow,oven,oblique=True)


def face(root,allow,oven):return run(root,allow,oven,face=True)


def dorsal(root,allow,oven):return run(root,allow,oven,dorsal=True)
