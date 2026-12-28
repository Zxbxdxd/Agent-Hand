"""Same-exposure audit of continuous screening; no previous action can be replayed."""
from time import monotonic
import numpy as np
from .sensors import bind
from .aisle import five_at
from .registered_transit import first
from .unsent import examine


def run(root,allow,oven,*,turn_adjustment=0.,advance=None,bank=False,narrow=False,azimuth=0.,detour=False,opposite=False):
    screen,d,counts,*_=bind(root,allow,oven)
    from rsi_sim2real.metatron_walk import generate
    from rsi_oven2.transit import project
    from .palm_priority import sample_risk
    from .early_left import separate
    from .free_palm import widen
    from .ingress import join
    from .incline import angle_pose
    inputs=d["stance"]
    p=screen.p
    robot=inputs["robot"]
    hands=robot["hands"]
    request=inputs["args"]
    q,five,kwargs=five_at(screen,robot)
    angle=kwargs["base_heading"]
    A=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    displacement=A@request["xy_m"]
    yaw=request["yaw_rad"]+turn_adjustment
    if advance:
        from .aisle import hypotheses
        cup=p.registrations["cup"]
        _,_,_,displacement,yaw=next(hypotheses(np.array(robot["base_T"]),d["worktop"],
                   np.asarray(cup["world_T_object"])[:3,3],lineup=[advance]))
    original=generate(five,displacement,yaw,edge=d["worktop"],**kwargs)
    ws=p.workspace
    ws.ik.poses(q)
    raw=ws.sample(ws.ik.scratch)
    start=monotonic()
    checks=[]
    cache={}
    options=[[.146,.175,.106,.16,2.45]]*4+[[.134,.175,.106,.16,2.45],[.146,.188,.106,.16,2.45],
                    [.122,.188,.122,.215,2.45]]+[[.134,.175,.106,.16,2.45]]*2
    left={1:[.082,.149,.125,.11,1.28],2:[.078,.142,.134,.11,1.22],3:[.095,.153,.128,.11,1.36]}
    left.update({7:left[1],8:left[1]})
    right={4:[.082,.149,.125,.11,1.92],5:[.09,.184,.06,.26,1.92],6:[.115,.18,.042,.30,1.54]}
    right.update({7:right[4],8:right[6]})
    if turn_adjustment or advance:
        left={1:[.093,.146,.094,.17,1.95],2:[.082,.149,.125,.11,1.28],3:[.08,.161,.083,-.04,1.57],
              7:[.093,.146,.094,.17,1.95],8:[.075,.144,.122,-.08,1.95]}
    if narrow:
        for width in (.175,.166,.159,.151,.146):
            for height in (.106,.119):
                for reach in (.146,.154):
                    if monotonic()>start+160:break
                    row=dict(width=width,height=height,reach=reach,index=len(checks),approval=False)
                    checks.append(row)
                    try:
                        ref,note=project(original,hands,[reach,width,height,.16,2.45],.02)
                        ref,note=angle_pose(ref,original,note,hands,-1.32,azimuth)
                        row["azimuth"]=azimuth
                        if opposite:
                            other=[.082,.149,.125,.11,1.28]
                            ref,note=separate(ref,original,hands,note,other,.195,1.36)
                            row["left"]=other
                        else:ref,note=widen(ref,original,hands,note,.195,wait_s=1.36)
                        if detour:
                            via=[.115,.18,.042,.30,1.54]
                            ref,note=join(ref,original,hands,note,via)
                            row.update(via=via,arrival_preserved=bool(note.get("arrival_unchanged",False)))
                        row["registered"]=first(p,raw,ref)
                        examine(p,q,ref,row)
                    except (ValueError,ArithmeticError,KeyError,RuntimeError) as exc:
                        row["failure"]=str(exc)[:112]
        return dict(frame=counts,results=checks,nominal_only=True,elapsed_s=monotonic()-start,
                    physics_steps=0,robot_output=False,motion_authorized=False)
    if bank:
        for alt in ((-.04,.12),(.0,.17),(.0,.22),(.04,.25),(.12,.25),(.12,.32),(.14,.2),(.20,.28)):
            roll=-1.32+alt[0]
            yaw_angle=alt[1]
            if monotonic()>start+160:break
            for height in (.106,.092,.122):
                if monotonic()>start+160:break
                row=dict(roll=roll,yaw=yaw_angle,height=height)
                checks.append(row)
                try:
                    ref,note=project(original,hands,[.146,.175,height,.16,2.45],.02)
                    ref,note=angle_pose(ref,original,note,hands,roll,yaw_angle)
                    ref,note=widen(ref,original,hands,note,.195,wait_s=1.36)
                    # No negative cache is shared between wrist headings.
                    trial=dict(index=len(checks),approval=False,registered=first(p,raw,ref))
                    examine(p,q,ref,trial)
                    row.update(trial,angle=note["initial_change_rad"])
                except (ValueError,ArithmeticError,KeyError,RuntimeError) as exc:
                    row["failure"]=str(exc)[:110]
        return dict(frame=counts,results=checks,nominal_only=True,elapsed_s=monotonic()-start,
                    physics_steps=0,robot_output=False,motion_authorized=False)
    for i,target in enumerate(options):
        ref,note=project(original,hands,target,.02)
        ref,note=angle_pose(ref,original,note,hands,-1.32)
        if i in left:ref,note=separate(ref,original,hands,note,left[i],.195,1.36)
        else:ref,note=widen(ref,original,hands,note,.195,wait_s=1.36)
        if i in right:ref,note=join(ref,original,hands,note,right[i])
        motion=sample_risk(p,raw,ref,cache)
        entry=dict(motion,index=i,registered=first(p,raw,ref))
        examine(p,q,ref,entry)
        checks.append(entry)
    return dict(frame=counts,advance=advance,yaw=yaw,world_displacement=displacement.tolist(),turn_adjustment=turn_adjustment,results=checks,matching_original_input_unverified=True,
             elapsed_s=monotonic()-start,physics_steps=0,motion_authorized=False,robot_output=False)


def angled(root,allow,oven):return run(root,allow,oven,turn_adjustment=-.24)


def reach(root,allow,oven):return run(root,allow,oven,advance=(.698,.106,-.086))

def lateral(root,allow,oven):return run(root,allow,oven,bank=True)

def narrower(root,allow,oven):return run(root,allow,oven,narrow=True)

def yaw_heading(root,allow,oven):return run(root,allow,oven,narrow=True,azimuth=.09)

def yaw_ingress(root,allow,oven):return run(root,allow,oven,narrow=True,azimuth=.09,detour=True)

def paired_ingress(root,allow,oven):
    return run(root,allow,oven,narrow=True,azimuth=.09,detour=True,opposite=True)
