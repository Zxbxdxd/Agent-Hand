"""Independent additive planning revision for the stock sim25w staging protocol."""
from contextlib import contextmanager
import base64
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import zlib

from lab import natural_start,oven_pool
from lab.trial import HOME,LAB,ROOT,SERVER,DEVICE,sha,data_hash,require,save,read
from lab.oven_pool import WORKER,WORKER_SHA,CAD,CAD_SHA

HERE=Path(__file__).resolve().parent
API=HOME/"agent_hand_v2"
TAG=os.environ.get("HAND_RC2_TAG","h01")
require(re.fullmatch("h[0-9]{2}",TAG),"candidate name")
VARIANT=HERE/"variants"/TAG
PROFILE=read(VARIANT/"profile.json")
GOAL="complete_oven" if PROFILE.get("scope")=="complete-oven" else "right_lift_hold"
require(sha(LAB/"oven_pool.py")=="9cc5f7527fcf44e15045ec2849e3cb062aea903deccaa0bd1003eb947b33953a",
        "base supervisor changed")
ACTIVE={"rsi_oven2/distance.py":HERE/"distance.py","rsi_oven2/precheck.py":HERE/"precheck.py"}
if PROFILE["provider"]=="agent_hand_v2":
    ACTIVE.update({"rsi_oven2/reach_bridge.py":HERE/"reach_bridge.py",
                   "rsi_oven2/synthesis.py":API/"synthesis.py","rsi_oven2/common.py":API/"common.py",
                   "rsi_code/contracts.py":ROOT/"src/rsi_code/contracts.py"})
else:
    require(PROFILE["provider"]=="B74","no provider fallback")


if PROFILE.get("near_leg") is True:
    ACTIVE["rsi_oven2/near_transit.py"]=HERE/"near_transit.py"


if PROFILE.get("geometry",{}).get("silhouette"):
    ACTIVE["rsi_oven2/optical_fit.py"]=HERE/"optical_fit.py"
if PROFILE.get("geometry",{}).get("wrist_preference"):
    ACTIVE["rsi_oven2/flexion.py"]=HERE/"flexion.py"

if PROFILE.get("block_hulls"):
    require(PROFILE.get("strict_hulls") is True,"full optical proof required")
    ACTIVE["rsi_oven2/block_bounds.py"]=HERE/"block_bounds.py"

if PROFILE.get("strict_hulls") is True:
    require(PROFILE.get("record_sweep") is True and PROFILE.get("geometry",{}).get("optical_offsets_deg"),"bound optical evidence needed")
    ACTIVE["rsi_oven2/clear_space.py"]=HERE/"clear_space.py"
    ACTIVE["rsi_oven2/precise_view.py"]=HERE/"precise_view.py"

if PROFILE.get("coherent_entry") is True:
    require(PROFILE.get("support_offset") is True,"wrist correction needed")
    ACTIVE["rsi_oven2/coherent.py"]=HERE/"coherent.py"

if PROFILE.get("support_offset") is True:
    require(PROFILE.get("contact_entry") is True,"must keep both support and contact checks")
    ACTIVE["rsi_oven2/support_offset.py"]=HERE/"support_offset.py"

if PROFILE.get("record_sweep") is True:
    ACTIVE["rsi_oven2/sweep_review.py"]=HERE/"sweep_review.py"
    ACTIVE["rsi_oven2/elbow.py"]=HERE/"elbow.py"

if PROFILE.get("geometry",{}).get("optical_offsets_deg"):
    for part in ("yaw_family","geometry_projection","optical_order"):
        ACTIVE["rsi_oven2/"+part+".py"]=HERE/(part+".py")
if PROFILE.get("contact_entry") is True:
    ACTIVE["rsi_oven2/open_path.py"]=HERE/"open_path.py"

LOCKED=PROFILE.get("matched_sampling",False)
if LOCKED:
    require(LOCKED is True and PROFILE["provider"]=="agent_hand_v2" and PROFILE.get("record_sweep") is True,
          "paired kinematics scope")
    for name in ("gradient_proof","profile_lock"):
        ACTIVE["rsi_oven2/"+name+".py"]=HERE/(name+".py")

SURFACE=PROFILE.get("fit_window_m")
if SURFACE is not None:
    require(SURFACE==.009 and PROFILE["geometry"].get("silhouette") and PROFILE.get("strict_hulls"),
         "unbound support screen")
    ACTIVE["rsi_oven2/surface_window.py"]=HERE/"surface_window.py"

BEND=PROFILE.get("empty_bend")
if BEND:
    require(BEND is True and PROFILE.get("align_grasp") is True,"missing alignment source")
    ACTIVE["rsi_oven2/lead_curve.py"]=HERE/"lead_curve.py"

ORIGIN=PROFILE.get("origin_proof")
if ORIGIN:
    require(ORIGIN is True and PROFILE.get("view_menu") and PROFILE.get("strict_hulls") is True,
            "no opening observation")
    ACTIVE["rsi_oven2/origin_proof.py"]=HERE/"origin_proof.py"

TANGENT=PROFILE.get("tangent")
if TANGENT:
    require(TANGENT is True and PROFILE.get("coherent_entry") and PROFILE["spread_fraction"]==.6 and
            PROFILE.get("strict_hulls") and PROFILE.get("block_hulls"),"unsupported tangent")
    ACTIVE["rsi_oven2/tangent.py"]=HERE/"tangent.py"

LEAD=PROFILE.get("align_grasp")
if LEAD:
    require(LEAD is True and PROFILE.get("view_menu") and PROFILE.get("strict_hulls") is True,
          "unbound pose suggestion")
    ACTIVE["rsi_oven2/lead_options.py"]=HERE/"lead_options.py"
WIDTH=PROFILE.get("free_width_m")
WAIT=PROFILE.get("width_start_s")
require((WIDTH is None)==(WAIT is None),"incomplete free width")
if WIDTH is not None:
    require(type(WIDTH) is float and .19<=WIDTH<=.245 and type(WAIT) is float and 1.<=WAIT<=1.85
            and PROFILE.get("fast_stance") is True and PROFILE.get("incline") is not None
            and PROFILE.get("empty_hand_routes"),"incomplete free hand input")
    ACTIVE["rsi_oven2/free_palm.py"]=HERE/"free_palm.py"

EARLY=PROFILE.get("left_entries",{})
if EARLY:
    require(WIDTH and isinstance(EARLY,dict) and len(EARLY)<=8 and
            len({tuple(v) for v in EARLY.values()})<=4 and all(
            str(i) in [str(k) for k in range(1,len(PROFILE["empty_hand_routes"])+1)] for i in EARLY),
            "left entry indexing")
    for row in EARLY.values():oven_pool.validate_waypoint(row)
    ACTIVE["rsi_oven2/early_left.py"]=HERE/"early_left.py"

RISE=PROFILE.get("clear_projection")
if RISE:
    require(RISE is True and PROFILE.get("sweep_rank") is True and ORIGIN,"no clearance-only proof")
    ACTIVE["rsi_oven2/column_route.py"]=HERE/"column_route.py"
DIVERSE=PROFILE.get("sweep_rank")
if DIVERSE:
    require(DIVERSE is True and BEND,"missing two-part checks")
    ACTIVE["rsi_oven2/lead_rank.py"]=HERE/"lead_rank.py"

AXIS=PROFILE.get("axis_fit")
LATE_AXIS=PROFILE.get("late_axis") is True
if LATE_AXIS:require(AXIS and PROFILE.get("early_axis") is False and DIVERSE,"separate alignment required")
if AXIS is not None:
    from .axis_fit import ANGLES,REDUCED
    short_axis=PROFILE.get("smaller_turn") is True
    require(not short_axis or LATE_AXIS,"short turn only after confirmed first alignment")
    wide_axis=PROFILE.get("distinct_axis_steps") is True
    if wide_axis:
        from .axis_fit import STEEP
        require(short_axis,"multi-position search only after measured alignment")
    approved_set=STEEP if wide_axis else (REDUCED if short_axis else ANGLES)
    reverse_axis=PROFILE.get("reverse_axis") is True
    if reverse_axis:
        from .axis_fit import BOTH
        require(wide_axis,"missing distinct calibrated orientation check")
        approved_set=BOTH
    center_turn=PROFILE.get("center_turn") is True
    if center_turn:
        from .axis_fit import CENTER
        require(reverse_axis and PROFILE.get("central_move") is True,"missing central approach")
        approved_set=CENTER
    require(AXIS==[list(row) for row in approved_set] and (PROFILE.get("early_axis") or LATE_AXIS) and BEND,
                 "unsigned orientation menu")
    ACTIVE["rsi_oven2/axis_fit.py"]=HERE/"axis_fit.py"

UNSENT=PROFILE.get("unsent_stance")
if UNSENT:
    require(UNSENT is True and PROFILE.get("registered_transit") and PROFILE.get("fast_stance"),
          "missing stance screen")
    ACTIVE["rsi_oven2/unsent.py"]=HERE/"unsent.py"

PIN_GAIT=PROFILE.get("record_stance")
if PIN_GAIT:
    require(PIN_GAIT is True and PROFILE.get("registered_transit"),"unbound stance")
    ACTIVE["rsi_oven2/record_stance.py"]=HERE/"record_stance.py"

BODIES=PROFILE.get("registered_transit")
if BODIES:
    require(BODIES is True and WIDTH and PROFILE.get("fast_stance"),"missing optical stance")
    ACTIVE["rsi_oven2/registered_transit.py"]=HERE/"registered_transit.py"
INGRESS=PROFILE.get("right_entries",{})
if INGRESS:
    require(WIDTH is not None and len(INGRESS)<=6 and isinstance(INGRESS,dict)
            and all(str(i) in [str(k) for k in range(1,len(PROFILE["empty_hand_routes"])+1)] for i in INGRESS),
            "right entry indexing")
    for row in INGRESS.values():oven_pool.validate_waypoint(row)
    ACTIVE["rsi_oven2/ingress.py"]=HERE/"ingress.py"

if PROFILE.get("independent_rotations") is True:
    require(PROFILE.get("reverse_axis") and LATE_AXIS,"missing measured orientation checks")
    ACTIVE["rsi_oven2/axis_bank.py"]=HERE/"axis_bank.py"

if PROFILE.get("opposite_links") is True:
    require(PROFILE.get("compact_entry") is True,"unbound entry screen")
    ACTIVE["rsi_oven2/opposite.py"]=HERE/"opposite.py"

if PROFILE.get("compact_entry") is True:
    require(PROFILE.get("local_fit_budget") and PROFILE.get("rank_shapes"),"missing entry preflight")
    ACTIVE["rsi_oven2/compact_entry.py"]=HERE/"compact_entry.py"

if PROFILE.get("rank_shapes") is True:
    require(PROFILE.get("empty_bend") is True and PROFILE.get("view_menu"),"unknown empty menu")
    ACTIVE["rsi_oven2/free_sweep_rank.py"]=HERE/"free_sweep_rank.py"

if PROFILE.get("local_fit_budget") is True:
    require(PROFILE.get("coherent_entry") is True,"missing original local fit")
    ACTIVE["rsi_oven2/fit_budget.py"]=HERE/"fit_budget.py"

if PROFILE.get("measured_opening") is True:
    require(ORIGIN and PROFILE.get("block_hulls") is True and PROFILE.get("matched_sampling") is True,
            "unbound measured opening")
    ACTIVE["rsi_oven2/occupied_interval.py"]=HERE/"occupied_interval.py"

MENU=PROFILE.get("view_menu")
if MENU is not None:
    require(PROFILE.get("block_hulls") is True and type(MENU) is list and 1<=len(MENU)<=28
            and all(type(row) is list and len(row)==6 and
                    all(type(n) in (int,float) and -.12<=n<=.12 for n in row[:3]) and
                    all(type(r) in (float,int) for r in row[3:]) and -.8<=row[3]<=-.4 and
                    -.2<=row[4]<=.25 and -.42<=row[5]<=.25 and sum(r*r for r in row[3:])<=.95**2
                    and .088**2<=sum(n*n for n in row[:3])<=.109**2
                    for row in MENU) and len({tuple(r) for r in MENU})==len(MENU),"unbound wrist options")
    for part in ("view_advice","view_direction"):
        ACTIVE["rsi_oven2/"+part+".py"]=HERE/(part+".py")

ROUTES=PROFILE.get("empty_hand_routes",[])
if ROUTES:
    require(isinstance(ROUTES,list) and 1<=len(ROUTES)<=8,"unexpected waypoint budget")
    for row in ROUTES:
        oven_pool.validate_waypoint(row)
    if PROFILE.get("fast_stance") is True:
        ACTIVE["rsi_oven2/palm_priority.py"]=HERE/"palm_priority.py"
    else:
        ACTIVE["rsi_oven2/palm_routes.py"]=HERE/"palm_routes.py"


INCLINE=PROFILE.get("incline")
AZIMUTH=PROFILE.get("azimuth",0.)
require(type(AZIMUTH) is float and -.71<=AZIMUTH<=.36 and (INCLINE is not None or AZIMUTH==0.),
        "unsupported finger-axis orientation")
if INCLINE is not None:
    require(ROUTES and PROFILE.get("fast_stance") is True and type(INCLINE) is float
            and -1.50<=INCLINE<=.84 and INCLINE!=0.,"out-of-bounds wrist orientation")
    ACTIVE["rsi_oven2/incline.py"]=HERE/"incline.py"


def replace(text,old,new):
    require(text.count(old)==1,"source mismatch "+old[:55])
    return text.replace(old,new)


def modules():
    raw={}
    for key,pin in oven_pool.OBSERVATIONS.items():
        p=HOME/"rsi3_harness"/Path(key).name
        require(sha(p)==pin,"changed original "+key)
        raw[key]=p.read_text()
    raw.update({k:p.read_text() for k,p in ACTIVE.items()})
    if PROFILE.get("contact_entry") is True:
        # The V2 observation extension may expose unapproved hypotheses.
        # Never turn a previous rejection into an authorization.
        key="rsi_oven2/entry_geometry.py"
        text=replace(raw[key],"    verified={}","    verified={}\n    open_options=[]")
        text=replace(text,
            "        return check_entry(context,raw,start,verified[cid],until)",
            "        result=check_entry(context,raw,start,verified[cid],until)\n"
            "        if variant.get('optimize'):\n"
            "            from .open_path import propose\n"
            "            candidate=propose(raw,side,reg,offer,result)\n"
            "            if candidate is not None:open_options.append(candidate)\n"
            "        return result")
        text=replace(text,"directions.append(dict(name='local_fit',rise=.5,lateral=.5,optimize=True))",
                "directions.insert(1,dict(name='local_fit',rise=.65,lateral=-.9,turn=.15,optimize=True))")
        raw["rsi_oven2/approach_v2.py"]=replace(text,"    if rank['suggestions']:",
                     "    rank['open_hypotheses']=open_options\n    if rank['suggestions']:")

    if PROFILE.get("support_offset") is True:
        key="rsi_oven2/approach_v2.py"
        raw[key]=replace(raw[key],"    rank['open_hypotheses']=open_options",
            "    rank['open_hypotheses']=open_options\n"
            "    from .support_offset import registered_options\n"
            "    rank['wrist_hypotheses']=registered_options(registry,request,candidates,reg,patch,context['workspace'])")
    if PROFILE.get("coherent_entry") is True:
        key="rsi_oven2/approach_v2.py"
        text=replace(raw[key],"    open_options=[]",
            "    open_options=[]\n"
            "    from .support_offset import registered_options\n"
            "    pending=registered_options(registry,request,candidates,reg,patch,context['workspace'])\n"
            "    delta_for={o['candidate']:np.asarray(o['delta_m']) for o in pending}")
        text=replace(text,"    from .support_offset import registered_options\n"
            "    rank['wrist_hypotheses']=registered_options(registry,request,candidates,reg,patch,context['workspace'])",
            "    rank['wrist_hypotheses']=pending")
        text=replace(text,"            offer=search(raw,source,now,reg,patch,context['shoulder'],limits,until,hand=hand,\n"
            "                         collision=context['collision'],seed=start)",
            "            from .coherent import fit as refit_opening\n"
            "            offer=refit_opening(search,raw,reg,source,now,patch,context['shoulder'],limits,until,\n"
            "                         hand,context['collision'],start,delta_for.get(cid,np.zeros(3)))")
        text=replace(text,"def check_entry(context,raw,seed,intent,deadline):",
                          "def check_entry(context,raw,seed,intent,deadline,adjustment=None):")
        text=replace(text,"        result=check_entry(context,raw,start,verified[cid],until)",
                      "        result=check_entry(context,raw,start,verified[cid],until,delta_for.get(cid))")
        raw[key]=replace(text,"    for n,(begin,goal,u,v) in enumerate(((start,pre,context['prescribed'],opening),(pre,end,opening,closed)),1):",
                      "    if adjustment is not None:\n"
                      "        pre[:3,3]+=adjustment\n"
                      "        end[:3,3]+=adjustment\n"
                      "    for n,(begin,goal,u,v) in enumerate(((start,pre,context['prescribed'],opening),(pre,end,opening,closed)),1):")
    if "spread_fraction" in PROFILE:
        value=PROFILE["spread_fraction"]
        require(type(value) is float and 0.<=value<=1. and PROFILE.get("coherent_entry") is True,"support spread")
        key="rsi_oven2/approach_v2.py"
        marker="pending=registered_options(registry,request,candidates,reg,patch,context['workspace'])"
        raw[key]=replace(raw[key],marker,marker[:-1]+",reserve_fraction="+repr(value)+")")
    if TANGENT:
        key="rsi_oven2/approach_v2.py"
        marker="pending=registered_options(registry,request,candidates,reg,patch,context['workspace'],reserve_fraction=0.6)"
        raw[key]=replace(raw[key],marker,marker[:-1]+",source=source,hand=hand)")
        key="rsi_oven2/support_offset.py"
        text=replace(raw[key],"workspace,*,reserve_fraction=0.):",
                    "workspace,*,reserve_fraction=0.,source=None,hand=None):")
        raw[key]=replace(text,'        plan=dict(value,candidate=cid,',
            '        from .tangent import refine\n'
            '        candidate_value=refine(workspace,reg,parent,hand,source,patch,value,limit,guard=0.)\n'
            '        plan=dict(candidate_value,candidate=cid,')
        raw[key]=replace(raw[key],'basis="observed_support_and_registered_optical_ray")',
                'basis="support_ray_and_tangent" if candidate_value["tangent"] else "observed_support_and_registered_optical_ray")')
    if PROFILE.get("block_hulls"):
        item="rsi_oven2/precise_view.py"
        code=replace(raw[item],"from . import clear_space","from . import block_bounds")
        raw[item]=replace(code,"clear_space.decline_on_error(","block_bounds.checked(")
    if WIDTH is not None:
        key="rsi_oven2/palm_priority.py"
        marker="            if (ref.n!=original.n or ref.transfers!=original.transfers or ref.held or"
        raw[key]=replace(raw[key],marker,
                "            from .free_palm import widen\n"
                "            try:\n"
                "                ref,proof=widen(ref,original,hands,proof,"+repr(WIDTH)+",wait_s="+repr(WAIT)+")\n"
                "            except ValueError as exc:\n"
                "                if str(exc) not in ('unsupported palm waypoint','excessive initial palm motion'):raise\n"
                "                report.append(dict(index=i,reason=str(exc)))\n"
                "                continue\n"+marker)
    if EARLY:
        key="rsi_oven2/palm_priority.py"
        marker="                ref,proof=widen(ref,original,hands,proof,"+repr(WIDTH)+",wait_s="+repr(WAIT)+")"
        raw[key]=replace(raw[key],marker,
            "                early="+repr(EARLY)+"\n"
            "                if str(i) in early:\n"
            "                    from .early_left import separate\n"
            "                    ref,proof=separate(ref,original,hands,proof,early[str(i)],"+repr(WIDTH)+","+repr(WAIT)+")\n"
            "                else:\n    "+marker)
    if PIN_GAIT:
        key="rsi_oven2/observed_stance.py"
        marker="    hint=stance_sweep_hint(host.workspace,host,q,reference)"
        raw[key]=replace(raw[key],marker,"    from .record_stance import record\n"
                     "    record(host,q,reference)\n"+marker)
    if BODIES:
        key="rsi_oven2/palm_priority.py"
        text=replace(raw[key],"            report.append(dict(index=i,**trial))",
             "            from .registered_transit import first as on_registered\n"
             "            trial['registered']=on_registered(p,measured,ref)\n"
             "            report.append(dict(index=i,**trial))")
        text=replace(text,'            key=(trial["sample_hits"],i)',
                    '            key=(int(bool(trial["registered"]))*1000000+trial["sample_hits"],i)')
        raw[key]=replace(text,'            if not trial["sample_hits"]:break',
                 '            if not trial["sample_hits"] and trial["registered"] is None:break')
    if UNSENT:
        key="rsi_oven2/palm_priority.py"
        text=replace(raw[key],'            if not trial["sample_hits"] and trial["registered"] is None:break',
               '            from .unsent import examine,choose\n'
               '            if not trial["sample_hits"] and trial["registered"] is None:\n'
               '                if examine(p,q,ref,report[-1]):break')
        raw[key]=replace(text,"        (_,chosen),selected,proof=min(ranking,key=lambda row:row[0])",
                            "        chosen,selected,proof=choose(p,q,ranking,report,deadline)")
    if INGRESS:
        key="rsi_oven2/palm_priority.py"
        marker="            if (ref.n!=original.n or ref.transfers!=original.transfers or ref.held or"
        raw[key]=replace(raw[key],marker,
             "            entries="+repr(INGRESS)+"\n"
             "            if str(i) in entries:\n"
             "                from .ingress import join\n"
             "                try:\n"
             "                    ref,proof=join(ref,original,hands,proof,entries[str(i)])\n"
             "                except ValueError as exc:\n"
             "                    if str(exc) not in ('unsupported palm waypoint','excessive initial palm motion','different free hand attitudes'):raise\n"
             "                    report.append(dict(index=i,reason=str(exc)))\n"
             "                    continue\n"+marker)
    if PIN_GAIT and UNSENT:
        key="rsi_oven2/palm_priority.py"
        marker="            trial=sample_risk(p,measured,ref,cache)"
        raw[key]=replace(raw[key],marker,
            "            if i==0:\n"
            "                from .record_stance import record as record_input\n"
            "                record_input(p,q,ref,candidate=True)\n"+marker)
    if MENU:
        key="rsi_oven2/view_advice.py"
        raw[key]=replace(raw[key],"MENU=()","MENU="+repr(MENU))
    if LEAD:
        key="rsi_oven2/view_advice.py"
        marker='                assessment["environment"]["empty_reference"]=hint'
        raw[key]=replace(raw[key],marker+"\n",marker+"\n"
             "                if not assessment.get('arm_issues') and 'body_clearance' not in assessment['issues']:\n"
             "                    from .lead_options import options\n"
             "                    try:\n"
             "                        hint['alignment']=options(self,p,current,hint['candidate'])\n"
             "                    except (ValueError,IndexError,KeyError,ArithmeticError,np.linalg.LinAlgError) as exc:\n"
             "                        hint['alignment_unavailable']=type(exc).__name__\n")
    if RISE:
        key="rsi_oven2/view_advice.py"
        marker='                assessment["environment"]["empty_reference"]=hint'
        raw[key]=replace(raw[key],marker+"\n",marker+"\n"
          "                if 'body_clearance' not in assessment['issues']:\n"
          "                    from .column_route import advise\n"
          "                    try:\n"
          "                        hint['free_height']=advise(self,p,current,hint['candidate'])\n"
          "                    except (ArithmeticError,ValueError,KeyError,IndexError,np.linalg.LinAlgError) as exc:\n"
          "                        hint['height_unavailable']=type(exc).__name__\n")
    if SURFACE is not None:
        key="rsi_oven2/reach_bridge.py"
        raw[key]=replace(raw[key],'            context=measured(ws.visibility,mask["mask"],scene.world)',
            "            from .surface_window import window\n"
            "            roi,audit=window(ws.visibility,mask['mask'],scene.world,mask['bounds'],reserve="+repr(SURFACE)+")\n"
            "            if audit['eligible']<24 or audit['eligible']<.65*audit['input_count']:\n"
            "                raise ValueError('insufficient bound target support')\n"
            "            context=measured(ws.visibility,roi,scene.world)\n"
            "            context[2]['cost_support']=audit\n"
            "            import json\n"
            "            with (host.out/'target-support.jsonl').open('a') as stream:\n"
            "                stream.write(json.dumps(dict(audit,frame_id=host.frame,request=request['object_id']),allow_nan=False)+'\\n')\n")
    if AXIS:
        if short_axis:
            raw["rsi_oven2/axis_fit.py"]+="\nANGLES=tuple(tuple(s) for s in "+("CENTER" if center_turn else "BOTH" if reverse_axis else "STEEP"if wide_axis else "REDUCED")+")\n"
        key="rsi_oven2/lead_options.py"
        marker="    passed=[]"
        raw[key]=replace(raw[key],marker,
                ("    if -.162<local[1]<-.063:\n" if LATE_AXIS else "    if local[1]<-.162:\n")+
                "        from .axis_fit import reorient\n"
                "        positions=reorient(ws,base,H,goal,measured,via,end,positions,deadline=t+.78*limit_s)\n"+marker)
        if wide_axis:
            raw[key]=replace(raw[key],"    passed=[]","    from .axis_fit import cover\n    positions=cover(positions)\n    passed=[]")
    if PROFILE.get("early_axis"):
        require(BEND and WIDTH is not None and LEAD,"early axis requires free pair and reference")
        key="rsi_oven2/lead_options.py"
        raw[key]=replace(raw[key],"-.162<local[1]<-.063","-.250<local[1]<-.063")
    if BEND:
        key="rsi_oven2/lead_options.py"
        marker='    return dict(schema="open-axis/1",frame_id=p.frame,candidate=key,side="right",'
        raw[key]=replace(raw[key],marker,
             "    from .lead_curve import select\n"
             "    passed=select(ws,base,H,measured,shoulder,passed,deadline=t+.56)\n"+marker)
    if DIVERSE:
        key="rsi_oven2/lead_options.py"
        marker="    from .lead_curve import select"
        text=replace(raw[key],"len(passed)>=5:break","len(passed)>=40:break")
        raw[key]=replace(text,marker,
              "    from .lead_rank import score as order_paths\n"
              "    passed=order_paths(ws,base,H,measured,passed,t+.51)\n"+marker)
        key="rsi_oven2/lead_curve.py"
        text=replace(raw[key],"    return output",
            "    if bends and direct and len(output)>1:\n"
            "        straight=direct[0]\n"
            "        if not any(v['via'] is None for v in output[:2]):\n"
            "            output=[output[0],straight]+[v for v in output[1:] if v is not straight]\n"
            "    return output[:5]")
        raw[key]=text
    if ORIGIN:
        key="rsi_oven2/view_advice.py"
        marker='                assessment["environment"]["empty_reference"]=hint'
        raw[key]=replace(raw[key],marker+"\n",marker+"\n"
             "                from . import origin_proof,geometry_projection\n"
             "                measured=current[0][self.groups['right','hand']]\n"
             "                hint['origin_conflict']=origin_proof.first(self.visibility,self,'right',measured,geometry_projection)\n")
    if PROFILE.get("central_move") is True:
        require(PROFILE.get("independent_rotations") is True and PROFILE.get("late_axis") is True,
                "need an empty measured start")
        key="rsi_oven2/axis_bank.py"
        src=raw[key]
        require(src.count("def enumerate_moves(")==src.count("def toward_center(")==1,"wrong wrist bank")
        raw[key]=src[:src.index("def enumerate_moves(")]+"def enumerate_moves("+src.split("def toward_center(")[1]
    if PROFILE.get("independent_rotations") is True:
        key="rsi_oven2/lead_options.py"
        text=raw[key]
        require(text.count("def proposals(")==text.count("def options(")==1,"unknown palm proposal code")
        # Displacements are evaluated with their actual declared rotation
        # by reorient(). Suppress no preview, only the unrelated seed filter.
        raw[key]=text[:text.index("def proposals(")]+(
             "def proposals(ws,base,H,target,measured,entry,closing,limit):\n"
             "    from .axis_bank import enumerate_moves\n"
             "    return enumerate_moves(base,H) if monotonic()<limit else []\n\n")+text[text.index("def options("):]
    if PROFILE.get("opposite_links") is True:
        key="rsi_oven2/approach_v2.py"
        raw[key]=replace(raw[key],"        overlap=kernel.overlap(lo,hi,other.min((0,1)),other.max((0,1)))",
             "        from .opposite import per_link\n        overlap=per_link(kernel,lo,hi,other)")
    if PROFILE.get("compact_entry") is True:
        key="rsi_oven2/approach_v2.py"
        raw[key]=replace(raw[key],"from .coherent import fit as refit_opening",
                         "from .compact_entry import choose as refit_opening")
        raw[key]=replace(raw[key],"hand,context['collision'],start,delta_for.get(cid,np.zeros(3)))",
                "hand,context['collision'],start,delta_for.get(cid,np.zeros(3)),context['workspace'])")
    if PROFILE.get("rank_shapes") is True:
        key="rsi_oven2/view_direction.py"
        mark="    ranking=compare(ws,measured,np.asarray(base),np.asarray(palm),via,end,menu,deadline=t+.48)"
        raw[key]=replace(raw[key],mark,mark+"\n    from .free_sweep_rank import attach\n"
                "    ranking=attach(ws,measured,base,palm,menu,ranking,t+.48)")
    if PROFILE.get("local_fit_budget") is True:
        key="rsi_oven2/entry_rank.py"
        raw["rsi_oven2/entry_fit_rank.py"]=replace(raw[key],"        until=min(deadline,now+(deadline-now)/max(1,left))",
           "        from .fit_budget import until as apportion\n"
           "        until=apportion(now,deadline,todo[j:j+left])\n"
           "        row['slice_s']=until-now")
        key="rsi_oven2/approach_v2.py"
        raw[key]=replace(raw[key],"from .entry_rank import rank_entries, fingerprint, current",
           "from .entry_fit_rank import rank_entries, fingerprint, current")
        raw[key]=replace(raw[key],"    rank['open_hypotheses']=open_options",
           "    from .fit_budget import completed\n"
           "    rank['open_hypotheses']=completed(rank,open_options)")
    if PROFILE.get("measured_opening") is True:
        item="rsi_oven2/precise_view.py"
        mark='        self.evidence=dict(side=self.side,segment=self.segment,broad=deepcopy(raw),certificate=verdict,'
        raw[item]=replace(raw[item],mark,
           "        from .occupied_interval import review\n"
           "        verdict=review(self.ws,self.prior,self.side,self.segment,boxes,pad,measured,verdict,\n"
           "                       geometry_projection,_box_axes,self.deadline)\n"+mark)
        item="rsi_oven2/view_advice.py"
        mark="                hint['origin_conflict']=origin_proof.first(self.visibility,self,'right',measured,geometry_projection)\n"
        raw[item]=replace(raw[item],mark,mark+
           "                if not hint['origin_conflict']:\n"
           "                    from .occupied_interval import hint as suggest_ray\n"
           "                    hint['lens_ray']=suggest_ray(self.visibility,current,self.frame,hint['candidate'])\n")
    if PROFILE.get("digit_path_rank") is True:
        require(PROFILE.get("rank_shapes") is True and PROFILE.get("matched_sampling") is True,
                "unbound phase input")
        from .candidate_rank import update
        raw=update(raw,(HERE/"digit_screen.py").read_text(),replace)
    for key,text in raw.items():
        compile(text,key,"exec")
    return raw


OBSERVATIONS={k:data_hash(s.encode()) for k,s in modules().items()}
WORK_EDITS=[]
if PROFILE.get("record_sweep") is True:
    WORK_EDITS.append(("        from .probe import Workspace, reference_sample, segment_evidence",
                       "        from .probe import reference_sample, segment_evidence\n        from .sweep_review import Workspace"))
if PROFILE.get("contact_entry") is True:
    WORK_EDITS.append(("                from .entry_geometry import guide_entry",
                       "                from .approach_v2 import guide_entry"))
if PROFILE["provider"]=="agent_hand_v2":
    WORK_EDITS.append(('        self.solver = x.hand(x.hands, folder / "candidates")',
                      '        from .reach_bridge import Geometry\n'
                      '        self.solver = Geometry(self,x.hand(x.hands,folder / "candidates"),folder / "candidates",'
                      +repr(PROFILE["geometry"])+')'))
if PROFILE.get("near_leg") is True:
    WORK_EDITS.append(("            from .transit import for_approach",
                       "            from .near_transit import for_approach"))
if ROUTES:
    WORK_EDITS.append(("            reference = self._stance_submitted\n            self.stance_report = self.during(",
       "            if hand_input is not None:\n"
       "                from .palm_routes import select as choose_palms\n"
       "                before = self.sense()['hands']\n"
       "                self._stance_submitted, hand_input = self.during('stance_clearance',lambda: choose_palms(\n"
       "                    self,q,reference,self._stance_submitted,hand_input,before,"+repr(ROUTES)+",1.75))\n"
       "            reference = self._stance_submitted\n            self.stance_report = self.during("))
if ROUTES and PROFILE.get("fast_stance") is True:
    WORK_EDITS.append(("                from .palm_routes import select as choose_palms",
                       "                from .palm_priority import select as choose_palms"))
if INCLINE is not None:
    WORK_EDITS.append(("hand_input,before,"+repr(ROUTES)+",1.75))",
                       "hand_input,before,"+repr(ROUTES)+",1.75,incline="+repr(INCLINE)+",azimuth="+repr(AZIMUTH)+"))"))
if PROFILE.get("strict_hulls") is True:
    WORK_EDITS.append(("        from .sweep_review import Workspace",
                       "        from .precise_view import Workspace"))
CAD_EDITS=[
    ('        self.hulls = [\n            BodyClearance(self.k, side, [], shoulders=True) for side in range(2)',
     '        from .distance import guarded\n        SafetyHull=guarded(BodyClearance)\n'
     '        self.hulls = [\n            SafetyHull(self.k, side, [], shoulders=True) for side in range(2)'),
    ('        def prepare():\n            parts = self.plan(rows, snap, q, table)',
     '        from . import precheck\n        stamp=precheck.begin(self,rows,bindings,preview,snap)\n'
     '        def prepare():\n            parts = self.plan(rows, snap, q, table)'),
    ('                if not preview and assessment["arm_issues"]:',
     '                precheck.report(self,stamp,assessment,parts)\n                if not preview and assessment["arm_issues"]:'),
    ('        parts, paths, assessment = p.during("preview" if preview else "plan", prepare)',
     '        try:\n            parts, paths, assessment = p.during("preview" if preview else "plan", prepare)\n'
     '        except Exception as error:\n            precheck.failure(self,stamp,error)\n            raise')
]

if MENU:
    WORK_EDITS.append(("        from .precise_view import Workspace",
                       "        from .view_advice import Workspace"))
    marker="        stamp=precheck.begin(self,rows,bindings,preview,snap)"
    CAD_EDITS.append((marker,marker+"\n        self._hint_origin=(snap['base_T'],snap['hands']['right']['fk']) if preview else None"))


if LOCKED:
    entry="        stamp=precheck.begin(self,rows,bindings,preview,snap)"
    CAD_EDITS.extend([
      (entry,entry+"\n        from . import profile_lock\n"
                   "        profile_lock.open_plan(self,stamp,q)\n"
                   "        stamp['planning_input']['finger_start']=deepcopy(snap['finger_origin'])"),
      ("        limits = RobotSeparation(self.hulls, prev, guarded=guarded)",
       "        from .gradient_proof import supplement\n"
       "        from .profile_lock import parameterize as bound_sampling\n"
       "        limits = supplement(RobotSeparation)(self.hulls, prev, guarded=guarded)"),
      ("            body, bases, parameters, rates = parameterize(\n"
       "                k, knots, samples, count, indices\n            )",
       "            body, bases, parameters, rates = bound_sampling(\n"
       "                self, n, parameterize, k, knots, samples, count, indices\n            )"),
      ("            if not n and seed_error:",
       "            note['_solver_trace']=dict(deepcopy(limits.audit),knot_count=len(knots),requested_ticks=count,\n"
       "                     peak_speed=rates['max_speed_rad_s'],peak_accel=rates['max_accel_rad_s2'],\n"
       "                     peak_jerk=rates['max_jerk_rad_s3'],guarded=bool(guarded))\n"
       "            if not n and seed_error:"),
      ("                precheck.report(self,stamp,assessment,parts)",
       "                profile_lock.check_plan(self,stamp,assessment,parts)\n"
       "                precheck.report(self,stamp,assessment,parts)"),
    ])


def edits(original,changes,key):
    text=original.decode()
    for k,v in changes:
        text=replace(text,k,v)
    compile(text,key,"exec")
    return text.encode()


def observation_worker(original,params):
    return edits(oven_pool.observation_worker(original,params),WORK_EDITS,WORKER)


def cad_preview(original):
    return edits(oven_pool.cad_preview(original),CAD_EDITS,CAD)


DECODE="""    import base64,zlib
    compressed=base64.b64decode(plan['observation_sources'],validate=True)
    zdec=zlib.decompressobj()
    uncompressed=zdec.decompress(compressed,512*1024)
    check(zdec.eof and not zdec.unused_data and not zdec.unconsumed_tail,'invalid compressed module set')
    extra=json.loads(uncompressed)
"""


CODEC=PROFILE.get("source_codec","zlib")
require(CODEC in ("zlib","xz-1","xz-3","xz-4","xz-6"),"unknown observer encoding")
XZ=CODEC!="zlib"
LZ_LEVEL=int(CODEC[-1]) if XZ else 1

DECODE_XZ="""    import base64,lzma
    compressed=base64.b64decode(plan['observation_sources'],validate=True)
    zdec=lzma.LZMADecompressor(format=lzma.FORMAT_XZ,memlimit=8*1024*1024)
    uncompressed=zdec.decompress(compressed,max_length=512*1024+1)
    check(zdec.eof and not zdec.unused_data and len(uncompressed)<=512*1024,'invalid compressed module set')
    extra=json.loads(uncompressed)
"""


def supervisor():
    raw=natural_start.supervisor("putin_oven2").decode()
    raw=raw[:raw.index("OBSERVATIONS = {")]+"OBSERVATIONS = "+repr(OBSERVATIONS)+"\n"+raw[raw.index("DEVICE = "):]
    raw=replace(raw,"    extra=plan['observation_sources']\n",DECODE_XZ if XZ else DECODE)
    raw=replace(raw,"        write(new/'sources'/version/key,extra[key].encode())",
                "        (new/'sources'/version/key).parent.mkdir(parents=True,exist_ok=True)\n"
                "        write(new/'sources'/version/key,extra[key].encode())")
    for k,v in ((WORKER,WORK_EDITS),(CAD,CAD_EDITS)):
        anchor="    compile(data,WORKER,'exec')" if k==WORKER else "    compile(source,CAD,'exec')"
        text='data.decode()' if k==WORKER else 'source'
        final='data=text.encode()' if k==WORKER else 'source=text'
        block="    text="+text+"\n    for k,v in "+repr(v)+":\n        check(text.count(k)==1,'planning source mismatch')\n        text=text.replace(k,v)\n    "+final+"\n"
        raw=replace(raw,anchor,block+anchor)
    compile(raw,"a4_pool.py","exec")
    require(len(raw.encode())<120000,"supervisor size")
    return raw.encode()


def compressed_sources(extra):
    # Keep the related approach/entry modules adjacent in the dictionary
    # window. Confirm exact reconstruction before sending the signed packet.
    order=sorted(extra,key=lambda name:(name.replace("approach_v2","entry_geometry"),name))
    data=json.dumps({key:extra[key] for key in order},separators=(",",":"),ensure_ascii=True).encode()
    require(len(data)<=512*1024,"decompressed source limit")
    if XZ:
        import lzma
        if LZ_LEVEL==6:
            # Full source, bounded dictionary. A larger encoder window cannot
            # help when the entire signed set is at most 512 KiB.
            packed=lzma.compress(data,format=lzma.FORMAT_XZ,filters=[
                {"id":lzma.FILTER_LZMA2,"dict_size":512*1024,"preset":LZ_LEVEL}])
        else:
            packed=lzma.compress(data,format=lzma.FORMAT_XZ,preset=LZ_LEVEL)
        decoded=lzma.decompress(packed,format=lzma.FORMAT_XZ,memlimit=8*1024*1024)
    else:
        packed=zlib.compress(data,9)
        decoded=zlib.decompress(packed)
    require(json.loads(decoded)==extra,"source compression mismatch")
    return base64.b64encode(packed).decode()


def payload(binding,inventory,release,folder=None):
    from rsi3_harness import sim_log
    diagnostics=sim_log.snapshot(binding["diagnostic_harness"])
    require(all(Path(key).name not in diagnostics or diagnostics[Path(key).name][1]==v
                for key,v in OBSERVATIONS.items()),"unversioned planning/diagnostic name collision")
    extra=modules() if folder is None else {k:(folder/Path(k).name).read_text() for k in OBSERVATIONS}
    require(all(data_hash(v.encode())==OBSERVATIONS[k] for k,v in extra.items()) and
            binding["observations"]==OBSERVATIONS,"private observer drift")
    packet=compressed_sources(extra)
    data=(json.dumps(dict(binding,inventory=inventory,release=release,observation_sources=packet))+"\n").encode()
    require(len(data)<131072,"original packet limit")
    return data


def snapshot(folder,binding,snapshots):
    pose=binding["natural_start"]
    raw=supervisor()
    require(data_hash(raw)==binding["supervisor"],"supervisor drift")
    with (folder/"a4_pool.py").open("xb") as f:
        f.write(raw)
    snapshots.pop("a4_pool.py")
    snapshots["pool_base.py"]=(LAB/"oven_pool.py",pose["base_supervisor"])
    snapshots["natural_start.py"]=(LAB/"natural_start.py",pose["source_sha256"])
    save(folder/"initial-posture.json",pose)
    for key,body in modules().items():
        p=folder/Path(key).name
        if p.name in snapshots:
            require(snapshots[p.name][1]==OBSERVATIONS[key],"module collision")
            continue
        with p.open("xb") as f:f.write(body.encode())
        require(sha(p)==binding["observations"][key],"module pin")
    for k,pin in binding["review_sources"].items():
        snapshots["review-"+k]=(HERE/k,pin)
    snapshots["review-profile.json"]=(VARIANT/"profile.json",binding["profile_sha256"])


@contextmanager
def sensor(folder,binding,inventory,release):
    from rsi_chair_mobile.launch import SSH
    raw=(folder/'a4_pool.py').read_bytes()
    require(raw==supervisor() and data_hash(raw)==binding['supervisor'],'unbound private host')
    message=payload(binding,inventory,release,folder)
    cmd=f'cd {SERVER} && exec python3 -ISB -c '+shlex.quote(raw.decode())
    with (folder/'provider.log').open('xb') as err,(folder/'provider.jsonl').open('xb') as events:
        proc=subprocess.Popen([*SSH,cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err)
        def event(phase):
            line=proc.stdout.readline(32768)
            require(line,'provider closed, see provider.log')
            events.write(line)
            events.flush()
            row=json.loads(line)
            require(row['pool']==binding['pool'] and row['phase']==phase,'provider protocol')
            return row
        try:
            proc.stdin.write(message)
            proc.stdin.flush()
            require(event('staged')['release']==binding['release_sha'],'deployment drift')
            ready=event('ready')
            require(ready['device']==DEVICE and ready['providers']==['sam3','wapr'],'vision binding')
            yield proc
        finally:
            proc.stdin.close()
            code=proc.wait(timeout=370)
            try:
                require(code==0 and event('closed')['provider_exit']==0,'provider exit')
            finally:
                proc.stdout.close()
