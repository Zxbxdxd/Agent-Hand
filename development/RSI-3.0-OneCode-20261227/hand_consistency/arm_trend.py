"""Report request-space movement and public preview reserve beside execution outcome."""
import numpy as np
from .metrics import locate,tools,read,E,require
import json


def build():
    samples=[]
    for marker in sorted((E/"archive").glob("h??.json")):
        tag=marker.stem
        folder=locate(tag)
        m=read(marker)
        require(m["scope_closed"] and m["reverified"] and m['sha256']==read(folder/"vault.json")["archive"]["sha256"],"unknown receipt")
        log=tools(folder)
        phase=0
        seen_cup=False
        for j,r in enumerate(log):
            if r["skill"]=="generate_grasps" and r["args"].get("object_id")=="cup":seen_cup=True
            if r["skill"]!="move_bimanual" or not seen_cup:continue
            prev=log[j-1]
            q=r["args"]["segments"]
            if prev["skill"]!="preview_bimanual" or not all("delta_m" in s.get("right",{}) and
                   not set(s["right"])-{"use_measured","express","rotvec","delta_m"} and
                   s["right"].get("express")=="world" and not s.get("registration")for s in q):continue
            H=prev["output"]
            b=np.array(H["observation"]["robot"]["base_T"])[:3,:3]
            from scipy.spatial.transform import Rotation
            rotation=Rotation.identity()
            for step in q:
                rotation=Rotation.from_rotvec(np.asarray(step["right"].get("rotvec",[0.,0.,0.]))) * rotation
            shift=b.T@sum(np.array(x["right"]["delta_m"])for x in q)
            axes=b.T@rotation.as_rotvec()
            fit=[w["arm_clearance"]["right"]for w in H["plan_envelope"]]
            tight=min(fit,key=lambda s:s["min_rad"])
            phase+=1
            answer=r["output"]
            issue=(answer.get("tracking")or{}).get("obstruction")or{}
            samples.append(dict(tag=tag,stage=phase,call=j+1,primary_palm=any("left"in s for s in q),
                translation_base_mm=(1000*shift).round(5).tolist(),rotation_base_rad=axes.round(6).tolist(),
                reserve_rad=tight["min_rad"],limited_joint=tight["joint"],parts=len(q),
                completion=answer.get("execution_status","unreported"),issue=issue.get("reason")or answer.get("reason"),
                error_deg=issue.get("remaining_deg"),error_mm=issue.get("remaining_mm"),
                archive=m["sha256"]))
    groups=[]
    for phase in sorted({s['stage']for s in samples}):
        selected=[s for s in samples if s['stage']==phase]
        groups.append(dict(step=phase,actions=len(selected),completed=sum(x['completion']=='completed'for x in selected)))
    # Retrospective band from the first 91 slot numbers. Later slots
    # are tracked separately and cannot change the original selection.
    probe=[]
    for s in samples:
        if s["stage"]!=1 or not s["primary_palm"]:continue
        x,y,z=s["rotation_base_rad"]
        height=s["translation_base_mm"][2]
        if -.56<=x<=-.44 and -.17<=y<=.05 and .219<=z<=.26 and 4.8<=height<=26.3:
            probe.append(s)
    evaluation=[]
    for name,population in (("chosen_in_h01_h91",[s for s in probe if int(s["tag"][1:])<=91]),
                  ("later_observations",[s for s in probe if int(s["tag"][1:])>91])):
        evaluation.append(dict(group=name,slots=[s["tag"]for s in population],n=len(population),
                      finished=sum(s["completion"]=="completed"for s in population)))
    path=E/"checks/unladen-actions.json"
    alt=path.with_suffix(".part")
    alt.write_text(json.dumps(dict(steps=groups,samples=samples,scope="empty right wrist after first cup proposal",
         retrospective=evaluation,grasp_authorization=False,
         causal_conclusion=False,physical_grasp=None),indent=2,allow_nan=False)+"\n")
    alt.replace(path)
    return groups


if __name__=="__main__":print(build())
