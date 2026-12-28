"""Compare long unloaded stance requests with their measured stop feedback."""
from collections import Counter
import json
from .metrics import E,T,read,locate,tools,require
import numpy as np


def build():
    names=[x['joint_name'].split("/")[-1]for x in read(T/"examples/oven-static-axes.json")['axes'][:29]]
    require(len(set(names))==29,"body axes")
    data=[]
    for f in sorted((E/"archive").glob("h??.json")):
        mark=read(f)
        p=locate(f.stem)
        require(mark['scope_closed'] and mark['reverified'] and
                read(p/"vault.json")["archive"]["sha256"]==mark['sha256'],"stale evidence")
        z=tools(p)
        tr=read(p/"public-trace.json")
        for j,r in enumerate(z):
            if (r["skill"]!="change_stance" or r["args"].get("held") or
                 np.linalg.norm(r["args"]["xy_m"])<.50):continue
            ev=r['output']
            info=ev.get("transit_input")or{}
            if not tr[j].get('advanced') or "actual_xy_m" not in tr[j]:continue
            row=dict(tag=f.stem,call=j+1,requested_xy_m=r["args"]["xy_m"],
                    requested_yaw=r["args"]["yaw_rad"],observed_xy_m=tr[j]["actual_xy_m"],
                    observed_yaw=tr[j]["actual_yaw_rad"],index=info.get("route_index"),waypoint=info.get('waypoint'),
                    archive=mark["sha256"],stop=read(p/"offline-audit.json").get("outcome",{}).get("reason"),peak=[])
            for k in range(j,len(z)):
                if k>j and z[k]["skill"]!="hold":break
                rb=z[k]["output"]["observation"]["robot"]
                speed=np.array(rb['dq_rad_s'])
                require(speed.shape==(29,) and np.isfinite(speed).all(),"missing joint feedback")
                top=int(abs(speed).argmax())
                row["peak"].append(dict(call=k+1,time_s=rb['time_s'],axis=names[top],abs_rad_s=float(abs(speed[top]))))
            data.append(row)
    target=E/"checks/arrival-feedback.json"
    temp=target.with_suffix(".part")
    temp.write_text(json.dumps(dict(long_stances=data,source="public velocity outputs and measured stance",
           new_exposures=0,motion_authorized=False),indent=2,allow_nan=False)+"\n")
    temp.replace(target)
    return data


if __name__=="__main__":
    print([(x["tag"],x["index"],[(v["axis"],round(v["abs_rad_s"],4))for v in x["peak"]]) for x in build()[-3:]])
