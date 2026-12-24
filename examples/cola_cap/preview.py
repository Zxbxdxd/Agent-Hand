"""One explicit RGB-D observation of a static task state and a separate third-person illustration."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import mujoco as mj


def preview(h, out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    # Offboard view for reviewing the workcell, unavailable to the controller.
    view=mj.MjvCamera()
    view.lookat[:]=[.17,0,.69]
    view.azimuth, view.elevation, view.distance=126.,-16.,2.20
    opt=mj.MjvOption()
    opt.geomgroup[3:]=0
    opt.sitegroup[:]=0
    with mj.Renderer(h.m,height=906,width=1350) as renderer:
        renderer.update_scene(h.d,camera=view,scene_option=opt)
        Image.fromarray(renderer.render()).save(out/"workcell.png")
    obs=h.observe("initial_stand")
    meta=obs["camera"]
    rgb=obs["rgb"]
    z=obs["depth_m"]
    if rgb.shape!=(1920,1088,3) or z.shape!=(1920,1088) or meta["calibration_qualified"]:
        raise ValueError("Insight9 shape or binding")
    Image.fromarray(rgb).save(out/"rgb.png")
    np.savez_compressed(out/"depth.npz",depth_m=z)
    (out/"frame.json").write_text(json.dumps({k:v for k,v in obs.items() if k not in ("rgb","depth_m")},indent=2)+"\n")
    audit=projection(h,meta,z)
    try:h.observe("stationary_repeat")
    except ValueError:pass
    else:raise ValueError("unmoved camera guard")
    return audit


def projection(h, meta, z):
    # Private FOV check using only this exposure. Match depths to the first
    # visible surface along each pixel ray, not the interior centre of a bottle.
    audit={}
    cam=np.linalg.inv(meta["world_T_camera"])
    rot=np.asarray(meta["world_T_camera"])[:3,:3]
    origin=np.asarray(meta["world_T_camera"])[:3,3]
    invK=np.linalg.inv(meta["K"])
    hit=np.empty(1,dtype=np.int32)
    groups=np.array([1,1,1,0,0,0],dtype=np.uint8)
    for body,offset in (("cola_bottle",.1),("cola_cap",0.)):
        b=h.d.body(body)
        point=b.xpos+offset*b.xmat.reshape(3,3)[:,2]
        xyz=(cam@np.r_[point,1.])[:3]
        u,v=np.rint((np.asarray(meta["K"])@xyz)[:2]/xyz[2]).astype(int)
        if not(8<u<1080 and 8<v<1912 and xyz[2]>0):raise ValueError("centre outside image")
        patch=z[v-8:v+9,u-8:u+9]
        ok=0
        for j,i in zip(*np.nonzero(patch>0)):
            ray=rot@invK@np.array([u+i-8,v+j-8,1.])
            start=.04/np.linalg.norm(ray)
            t=mj.mj_ray(h.m,h.d,origin+start*ray,ray,groups,1,-1,hit)
            if t>0 and h.m.geom_bodyid[hit[0]]==b.id and abs(t+start-patch[j,i])<.003:
                ok+=1
        audit[body]=dict(centre_px=[int(u),int(v)],matching_depth_pixels=ok,
                         valid_depth_pixels=int(np.count_nonzero(patch)))
        if ok<2:raise ValueError("insufficient depth on object surface")
    return audit

