"""Public arithmetic for an Agent-selected three-pad grasp, in the cap frame."""
import math


def tripod_contacts(*, side, radius_m, height_m, azimuth_rad, spread_rad, tolerance_m):
    """Choose a centre direction (between index and middle) and half separation.

    No IK, cached pose, camera call or registration is involved. The host
    must still validate all requested contacts against the registered CAD.
    """
    if side not in ("left","right"):
        raise ValueError("invalid hand")
    values=(radius_m,height_m,azimuth_rad,spread_rad,tolerance_m)
    if (not all(type(v) in (float,int) and math.isfinite(v) for v in values)
            or not 0<spread_rad<math.pi/2 or not 0<tolerance_m<radius_m):
        raise ValueError("invalid pad geometry")
    sign=1 if side=="right" else -1
    required=[]
    for digit, angle in (("thumb",azimuth_rad+math.pi),
                         ("index",azimuth_rad+sign*spread_rad),
                         ("middle",azimuth_rad-sign*spread_rad)):
        x,y=math.cos(angle),math.sin(angle)
        required.append({"digit":digit,"surface":"pad","region":"skirt",
                         "point_object_m":[radius_m*x,radius_m*y,height_m],
                         "normal_object":[x,y,0.],"tolerance_m":tolerance_m})
    return {"role":"turn","loads":["gravity","counter_torque"],"required":required}

