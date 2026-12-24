"""Compile registered opening intent as relative motion about an observed hinge.

Never query MuJoCo joints here. Absolute angles need a current observation.
The object transform, opening and CAD hinge all share the same object frame.
"""
from copy import deepcopy
import math

from .common import require,scalar,vector,unit


def requested_motion(query,arguments,registry,view):
    continuation=deepcopy(query.get("continuation") or {})
    require(isinstance(continuation,dict),"continuation_fields")
    if "follow_through_world_m" in arguments:
        follow=vector(arguments["follow_through_world_m"]).tolist()
        require("translation_world_m" not in continuation or
                follow==vector(continuation["translation_world_m"]).tolist(),"ambiguous_translation")
        continuation["translation_world_m"]=follow
    target=arguments.get("pull_opening_rad")
    if "pull_opening_rad" in arguments:
        require(query.get("intent")=="pull","opening_requires_pull")
        require(not any(k in continuation for k in ("rotation_rad","rotation_axis_object","rotation_pivot_object_m")),
                "ambiguous_hinge_motion")
        target=scalar(target,"pull_opening_rad",0.,math.tau)
    meta=registry.get("articulation") or {}
    requested=query.get("intent")=="pull"
    description=meta.get("type")=="hinge" and all(k in meta for k in
                  ("pivot_object_m","opening_axis_object","max_opening_rad"))
    if target is not None:
        require(description,"missing_registered_hinge","no_solution",
                adjustable=["continuation.rotation_axis_object","continuation.rotation_pivot_object_m",
                            "continuation.rotation_rad"])
    if requested and description and "rotation_rad" not in continuation:
        observed=view.get("articulation") or {}
        require(view.get("observation_id")==query.get("observation_id") and
                observed.get("observation_id")==query.get("observation_id") and
                query.get("observation_id") and "opening_rad" in observed,
                "hinge_angle_unobserved","stale_observation")
        limit=scalar(meta["max_opening_rad"],"hinge_limit",1.e-4,math.tau)
        current=scalar(observed["opening_rad"],"opening_rad",0.,limit)
        stop=min(math.pi/2,limit) if target is None else target
        require(current<=stop<=limit,"outside_opening_range","no_solution",
                current_opening_rad=current,max_opening_rad=limit,adjustable=["pull_opening_rad"])
        pivot=vector(meta["pivot_object_m"])
        axis=unit(vector(meta["opening_axis_object"]))
        require(float(axis@axis)>.99,"invalid_hinge_axis")
        continuation.update(rotation_rad=stop-current,rotation_axis_object=axis.tolist(),
                            rotation_pivot_object_m=pivot.tolist())
    if continuation:query["continuation"]=continuation
    return query
