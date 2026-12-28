# Candidate v2 computation cell. The host registered an explicit, existing feedback window.
ctx["inspection"] = {"status": "blocked", "reason": "entry"}
info = robo.helper_info("validate_call")
if info.get("available") is False or info.get("effect") != "read_only":
    ctx["inspection"]["reason"] = "helper_unavailable"
elif not ctx.get("inspect_args"):
    ctx["inspection"]["reason"] = "evidence_required"
else:
    args = ctx["inspect_args"]
    check = robo.validate_call("inspect_grip", args)
    if not check["valid"]:
        ctx["inspection"]["reason"] = "schema_mismatch"
    else:
        reply = robo.call("inspect_grip", **args)
        if (reply.get("status") == "completed" and reply.get("evidence_ref") and
                reply.get("motion_authorized") is False and reply.get("physics_advanced") is False):
            ctx["inspection"] = dict(status="reported", grip=reply["grip"],
                                     stability=reply["stability"], evidence_ref=reply["evidence_ref"],
                                     missing=reply["missing"])
        else:
            ctx["inspection"]["reason"] = reply.get("reason", "no_evidence")
