"""Hand consistency prototype. Explicit offline or one gated trial, never a queue."""
import argparse
import os
import json
import re


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--consistency",action="store_true",required=True)
    p.add_argument("command",choices=("forensic","witness","evidence","tight","sensor","stance","catalog","rays","postures","imaging","columns","study","plan","run","audit"))
    p.add_argument("variant",nargs="?")
    p.add_argument("--version")
    p.add_argument("--view",type=int)
    p.add_argument("--method")
    args=p.parse_args()
    if args.command in ("run","plan","audit"):
        if not re.fullmatch("h[0-9]{2}",args.variant or ""):
            p.error("explicit variant required")
        if args.command=="run" and not re.fullmatch("[0-9a-f]{64}",args.version or ""):
            p.error("exact program digest required")
        os.environ["HAND_RC2_TAG"]=args.variant
        if args.command=="audit":
            from .audit import review
            print(json.dumps(review(args.variant),indent=2))
            return 0
        from .runner import one
        return one(args)
    from .transport import run
    mode=args.command
    if mode=="study":
        if not re.fullmatch("[a-z_]{2,20}",args.method or "") or not args.variant or args.view is None:
            p.error("a named offline study with a bound variant and view is required")
        mode="study-"+args.method
    elif args.method is not None:p.error("--method is for a study only")
    print(json.dumps(run(mode,args.variant,args.view),indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
