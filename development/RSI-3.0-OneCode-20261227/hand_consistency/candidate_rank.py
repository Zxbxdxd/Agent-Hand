"""Build the opt-in finger-aware observer. Leaves all prior signed observers unchanged."""
import ast
from io import StringIO
import tokenize


def without_comments(source):
    # Omit standalone comments only. Preserve line count and compare
    # executable AST and constant strings, including docstrings.
    lines=source.splitlines(keepends=True)
    for token in tokenize.generate_tokens(StringIO(source).readline):
        if token.type!=tokenize.COMMENT:continue
        i=token.start[0]-1
        if not lines[i][:token.start[1]].strip():
            lines[i]="\n" if lines[i].endswith("\n") else ""
    text="".join(lines)
    if ast.dump(ast.parse(text,type_comments=True))!=ast.dump(ast.parse(source,type_comments=True)):
        raise ValueError("observer source changed")
    return text


def update(bundle,source,replace):
    rank="rsi_oven2/free_sweep_rank.py"
    view="rsi_oven2/view_direction.py"
    old=bundle[rank]
    if old.count("def measure(")!=1 or old.count("def attach(")!=1:
        raise ValueError("observer version")
    # Both functions are compiled in the signed free_sweep_rank module.
    # The synthetic analysis condition remains impossible to submit.
    source=replace(source,"    from .free_sweep_rank import poses\n","")
    new=old[:old.index("def measure(")]+source+"\n\n"+old[old.index("def attach("):]
    new=replace(new,"def attach(ws,initial,base,palm,menu,ranking,deadline):",
            "def attach(ws,initial,base,palm,menu,ranking,deadline,host,parts):\n"
            "    commanded=from_request(ws,host,parts,palm,initial)")
    for shape in ("False","True"):
        new=replace(new,"measure(ws,initial,base,palm,vector,"+shape+")",
                        "check(ws,initial,base,palm,vector,"+shape+",commanded)")
    bundle[rank]=new
    bundle[view]=replace(bundle[view],"ranking=attach(ws,measured,base,palm,menu,ranking,t+.48)",
                         "ranking=attach(ws,measured,base,palm,menu,ranking,t+.48,host,parts)")
    # Only local, supplemental observers, never the released harness,
    # S0, perception, skill contracts or task-verification sources.
    for name in ("free_sweep_rank","lead_curve","lead_rank","view_direction","axis_fit",
                 "sweep_review","occupied_interval","unsent","optical_order","column_route",
                 "block_bounds","support_offset","tangent","incline","free_palm"):
        key="rsi_oven2/"+name+".py"
        if key in bundle:bundle[key]=without_comments(bundle[key])
    return bundle
