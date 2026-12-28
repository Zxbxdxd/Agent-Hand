"""Apply the original articulated-depth proof to the measured elbow mesh.

The proof kernel indexes a fixed group named 'forearm'. This read-only
projection supplies the elbow group instead, including its own body chain,
geometry IDs and original mesh query. No contact or object exceptions.
"""
from types import SimpleNamespace
import numpy as np


def group(ws,side):
    ids=np.asarray(ws.groups[side,"elbow"])
    if not len(ids):raise ValueError("missing elbow")
    m=ws.ik.m
    for i in ids:
        slot=ws.links[i]
        label=m.body(int(ws.body[slot])).name.rsplit("/",1)[-1]
        if (label!=side+"_elbow_link" or ws.primitives[slot] or
                m.geom_bodyid[ws.geom_ids[i]]!=ws.body[slot] or m.body_rootid[ws.body[slot]]!=ws.ik.root):
            raise ValueError("unknown elbow geometry")

    def mesh_gap(key,role,index,pair,point):
        if key!=side or role!="forearm":raise ValueError("changed group identity")
        return ws._mesh_gap(key,"elbow",index,pair,point)

    return SimpleNamespace(ik=ws.ik,tree=ws.tree,groups={(side,"forearm"):ids},
                    vertices=ws.vertices,links=ws.links,body=ws.body,_mesh_gap=mesh_gap)
