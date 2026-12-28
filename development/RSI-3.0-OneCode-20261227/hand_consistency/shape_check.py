"""Compare nominal first-sweep depth predictions against closed candidate geometry."""
import numpy as np
from time import monotonic
from .sealed_sweep import checked
from .view_direction import compare
from .free_sweep_rank import attach
OPTIONS=[[-0.018,0.092,-0.011,-0.48,-0.19,0.015],[-0.018,0.092,-0.011,-0.53,0.035,0.08],[-0.01,0.091,0.021,-0.53,0.035,0.08],[-0.007,0.095,0.008,-0.53,0.035,0.08],[-0.01,0.091,0.021,-0.6,-0.04,0.08],[-0.01,0.091,0.021,-0.44,0.035,0.245],[-0.007,0.095,0.008,-0.59,-0.02,0.15],[-0.007,0.095,0.008,-0.48,-0.19,0.015],[-0.018,0.089,0.02,-0.6,0.005,0.225],[-0.017,0.067,0.064,-0.49,-0.12,0.065],[-0.03,0.072,0.057,-0.49,-0.12,0.065],[-0.017,0.067,0.064,-0.47,-0.085,0.235],[-0.03,0.072,0.057,-0.46,-0.04,0.15],[-0.025,0.082,0.044,-0.47,-0.13,-0.065],[-0.021,0.075,0.047,-0.55,-0.08,0.025]]


def run(root,allow,oven,*,options=OPTIONS):
    screen,d,frame,rec,arr,request=checked(root,allow,oven)
    ws=screen.p.workspace
    base,palm=(np.array(request["assessed"]["base"]),np.array(request["assessed"]["fk"]["right"]))
    volume=np.zeros((len(ws.links),8,3))
    via=volume.copy();end=volume.copy()
    for link in ("hand","forearm","elbow"):
        slot=ws.groups["right",link]
        vals=arr["right_"+link+"_1_boxes"]
        volume[slot]=vals[0]
        via[slot]=vals[-1]
        end[slot]=arr["right_"+link+"_2_boxes"][-1]
    start=monotonic()
    raw=compare(ws,volume,base,palm,via,end,options,deadline=start+.48)
    rows=attach(ws,volume,base,palm,options,raw,start+.48)
    return dict(frame=frame,options=options,results=rows,elapsed_s=monotonic()-start,
           physics_steps=0,motion_authorized=False,robot_output=False,full_preview_required=True)

def near_prior(root,allow,oven):
    return run(root,allow,oven,options=[[-0.018,0.092,-0.011,-0.48,-0.19,0.015],[-0.018,0.092,-0.011,-0.53,0.035,0.08],[-0.01,0.091,0.021,-0.53,0.035,0.08],[-0.007,0.095,0.008,-0.53,0.035,0.08],[-0.01,0.091,0.021,-0.6,-0.04,0.08],[-0.01,0.091,0.021,-0.44,0.035,0.245],[-0.007,0.095,0.008,-0.59,-0.02,0.15],[-0.007,0.095,0.008,-0.48,-0.19,0.015],[-0.018,0.089,0.02,-0.6,0.005,0.225],[-0.017,0.067,0.064,-0.49,-0.12,0.065],[-0.03,0.072,0.057,-0.49,-0.12,0.065],[-0.017,0.067,0.064,-0.47,-0.085,0.235],[-0.03,0.072,0.057,-0.46,-0.04,0.15],[-0.025,0.082,0.044,-0.47,-0.13,-0.065],[-0.021,0.075,0.047,-0.55,-0.08,0.025],[-0.04,0.089,0.005,-0.47,-0.085,0.235],[-0.046,0.079,0.021,-0.47,-0.085,0.235],[-0.042,0.078,0.012,-0.47,-0.085,0.235],[-0.035,0.085,0.012,-0.47,-0.085,0.235],[-0.028,0.092,0.011,-0.47,-0.085,0.235],[-0.038,0.077,0.024,-0.47,-0.085,0.235],[-0.018,0.092,0.011,-0.49,-0.105,0.235],[-0.01,0.091,0.021,-0.5,-0.12,0.25],[-0.023,0.085,0.018,-0.47,-0.085,0.235],[-0.029,0.083,0.019,-0.5,-0.12,0.25],[-0.033,0.081,0.019,-0.53,-0.085,0.235],[-0.023,0.086,0.012,-0.53,0.035,0.235],[-0.034,0.082,0.018,-0.47,-0.09,0.235]])
