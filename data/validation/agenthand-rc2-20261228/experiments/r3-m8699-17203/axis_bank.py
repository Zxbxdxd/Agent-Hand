"""Unloaded translations before independent wrist orientation ranking."""
import itertools
import numpy as np


def enumerate_moves(base,pose):
    local=base[:3,:3].T@(pose[:3,3]-base[:3,3])
    output=[]
    for dy,dx,z in itertools.product((.079,.074,.069,.064,.057),(-.017,-.010,-.024,-.032,.003),(.028,.037,.044,.052,.057)):
        d=(dx,dy,z)
        x,y,h=local+d
        if (.084<np.linalg.norm(d)<.105 and .062<=x<=.238 and -.15<y<-.020 and .095<h<.269):
            output.append(dict(delta=list(d)))
    return output
