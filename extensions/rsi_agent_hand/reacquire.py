"""Explicit, contact-free posture recovery for a fresh camera view.

A dry run and an execution both check measured support. The command is a
secondary IK preference. Visibility still requires a subsequent observation.
"""
import numpy as np


def guard(packet, duration, feet, hands, *, stance, touch, loaded):
    if not isinstance(packet, bool):
        return 'upright_flag_type'
    if not packet:
        return None
    if duration < 2.0:
        return 'upright_duration'
    if not stance or len(feet)!=2 or not np.isfinite(list(feet.values())).all() or min(feet.values())<20.:
        return 'upright_needs_two_loaded_feet'
    if loaded or set(hands)!={'left','right'} or any(
          h.get('occupied',True) or h.get('fingers') or h.get('state')!='free' for h in hands.values()):
        return 'upright_needs_empty_hands'
    if touch:
        return 'upright_requires_arm_clearance'
    return None


def check(session, points, duration):
    from rsi_metatron import contact_continuity as continuous
    from rsi_metatron.standing_five import measured
    from rsi_hybrid.hold_evidence import hand_resources
    s=session.robot
    m=session.model
    touching=False
    for c in session.data.contact:
        if c.efc_address < 0 or c.dist > 0.:
            continue
        a,b=(m.body(int(m.geom_bodyid[x])).name for x in c.geom)
        for name,other in ((a,b),(b,a)):
            if not name.startswith("robot_1/") or other.startswith("robot_1/"):
                continue
            if any(v in name for v in ("/revo2_","wrist","elbow","shoulder")):
                touching=True
    from .withdrawn import eligibility
    empty=eligibility(session,hand_resources(session))
    return guard(True,duration,continuous.stance(session),empty,
             stance=continuous.capture(session,measured(s)[0],points) is not None,touch=touching,
             loaded=bool(getattr(s,'carry_active',False) or getattr(s,'held_object_reference',None) or
                     getattr(s,'agent_idle_state',None) or continuous.gripped(session) or
                     list(continuous.independent_arms(s))))


def posture(plan, now, initial, neutral):
    """Interpolate only the redundant posture target, never an actuator output."""
    t=float(np.clip((now-plan['start'])/plan['duration'],0.,1.))
    phase=t*t*(3.-2.*t)
    return (1.-phase)*initial+phase*neutral


def pitch(robot):
    return float(np.degrees(np.arccos(np.clip(robot.body_tf('torso_link')[2,2],-1.,1.))))
