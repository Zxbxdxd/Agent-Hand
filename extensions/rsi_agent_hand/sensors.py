"""Observation-only, pressure-optional hand adapter. Has no simulator or hardware I/O.

All times are seconds on a synchronized monotonic clock. Only accepted samples
update the visual reference. A receipt is not permission to energize a device.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np

from . import FINGERS, SIDES
from .common import Rejection, digest, require, rigid, scalar, is_hash


def fields(obj,required,optional=()):
    require(isinstance(obj,dict) and set(required)<=obj.keys()<=set(required)|set(optional),
            "sensor_record_fields","invalid_observation")


def named(values,keys):
    require(isinstance(values,dict) and set(values)==set(keys),"six_drive_names","invalid_observation")
    return np.array([scalar(values[k],k) for k in keys])


def positive(x,name):
    n=scalar(x,name)
    require(n>0,name,"invalid_observation")
    return n


@dataclass(frozen=True)
class Limits:
    max_command_age_s:float
    max_camera_age_s:float
    max_optional_age_s:float
    max_skew_s:float
    max_frame_gap_s:float
    drift_limit_m:float
    follow_min_rise_m:float
    min_baseline_s:float
    encoder_block_rad:float
    min_block_time_s:float
    max_angular_drift_rad:float
    max_confidence_radius_m:float

    def __post_init__(self):
        for k,v in vars(self).items():positive(v,k)
        require(self.min_baseline_s>=self.max_skew_s,"unsynchronized_window")
        require(self.max_confidence_radius_m*2<self.drift_limit_m,"insufficient_tracking_resolution")


def blank_calibration(profile):
    return dict(schema="agent-hand-instrumentation/1",purpose="uncommissioned",side=profile.side,
        serial=None,active=list(profile.active),joint_order=list(profile.names),
        linkage=None,command_sign=None,encoder_zero_rad=None,encoder_sign=None,
        lower_rad=None,upper_rad=None,speed_rad_s=None,hand_profile_sha256=profile.document["profile_sha256"],
        wrist_T_hand=None,base_T_camera=None,camera_serial=None,clock_offset_s=None,
        delay_s=None,loss_fraction=None,watchdog_verified=False,limits_verified=False,
        fault_stop_verified=False,pressure={},calibration_report_sha256=None)


def validate_calibration(c,profile):
    """Accept only explicit per-unit information. Never fill physical limits from simulation."""
    fields(c,blank_calibration(profile).keys())
    require(c["schema"]=="agent-hand-instrumentation/1" and c["side"]==profile.side in SIDES and
            c["hand_profile_sha256"]==profile.document["profile_sha256"] and
            c["active"]==profile.active and c["joint_order"]==profile.names,"wrong_hand_configuration","source_mismatch")
    require(c["purpose"] in ("bench_replay","measured") and
            all(type(c[k]) is str and c[k].strip() for k in ("serial","camera_serial")) and
            is_hash(c["calibration_report_sha256"]),"uncommissioned","calibration_required")
    for k in ("watchdog_verified","limits_verified","fault_stop_verified"):
        require(c[k] is True,k,"calibration_required")
    for key in ("wrist_T_hand","base_T_camera"):rigid(c[key])
    scalar(c["clock_offset_s"],"clock_offset_s")
    scalar(c["delay_s"],"delay_s",0.)
    scalar(c["loss_fraction"],"loss_fraction",0.,1.)
    require(c["loss_fraction"]<1.,"no_feedback","calibration_required")
    for key in ("command_sign","encoder_sign"):
        require(np.all(abs(named(c[key],profile.active))==1.),"drive_directions","calibration_required")
    named(c["encoder_zero_rad"],profile.active)
    lo,hi,speed=[named(c[key],profile.active) for key in ("lower_rad","upper_rad","speed_rad_s")]
    require(np.all(lo<hi) and np.all(speed>0.),"inactive_drive","calibration_required")
    # Apply the intersection, never a wider range than either configuration.
    require(np.all(np.maximum(lo,profile.lower)<np.minimum(hi,profile.upper)),
            "disjoint_drive_range","calibration_required")
    linkage=c["linkage"]
    require(isinstance(linkage,dict) and set(linkage)==set(profile.names)-set(profile.active),
            "measured_followers","calibration_required")
    for i,joint in enumerate(profile.names):
        if joint in profile.active:continue
        v=linkage[joint]
        fields(v,["drive","scale","offset_rad","lower_rad","upper_rad"])
        require(v["drive"] in profile.active and profile.mapping[i,profile.active.index(v["drive"])]!=0,
                 "follower_map_changed","calibration_required")
        gain=scalar(v["scale"],"scale")
        require(gain!=0,"zero_follower_scale","calibration_required")
        offset=scalar(v["offset_rad"],"offset_rad")
        j=profile.active.index(v["drive"])
        l,h=sorted((gain*lo[j]+offset,gain*hi[j]+offset))
        require(scalar(v["lower_rad"],"lower_rad")<=l and h<=scalar(v["upper_rad"],"upper_rad"),
                "follower_travel","calibration_required")
    channels=c["pressure"]
    require(isinstance(channels,dict) and set(channels)<=set(FINGERS),"unknown_channel")
    for channel in channels.values():
        fields(channel,["tare","unit_N","deadband_N","zero_tolerance","saturation","max_N"])
        tare=scalar(channel["tare"],"tare")
        require(scalar(channel["saturation"],"saturation")>tare,"pressure_range")
        for k in ("unit_N","deadband_N","zero_tolerance","max_N"):positive(channel[k],k)
        require(channel["max_N"]>channel["deadband_N"],"pressure_deadband")
    return digest(c)


class Observer:
    """One stream per hand. The caller supplies task tolerances and a signed clock offset.

    Explicit field allowlists keep contact force, simulation flags and object
    ground truth out of the real-time channels. The audit stream is external.
    """
    def __init__(self,profile,calibration,limits:Limits,*,verify_receipt=None):
        self.pin=validate_calibration(calibration,profile)
        self.c=deepcopy(calibration)
        self.profile=profile
        self.limits=limits
        self.keys=tuple(profile.active)
        self.lo=np.maximum(named(self.c["lower_rad"],self.keys),profile.lower)
        self.hi=np.minimum(named(self.c["upper_rad"],self.keys),profile.upper)
        self.speed=np.minimum(named(self.c["speed_rad_s"],self.keys),profile.speed)
        self.verify_receipt=verify_receipt
        self.inhibit=None
        self._command_id=None
        self.seen_commands=deque(maxlen=256)
        self.seen_frames=deque(maxlen=64)
        self.newer_than=-1.
        self.last_pressure=None
        self.last_encoder_stamp=None
        self.last_clock=None
        self.track=None
        self.blocked_since=[None]*len(self.keys)
        self.events=deque(maxlen=16)
        self.last_frame=None
        self.last_command=None
        self.last_encoder=None

    def stamp(self,packet,source,now,max_age):
        require(packet["source"]==source,"invalid_channel_source","invalid_observation")
        t=scalar(packet["t_s"],"t_s",0.)
        recv=scalar(packet["received_s"],"received_s",0.)
        require(t<=recv<=now and now-t<=max_age,"stale_or_future_"+source,"stale_observation")
        return t

    def clear_track(self):
        self.track=None
        self.blocked_since=[None]*len(self.keys)
        self.last_encoder=None

    def reconcile(self,receipt,now):
        """Consume independent ledger evidence after an unknown reply or a device stop.

        No acknowledgement can be inferred by retrying a motion. The deployment
        must provide its own authenticated receipt verifier. This object never
        issues a movement or clears a physical device fault.
        """
        now=scalar(now,"now_s",0.)
        require(self.inhibit is not None and now>self.last_clock,"no_pending_reconciliation")
        fields(receipt,["source","t_s","received_s","serial","command_id","resolution","proof_sha256"])
        t=self.stamp(receipt,"device_ledger",now,self.limits.max_command_age_s)
        cause,identifier,since=self.inhibit
        allowed=("applied","not_applied") if cause=="result_unknown" else ("device_recommissioned",)
        require(t>=since and receipt["serial"]==self.c["serial"] and receipt["command_id"]==identifier
                and is_hash(receipt["proof_sha256"]) and receipt["resolution"] in allowed,
                "reconciliation_mismatch","result_unknown")
        require(callable(self.verify_receipt) and self.verify_receipt(deepcopy(receipt)) is True,
                "independent_evidence_required","result_unknown")
        self.seen_commands.append(identifier)
        self.newer_than=now
        self.last_clock=now
        self.last_command=None
        self.inhibit=None
        self.clear_track()
        self.events.append((t,"reconciled",digest(receipt)))
        return dict(reconciled=True,replay_allowed=False,refetch_required=True,can_send_hardware=False)

    def read(self,packet,now):
        try:
            return self._read(packet,now)
        except (Rejection,ValueError,KeyError,TypeError,IndexError,OverflowError) as exc:
            self.clear_track()
            status=exc.status if isinstance(exc,Rejection) else "invalid_observation"
            msg=exc.reason if isinstance(exc,Rejection) else "unreadable_observation"
            self.events.append((str(now),msg))
            if status in ("result_unknown","limit_event") and self.inhibit is None:
                self.inhibit=status,self._command_id,self.last_clock
            return dict(status=status,reason=msg,decision="reconcile" if self.inhibit else "hold_for_reobservation",
                        latched=self.inhibit is not None,replay_allowed=False,accepted=False,
                        contact_digits=None,normal_N=None,tracking=None,actual_rad=None,task_success=None,
                        can_send_hardware=False,correction_permitted=False,unit=self.c["serial"])

    def _read(self,p,now):
        now=scalar(now,"now_s",0.)
        require(self.last_clock is None or now>self.last_clock,"observer_time_order","stale_observation")
        self.last_clock=now
        if self.inhibit:raise Rejection(self.inhibit[0],"unreconciled_command_or_limit")
        self._command_id=None
        fields(p,["side","serial","object_id","command","camera"],["encoder","pressure","phase"])
        phase=p.get("phase","default")
        require(isinstance(phase,str) and phase.strip(),"invalid_phase","invalid_observation")
        require(p["side"]==self.profile.side and p["serial"]==self.c["serial"] and
                type(p["object_id"]) is str and p["object_id"].strip(),"observation_binding","stale_observation")
        lim=self.limits
        cmd=p["command"]
        if isinstance(cmd,dict) and isinstance(cmd.get("id"),str):
            self._command_id=cmd["id"]
        require(self._command_id and cmd.get("ack_id")==self._command_id,
                "command_ack_unknown","result_unknown")
        if cmd.get("accepted") is False:
            self.seen_commands.append(self._command_id)
            raise Rejection("command_rejected","device_declined")
        require(cmd.get("accepted") is True,"command_ack_unknown","result_unknown")
        fields(cmd,["source","t_s","received_s","id","ack_id","accepted","target_rad"])
        tc=self.stamp(cmd,"command_ack",now,lim.max_command_age_s)
        require(tc>self.newer_than,"command_precedes_reconciliation","stale_observation")
        if self.last_command:
            prev_ts,prev_id,prev_hash=self.last_command
            require(tc>=prev_ts and ((prev_id==cmd["id"] and digest(cmd)==prev_hash)
                    or (tc>prev_ts and prev_id!=cmd["id"])),"out_of_order_command","result_unknown")
        if not self.last_command or self.last_command[1]!=cmd["id"]:
            require(cmd["id"] not in self.seen_commands,"duplicate_command","result_unknown")
            self.seen_commands.append(cmd["id"])
        self.last_command=tc,cmd["id"],digest(cmd)
        target=named(cmd["target_rad"],self.keys)
        require(np.all((target>=self.lo)&(target<=self.hi)),"command_outside_calibration","limit_event")
        v=p["camera"]
        fields(v,["source","serial","t_s","received_s","frame_id","object_id","camera_T_object",
                  "camera_T_hand","support_distance_m","radius95_m","visible"])
        tv=self.stamp(v,"vision",now,lim.max_camera_age_s)
        require(tv>self.newer_than and v["serial"]==self.c["camera_serial"] and
                type(v["frame_id"]) is str and v["frame_id"] and v["frame_id"] not in self.seen_frames,
                "duplicate_or_wrong_frame","stale_observation")
        if self.last_frame:
            require(tv>self.last_frame[0] and self.last_frame[1]!=v["frame_id"],"duplicate_frame","stale_observation")
            if tv-self.last_frame[0]>lim.max_frame_gap_s:self.clear_track()
        self.seen_frames.append(v["frame_id"])
        self.last_frame=tv,v["frame_id"]
        require(v["object_id"]==p["object_id"] and v["visible"] is True,
                "occluded_or_wrong_binding","stale_observation")
        require(abs(tv-tc)<=lim.max_skew_s,"unsynchronized_command","stale_observation")
        sigma=scalar(v["radius95_m"],"radius95_m",0.)
        require(sigma<=lim.max_confidence_radius_m,"low_visual_resolution","insufficient_observation")
        height=scalar(v["support_distance_m"],"support_distance_m")
        obj=rigid(v["camera_T_object"])
        hand=rigid(v["camera_T_hand"])
        # Relative motion is independent of any rigid movement of the camera.
        current=np.linalg.inv(hand)@obj
        context=(p["object_id"],phase)
        if not self.track or self.track[0]!=context:
            self.clear_track()
            self.track=(context,tv,current,height,sigma)
        _,t0,reference,h0,sigma0=self.track
        drift=float(np.linalg.norm(current[:3,3]-reference[:3,3]))
        angle=math.acos(float(np.clip((np.trace(current[:3,:3].T@reference[:3,:3])-1.)*.5,-1.,1.)))
        delta=height-h0
        uncertainty=sigma0+sigma
        too_far=drift>lim.drift_limit_m+uncertainty or angle>lim.max_angular_drift_rad
        follows=None
        if tv-t0>=lim.min_baseline_s:
            if too_far:follows=False
            elif drift+uncertainty<lim.drift_limit_m and delta-uncertainty>=lim.follow_min_rise_m:
                follows=True
        degraded=[]
        evidence={"command":dict(source=cmd["source"],id=cmd["id"],time_s=tc,received_s=cmd["received_s"]),
                  "camera":dict(source=v["source"],id=v["frame_id"],time_s=tv,received_s=v["received_s"])}
        actual=error=None;blocked=None;rate=None;lag=None
        if p.get("encoder") is not None:
            try:
                enc=p["encoder"]
                fields(enc,["source","t_s","received_s","raw_rad"])
                te=self.stamp(enc,"encoder",now,lim.max_optional_age_s)
                require(te>self.newer_than and (self.last_encoder_stamp is None or te>self.last_encoder_stamp),
                        "stale_encoder","stale_observation")
                self.last_encoder_stamp=te
                require(abs(te-tv)<=lim.max_skew_s,"encoder_skew","stale_observation")
                actual=(named(enc["raw_rad"],self.keys)-named(self.c["encoder_zero_rad"],self.keys))*named(self.c["encoder_sign"],self.keys)
                require(np.all((actual>=self.lo)&(actual<=self.hi)),"encoder_travel","limit_event")
                if self.last_encoder is not None:
                    last,values=self.last_encoder
                    require(te>last,"stale_encoder","stale_observation")
                    rate=(actual-values)/(te-last)
                self.last_encoder=(te,actual.copy())
                lag=te-tc;error=target-actual
                blocked=[]
                for i,f in enumerate(self.keys):
                    stagnant=rate is not None and abs(rate[i])<.03*self.speed[i] and abs(error[i])>lim.encoder_block_rad
                    if not stagnant:self.blocked_since[i]=None
                    elif self.blocked_since[i] is None:self.blocked_since[i]=te
                    elif te-self.blocked_since[i]>=lim.min_block_time_s:blocked.append(f)
                evidence["encoder"]=dict(source="encoder",time_s=te,received_s=enc["received_s"])
            except Rejection as exc:
                if exc.status not in ("stale_observation",):raise
                degraded.append(exc.reason);actual=None
        if actual is None:
            self.blocked_since=[None]*len(self.keys);self.last_encoder=None
            if not p.get("encoder"):degraded.append("encoder_absent")
        forces=None;digits=None
        if p.get("pressure") is not None:
            try:
                ch=p["pressure"]
                fields(ch,["source","t_s","received_s","raw","zero"])
                tp=self.stamp(ch,"pressure",now,lim.max_optional_age_s)
                require(tp>self.newer_than and (self.last_pressure is None or tp>self.last_pressure),
                        "stale_pressure","stale_observation")
                self.last_pressure=tp
                require(abs(tp-tv)<=lim.max_skew_s,"pressure_skew","stale_observation")
                calibration=self.c["pressure"]
                require(calibration and isinstance(ch["raw"],dict) and set(ch["raw"])==set(ch["zero"])==set(calibration),
                        "uncalibrated_or_missing_pressure","insufficient_observation")
                forces={};digits=[]
                for key,k in calibration.items():
                    raw=scalar(ch["raw"][key],key)
                    zero=scalar(ch["zero"][key],key)
                    require(abs(zero-k["tare"])<=k["zero_tolerance"],"pressure_zero_drift","insufficient_observation")
                    require(raw<k["saturation"],"pressure_saturation","limit_event")
                    value=(raw-zero)*k["unit_N"]
                    require(value>=-k["deadband_N"],"pressure_negative","insufficient_observation")
                    require(value<k["max_N"],"pressure_load_limit","limit_event")
                    forces[key]=max(value,0.)
                    if value>k["deadband_N"]:digits.append(key)
                evidence["pressure"]=dict(source="pressure",time_s=tp,received_s=ch["received_s"])
            except Rejection as exc:
                if exc.status not in ("stale_observation","insufficient_observation"):raise
                degraded.append(exc.reason);forces=None;digits=None
        else:degraded.append("pressure_absent")
        motion="reacquire" if too_far else ("review_blockage" if blocked else "track")
        row=dict(phase=phase,object_id=p["object_id"],latched=False,replay_allowed=False,
                 status="degraded" if degraded else "observed",accepted=True,
                 decision=motion,tracking=dict(visual_follow=follows,drift_m=drift,rotation_rad=angle,
                   rise_m=delta,uncertainty_m=uncertainty,relative=current.tolist(),span_s=tv-t0),
                 source=evidence,unit=p["serial"],side=p["side"],calibration_pin=self.pin,
                 pressureless=forces is None,normal_N=forces,contact_digits=digits,blocked=blocked,
                 actual_rad=None if actual is None else dict(zip(self.keys,actual.tolist())),
                 error_rad=None if error is None else dict(zip(self.keys,error.tolist())),
                 rate_rad_s=None if rate is None else dict(zip(self.keys,rate.tolist())),
                 command_encoder_offset_s=lag,missing=degraded,task_success=None,
                 can_send_hardware=False,correction_permitted=motion=="track" and follows is True)
        self.events.append((tv,motion))
        return row
