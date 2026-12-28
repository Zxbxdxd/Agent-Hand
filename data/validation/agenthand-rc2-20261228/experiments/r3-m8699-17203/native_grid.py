"""Retain the real left raster from the SAME capture before z-buffer registration."""
import hashlib
import json
import numpy as np


def require(ok,why):
    if not ok:
        raise ValueError(why)


def take(sensor,label,pair,q,seq):
    # Keep the original camera, registration, SAM3 and WAPR path intact.
    # No render or physical read is added. Never request a robot-only pass.
    if sensor.cam is None:
        import mujoco as mj
        from rsi_vision.camera import RGBDCamera
        from rsi_vision.insight9 import PIN,camera_config
        from rsi_sim2real.sensors import Camera

        class PairedDepth(RGBDCamera):
            def _depth(self,renderer):
                value=super()._depth(renderer)
                if renderer is self.left:
                    if self.pending is not None:
                        raise ValueError('repeated left exposure')
                    # arrays() applies the original near/far conversion
                    # in place on this array, then creates the RGB raster.
                    self.pending=value
                return value

        p=sensor.plant
        sensor.cam=Camera(mj,p.m,PairedDepth,camera_config(),PIN,p.device.episode,p.palms)
    rig=sensor.cam.rig
    rig.pending=None
    raw=sensor.take(label,pair,q,seq)
    sensor.one_left=(label,pair.rgb.time,pair.left.time,rig.pending)
    rig.pending=None
    return raw


def reconcile(raster,registered,original,registration):
    source=np.asarray(raster)
    old=np.asarray(original)
    require(source.shape==old.shape==(640,544) and registered.shape==(1920,1088),
            'unexpected native grid')
    require(np.isfinite(source).all() and np.min(source)>=0. and np.isfinite(old).all(),
            'invalid native readings')
    projected,_=registration.align(source)
    require(np.array_equal(projected,registered),'native projection mismatch')
    present=(source>.045)&(source<3.5)
    known=old>0
    require(not np.any(known&~present),'invalid winner')
    # The original inverse projection and the native sensor must agree
    # within optical-Z float32 quantization. Preserve every known value.
    require(np.allclose(source[known],old[known],rtol=1.e-6,atol=1.e-6),'inconsistent sensor pairs')
    extra=present&~known
    result=old.copy()
    result[extra]=source[extra]
    return result,dict(original_points=int(known.sum()),native_points=int(present.sum()),
                       additional_measurements=int(extra.sum()),unknown=int((~present).sum()))


def capture_workspace(host,q,names):
    # All registered depth collision, support, calibration and masking
    # operations run before this evidence-only addition to ray queries.
    ws=host.workspace
    ws.capture(host,q,names)
    sensor=host.sensor
    folder=host.image.parent
    label,rgb_time,depth_time,left=sensor.one_left
    sensor.one_left=None
    require(ws.frame==host.frame and label==folder.name and left is not None,'unpaired native grid')
    view=ws.visibility
    require(view is not None and not view.error,'no calibrated native visibility')
    camera=json.loads((folder/'camera.json').read_bytes())
    require(abs(camera['time_s']-rgb_time/1.e9)<1.e-8 and rgb_time==depth_time and
            camera['calibration_qualified'] is False and
            camera['depth_registration']=='left_to_rgb_zbuffer','native clock mismatch')
    with np.load(folder/'depth.npz',allow_pickle=False) as d:
        updated,counts=reconcile(left,d['z'],view.depth,sensor.cam.rig.registration)
    require(not np.any(view.own & (updated!=view.depth)),'measured shell mask changed')
    # A new ray remains a foreground obstacle. No new self classification.
    view.depth=updated
    evidence=dict(schema='native_left_depth/1',frame_id=host.frame,
                  rgb_time_ns=int(rgb_time),depth_time_ns=int(depth_time),
                  raw_sha256=hashlib.sha256(np.ascontiguousarray(left).tobytes()).hexdigest(),
                  width=544,height=640,unit='optical_z_m',projection_identical=True,
                  added_exposures=0,**counts)
    np.savez_compressed(folder/'left-native.npz',z=left)
    with (folder/'left-native.json').open('x') as f:
        json.dump(evidence,f,sort_keys=True,allow_nan=False)
    host.native_left_evidence=evidence
