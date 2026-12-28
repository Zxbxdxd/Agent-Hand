# Room 5 CAM4, v2 cell. All distances below are in metres in the indicated
# CAD or measured frame. Only the Toolkit owns motion, capture and elapsed time.
# Empty aisle transit only. Relative to the native chest yaw frame:
# palm forward, half-width, elevation, finger-axis rise and blend time.
transit_palms = [0.154,0.159,0.106,0.16,2.45]
entry_roll_rad = -1.32
entry_azimuth_rad = 0.09
empty_hand_routes = [[0.154,0.159,0.106,0.16,2.45],[0.146,0.159,0.106,0.16,2.45],[0.146,0.166,0.106,0.16,2.45],[0.134,0.166,0.106,0.16,2.45],[0.146,0.166,0.106,0.16,2.45],[0.146,0.175,0.106,0.16,2.45],[0.134,0.166,0.106,0.16,2.45],[0.134,0.166,0.106,0.16,2.45]]
left_entries = {"1":[0.082,0.149,0.125,0.11,1.28],"2":[0.093,0.146,0.094,0.17,1.95],"3":[0.08,0.161,0.083,-0.04,1.57],"7":[0.093,0.146,0.094,0.17,1.95],"8":[0.075,0.144,0.122,-0.08,1.95]}
right_entries = {"1":[0.115,0.18,0.042,0.3,1.54],"4":[0.082,0.149,0.125,0.11,1.92],"5":[0.09,0.184,0.06,0.26,1.92],"6":[0.115,0.18,0.042,0.3,1.54],"7":[0.082,0.149,0.125,0.11,1.92],"8":[0.115,0.18,0.042,0.3,1.54]}
view_menu = [[-0.017,0.067,0.064,-0.49,-0.12,0.065],[-0.03,0.072,0.057,-0.49,-0.12,0.065],[-0.017,0.067,0.064,-0.47,-0.085,0.235],[-0.03,0.072,0.057,-0.46,-0.04,0.15],[-0.025,0.082,0.044,-0.47,-0.13,-0.065],[-0.021,0.075,0.047,-0.55,-0.08,0.025],[-0.042,0.078,0.012,-0.47,-0.085,0.235],[-0.035,0.085,0.012,-0.47,-0.085,0.235],[-0.028,0.092,0.011,-0.47,-0.085,0.235],[-0.038,0.077,0.024,-0.47,-0.085,0.235],[-0.038,0.077,0.024,-0.46,-0.16,0.25],[-0.038,0.077,0.024,-0.45,-0.17,0.245],[-0.038,0.077,0.024,-0.48,-0.15,0.25],[-0.038,0.077,0.024,-0.5,-0.12,0.25],[-0.035,0.084,0.013,-0.46,-0.16,0.25],[-0.035,0.084,0.013,-0.45,-0.17,0.245],[-0.035,0.084,0.013,-0.48,-0.15,0.25],[-0.032,0.085,0.01,-0.46,-0.16,0.25],[-0.032,0.085,0.01,-0.45,-0.17,0.245],[-0.028,0.092,0.011,-0.46,-0.16,0.25],[-0.028,0.092,0.011,-0.45,-0.17,0.245],[-0.028,0.092,0.011,-0.48,-0.15,0.25],[-0.026,0.087,0.016,-0.46,-0.16,0.25],[-0.026,0.087,0.016,-0.45,-0.17,0.245],[-0.026,0.087,0.016,-0.48,-0.15,0.25],[-0.023,0.091,0.012,-0.46,-0.16,0.25],[-0.023,0.091,0.012,-0.45,-0.17,0.245],[-0.023,0.091,0.012,-0.48,-0.15,0.25]]
free_width_m = 0.195
width_start_s = 1.36
axis_menu = [[0.33,0.09,-0.12],[0.36,0.065,-0.075],[0.34,0.08,-0.06],[0.375,-0.06,-0.104],[0.33,0.025,-0.088],[0.36,0.05,-0.05],[0.35,-0.045,-0.17],[0.42,0.08,-0.04],[-0.34,-0.08,0.08],[-0.37,-0.035,0.11],[-0.4,-0.12,0.13],[-0.335,-0.02,0.16],[-0.42,-0.1,0.08],[-0.32,-0.06,0.01]]
development_goal = 'complete_oven'
ctx['success'] = False
ctx['outcome'] = dict(status='blocked', phase='entry', reason='not_started')
state = dict(frames=[], identities={}, moved=False, stopped=False)
up = np.array([0., 0., 1.])
hinge = np.array([.0235, .3825, 0.])


def phase(name):
    ctx['outcome']['phase'] = name


def stop(reason, locked=False):
    state['stopped'] = True
    ctx['outcome'].update(status='locked' if locked else 'blocked', reason=reason)
    raise ValueError(reason)


def call(tool, optional=False, **args):
    if state['stopped']:
        stop('episode_end', True)
    cached = robo.observe()
    if cached.get('stopped_reason'):
        stop('stopped', True)
    if tool != 'hold' and cached['task'].get('success') is True:
        stop('terminal_before_verification')
    # A raised transport error may follow a dispatch. Never turn it into a
    # retryable refusal. Host cancellation/budget exceptions remain terminal.
    state['pending'] = tool
    try:
        r = robo.call(tool, **args)
    except RuntimeError as error:
        if str(error) == 'motion_declined':
            stop('host_motion_declined', True)
        raise
    state['pending'] = None
    if not isinstance(r, dict):
        stop('missing_receipt', True)
    status = r.get('status')
    o = r.get('outcome', {})
    if (not isinstance(o, dict) or not isinstance(r.get('observation', {}), dict)):
        stop('malformed_receipt', True)
    signals = (r, o, r.get('observation', {}))
    if (any(row.get(key) for row in signals
            for key in ('stop_run', 'physical_lock', 'physical_state_unknown', 'stopped_reason',
                        'stop_reason', 'error')) or
            any(row.get(k) in ('control_stop', 'attitude_protection', 'timeout', 'disconnected',
                                'unknown', 'transport_lost', 'physical_state_unknown', 'execution_unknown')
                for row in signals for k in ('code','status','reason','execution_status')) or
            o.get('physical_state_changed', r.get('physical_state_changed')) is not r.get('physical_state_changed') or
            status not in ('completed', 'declined')):
        stop(str(r.get('error') or o.get('code') or status or 'unknown_result'), True)
    diag=r.get('diagnostic')
    if diag is not None:
        if (not isinstance(diag,dict) or diag.get('version')!='rsi3-diagnostics/1'
                or diag.get('motion_authorized') is not False or
                not isinstance(diag.get('sequence'),int) or isinstance(diag['sequence'],bool)
                or diag['sequence']<=0 or ('diagnostic_sequence' in state and
                    diag['sequence']!=state['diagnostic_sequence']+1)
                or diag.get('frame_id')!=((r.get('observation') or {}).get('vision') or {}).get('frame_id')):
            stop('diagnostic_binding_changed',True)
        state['diagnostic_sequence']=diag['sequence']
        if diag.get('disposition')=='locked':
            stop(str(diag.get('reason') or 'control_stop'),True)
        if diag.get('disposition')=='reconcile' and r.get('status')=='declined':
            stop('ambiguous_decline',True)
    elif state.get('diagnostic_sequence') or (r.get('entry_guidance') or {}).get('schema')=='registered_entry/2':
        stop('missing_diagnostic',True)
    if status == 'declined' or r.get('declined'):
        if (status != 'declined' or r.get('declined') is not True or r.get('completed') is not True or
                r.get('physical_state_changed') is not False or not r.get('reason') or
                any(row.get('dispatch', 'none') != 'none' or row.get('recoverable') is False
                    or row.get('action_completed') or row.get('physical_state_changed', False) is not False
                    or row.get('execution_status') not in (None, 'not_started', 'not_applicable')
                    for row in signals)):
            stop('ambiguous_decline', True)
        if optional and tool in ('generate_grasps', 'preview_bimanual'):
            return None
        if (optional and tool == 'change_stance' and args.get('held') == [] and
                'stance sweep' in r['reason'] and 'vs depth' in r['reason']):
            if r.get('dispatch', o.get('dispatch')) != 'none':
                stop('no_dispatch_proof', True)
            return None
        stop(r.get('reason') or 'declined')
    if r.get('completed') is not True:
        stop('incomplete_receipt', True)
    if tool in ('move_bimanual', 'change_stance'):
        if r.get('physical_state_changed') is not True or r.get('physics_advanced') is not True:
            stop('unconfirmed_motion', True)
        state['moved'] = True
    elif r.get('physical_state_changed') is not False:
        stop('unexpected_motion', True)
    if r.get('execution_status') == 'obstructed' or r.get('tracking', {}).get('stalled'):
        if diag:
            ctx['execution_boundary']=dict(
                phase=ctx['outcome']['phase'],sequence=diag['sequence'],frame=diag.get('frame_id'),
                disposition=diag.get('disposition'),missing=diag.get('missing'),
                state_version=diag.get('state_version'),invalidated=diag.get('invalidate'),
                completed_segments=diag.get('completed_segments'),confirmed_ticks=diag.get('confirmed_ticks'),
                side=diag.get('side'),tick=diag.get('tick'),position_limit=diag.get('position_limit'),
                rotation_limit=diag.get('rotation_limit'),automatic_recovery=False)
            state.pop('bindings',None)
            if (diag.get('disposition')=='new_cell_only' and diag.get('may_plan_new_cell') is True
                    and diag.get('entry_cell') and diag.get('missing')==[]):
                ctx['execution_boundary']['entry_cell']=diag['entry_cell']
                stop('replan_from_confirmed_cell_boundary')
            stop('motion_obstructed',True)
        stop('motion_obstructed')
    if diag and diag.get('disposition') in ('reconcile','new_cell_only'):
        stop('execution_requires_reconciliation',True)
    if r.get('execution_status', 'completed') != 'completed':
        stop('unknown_execution', True)
    return r


def matrix(value):
    t = np.asarray(value, float)
    if (t.shape != (4, 4) or not np.isfinite(t).all() or
            not np.allclose(t[3], [0., 0., 0., 1.]) or
            not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=.002) or
            np.linalg.det(t[:3, :3]) < .998):
        stop('invalid_transform')
    return t


def frame(first=False, navigation=False):
    if first:
        sample = robo.observe()
        if ctx.get('initial_rgb', sample['vision']).get('frame_id') != sample['vision'].get('frame_id'):
            stop('initial_frame_mismatch')
    else:
        if not state['moved']:
            stop('no_new_view')
        r = call('observe', mode='capture')
        sample = r['observation']
        if r['observation_id'] != sample['vision']['frame_id']:
            stop('exposure_mismatch')
    v = sample['vision']
    fid = v.get('frame_id')
    calibrated = v.get('calibration') == 'current'
    rig_view = navigation and v.get('calibration') == 'rig'
    initial_body_only=first and v.get('calibration') in ('unknown','rig')
    if (not fid or fid in state['frames'] or v.get('status') != 'captured' or
            v.get('stale') is not False or not (calibrated or rig_view or initial_body_only) or
            v.get('source') != 'sam3_wapr_rgbd' or
            not state.get('time', -1.) < v['frame_time_s'] <= sample['time_s']):
        stop('unusable_frame')
    state['frames'].append(fid)
    state.pop('empty_reference',None)
    state.pop('lead_choice',None)
    state.pop('height_request',None)
    state.pop('lead_signal',None)
    state.pop('origin_cut',None)
    state.pop('opening_issue',None)
    state.pop('depth_start',None)
    state.pop('current_view_failure',None)
    state.pop('risk',None)
    state.update(moved=False, time=v['frame_time_s'], sample=sample, vision=v)


def registered(cad, navigation=False):
    v = state['vision']
    if v['calibration'] != 'current' and not (navigation and cad == 'cup' and v['calibration'] == 'rig'):
        stop('contact_calibration_missing')
    items = [r for key, r in v['registered'].items()
             if r.get('cad') == cad and r.get('object_id') == key
             and key not in v.get('invalidated', {}) and r.get('pose_source') == 'current'
             and r.get('source') == v['source'] and r.get('calibration') == v['calibration']
             and r.get('frame_id') == v['frame_id'] and r.get('observation_id')
             and r.get('frame_time_s') == v['frame_time_s'] == r.get('depth_time_s')
             and r.get('fit_score', 0.) >= .25]
    if len(items) != 1:
        stop(cad + '_not_uniquely_registered')
    item = items[0]
    old = state['identities'].get(cad)
    if old and (item['object_id'] != old['object_id'] or
                (item['instance_id'] != old['instance_id'] and
                 not matches(item.get('associated_from') or {}, old))):
        stop('identity_changed')
    if cad == 'door':
        target = v['targets']['door']
        detected = target['instances'][item['instance_id']]
        component = detected.get('component', {})
        if (target.get('reason') or detected.get('reason') or
                detected.get('object_id') != item['object_id'] or
                component.get('supported') is not True or component.get('region') != 'vertical_handle'):
            stop('unconfirmed_handle')
    if v['calibration'] == 'current':
        state['identities'][cad] = item
    return item, matrix(item['world_T_object'])


def binding(item):
    return dict(object_id=item['object_id'], observation_id=item['observation_id'])


def matches(row, item):
    return (row.get('pose_source') == 'current' and
            all(row.get(k) == item[k] for k in ('object_id', 'observation_id', 'frame_id', 'instance_id')))


def visible_cads():
    v = state['vision']
    return [r.get('cad') for r in v['registered'].values()
            if r.get('pose_source') == 'current' and r.get('frame_id') == v['frame_id']]


def hand(side):
    return state['sample']['robot']['hands'][side]


def fingers(side):
    h = hand(side)
    cmd, enc = np.asarray(h['command_rad']), np.asarray(h['encoder_rad'])
    if cmd.shape != (6,) or enc.shape != (6,) or not np.isfinite(cmd - enc).all():
        stop('finger_feedback_missing')
    return cmd - enc


def arm_ok(fit):
    return fit.get('flags') == [] and 0. < fit.get('wrist_reach_fraction', 0.) <= 1.


def preview(rows, mode='direct'):
    state.pop('conflict',None)
    state.pop('lead_signal',None)
    state.pop('origin_cut',None)
    state.pop('lens_route',None)
    state.pop('height_signal',None)
    state.pop('risk',None)
    r = call('preview_bimanual', optional=True, segments=rows, clearance_mode=mode)
    if not r:
        return None
    approved = rows if mode == 'direct' else r.get('clear_segments')
    a = r['assessment']
    env = a.get('environment', {})
    visibility = env.get('visibility', {})
    signal=env.get("empty_reference")
    if signal:
        cup=state["identities"].get("cup") or {}
        key=rows[-1].get("right",{}).get("candidate")
        if (not key or mode!="direct" or not cup or state["moved"] or
                signal.get("schema")!="empty-reference-rank/1" or
                signal.get("motion_authorized") is not False or signal.get("full_preview_required") is not True
                or signal.get("side")!="right" or signal.get("role")!="free" or signal.get("candidate")!=key
                or signal.get("table")!=view_menu or env.get("frame_id")!=state["frames"][-1]
                or env.get("checked") is not True or env.get("stale") is not False
                or a.get("feasible") is not False or "view_coverage_insufficient" not in a.get("issues",[])
                or any(signal.get(k)!=cup[k] for k in ("object_id","observation_id","instance_id","frame_id"))
                or signal["frame_id"]!=state["frames"][-1]
                or not all(b.get("right",{}).get("candidate")==key for b in r["registration_bindings"])):
            stop("unbound_view_recommendation",True)
        block=signal.get("origin_conflict")
        if block:
            if (block.get("schema")!="measured-opening-obstruction/1" or block.get("side")!="right"
                or block.get("kind")!="unassigned_return" or block.get("negative_only") is not True
                or block.get("physical_collision") is not None or block.get("at_measured_origin") is not True
                or block.get("grasp_permission") is not False or not block.get("interior_m",0.)>=.00025
                or not .045<block.get("optical_z_m",0.)<block.get("point_z_m",0.)
                or block.get("frame_id")!=signal["frame_id"]):
                stop("unbound_measured_origin",True)
            state["origin_cut"]=dict(candidate=key,frame=signal["frame_id"],proof=block)
        lens=signal.get("lens_ray")
        if lens:
            axis=np.asarray(lens.get("unit_world",[]))
            if (block or lens.get("schema")!="whole-route-ray/1" or lens.get("frame_id")!=signal["frame_id"]
                or lens.get("side")!="right" or lens.get("candidate")!=key
                or lens.get("motion_authorized") is not False or lens.get("full_coverage_required") is not True
                or not .17<lens.get("distance_m",0.)<.86 or axis.shape!=(3,)
                or not abs(np.linalg.norm(axis)-1.)<1.e-8):
                stop("unbound_lens_route",True)
            if (state.get("wrist_aligned") and state.get("pregrasped") and
                not any(g["segment"]>1 for g in visibility.get("gaps",[])) and
                not any(h["segment"]==2 and h["link"]=="hand" for h in env.get("hits",[]))):
                state["lens_route"]=lens
        height=signal.get("free_height")
        if height and height.get("choices") and not state.get("lead_done") and state.get("pregrasped"):
            if (height.get("schema")!="free-height/1" or height.get("permitted") is not False
               or height.get("observed_improvement") is not False or height.get("side")!="right"
               or height.get("frame_id")!=signal["frame_id"] or height.get("candidate")!=key
               or height.get("status")!="proposed" or len(height["choices"])>3):
                stop("unbound_free_height",True)
            state["height_signal"]=height
        direction=signal.get("alignment")
        if direction and direction.get("choices") and not state.get("lead_done") and state.get("pregrasped"):
            if (direction.get("schema")!="open-axis/1" or direction.get("candidate")!=key
                or direction.get("command") is not False or direction.get("side")!="right"
                or direction.get("motion_authorized") is not False
                or direction.get("requires_full_preview") is not True
                or direction.get("frame_id")!=signal["frame_id"] or len(direction["choices"])>5):
                stop("unbound_axis_advice",True)
            state["lead_signal"]=direction
        order=[]
        seen=[]
        for entry in signal["sorted"]:
            number=entry.get("index")
            if (isinstance(number,bool) or not isinstance(number,int) or not 0<=number<len(view_menu) or
                number in seen or not all(math.isfinite(entry[k]) for k in ("rank","nominal_edge_px","orientation"))):
                stop("invalid_view_recommendation",True)
            seen.append(number)
            if entry["nominal_edge_px"]>=7. and entry["orientation"]>=.88:
                order.append(number)
        # In this free wrist transition, large vertical demands have hit
        # the physical tracking limit despite an admissible nominal path.
        # Prefer lifting within the prior reachable band when available.
        free=[]
        curve=[]
        for x in signal["sorted"]:
            i=x["index"]
            if i not in order:
                continue
            estimate=x.get("depth_estimate")
            if estimate:
                if (estimate.get("frame_id")!=signal["frame_id"] or estimate.get("approval") is not False
                    or estimate.get("scope")!="nominal_unloaded_right"):
                    stop("unbound_wrist_depth",True)
                straight=estimate.get("straight") or {}
                across=estimate.get("bend") or {}
                if straight.get("clear") is True and straight.get("samples")==37 and straight.get("hit") is None:
                    free.append(i)
                elif (across.get("clear") is True and across.get("samples")==37 and across.get("hit") is None
                      and .053<=view_menu[i][2]<=.065):
                    curve.append(i)
            elif x.get("sampled_overlap")==0 and x.get("sampled_near")==0:
                free.append(i)
        moderate=[i for i in free if .005<=view_menu[i][2]<=.026 and .22<=view_menu[i][5]<=.25
                     and -.56<=view_menu[i][3]<=-.44 and -.17<=view_menu[i][4]<=.05]
        # Rank complete target poses only. Keep the observed goal and all
        # measured after-dwell checks independent from this ranking.
        settled_choices=[i for i in moderate if -.168<=view_menu[i][4]<=-.145 and -.04<=view_menu[i][0]<=-.025]
        near_prior=[i for i in moderate if -.045<=view_menu[i][0]<=-.027 and i not in settled_choices]
        preferred=settled_choices+near_prior+[i for i in moderate if i not in near_prior and i not in settled_choices]
        low=[i for i in free if i not in moderate and .005<=view_menu[i][2]<=.045 and view_menu[i][5]>=.08]
        order=preferred+curve+low+[i for i in free if i not in moderate and i not in low]+[
                i for i in order if i not in free and i not in curve]
        state["empty_reference"]=dict(order=order,bends=curve,frame=signal["frame_id"],candidate=key,
                        cost_ms=signal.get("computed_ms"),selected=[x for x in signal["sorted"] if x["index"] in order[:2]])
    # Keep all public results. Only an unchanged first-interval witness
    # on this very exposure can end the search for other wrist endpoints.
    if (state.get("transit_checked") and state.get("frames") and env.get("checked") is True
            and env.get("stale") is False and env.get("frame_id")==state["frames"][-1]
            and a.get("feasible") is False and "environment_clearance" in a.get("issues",[])):
        for hit in env.get("first_depth",[]):
            if (hit.get("segment")!=1 or hit.get("interval")!=0 or hit.get("phase")!="encoder_to_plan"
                    or hit.get("link")!="forearm" or hit.get("measured_box_overlap") is not True
                    or hit.get("source")!="workspace_depth"):
                continue
            point=hit.get("depth_point_world_m")
            if not isinstance(point,list) or len(point)!=3:
                continue
            same=state.get("depth_start")
            here=dict(frame=env["frame_id"],side=hit["side"],link=hit["link"],
                      box=hit["box_index"],point=point)
            retained=any(y.get("segment")==1 and y.get("side")==hit["side"] and y.get("link")==hit["link"]
                         and y.get("obstacle")=="depth" and y.get("tick")==1 for y in env["hits"])
            if not retained:
                continue
            if same==here and not state.get("moved"):
                ctx["first_depth_repeat"]=dict(here,measured_axis_gap_mm=hit["measured_axis_gap_mm"],
                       reason="same_measured_start",remaining="deferred",physical_dispatch=False)
                stop("repeated_measured_forearm_conflict")
            state["depth_start"]=here
            break
    diag=r.get('diagnostic') or {}
    if diag:
        if (not state['frames'] or diag.get('frame_id')!=state['frames'][-1] or
                diag.get('frame_id')!=env.get('frame_id') or env.get('stale') is not False):
            stop('stale_preview_diagnostic',True)
        if a.get('feasible') is False:
            note=dict(frame=diag['frame_id'],sequence=diag['sequence'],causes=diag.get('causes',[]),
                      candidates=diag.get('candidate_ids',[]),levels=diag.get('levels',[]),
                      request_sha256=diag.get('request_sha256'),duplicate=diag.get('already_tried'))
            ctx['last_preview_rejection']=note
            # A shared starting symptom informs the next task decision only.
            # No permission or collision conclusion is inherited by another path.
            if (visibility.get('required') is True and 'view_coverage_insufficient' in a.get('issues',[])
                    and any(x.get('side')=='right' and x.get('segment')==1 and x.get('first_tick')==1
                            for x in visibility.get('gaps',[]))
                    and any(x.get('side')=='right' for x in diag.get('static_constraints',[])) and
                    any(seg.get('right',{}).get('candidate') in note['candidates'] for seg in rows)):
                state['opening_issue']=note
                # Further approach shapes on the same exposure cannot change
                # an uncovered *measured start*. Require two distinct plans
                # with the same registered shutter, side, link and start cause.
                blocked=None
                next_start=None
                for witness in env.get("inspection",[]):
                    if (witness.get("stage")!="visibility" or witness.get("frame_id")!=diag["frame_id"]
                            or witness.get("segment")!=1 or witness.get("side")!="right"):
                        continue
                    for band in witness.get("intervals",[]):
                        gap=band.get("first_gap")
                        if band.get("phase")!="measured_static" or not gap:
                            continue
                        next_start=dict(frame=diag["frame_id"],part=gap.get("part"),
                             reason=gap.get("raw",{}).get("reason"),lens=gap.get("raw",{}).get("lens"))
                        if not next_start["part"] or not next_start["lens"]:
                            continue
                        blocked=state.get("current_view_failure")
                        if (state.get("pregrasped") and blocked and blocked["start"]==next_start and
                                blocked.get("request")!=note["request_sha256"] and not state.get("moved")):
                            ctx["uncovered_start"]=dict(next_start,deferred="remaining contact alternatives")
                            stop("repeat_uncovered_measured_opening")
                        state["current_view_failure"]=dict(start=next_start,request=note["request_sha256"])
        elif any(x.get('side')=='right' and x.get('segment')==1 and x.get('obstructed',0)>0
                 for x in diag.get('tracking_evidence',[])):
            state['risk']=diag['tracking_evidence']
    advice=r.get('approach_preview') or {}
    if (advice.get('version')=='rsi3-approach/1' and
            advice.get('motion_authorized') is False and
            advice.get('frame_id')==state['frames'][-1]==env.get('frame_id') and
            a.get('feasible') is False and advice.get('other_arm_affected') is True):
        state['conflict']=advice
    if (not approved or a.get('feasible') is not True or a.get('issues') != [] or
            a.get('arm_issues') != [] or not 0. <= a['max_tilt_deg'] < 20. or
            not min(a['com_margin_mm'], a['capture_margin_mm']) > 0. or
            env.get('checked') is not True or env.get('stale') is not False or
            env.get('frame_id') != state['frames'][-1] or env.get('hits') != [] or
            (visibility.get('required') and visibility.get('gaps')) or
            len(r['plan_envelope']) != len(approved)):
        return None
    if diag and (diag.get('disposition')!='computed' or not diag.get('plan_sha256')):
        stop('missing_approved_plan_binding',True)
    for seg, plan in zip(approved, r['plan_envelope']):
        for side in ('left', 'right'):
            if (side in seg or 'pelvis_delta_m' in seg) and (
                    not arm_ok(a['arm_fit'].get(side,{})) or
                    not plan['arm_clearance'].get(side,{}).get('min_rad',-1.) >= 0.):
                return None
    if len(approved)==1 and 'pelvis_delta_m' in approved[0] and (
            'left' not in approved[0] and 'right' not in approved[0]):
        # In this plan both palms must stay at the existing world targets.
        # An absent goal, unverified arm or a sweep is not a stationary arm.
        if not r.get('goals') or not palms_at(r['goals'],15.,8.):
            return None
        state['fixed_palms']=r['goals']
    bindings = r.get('registration_bindings')
    if not isinstance(bindings, list) or len(bindings) != len(approved):
        return None
    for seg, pair in zip(approved, bindings):
        if 'registration' in seg and pair.get('rigid') != seg['registration']:
            return None
        for side in ('left', 'right'):
            target = seg.get(side, {})
            if 'candidate' in target and pair.get(side, {}).get('candidate') != target['candidate']:
                return None
            if 'contact_object_id' in target and (
                    pair.get(side, {}).get('object_id') != target['contact_object_id'] or
                    pair.get(side, {}).get('observation_id') != target['contact_observation_id']):
                return None
    state['bindings'] = bindings
    state['travel'] = r.get('approach_motion') or {}
    return approved


def palms_at(goals,mm,deg):
    hands = robo.observe()['robot']['hands']
    for side in ('left','right'):
        if not goals.get(side):
            return False
        fk = matrix(hands[side]['fk'])
        point = np.asarray(goals[side]['xyz'])
        quat = np.asarray(goals[side]['xyzw'])
        if (point.shape != (3,) or quat.shape != (4,) or
                not abs(np.linalg.norm(quat)-1.) < .001):
            stop('invalid_retraction_goal')
        x,y,z,w = quat/np.linalg.norm(quat)
        skew = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        rot = np.eye(3)+2.*(w*skew+skew@skew)
        distance = float(np.linalg.norm(point-fk[:3,3])*1000.)
        relative = rot.T@fk[:3,:3]
        cosine = float((relative[0,0]+relative[1,1]+relative[2,2]-1.)/2.)
        if not distance <= mm or not cosine >= math.cos(math.radians(deg)):
            return False
    return True


def check_retraction(goals):
    # Empty hands only. The reported endpoint still has residual motion.
    # Keep the same command, then compare FK with the original world goals.
    dwell = call('hold',seconds=.30)
    if dwell.get('physics_advanced') is not True or dwell.get('seconds',0.) < .30:
        stop('settle_unconfirmed',True)
    settle('before')
    if not palms_at(goals,26.,20.):
        stop('wrist_residual')
    ctx['retraction_verified_after_hold'] = True


def execute(approved, free_retract=False):
    if not approved:
        stop('no_feasible_route')
    v = robo.observe()['vision']
    if v.get('frame_id') != state['frames'][-1] or v.get('stale') is not False:
        stop('preview_expired')
    r = call('move_bimanual', segments=approved)
    track = r.get('tracking', {})
    if (r.get('registration_bindings') != state.pop('bindings') or
            r.get('execution_status') != 'completed' or track.get('available') is not True or
            track.get('stalled') is not False or len(r.get('hand_readbacks', [])) != len(approved)):
        stop('unconfirmed_endpoint', True)
    needs_settle = False
    for side in ('left', 'right'):
        if any(side in row for row in approved):
            read = r['hand_readbacks'][-1].get(side, {})
            residual = np.asarray(read.get('remaining_mm', []))
            rotation = np.asarray(read.get('remaining_rotvec_rad', []))
            if (residual.shape != (3,) or rotation.shape != (3,) or
                    not np.isfinite(residual).all() or not np.isfinite(rotation).all() or
                    not 0 <= track[side]['mm'] <= 40. or not 0 <= track[side]['deg'] <= 24.):
                stop('wrist_residual')
            mm = max(track[side]['mm'],np.linalg.norm(residual))
            deg = max(track[side]['deg'],math.degrees(np.linalg.norm(rotation)))
            if mm > 26. or deg > 20.:
                if not free_retract or mm > 40. or deg > 24. or not r.get('goals'):
                    stop('wrist_residual')
                needs_settle = True
    if needs_settle:
        check_retraction(r['goals'])
    return r


def move(rows):
    return execute(preview(rows))


def surface(item):
    r = call('register_support_surface', **binding(item))
    p = r.get('patch') or {}
    bounds = p.get('bounds_object_m')
    # This is a geometric landing opportunity, not evidence of applied load.
    if (not matches(r, item) or r.get('found') is not True or
            not bounds or not all(bounds[0][j] <= 0 <= bounds[1][j] for j in (0, 1)) or
            not p['normal_world'][2] >= .993 or
            not abs(p['offset_m'] - item['profile']['bounds'][0][2]) <= .012):
        stop('missing_support_under_cup')
    return r.get('worktop')


def cup_direction(item):
    # Use the measured right wrist and the visible cup centre to choose
    # a front entry. Cup CAD yaw is ambiguous for a symmetric container.
    target = matrix(item['world_T_object'])[:3,3]
    start = matrix(hand('right')['fk'])[:3,3]
    motion = target-start
    line = np.array([motion[0],motion[1],0.])
    if np.linalg.norm(line)<.13:
        return None
    fwd = line/np.linalg.norm(line)
    inward = np.array([-fwd[1],fwd[0],0.])
    normal = math.cos(.71)*inward-math.sin(.71)*up
    axis = math.cos(.31)*fwd-math.sin(.31)*(math.sin(.71)*inward+math.cos(.71)*up)
    return dict(frame='world',palm_normal=normal.tolist(),wrist_to_knuckles=axis.tolist())


def close_then_lift(item,candidate,evidence,entry=None):
    # Contact with the registered cup is only allowed at the end of
    # an approach plan. Re-observe before binding the independent lift.
    contacts=candidate.get('contacts') or []
    if ('thumb' not in contacts or not any(k in contacts for k in ('index','middle','ring','pinky'))
            or len(candidate.get('squeeze_rad') or [])!=6):
        return None
    cid=candidate['id']
    approach=dict(seconds=1.12,right=dict(candidate=cid,stage='pregrasp'))
    closing=dict(seconds=.88,settle_s=.28,right=dict(candidate=cid,stage='squeeze'))
    # Open approach variants and an optional same-frame support adjustment
    # are task requests. Keep the signed local candidate and all finger axes
    # unchanged. Only a fresh, complete preview of the final plan can be used.
    corrections=(entry or {}).get("wrist_hypotheses",[])
    wrist=[h for h in corrections if h.get("candidate")==cid]
    shift=None
    if wrist:
        h=wrist[0]
        shift=np.asarray(h.get("delta_m",[]),float)
        if (len(wrist)!=1 or shift.shape!=(3,) or not np.isfinite(shift).all()
            or not 0.<np.linalg.norm(shift)<=h.get("bound_m",0.)<=.009
            or abs(np.linalg.norm(shift)-h.get("offset_m",0.))>.000001
            or h.get("schema")!="agent-hand-wrist-proposal/1" or h.get("side")!="right"
            or h.get("motion_authorized") is not False or h.get("original_preview_required") is not True
            or h.get("contact_axes_preserved") is not True or h.get("pose_changed") is not False
            or len(h.get("reference_id",""))!=64 or h.get("unverified") is not True
            or h.get("spread_fraction")!=.6 or not 0.<=h.get("spread_reserve_m",-1.)<=.001
            or h.get("spread_reserve_m")>.6*h.get("support_p90_m",0.)+1.e-10
            or not shift[2]>0. or not abs(shift[2]-h.get("residual_m",0.)-h["spread_reserve_m"])<.0015
            or any(h.get(k)!=item[k] for k in ("instance_id","frame_id","object_id","observation_id"))):
            stop("unbound_task_wrist_offset",True)
        adjustment=h.get("tangent")
        if adjustment is not None:
            nominal=np.asarray(adjustment["nominal_m"])
            local=np.asarray(adjustment["relative_m"])
            normal=np.asarray(adjustment["normal"])
            history=adjustment["compared"]
            if (adjustment.get("schema")!="support-tangent/1" or h.get("basis")!="support_ray_and_tangent"
                    or adjustment.get("motion_authorized") is not False or adjustment.get("preview_required") is not True
                    or adjustment.get("active_contacts_changed") is not False
                    or adjustment.get("forecast")!="nominal_endpoint_only" or len(history)<2
                    or not history[0][:2]==[0.,0.] or not history[0][2]>0 or history[-1][2]!=0
                    or adjustment.get("basis")!=history[-1][:2] or nominal.shape!=(3,) or local.shape!=(3,)
                    or normal.shape!=(3,) or not abs(np.linalg.norm(normal)-1.)<.001 or not normal[2]>.993
                    or not np.linalg.norm(nominal+local-shift)<1.e-9 or not abs(local@normal)<1.e-8
                    or not 0.<np.linalg.norm(local)<.000708 or not np.linalg.norm(local)<=h["support_p90_m"]
                    or not 0.<np.linalg.norm(nominal)<=h["bound_m"] or adjustment["new_m"]!=h["delta_m"]
                    or adjustment.get("measured_p90_m")!=h["support_p90_m"]):
                stop("unverified_tangent_suggestion",True)
            evidence["tangent_hint"]=dict(parent=cid,frame=item["frame_id"],applied_m=local.tolist(),
                    compared=history,preview_required=True)
        evidence["new_wrist_reference"]=dict(id=h["reference_id"],parent=cid,
                   frame=item["frame_id"],offset_m=shift.tolist(),preflight_required=True)
    offset=matrix(state['sample']['robot']['base_T'])[:3,:3]@[-.054,.012,.034]
    high=dict(seconds=1.34,right=dict(candidate=cid,stage='pregrasp',
                                     express='world',delta_m=offset.tolist()))
    proposals=[]
    if entry and entry.get('schema')=='registered_entry/2':
        offers=[s for s in entry.get('suggestions',[]) if s.get('candidate')==cid]
        # An unapproved contact-aware route still needs the full original
        # preview, including both arms, visibility, contact and motion checks.
        trials=[s for s in entry.get('open_hypotheses',[]) if s.get('candidate')==cid]
        if not offers and trials:
            trial=trials[0]
            if (len(trials)!=1 or trial.get('schema')!='agent-hand-open/1' or
                    trial.get('status')!='needs_original_preview' or trial.get('side')!='right'
                    or trial.get('reference')!='candidate_pregrasp' or trial.get('motion_authorized') is not False
                    or entry.get('motion_authorized') is not False or trial.get('full_preview_required') is not True
                    or not trial.get('unresolved') or any(x not in ('visibility_unverified','check_contact_part')
                                                      for x in trial.get('unresolved',[]))
                    or not trial.get('path_sha256') or not trial.get('wrist_turn_deg',180.)<100.
                    or not trial.get('table_gap_m',0.)>=.003
                    or any(trial.get(k)!=item[k] for k in ('object_id','instance_id','frame_id','observation_id'))):
                stop('inconsistent_open_hypothesis',True)
            position=np.asarray(trial['xyz'])
            axes=np.asarray(trial['xyzw'])
            if (position.shape!=(3,) or axes.shape!=(4,) or not np.isfinite(position).all()
                    or not abs(np.linalg.norm(axes)-1.)<=.00001):
                stop('invalid_entry_axes',True)
            evidence["open_hypothesis"]=dict(candidate=cid,frame=item["frame_id"],
                path=trial["path_sha256"],unresolved=trial["unresolved"])
            via=dict(seconds=1.36,right=dict(candidate=cid,stage='pregrasp',
                        xyz=position.tolist(),xyzw=axes.tolist()))
            proposals.append((via,'direct'))
        if len(offers)>1:
            stop('inconsistent_entry_geometry',True)
        if offers:
            entry=dict(entry,candidate=cid,xyz=offers[0]['xyz'],xyzw=offers[0]['xyzw'],
                       reference=offers[0]['reference'],table_gap_m=offers[0].get('table_gap_m'))
        else:
            entry=None
    if entry and entry.get('status')=='proposal' and entry.get('candidate')==cid:
        point=np.asarray(entry.get('xyz',[]))
        rotation=np.asarray(entry.get('xyzw',[]))
        if (entry.get('schema') not in ('registered_entry/1','registered_entry/2') or entry.get('motion_authorized') is not False
                or entry.get('side')!='right' or entry.get('reference')!='candidate_pregrasp'
                or any(entry.get(k)!=item[k] for k in ('frame_id','observation_id','object_id','instance_id'))
                or not (entry.get('table_gap_m') or 0.)>=.003 or point.shape!=(3,) or
                rotation.shape!=(4,) or not np.isfinite(point).all() or
                not abs(np.linalg.norm(rotation)-1.)<.001):
            stop('unbound_entry_geometry',True)
        # Keep the candidate's verified opening and the unmodified squeeze.
        # A change to the free entry requires its own complete preflight.
        alternate=dict(seconds=1.36,right=dict(candidate=cid,stage='pregrasp',
                        xyz=point.tolist(),xyzw=rotation.tolist()))
        proposals.append((alternate,'direct'))
    proposals.extend([(approach,'direct'),(high,'direct')])
    if len(proposals)==2 and shift is None:
        proposals.append((approach,'approach'))
    attempted_here=0
    for via,mode in proposals:
        end=closing
        if shift is not None:
            off=np.asarray(via["right"].get("delta_m",[0.,0.,0.]))
            tip=dict(via["right"],express="world",delta_m=(off+shift).tolist())
            via=dict(via,right=tip)
            end=dict(closing,right=dict(closing["right"],express="world",delta_m=shift.tolist()))
        plan=preview([via,end],mode)
        attempted_here+=1
        evidence['paths']+=1
        lens=state.pop("lens_route",None)
        if (not plan and mode=="direct" and lens and not state.get("moved")
                and lens["frame_id"]==item["frame_id"] and lens["candidate"]==cid
                and not state.get("origin_cut") and not state.get("ray_tried")
                and empty_for_alignment() and settled()):
            # One original, complete candidate-bound request, including its
            # first interval. No partial approval and no stand-alone withdrawal.
            lead=state.pop("lead_signal",None)
            height=state.pop("height_signal",None)
            ray=np.asarray(lens["unit_world"])
            prefix=dict(seconds=1.15,right=dict(use_measured=True,express="world",delta_m=(.083*ray).tolist()))
            combined=[prefix,via,end]
            state["ray_tried"]=True
            if robo.validate_call("preview_bimanual",dict(segments=combined,clearance_mode="direct")).get("valid"):
                plan=preview(combined)
                attempted_here+=1
                evidence['paths']+=1
                evidence["whole_route"]=dict(frame=item["frame_id"],candidate=cid,approved=bool(plan))
            if not plan:
                if lead:state["lead_signal"]=lead
                if height:state["height_signal"]=height
        if not plan:
            shared=state.get('opening_issue') or {}
            heading=state.pop("lead_signal",None)
            height=state.pop("height_signal",None)
            if (height and not heading and height["frame_id"]==item["frame_id"] and height["candidate"]==cid
                and shared.get("frame")==item["frame_id"] and cid in shared.get("candidates",[])
                and state.get("pregrasped") and state.get("wrist_aligned") and not state.get("lead_done")
                and empty_for_alignment()):
                state["height_request"]=height
                evidence["starting_constraint"]=shared
                return None
            if (heading and heading["candidate"]==cid and heading["frame_id"]==item["frame_id"]
                    and shared.get("frame")==item["frame_id"] and cid in shared.get("candidates",[])
                    and (state.get("pregrasped") or state.get("transit_checked")) and not state.get("lead_done") and empty_for_alignment()):
                axis=np.asarray(heading.get("intended_xyzw",[]),float)
                signed=np.asarray(candidate["pose"]["xyzw"],float)
                if (axis.shape!=(4,) or signed.shape!=(4,) or
                         not abs(np.linalg.norm(axis)-1.)<.0001 or not abs(axis@signed)>.999):
                    stop("grasp_orientation_mismatch",True)
                state["lead_choice"]=heading
                evidence["starting_constraint"]=shared
                evidence["active_alignment_proposed"]=cid
                return None
            cut=state.pop("origin_cut",None)
            if (cut and state.get("pregrasped") and not state.get("moved") and cut["candidate"]==cid
                and cut["frame"]==item["frame_id"] and shared.get("frame")==item["frame_id"]
                and cid in shared.get("candidates",[])):
                ctx["uncovered_start"]=dict(cut,deferred="remaining same-origin contacts")
                stop("uncovered_measured_origin")
            if (shared.get('frame')==item['frame_id'] and cid in shared.get('candidates',[]) and
                    not state.get('pregrasped') and state.get('transit_checked') and empty_for_alignment()):
                evidence['starting_constraint']=shared
                evidence['untried_references']=len(proposals)-attempted_here
                return None
            continue
        phase('close_on_cup')
        execute(plan)
        evidence['selected']=cid
        settle('contact')
        frame()
        fresh,pose=registered('cup')
        delta_cup=pose[:3,3]-matrix(item['world_T_object'])[:3,3]
        error=fingers('right')
        if (fresh['observation_id']==item['observation_id'] or
                np.linalg.norm(delta_cup)>.025 or not max(error[0],error[1])>.012
                or not np.max(error[2:])>.012 or
                not np.linalg.norm(pose[:3,3]-matrix(hand('right')['fk'])[:3,3])<.20):
            stop('prelift_contact_unconfirmed')
        phase('lift')
        return transport(fresh,[dict(seconds=.82,level=True,
                       origin_world_m=(pose[:3,3]+.093*up).tolist())])
    return None


def grip(item, side, tail, can_stage=False, remaining=None):
    cup = item['cad'] == 'cup'
    if (item['cad'],side) not in (('cup','right'),('door','left')):
        stop('task_hand_mismatch',True)
    # CAM4 pickup direction, expressed relative to the moving pelvis.
    # The reference only ranks a new B74 query on the current exposure.
    intent = dict(role='lift',loads=['gravity']) if cup else dict(role='pull',loads=['pull'])
    choices = [('body','power_wrap','lateral'), ('upper','tripod',None),
               ('body','tripod','down'), ('upper','tripod','measured'),
               ('upper','tip_pinch','down'), ('body','tripod',None)] if cup else [
        ('vertical_handle','tripod','handle'), ('vertical_handle','hook',None),
        ('vertical_handle','tip_pinch','handle')]
    if cup and (state.get('aisle_arrival')==item['frame_id'] or state.get('wrist_aligned')):
        choices=[('upper','tip_pinch','visible_arc'),('upper','tip_pinch','lift_arc'),
                 ('upper','tip_pinch','optical'),
                 ('upper','tripod','tangent'),
                 ('upper','tripod','ulnar'),('upper','tripod','angled')]+choices
    tried = []
    if remaining is not None:
        if (not cup or not can_stage or remaining['frame']!=item['frame_id'] or
                remaining['side']!=side or state['moved'] or not state.get('pregrasped')):
            stop('unbound_grasp_continuation',True)
        choices=choices[remaining['next_choice']:]
        tried=list(remaining.get('tried',[]))
    count = 0
    evidence = dict(frame=item['frame_id'],side=side,cad=item['cad'],queries=0,returned=0,
                    feasible=0,paths=0,shoulder=0,best_reach=None,approach=None)
    if 'grasp_search' not in ctx:
        ctx['grasp_search'] = []
    ctx['grasp_search'].append(evidence)
    for choice in range(len(choices)):
        region,kind,guided=choices[choice]
        evidence['next_choice']=choice+1
        evidence['tried']=tried
        if len(tried)>=(5 if cup else 8):
            break
        options = binding(item)
        query_intent=intent
        if guided in ('visible_arc','lift_arc'):
            # Pick independent thumb and index pad regions on the near arc of
            # this measured cylinder. A solve, an entry and a full preview are
            # still needed. This is neither a point observation nor a contact.
            center=matrix(item["world_T_object"])
            base=matrix(robo.observe()["robot"]["base_T"])
            bounds=np.asarray(item["profile"]["bounds"])
            span=bounds[1]-bounds[0]
            if (bounds.shape!=(2,3) or abs(span[0]-span[1])>.002 or
                    not .036<min(span[0],span[1])<.125 or center[2,2]<.975):
                continue
            toward=center[:3,:3].T@(base[:3,3]-center[:3,3])
            toward[2]=0.
            if np.linalg.norm(toward)<.14:
                continue
            toward=toward/np.linalg.norm(toward)
            cross=np.array([toward[1],-toward[0],0.])
            points=[]
            for digit,sign in (("thumb",1.),("index",-1.)):
                extent=58. if guided=='visible_arc' else 74.
                level=.35 if guided=='lift_arc' and state.get("pregrasped") else .73
                split=.08 if guided=='lift_arc' and state.get("pregrasped") else .10
                azimuth=-18. if guided=='visible_arc' else -11.
                angle=math.radians(extent*sign+azimuth)
                normal=math.cos(angle)*toward+math.sin(angle)*cross
                site=.5*(bounds[0]+bounds[1])+.465*min(span[0],span[1])*normal
                site[2]+=.5*span[2]*(level+split*sign)
                points.append(dict(digit=digit,surface="pad",point_object_m=site.tolist(),
                                   normal_object=normal.tolist(),tolerance_m=.009,angular_tolerance_rad=.78))
            options['grip_reference']=dict(frame="pelvis",palm_normal=[.15,.95,-.52],
                        wrist_to_knuckles=[.98,-.21,-.32])
            query_intent=dict(role='lift',loads=['gravity'],required=points)
            evidence['requested_pads']=points
        elif guided=='optical':
            options['grip_reference']=dict(frame='pelvis',palm_normal=[math.sin(.08),math.cos(.08),-.53],
                         wrist_to_knuckles=[math.cos(.08),-math.sin(.08),-.24])
            query_intent=dict(role='lift',loads=['gravity'],
                         required=[dict(digit=d,surface='pad') for d in ('thumb','index')])
        elif guided=='tangent':
            base=matrix(robo.observe()['robot']['base_T'])
            ray=matrix(item['world_T_object'])[:3,3]-base[:3,3]
            ray[2]=0.
            if np.linalg.norm(ray)<.15:
                stop('unverified_approach_axis')
            ray=ray/np.linalg.norm(ray)
            cross=np.array([-ray[1],ray[0],0.])
            options['grip_reference']=dict(frame='world',
                     palm_normal=(.958*ray-.286*cross).tolist(),
                     wrist_to_knuckles=(.286*ray+.958*cross-.055*up).tolist())
            query_intent=dict(role='lift',loads=['gravity'],
                              required=[dict(digit=d,surface='pad') for d in ('thumb','index','middle')])
        elif guided in ('ulnar','angled'):
            # Explicit right Revo2 pads. A changed wrist orientation must
            # be checked by B74 on this very exposure, including the thumb.
            digits=['thumb','middle','ring'] if guided=='ulnar' else ['thumb','index','middle']
            query_intent=dict(role='lift',loads=['gravity'],
                              required=[dict(digit=d,surface='pad') for d in digits])
            if guided=='ulnar':
                options['grip_reference']=dict(frame='pelvis',palm_normal=[.08,.85,-.53],
                                               wrist_to_knuckles=[.96,.08,-.24])
            else:
                options['grip_reference']=dict(frame='pelvis',palm_normal=[.27,.85,-.53],
                                               wrist_to_knuckles=[.97,.12,-.34])
        elif guided=='measured':
            direction=cup_direction(item)
            if not direction:
                continue
            options['grip_reference'] = direction
        elif guided=='down':
            options['grip_reference'] = dict(frame='pelvis',palm_normal=[.07,.73,-.68],
                                             wrist_to_knuckles=[.97,-.22,-.14])
        elif guided=='lateral':
            # Transfer the 1221 lateral grip relative to the robot, without
            # importing any past object transform or arm command.
            options['grip_reference'] = dict(frame='pelvis',palm_normal=[.18,.97,-.08],
                                             wrist_to_knuckles=[.97,-.18,.05])
        elif guided=='handle':
            options['grip_reference'] = dict(frame='object',palm_normal=[-.45,-.76,-.48],
                                             wrist_to_knuckles=[.89,-.34,-.29])
        r = call('generate_grasps', optional=True, side=side, object_region=region,
                 grasp_type=kind, contact_intent=query_intent, **options)
        evidence['queries'] += 1
        if not r or r.get('found') is not True:
            continue
        count += len(r['candidates'])
        evidence['returned'] = count
        # Collect the reason only. A rejected pose is never a motion target.
        for c in r['candidates']:
            fit = c.get('arm_fit') or {}
            ratio = fit.get('wrist_reach_fraction',0.)
            if (c.get('side')==side and matches(c.get('registration') or {}, item)
                    and 'needs_shoulder_shift' in (fit.get('flags') or [])
                    and math.isfinite(ratio) and ratio > 1.):
                evidence['shoulder'] += 1
                if evidence['best_reach'] is None or ratio < evidence['best_reach']:
                    evidence['best_reach'] = float(ratio)
        if cup and can_stage:
            # The local simulation Harness classifies the approach. A
            # pregrasp never consumes a rejected B74 pose as a command.
            entry=(r.get('grasp_guidance') or {}).get('approach') or {}
            if (entry.get('version')!='rsi3-approach/1' or entry.get('side')!=side or
                    entry.get('motion_authorized') is not False or
                    any(entry.get(k)!=item[k] for k in ('object_id','observation_id','frame_id'))):
                stop('unbound_approach_feedback',True)
            decision=entry.get('transition')
            if decision=='blocked':
                evidence['blocked']=entry.get('reason')
                continue
            if decision in ('preview','pregrasp'):
                if entry.get('within_tolerance') is not True:
                    stop('inconsistent_approach_feedback',True)
                evidence['approach']=entry
                if decision=='pregrasp':
                    # Once in range, change phase immediately. After a
                    # real pregrasp, look for an executable grasp instead.
                    if not state.get('pregrasped'):
                        return None
                    continue
            elif decision=='compensate':
                if entry.get('alignment_only') is True:
                    if (entry.get('within_tolerance') is not False or
                            state.get('realignment')!='withdrawn'):
                        continue
                    evidence['outside_bent']=evidence.get('outside_bent',0)+len(r['candidates'])
                    prior=evidence.get('outside_advice')
                    if not prior or entry['shortfall_m']<prior['shortfall_m']:
                        evidence['outside_advice']=entry
                    continue
                if not evidence.get('approach') or (not evidence['approach']['within_tolerance']
                        and entry['shortfall_m']<evidence['approach']['shortfall_m']):
                    evidence['approach']=entry
                continue
            elif decision=='search':
                continue
            else:
                stop('unknown_approach_feedback',True)
        ordered=r['candidates']
        ranking=r.get('entry_guidance') or {}
        if ranking.get('schema')=='registered_entry/2':
            if (ranking.get('motion_authorized') is not False or
                    ranking.get('full_preview_required') is not True or
                    ranking.get('status') in ('conflicting_candidate','unbound','unregistered_support')):
                stop('unbound_entry_ranking',True)
            order=ranking.get('order',[])
            available=[q['id'] for q in ordered if q.get('feasible') is True]
            if (order and (len(set(order))!=len(order) or any(k not in available for k in order)
                    or ranking.get('side')!=side or
                    any(ranking.get(k)!=item[k] for k in ('object_id','instance_id','observation_id','frame_id')))):
                stop('candidate_ranking_changed',True)
            evidence['ranking']=dict(status=ranking['status'],order=order,paths=ranking.get('distinct_paths'),
                                     untested=ranking.get('not_evaluated',[]),elapsed_s=ranking.get('elapsed_s'))
            if guided in ("optical","visible_arc","lift_arc"):
                trusted=[h["candidate"] for h in ranking.get("open_hypotheses",[])
                      if h.get("motion_authorized") is False and h.get("frame_id")==item["frame_id"]]
                # Within each entry family prefer lower nominal shadow cost.
                # A fresh full preview is mandatory for the first proposal too.
                order=[q["id"] for q in ordered if q["id"] in order and q["id"] in trusted]+[
                    q["id"] for q in ordered if q["id"] in order and q["id"] not in trusted]
                evidence["screened_optically"]=dict(frame=item["frame_id"],offered=order,open_geometry=trusted)
            ordered=[q for i in order for q in ordered if q['id']==i]
        for c in ordered[:5]:
            if (not c.get('id') or c['id'] in tried or
                    c.get('feasible') is not True or c.get('issues') != [] or
                    c['side'] != side or not matches(c['registration'], item) or
                    not arm_ok(c['arm_fit'])):
                continue
            tried.append(c['id'])
            evidence['feasible'] = len(tried)
            if cup and c.get('pre_count') and c.get('contacts'):
                lifted=close_then_lift(item,c,evidence,r.get('entry_guidance'))
                if lifted:
                    return lifted
                if (not state.get('pregrasped') and not state.get('loose_basis')
                        and c.get('pose',{}).get('xyzw')):
                    # Keep the observed rotation only. Never reuse the pose
                    # as an executable contact, or across an exposure.
                    state['loose_basis']=dict(frame_id=item['frame_id'],
                        xyzw=c['pose']['xyzw'],side=side)
                if evidence.get('starting_constraint'):
                    evidence['untried_candidates']=[q['id'] for q in ordered
                                                   if q['id'] not in tried and q.get('feasible') is True]
                    return None
                if len(tried)>=5:
                    break
                continue
            rows = [dict(seconds=seconds, **{side: dict(candidate=c['id'], stage=stage)})
                    for stage, seconds in [('pregrasp', .9), ('grasp', .52), ('squeeze', .54)]]
            approved = preview(rows + tail, 'approach')
            evidence['paths'] += 1
            if approved:
                evidence['selected'] = c['id']
                return execute(approved)
            if len(tried)>=8:
                break
        if len(tried)>=(5 if cup else 8):
            break
    if cup and can_stage:
        if (count and evidence.get('outside_bent')==count and not evidence.get('blocked')
                and state.get('realignment')=='withdrawn' and evidence['approach'] is None):
            # The Harness marked every row outside, with no usable pose.
            # Carry only the lower bound to the empty-stance calculation.
            evidence['approach']=evidence['outside_advice']
        return None
    stop('no_reachable_' + item['cad'] + '_grasp')


def carried():
    item, cup = registered('cup')
    palm = matrix(hand('right')['fk'])
    local = palm[:3, :3].T @ (cup[:3, 3] - palm[:3, 3])
    if (not fingers('right').max() > .012 or not cup[2, 2] > math.cos(math.radians(50)) or
            not np.linalg.norm(local - state['load']) <= state['radius']):
        stop('unconfirmed_carry')
    return item, cup


def transport(item, via):
    r = call('rigid_hand_path', hands=['right'], use_measured=True, via=via, **binding(item))
    if (not matches(r, item) or len(r['segments']) != len(via) or
            any(not matches(s['registration'], item) for s in r['segments'])):
        stop('payload_binding_mismatch')
    return move(r['segments'])


def delta(seconds, side, displacement, release=False):
    target = dict(delta_m=displacement.tolist())
    if release:
        target['joints_rad'] = state['rest'][side]
    return dict(seconds=seconds, **{side: target})


def pivot(door):
    return door[:3, 3] + door[:3, :3] @ hinge


def opening():
    item, leaf = registered('door')
    closed = state['closed']
    rel = closed[:3, :3].T @ leaf[:3, :3]
    angle = math.atan2(-rel[1, 0], rel[0, 0])
    if (not np.linalg.norm(pivot(leaf) - pivot(closed)) <= state['radius'] or
            not rel[2, 2] > .98):
        stop('inconsistent_hinge')
    return item, leaf, angle


def passage():
    item, leaf, angle = opening()
    # Project observed panel corners into the closed frame. Check the full
    # insertion lane, allowing room for both the cup and the carrying hand.
    lo, hi = item['profile']['bounds']
    inner = min((state['closed'][:3, 1] @ (leaf[:3, 3] - state['closed'][:3, 3] +
                 leaf[:3, :3] @ [x, y, z])) for x in (lo[0], hi[0])
                for y in (lo[1], hi[1]) for z in (lo[2], hi[2]))
    if not 0. < angle < math.pi or inner <= .116 + 2 * state['radius']:
        stop('doorway_not_clear')
    return item, leaf, angle


def close_door():
    door, leaf, angle = passage()
    rows = []
    # B74 palm geometry at measured start, then successive panel poses
    # about the observed hinge. The contact is unloaded before withdrawal.
    for i in range(8):
        yaw = -angle * (1. - max(0, i - 1) / 6.)
        rot = state['closed'][:3, :3] @ np.array([
            [math.cos(yaw), -math.sin(yaw), 0.],
            [math.sin(yaw), math.cos(yaw), 0.], [0., 0., 1.]])
        normal = rot[:, 0]
        anchor = pivot(leaf) - .281 * rot[:, 1] - .009 * normal - .017 * rot[:, 2]
        request = call('palm_contact_pose', side='left', zone='palm',
                       anchor_world=anchor.tolist(), normal_world=normal.tolist(),
                       fingers_world=(-rot[:, 2]).tolist(), clearance_m=.058 if i == 0 else 0.,
                       joints_rad=[.46, .28, .46, .46, .46, .46])
        if request.get('self_overlap') is not False:
            stop('press_geometry')
        pose = dict(request['pose'])
        if i == 7:
            pose.update(contact_object_id=door['object_id'], contact_observation_id=door['observation_id'])
        rows.append(dict(left=pose, seconds=1.1 if i == 0 else .52))
    forward = state['closed'][:3, 0]
    rows.extend([delta(.57, 'left', -.05 * forward),
                 delta(.76, 'left', -.152 * forward, True)])
    # Only the final segment may declare an explicit contact. Keep the
    # pressure and the measured separation as separate bound plans.
    move(rows[:8])
    frame()
    door, leaf, angle = opening()
    if abs(angle) > .15:
        stop('closure_not_reached')
    move(rows[8:])


def peak_joint_speed():
    robot = robo.observe()['robot']
    speed = np.asarray(robot['dq_rad_s'])
    if (speed.shape != (29,) or not np.isfinite(speed).all() or
            not matrix(robot['base_T'])[2, 2] > math.cos(math.radians(20.))):
        stop('unverified_stance')
    return float(np.max(np.abs(speed)))


def settled():
    return peak_joint_speed() <= .20


def settle(when):
    # Only passive observation of measured joints. No new RGB-D exposure.
    peak = peak_joint_speed()
    previous = peak
    for wait in range(4):
        if peak <= .20:
            return
        # A motion that is still settling just above the threshold can
        # earn a little more dwell. Never relax the measured arrival test.
        if wait >= 2 and (peak > .32 or peak >= previous):
            break
        dwell = call('hold', seconds=.30)
        if dwell.get('physics_advanced') is not True or dwell.get('seconds', 0.) < .30:
            stop('settle_unconfirmed', True)
        previous, peak = peak, peak_joint_speed()
        # A 2x increase after a dwell already puts us above .40 rad/s.
        # The peak may transfer from the arms to the legs or waist, so
        # check every axis. A second dwell is still a physical request.
        if peak > 2.*previous:
            ctx['settle_divergence'] = dict(previous_rad_s=previous, measured_rad_s=peak,
                                            hold_count=wait+1, when=when)
            stop('diverging_' + when + '_stance')
    if peak > .20:
        stop('unsettled_' + when + '_stance')


def useful_step(move_xy, turn, actual, angle):
    if (actual.shape != (2,) or not np.isfinite(actual).all() or
            not abs(angle - turn) <= .16):
        return False
    length = np.linalg.norm(move_xy)
    turned = abs(turn) >= .12 and abs(angle) >= .12 and angle * turn > 0.
    if length < .01:
        return turned and np.linalg.norm(actual) <= .16
    axis = move_xy / length
    progress = actual @ axis
    sideways = abs(axis[0] * actual[1] - axis[1] * actual[0])
    return (sideways <= .15 and 0. <= progress <= length + .12 and
            (progress >= .06 or turned))


def lateral_arrival(move_xy,turn,actual,angle):
    # The task for this leg is a lateral transfer. A diagonal projection
    # can under-report the gain on that axis. Keep the same 6 cm floor
    # on the measured lateral component and check the new offset as well.
    offset=state.get('alignment_target')
    if (offset is None or ctx['outcome']['phase']!='pickup_step' or
            not .14<=move_xy[1]<=.30 or not .06<=actual[1]<=move_xy[1]+.06 or
            not -.02<=actual[0]<=move_xy[0]+.03 or abs(angle-turn)>.16):
        return False
    x,y=offset[0]-actual[0],offset[1]-actual[1]
    new_y=math.cos(angle)*y-math.sin(angle)*x
    return bool(abs(offset[1]+.105)-abs(new_y+.105)>=.06)


def tuck_for_step(forward=.022, width=.295, height=.047, lift=0.):
    # Preflight a compact empty-handed posture from this frame's measured
    # wrists, with no finger action. Do not reuse this preview after motion.
    base = matrix(state['sample']['robot']['base_T'])
    row = dict(seconds=1.35)
    for side, sign in [('left',1.), ('right',-1.)]:
        start = matrix(hand(side)['fk'])[:3,3]
        point = base[:3,3] + base[:3,:3] @ [forward,sign*width,height]
        row[side] = dict(delta_m=(point - start).tolist(), use_measured=True)
        if lift:
            row[side]['rotvec'] = (-lift*base[:3,1]).tolist()
    return preview([row])


def raise_for_step(inset=.06, pelvis=None, retreat=False, central=False, folded=False, narrow=False, upright=False, working=False):
    # Use the current palm's longitudinal axis to pitch the fingers up.
    # Translate each wrist only enough to clear the front lip.
    base = matrix(state['sample']['robot']['base_T'])
    row = dict(seconds=1.5,settle_s=.30)
    back = dict(seconds=.92)
    if pelvis is not None:
        row['pelvis_delta_m'] = pelvis.tolist()
    for side,sign in [('left',1.),('right',-1.)]:
        fk = matrix(hand(side)['fk'])
        axis = np.array([fk[1,2],-fk[0,2],0.])
        if not np.linalg.norm(axis) > .35:
            return None
        rise = min(.16,base[2,3]+.204-fk[2,3])
        if rise < .11:
            return None
        angle = float(np.clip(.72-math.asin(float(np.clip(fk[2,2],-1.,1.))),.0,1.12))
        if central:
            # Turn the longitudinal hand axes into the camera cone while
            # keeping the elbows separated. Use only measured rotations.
            aim = base[:3,0]-.22*sign*base[:3,1]+.45*up
            if upright:
                # Shorter lateral arc for the fingers near the front lip.
                # Let the hand pitch up naturally as the elbow bends.
                aim = base[:3,0]+.03*sign*base[:3,1]+.55*up
            aim = aim/np.linalg.norm(aim)
            x,y,z = fk[:3,2]
            axis = np.array([y*aim[2]-z*aim[1],z*aim[0]-x*aim[2],x*aim[1]-y*aim[0]])
            if np.linalg.norm(axis) < .08:
                return None
            angle = min(1.12,math.acos(float(np.clip(fk[:3,2]@aim,-1.,1.))))
            rise = min(rise,.149)
        width = sign*((fk[:3,3]-base[:3,3])@base[:3,1])
        # Raised palms near the frame boundary lose calibration features.
        # Bring the wrists inside the field of view, with a separate clear
        # route for each hand and no approach through the midline.
        inward = float(np.clip(width-(.145 if narrow else .174),0.,inset))
        forward = .015
        if narrow:
            forward = float(np.clip(.171-(fk[:3,3]-base[:3,3])@base[:3,0],-.038,.018))
            rise=min(.166,base[2,3]+.192-fk[2,3])
        if folded:
            # A common withdrawal distance over-folds the nearer shoulder.
            # Bound the two paths in the current body frame instead.
            palm_x = (fk[:3,3]-base[:3,3])@base[:3,0]
            forward = float(np.clip((.124 if narrow else .100)-palm_x,-.085,0.))
            rise = min(.17,base[2,3]+.204-fk[2,3])
        if working:
            # Keep the working wrist in front of the shoulder as both
            # palms rise. The left hand withdraws behind the worktop lip.
            palm_x=(fk[:3,3]-base[:3,3])@base[:3,0]
            goal,width_goal=(.232,.126) if side=='right' else (.096,.177)
            forward=float(np.clip(goal-palm_x,-.09,.066))
            inward=float(np.clip(width-width_goal,0.,.12))
            rise=min(.165,base[2,3]+.193-fk[2,3])
        target = forward*base[:3,0]+rise*up-sign*inward*base[:3,1]
        if retreat:
            # First take the empty palms backwards along the measured
            # fingers. Then clear the counter from behind the fingertips.
            offset = -.095*fk[:3,2]-.043*up
            back[side] = dict(use_measured=True,delta_m=offset.tolist(),express='world')
            target -= offset
        row[side] = dict(delta_m=target.tolist(),express='world',
                         rotvec=(angle*axis/np.linalg.norm(axis)).tolist())
        if not retreat:
            row[side]['use_measured'] = True
    return preview([back,row] if retreat else [row])


def wrists_cleared():
    # A large two-handed withdrawal removes both palms from the sweep.
    # This is a distinct manipulation state, not another static exposure.
    hands = robo.observe()['robot']['hands']
    base = matrix(state['sample']['robot']['base_T'])
    back = True
    raised = True
    for side in ('left','right'):
        travel = matrix(hand(side)['fk'])[:3,3]-matrix(hands[side]['fk'])[:3,3]
        back = back and travel @ base[:3,0] >= .10
        raised = raised and travel[2] <= -.12
    return back or raised


def returned_from_clearance(request,turn,actual,angle):
    # A short plant displacement after a genuine two-arm withdrawal can
    # also bring both hands back to the walking posture. This invalidates
    # the old clearance image. Count at most one such change, never a
    # command alone or a small base adjustment with stationary hands.
    if (state.get('short_replan') or actual.shape!=(2,) or
            not np.isfinite(actual).all() or not abs(angle-turn)<=.16 or
            not np.linalg.norm(request)>=.18 or not .035<=np.linalg.norm(actual)<.075 or
            not actual@request>=.80*np.linalg.norm(request)*np.linalg.norm(actual)):
        return False
    before = state['sample']['robot']
    after = robo.observe()['robot']
    for side in ('left','right'):
        positions = []
        for robot in (before,after):
            base = matrix(robot['base_T'])
            palm = matrix(robot['hands'][side]['fk'])
            positions.append(base[:3,:3].T@(palm[:3,3]-base[:3,3]))
        if not np.linalg.norm(positions[1]-positions[0])>=.10:
            return False
    state['short_replan'] = True
    ctx['short_step_m'] = actual.tolist()
    return True


def ready_from_clearance(base,p,reach_short=False):
    # Start from the verified high palms, so the next sweep is visible.
    near=.455 if reach_short else .535
    if (state.get('ready') or state['vision']['calibration']!='current'
            or not (near < p[0] <= .635 and -.205 <= p[1] <= .15)):
        return False
    hands = [matrix(hand(s)['fk']) for s in ('left','right')]
    if min(h[2,3]-base[2,3] for h in hands)<.12:
        return False
    state['ready'] = True
    forward = np.array([base[0,0],base[1,0],0.])
    forward = forward/np.linalg.norm(forward)
    left = np.array([-forward[1],forward[0],0.])
    aim=.397 if reach_short else .46
    shift = min(.106,p[0]-aim)*forward+float(np.clip(.33*(p[1]+.105),-.03,.036))*left
    for scale in (1.,.72):
        row = dict(seconds=1.54,settle_s=.32,pelvis_delta_m=(scale*shift-.032*up).tolist())
        for side,sign in [('left',1.),('right',-1.)]:
            delta_hand = .118*forward-sign*.026*left-.019*up
            row[side] = dict(use_measured=True,delta_m=delta_hand.tolist(),express='world')
        plan = preview([row])
        if not plan:
            continue
        phase('ready')
        execute(plan)
        settle('ready')
        robot = robo.observe()['robot']
        for i,s in enumerate(('left','right')):
            fk = matrix(robot['hands'][s]['fk'])
            if not (fk[:3,3]-hands[i][:3,3])@forward >= .09:
                stop('ready_not_reached')
        frame()
        return True
    # If the approach has no clear hand path, reposition just the body
    # under the high, stationary palms. This is not permission to reach.
    # Both arms, support and environment still require their own preflight.
    row = dict(seconds=1.68,settle_s=.36,pelvis_delta_m=(shift-.028*up).tolist())
    plan = preview([row])
    if plan:
        phase('shoulder_alignment')
        reference = state.pop('fixed_palms')
        result = execute(plan)
        settle('ready')
        if (not result.get('goals') or not palms_at(result['goals'],26.,20.) or
                not palms_at(reference,26.,20.)):
            stop('stationary_palm_moved')
        after = matrix(robo.observe()['robot']['base_T'])
        if not (after[:3,3]-base[:3,3])@forward >= .075:
            stop('shoulder_shift_not_reached')
        frame()
        return True
    return False


def cleared_after_search():
    # Use the actual post-turn wrist positions only after our original
    # empty-hand retraction, completed turn and new calibrated exposure.
    if (state.get('steps')!=1 or not ctx.get('stance_feedback') or
            state['vision']['calibration']!='current' or not settled()):
        return False
    prev=ctx['stance_feedback'][-1]
    if (not prev['meaningful'] or np.linalg.norm(prev['request_m'])>.001
            or not .12<=abs(prev['yaw_rad'])<=.55):
        return False
    base=matrix(state['sample']['robot']['base_T'])
    for side,sgn in [('left',1.),('right',-1.)]:
        fk=matrix(hand(side)['fk'])
        x,y,z=base[:3,:3].T@(fk[:3,3]-base[:3,3])
        if (not .07<x<.20 or not .17<sgn*y<.30 or not -.06<z<.07
                or np.max(np.abs(fingers(side)))>.085 or
                np.max(np.abs(np.asarray(hand(side)['command_rad'])))>.15):
            return False
    return True


def walk(shift, yaw):
    if np.linalg.norm(shift) < .09 and abs(yaw) < .12:
        stop('no_useful_view_change')
    phase('stance')
    crossing = np.linalg.norm(shift)>.60
    if (not state.get('steps') and ctx.get('raised_from_natural') and settled()
            and np.linalg.norm(shift)<.001 and .12<=abs(yaw)<=.45 and
            state['vision'].get('calibration')=='current'):
        # The left hand is already visible. Ask the original two-arm sweep
        # to review the turn from the actual stance, without a second tuck.
        change_empty_stance(shift,yaw,False)
        return
    compact = state.pop('near_counter',False) or crossing
    if crossing and cleared_after_search() and 'cup' in visible_cads():
        item,cup=registered('cup')
        base=matrix(state['sample']['robot']['base_T'])
        edge=surface(item)
        if edge is not None:
            # The two hands are already behind the transit envelope.
            # Do not swing them up across their own frontal depth returns.
            shift,yaw=high_aisle(base,cup,edge)
            if not .30<=np.linalg.norm(shift)<=.846 or abs(yaw)>.24:
                stop('retraction_changed_route')
            settle('before')
            change_empty_stance(shift,yaw,True,posture_view=True)
            if ctx['stance_feedback'][-1]['meaningful']:
                state['aisle_arrival']=state['frames'][-1]
            return
    # The two longer folded-arm traversals both hit the right depth sweep.
    # Prefer the shorter aisle approach. Fold only as a clearance fallback.
    plan = raise_for_step() if crossing else None
    if not plan and compact:
        plan = tuck_for_step()
    if not plan and compact and not crossing:
        plan = raise_for_step(.061,central=True)
    if not plan and compact and not crossing:
        plan = raise_for_step(.031,central=True)
    if not plan and compact and not crossing:
        plan = raise_for_step(.036)
    if not plan and compact and not crossing:
        plan = raise_for_step()
    if not plan and compact:
        plan = raise_for_step(0.)
    if not plan and compact:
        plan = raise_for_step(retreat=True)
    if not plan and crossing:
        plan = raise_for_step(retreat=True,folded=True)
    if not plan and compact:
        # A higher, visible empty-hand pose may clear the counter and
        # avoid carrying the wrists outside the RGB field of view.
        plan = tuck_for_step(.165,.225,.198,.325)
    if not plan and compact:
        plan = tuck_for_step(.087,.254,.106,.17)
    if not plan:
        plan = preview([dict(seconds=1.2, left=dict(use_measured=True),
                             right=dict(use_measured=True))], 'retract')
    if not plan and not compact:
        plan = raise_for_step()
    if not plan and not compact:
        plan = tuck_for_step()
    if not plan:
        # Move out from the ribs and lift the fingers away from the edge.
        # Evaluate the whole sweep from measured FK on the same exposure.
        plan = tuck_for_step(.105,.314,.115)
    execute(plan, free_retract=True)
    # Sole forces are not exposed in CAM4. Rate checks cannot certify load.
    # The original stance planner and worker still check the whole sweep.
    settle('before')
    cleared = compact and wrists_cleared()
    if cleared:
        # The hands seen over the counter in the original exposure have
        # moved. Bind the next sweep to the new arms-clear depth image.
        if state.get('clear_views',0) >= 3:
            stop('retraction_view_budget')
        state['clear_views'] = state.get('clear_views',0)+1
        # Raised palms may leave the calibration view. A single rig-prior
        # image can guide an empty-handed transit, never an interaction.
        frame(navigation=True)
        item, cup = registered('cup',navigation=True)
        base = matrix(state['sample']['robot']['base_T'])
        p = base[:3,:3].T @ (cup[:3,3]-base[:3,3])
        rig = state['vision']['calibration'] == 'rig'
        if rig and p[0] <= .535:
            stop('contact_calibration_missing')
        if .27 <= p[0] <= .535 and abs(p[1]) <= .18:
            return
        if ready_from_clearance(base,p):
            return
        if crossing:
            shift, yaw = aisle_request(p)
            if not rig and high_palms(base):
                # Move toward the working shoulder while still out in
                # the aisle. Do not rely on a short last diagonal near
                # the table once the hands have returned to walking pose.
                # Request the visible support explicitly on this exposure.
                # The original gait planner can then use its table-edge
                # input, with the same independent sweep and tilt checks.
                edge=surface(item)
                shift,yaw=high_aisle(base,cup,edge)
        else:
            above = all(hand(s)['fk'][2][3]-base[2,3]>=.12 for s in ('left','right'))
            if (not rig and above and not state.get('flanked') and
                    .535 < p[0] <= .66 and -.044 <= p[1] <= .11):
                # Line the right shoulder up with the cup across the
                # open front of the counter. Do not walk into the lip.
                state['flanked'] = True
                shift = np.array([.109,float(np.clip(.261+p[1],.221,.293))])
                yaw = -.19
            else:
                shift, yaw = cup_waypoint(base,p,above)
            if rig:
                # Only use the coarse distance for transit. Stop short of
                # the pickup line and require a new hand-referenced view.
                shift[0] = min(shift[0],max(0.,p[0]-.48))
        state.pop('near_counter',False)
        high_crossing=crossing and not rig and high_palms(base)
        bound = .846 if high_crossing else (.815 if crossing else .471)
        if (np.linalg.norm(shift) < .09 or np.linalg.norm(shift) > bound or
                abs(yaw) > (.24 if high_crossing else .20)):
            stop('retraction_changed_route')
        settle('before')
    change_empty_stance(shift,yaw,cleared)
    if crossing and cleared and ctx.get('stance_feedback') and ctx['stance_feedback'][-1]['meaningful']:
        state['aisle_arrival']=state['frames'][-1]


def inward_rotation(base,start,sign,lift):
    # Revo2 X is the palm normal. Keep the thumb and other fingers
    # independent of the body reference, even for a clearance move.
    x=-sign*base[:3,1]
    z=base[:3,0]+lift*up
    z=z-(z@x)*x
    z=z/np.linalg.norm(z)
    y=np.array([z[1]*x[2]-z[2]*x[1],z[2]*x[0]-z[0]*x[2],z[0]*x[1]-z[1]*x[0]])
    rotation=np.array([x,y,z]).T@start[:3,:3].T
    trace=rotation[0,0]+rotation[1,1]+rotation[2,2]
    theta=math.acos(float(np.clip(.5*(trace-1.),-1.,1.)))
    if theta<.00001:
        return np.zeros(3)
    if theta>1.60:
        stop('excessive_wrist_rotation')
    raw=np.array([rotation[2,1]-rotation[1,2],rotation[0,2]-rotation[2,0],
                  rotation[1,0]-rotation[0,1]])
    return raw*(theta/(2.*math.sin(theta)))


def restore_visible_palms():
    # The worktop-aware gait may finish with both arms below the cameras.
    # Only an empty-hand posture is planned here, entirely from current FK.
    # A rig-only object registration must never become a contact target.
    phase('restore_hand_view')
    if state.get('hand_view_used') or not settled():
        stop('unconfirmed_hand_view')
    state['hand_view_used']=True
    base=matrix(state['sample']['robot']['base_T'])
    starts={}
    for side,sign in [('left',1.),('right',-1.)]:
        fk=matrix(hand(side)['fk'])
        starts[side]=fk
        x,y,z=base[:3,:3].T@(fk[:3,3]-base[:3,3])
        if (not -.075<=x<=.123 or not .13<=sign*y<=.31 or not -.22<=z<.006 or
                np.max(np.abs(fingers(side)))>.085 or
                np.max(np.abs(np.asarray(hand(side)['command_rad'])))>.15):
            stop('low_empty_hands_unverified')
    for front,width,height,lift in ((.131,.237,.086,.08),(.11,.251,.089,.0),
                                    (.143,.242,.135,.24),(.087,.267,.061,-.29)):
        row=dict(seconds=1.78,settle_s=.38)
        for side,sign in [('left',1.),('right',-1.)]:
            start=starts[side]
            goal=base[:3,3]+base[:3,:3]@[front,sign*width,height]
            row[side]=dict(use_measured=True,express='world',
                           delta_m=(goal-start[:3,3]).tolist(),
                           rotvec=inward_rotation(base,start,sign,lift).tolist())
        plan=preview([row])
        if not plan:
            continue
        execute(plan)
        settle('visible')
        hands=robo.observe()['robot']['hands']
        for side in ('left','right'):
            end=matrix(hands[side]['fk'])
            if end[2,3]-starts[side][2,3]<.12:
                stop('insufficient_arm_lift')
        frame()
        return
    stop('no_clear_visible_posture')


def settled_right(start,shift,target,kind,limit,turn_limit):
    h=robo.observe()["robot"]["hands"]["right"]
    current=matrix(h["fk"])
    travel=current[:3,3]-start[:3,3]
    R=current[:3,:3]@target.T
    miss=math.acos(float(np.clip(.5*(R[0,0]+R[1,1]+R[2,2]-1.),-1.,1.)))
    distance=float(travel@shift/np.linalg.norm(shift))
    error=float(np.linalg.norm(travel-shift))
    if "after_dwell" not in ctx:
        ctx["after_dwell"]=[]
    ctx["after_dwell"].append(dict(mode=kind,projection_m=distance,miss_rad=miss,position_error_m=error))
    if (not distance>=.075 or not error<=limit or not miss<=turn_limit
         or not np.max(abs(np.asarray(h["encoder_rad"])-np.asarray(h["command_rad"])))<=.085):
        stop("unconfirmed_settled_wrist")
    return current


def steady_for_shutter(check_even_if_slow=False,wrist_goal=None):
    # A gait can meet the base stability test while the hands are still
    # moving. Before the one permitted capture, use only time and encoders.
    peak=peak_joint_speed()
    if peak<=.035 and not check_even_if_slow:
        return
    record=[]
    for attempt in range(4):
        before=robo.observe()["robot"]
        dwell=call("hold",seconds=.42)
        now=dwell["observation"]["robot"]
        span=now["time_s"]-before["time_s"]
        if dwell.get("physics_advanced") is not True or span<.42-.000001 or dwell.get("seconds",0.)<.42:
            stop("unconfirmed_gait_dwell",True)
        motion=0.
        delta=0.
        for s in ("left","right"):
            prev=matrix(before["hands"][s]["fk"])
            wrist=matrix(now["hands"][s]["fk"])
            motion=max(motion,float(np.linalg.norm(wrist[:3,3]-prev[:3,3])))
            c=wrist[:3,:3]@prev[:3,:3].T
            delta=max(delta,math.acos(float(np.clip((c[0,0]+c[1,1]+c[2,2]-1.)*.5,-1.,1.))))
        speed=peak_joint_speed()
        record.append(dict(time=now["time_s"],seconds=span,initial=peak,peak=speed,travel_m=motion,change_rad=delta))
        if "shutter_stability" not in ctx:
            ctx["shutter_stability"]=[]
        ctx["shutter_stability"].append(record[-1])
        if speed>.20:
            stop("postgait_wrist_unsettled")
        if speed<=.035 and motion<=.0015 and delta<=.01:
            return
        if attempt>=2:
            if speed<=.070 and motion<=.004 and delta<=.018:
                # Only real deceleration with decreasing orientation error
                # may consume the final unused dwell. No new exposure here.
                if (wrist_goal is not None and check_even_if_slow and attempt==2
                    and .035<speed<record[-2]["peak"] and motion<=.002):
                    angles=[]
                    for measured in (before,now):
                        change=matrix(measured["hands"]["right"]["fk"])[:3,:3]@wrist_goal.T
                        angles.append(math.acos(float(np.clip(.5*(change[0,0]+change[1,1]+change[2,2]-1.),-1.,1.))))
                    if math.radians(8.)<angles[1]<angles[0]<=math.radians(9.):
                        ctx["converging_right_wrist"]=dict(before_rad=angles[0],current_rad=angles[1],
                              decision="last_dwell",frame=state["frames"][-1],measured_speed=speed)
                        continue
                return
            if (attempt==2 and check_even_if_slow and speed<=.035 and motion<=.006 and
                delta<=.030 and speed<record[-2]["peak"]):
                # One actual additional hold before the only permitted
                # capture. No threshold or clock reset; the new interval
                # must independently meet the original stationary test.
                ctx["unsettled_open_wrist"]=dict(record[-1],decision="one_more_hold",frame=state["frames"][-1])
                continue
            stop("incomplete_postgait_convergence")
    stop("incomplete_postgait_convergence")


def change_empty_stance(shift,yaw,cleared,posture_view=False):
    # Shared by transit and the pre-contact recovery. Never restart the
    # original eight-waypoint allowance when the pickup state changes.
    if state.get('steps',0) >= 8:
        stop('view_budget')
    choices = [(shift, yaw)]
    if np.linalg.norm(shift) >= .19:
        choices.append((.60 * shift, 0.))
    if np.linalg.norm(shift) >= .09 and abs(yaw) >= .20:
        choices.append((np.zeros(2), yaw))
    for move_xy, turn in choices:
        before = matrix(robo.observe()['robot']['base_T'])
        step = call('change_stance', optional=True, xy_m=move_xy.tolist(), yaw_rad=turn, held=[])
        if step is None:
            # No successful motion to settle or expose. A host may instead
            # latch a declined motion and terminate the cell before return.
            if not settled():
                stop('unsettled_decline')
            continue
        state['steps'] = state.get('steps',0)+1
        expected=state.pop('transit_input',None)
        actual_input=step.get('transit_input')
        if expected is not None:
            options=[expected['waypoint']]+empty_hand_routes
            index=(actual_input or {}).get('route_index')
            if not isinstance(index,int) or isinstance(index,bool) or not 0<=index<len(options):
                stop("unbound_transit_choice",True)
            left_option=left_entries.get(str(index),options[index])
            if (not actual_input or expected['frame_id']!=actual_input.get('frame_id') or
                    not isinstance(index,int) or isinstance(index,bool) or not 0<=index<len(options) or
                    options[index]!=actual_input.get('waypoint') or actual_input.get("full_check_required") is not True or
                    not index<actual_input.get("examined",0)<=len(options) or
                    len(actual_input.get("route_checks",[]))!=actual_input.get("examined") or
                    actual_input["route_checks"][index].get("index")!=index or
                    actual_input["route_checks"][index].get("role")!="risk_estimate" or
                    actual_input["route_checks"][index].get("registered") is not None or
                    (actual_input["route_checks"][index].get("continuous") or {}).get("clear") is not True or
                    actual_input["route_checks"][index]["continuous"].get("submitted") is not False or
                    actual_input["route_checks"][index]["continuous"].get("motion_authorized") is not False or
                    actual_input["route_checks"][index]["continuous"].get("frame_id")!=expected["frame_id"] or
                    "registered" not in actual_input["route_checks"][index] or
                    actual_input["route_checks"][index].get("approval") is not False or
                    actual_input.get("free_width_m")!=free_width_m or
                    actual_input.get("width_start_s")!=width_start_s or
                    actual_input.get("right_unchanged_by_width") is not True or
                    actual_input.get("separate_left")!=left_entries.get(str(index)) or
                    actual_input.get("right_ingress")!=right_entries.get(str(index)) or
                    (str(index) in right_entries and
                     (actual_input.get("arrival_unchanged") is not True or
                      actual_input.get("ingress_delay_s")!=1.36 or actual_input.get("ingress_blend_s")!=1.38)) or
                    actual_input.get("left_waypoint")!=[left_option[0],max(left_option[1],free_width_m)]+left_option[2:] or
                    actual_input.get("roll_right_rad")!=entry_roll_rad or
                    actual_input.get("azimuth_right_rad")!=entry_azimuth_rad or
                    not 0.<=actual_input.get("initial_change_rad",2.)<=1.42 or
                    actual_input.get("left_unchanged") is not True or
                    not actual_input.get("fixed_center_error_m",1.)<=1.e-8 or
                    actual_input.get('changed_slots')!=[3,4] or
                    actual_input.get('before')!=actual_input.get('after') or not actual_input.get('after') or
                    actual_input.get('initial_same') is not True or
                    actual_input.get('motion_authorized') is not False):
                stop('transit_receipt_mismatch',True)
            ctx['checked_empty_route']=dict(index=index,frame=actual_input['frame_id'],
                    waypoint=actual_input['waypoint'],left=actual_input["left_waypoint"],width_start_s=width_start_s,
                    right_ingress=actual_input.get("right_ingress"),
                    checked=actual_input.get('route_checks'))
            ctx['transit_checked']=True
            state['transit_checked']=True
        elif actual_input is not None:
            stop('unexpected_transit_input',True)
        actual = np.asarray(step['actual_xy_m'])
        angle = step['actual_yaw_rad']
        # A partial approach is useful when it moves in the intended
        # direction. Replan entirely from the next measured pose and image.
        if (step.get('held') != [] or step.get('vision_stale') is not True or
                step.get('held_clearance') not in (None, 'not_applicable')):
            stop('stance_not_reached')
        if actual.shape!=(2,) or not np.isfinite(actual).all() or not math.isfinite(angle):
            stop('invalid_stance_readback',True)
        settle('after')
        if expected is not None:
            steady_for_shutter()
        after = matrix(robo.observe()['robot']['base_T'])
        heading = math.atan2(before[1,0],before[0,0])
        direction = np.array([math.cos(heading),math.sin(heading)])
        movement = after[:2,3]-before[:2,3]
        displacement = np.array([movement@direction,direction[0]*movement[1]-direction[1]*movement[0]])
        relative = math.atan2(after[1,0],after[0,0])-heading
        rotation = math.atan2(math.sin(relative),math.cos(relative))
        # Use the settled position for translations. The returned gait-end
        # measurement alone does not show whether the base kept advancing.
        translated = np.linalg.norm(move_xy)>=.01
        reached = useful_step(move_xy,turn,displacement,rotation) if translated else useful_step(move_xy,turn,actual,angle)
        lateral=translated and lateral_arrival(move_xy,turn,displacement,rotation)
        if 'stance_feedback' not in ctx:
            ctx['stance_feedback'] = []
        ctx['stance_feedback'].append(dict(request_m=move_xy.tolist(),gait_m=actual.tolist(),
            settled_m=displacement.tolist(),yaw_rad=rotation,meaningful=bool(reached),
            lateral_progress=bool(lateral)))
        if lateral:
            frame()
            return
        if not reached and not (cleared and returned_from_clearance(move_xy,turn,displacement,rotation)):
            if not (cleared and ctx['outcome']['phase']=='pickup_step'
                    and returned_to_walking_pose(move_xy,turn,displacement,rotation)):
                stop('stance_not_reached')
            ctx['stance_feedback'][-1]['new_arm_posture']=True
        frame(navigation=posture_view)
        if posture_view and state['vision']['calibration']=='rig':
            restore_visible_palms()
        return
    stop('stance_sweep_blocked')


def returned_to_walking_pose(request,turn,actual,angle):
    # A short sideways landing can be a real posture change even if the
    # forward component did not advance. It does not prove arrival.
    if (state.get('short_replan') or not .035<=np.linalg.norm(actual)<.075
            or abs(angle-turn)>.16 or not request@actual>0.
            or abs(request[1])<.14 or actual[1]*request[1]<.03*abs(request[1])
            or actual[0]<-.02):
        return False
    measured=robo.observe()['robot']
    base=matrix(measured['base_T'])
    before=matrix(state['sample']['robot']['base_T'])
    for side in ('left','right'):
        start=matrix(hand(side)['fk'])[:3,3]
        end=matrix(measured['hands'][side]['fk'])[:3,3]
        if not (start[2]-before[2,3]>=.12 and end[2]-base[2,3]<.08 and
                np.linalg.norm(start-end)>=.12):
            return False
    state['short_replan']=True
    return True


def transit_posture(base):
    # Fresh measured pose only, after both wrists have actually cleared.
    # The native stance sweep still evaluates the complete moving body.
    for side,sign in [('left',1.),('right',-1.)]:
        fk = matrix(hand(side)['fk'])
        x,y,z = base[:3,:3].T @ (fk[:3,3]-base[:3,3])
        # Only the right hand travels beside the cabinet.
        limit = .144 if side=='right' else .166
        if (not .025 <= x <= limit or not .134 <= sign*y <= .276 or
                not .136 <= z <= .293 or not fk[2,2] >= .405):
            return False
    return True


def aisle_request(point,folded=False):
    bearing=math.atan2(point[1],point[0])
    if not (bearing>=.40 and point[0]>.82 and point[1]>.42):
        stop('changed_aisle')
    # The outer wrist has to travel past the same cabinet even with the
    # forearms raised. Never swing the right shoulder toward the edge.
    turn = -min(.134,.25*bearing)
    if folded:
        # Bound both the clearance to the visible cup and total travel.
        shift = np.array([min(.548,point[0]-.412),min(.6,point[1]+.028)])
        return shift, turn
    # Hold the right wrist clear of the counter by turning its shoulder
    # back slightly through the diagonal. Use the same current measured
    # centre for both components and reserve a small lateral lead.
    approach = min(.492,point[0]-.477)
    cross = min(.622,point[1]+.021)
    return np.array([approach,cross]), turn


def high_aisle(base,cup,edge=None):
    # Gait translations are horizontal in the yaw frame, not in the
    # pitched pelvis frame. Project the fresh cup measurement accordingly.
    fwd=base[:2,0]/np.linalg.norm(base[:2,0])
    offset=cup[:2,3]-base[:2,3]
    x,y=offset@fwd,offset[1]*fwd[0]-offset[0]*fwd[1]
    if not (x>.82 and y>.42 and math.atan2(y,x)>=.40):
        stop('changed_aisle')
    if edge is not None:
        frame_id=state['frames'][-1]
        obj=state['identities'].get('cup') or {}
        if (edge.get('source')!='same_frame_top_and_front' or edge.get('frame_id')!=frame_id or
                edge.get('observation_id')!=obj.get('observation_id') or
                edge.get('object_id')!=obj.get('object_id') or
                edge.get('face_strips',0)<8 or not 0.<=edge.get('max_line_error_m',1.)<=.012):
            stop('unbound_front_edge',True)
        normal=np.asarray(edge['forward'])
        front=np.asarray(edge['front'])
        if (normal.shape!=(3,) or front.shape!=(3,) or not np.isfinite(normal+front).all()
                or not abs(np.linalg.norm(normal[:2])-1.)<=.001 or not normal[:2]@fwd>.93):
            stop('unexpected_front_edge')
        lateral=np.array([-normal[1],normal[0]])
        setback=(cup[:2,3]-front[:2])@normal[:2]
        if (not .08<setback<.32 or abs(setback-edge['cup_setback_m'])>.002 or
                abs((cup[:2,3]-front[:2])@lateral)>.5*edge['width_m']):
            stop('unsupported_approach')
        state['transit_input']=dict(frame_id=frame_id,waypoint=list(transit_palms))
        # Use the visible edge as an upper bound on the approach. A
        # modest rotation aims the right shoulder past the front of the
        # cup. Both measured arrival and clearance are rechecked.
        # Leave more of the diagonal for alignment with the front edge.
        forward=min(.698,float((front[:2]-base[:2,3])@normal[:2])-.106)
        if not .30<=forward<=.698:
            stop('insufficient_aisle')
        side=min(float(offset@lateral)+.104,math.sqrt(.844**2-forward**2))
        delta=normal[:2]*forward+lateral*side
        turn=math.atan2(normal[1]*fwd[0]-normal[0]*fwd[1],normal[:2]@fwd)
        return np.array([delta@fwd,delta[1]*fwd[0]-delta[0]*fwd[1]]),float(np.clip(turn-.086,-.22,.235))
    # Leave the working palm behind the counter edge through the last
    # swing. More lateral travel permits a larger turn away from the
    # tall cabinet. Keep the resultant below the 0.85 m Toolkit limit.
    reach=min(.510,x-.448)
    side=min(y+.115,math.sqrt(.845**2-reach**2))
    return np.array([reach,side]),-min(.222,.405*math.atan2(y,x))


def cup_waypoint(base, point, raised=False):
    # CAM4 has a tall cabinet on the right of the counter. Use the heading
    # after the initial search turn as the approach direction. Carry only a
    # travel direction across exposures, never a past cup/door position.
    bearing = math.atan2(point[1],point[0])
    if 'counter_heading' not in state:
        state['counter_heading'] = math.atan2(base[1,0],base[0,0])
        if bearing >= .40 and point[0] > .82 and point[1] > .42:
            # Cross the open aisle first. A large initial turn swings the
            # outer forearm close to the side cabinet on the next step.
            return aisle_request(point)
        if bearing >= .40:
            return .35 * point[:2] / np.linalg.norm(point[:2]), min(.42,bearing)
    heading = state['counter_heading'] - math.atan2(base[1,0],base[0,0])
    heading = math.atan2(math.sin(heading),math.cos(heading))
    forward = np.array([math.cos(heading),math.sin(heading)])
    left = np.array([-forward[1],forward[0]])
    x,y = point[:2] @ forward,point[:2] @ left
    if x <= 0.:
        stop('unreliable_view')
    if .535 < x <= .91 and y <= .415:
        # The diagonal approach also crosses the cabinet's front edge.
        # Standard lateral retraction may leave one wrist well forward.
        state['near_counter'] = True
    # Traverse the aisle while there is still depth for the hand sweep.
    # Turn towards the front as the lateral offset is taken out by stepping.
    if y > .225 or (.79 <= x <= .91 and y > .15):
        if x >= .76 and y <= .415:
            # Aim the right shoulder along the clear aisle, completing
            # the turn before the last approach to the worktop.
            transverse = min(.277, y + .01)
            shift = transverse*left + min(.411,x-.425)*forward
            return shift * min(1.,.47/np.linalg.norm(shift)), float(np.clip(heading,-.11,.11))
        transverse = min(.33, y - .035)
        shift = transverse*left + min(.025, max(0., x - .72))*forward
        correction = math.atan2(y - transverse, x)
        return shift, float(np.clip(heading + correction, -.26, .26))
    if x > .535:
        if x <= .80:
            state['near_counter'] = True
            # Keep both palms close to the base on the final diagonal.
            # Place the cup to the right of centre near the right shoulder.
            # The nominal endpoint stays at least .33 m from the cup.
            # Shorten the approach again for the rig-only transit above.
            step = min(.296,x-(.368 if raised else .430))
            side = float(np.clip(y+(.055 if raised else .105),-.075,.171))
            offset = step*forward + side*left
            return offset * min(1.,.34/np.linalg.norm(offset)), float(np.clip(.48*heading,-.065,.025))
        side = float(np.clip(y - .02, -.14,.14))
        return .29*forward + side*left, float(np.clip(heading, -.23,.23))
    if abs(bearing) >= .16:
        return np.zeros(2), float(np.clip(bearing,-.40,.40))
    stop('missing_view_direction')


def prepare_pickup(base,p):
    # Shift the shoulder in the same plan as raising both empty hands.
    # This only requests a reference. The native WBC owns the entire move.
    if state.get('prepared') or not (.535 < p[0] <= .628 and -.205 <= p[1] <= .15):
        return False
    state['prepared']=True
    phase('prepare_pickup')
    forward = np.array([base[0,0],base[1,0],0.])
    forward = forward/np.linalg.norm(forward)
    left = np.array([-forward[1],forward[0],0.])
    side = float(np.clip(.4*(p[1]+.095),-.029,.039))
    advance = float(np.clip(p[0]-.468,.052,.102))
    for scale in (1.,.68):
        pelvis = scale*(advance*forward+side*left-.055*up)
        plan = raise_for_step(pelvis=pelvis)
        if not plan:
            continue
        execute(plan,free_retract=True)
        settle('pickup')
        if not wrists_cleared():
            stop('pickup_posture_not_reached')
        frame()
        return True
    return False


def pickup_query(point, item):
    # A cylindrical surface can be closer than its registered centre.
    # This screen only permits requesting a support patch and B74
    # candidates. Wrist reach, contact and whole-path clearance are
    # still tested for each specific hand pose on this same frame.
    if not (.27 <= point[0] and abs(point[1]) <= .18):
        return False
    if point[0] <= .535:
        return True
    limits = np.asarray(item['profile']['bounds'],float)
    if (limits.shape!=(2,3) or not np.isfinite(limits).all() or
            not matrix(item['world_T_object'])[2,2] >= .98):
        return False
    reach = min(-limits[0,0],-limits[0,1],limits[1,0],limits[1,1])
    return .01 < reach < .10 and point[0]-reach <= .535 and item.get('calibration')=='current'


def locate():
    # Up to eight distinct empty-handed waypoints. A bearing alone
    # permits a search turn but no contact or translation.
    for attempt in range(9):
        v = state['vision']
        visible = visible_cads()
        targets = [registered(cad) for cad in ('cup', 'door') if cad in visible]
        base = matrix(state['sample']['robot']['base_T'])
        if 'cup' in visible and attempt < 8:
            reach = base[:3,:3].T @ (targets[0][1][:3,3] - base[:3,3])
            if pickup_query(reach,targets[0][0]):
                return targets[0], targets[1] if len(targets)==2 else (None,None)
            if prepare_pickup(base,reach):
                continue
        shift = np.zeros(2)
        yaw = 0.
        if len(targets) == 2:
            cup, door = targets[0][1], targets[1][1]
            point = base[:3,:3].T @ (cup[:3,3] - base[:3,3])
            middle = (cup[:3, 3] + door[:3, 3]) / 2
            local = base[:3, :3].T @ (middle - base[:3, 3])
            if .27 <= point[0] <= .535 and abs(point[1]) <= .18:
                return targets
            # The fitted door gives a better normal than the search turn.
            # Do not turn a successful distant registration into a direct
            # reach across the cabinet. Keep using the same aisle approach.
            if door[2,2] < .96 or (door[:3,3] - base[:3,3]) @ door[:3,0] <= 0.:
                stop('inconsistent_door_normal')
            state['counter_heading'] = math.atan2(door[1,0],door[0,0])
            if (cup[:3,3] - base[:3,3]) @ door[:3,0] > .535:
                shift,yaw = cup_waypoint(base,point)
            else:
                shift = np.clip([local[0] - .405, local[1]], -.18, .18)
        else:
            if targets and targets[0][0]['cad']=='cup':
                p = base[:3,:3].T @ (targets[0][1][:3,3] - base[:3,3])
                # The pickup is bound to the cup only. Never reach for the
                # handle without a separate, current component registration.
                if .27 <= p[0] <= .535 and abs(p[1]) <= .18:
                    return targets[0], (None,None)
            rays = [row['bearing_rad'] for key, row in v.get('navigation_only', {}).items()
                    if key.split('_')[0] in ('door', 'cup') and row.get('bearing_rad') is not None]
            if len(rays) == 1 and .12 <= abs(rays[0]) <= math.pi / 2:
                yaw = float(np.clip(rays[0], -.45, .45))
            elif targets:
                point = base[:3, :3].T @ (targets[0][1][:3, 3] - base[:3, 3])
                if point[0] <= 0.:
                    stop('unreliable_view')
                if targets[0][0]['cad'] == 'cup':
                    shift, yaw = cup_waypoint(base, point)
                else:
                    yaw = float(np.clip(math.atan2(point[1], point[0]), -.42, .42))
                    if abs(yaw) < .12:
                        stop('missing_view_direction')
            elif (attempt == 0 and v['targets']['door'].get('reason') == 'ambiguous_alias'
                  and v['targets']['door'].get('found') is True):
                # A search turn does not infer a bearing or distance from a mask.
                yaw = math.radians(19.)
            elif (attempt==1 and not targets and not rays and not state.get("search_more")
                  and state.get("steps")==1 and cleared_after_search()
                  and all(v.get("targets",{}).get(k,{}).get("reason")=="ambiguous_alias"
                       and v["targets"][k].get("found") is True for k in ("door","cup"))):
                # One real second search sector from an explicit empty-hand
                # waypoint. No position estimate, contact, or forward motion.
                state["search_more"]=state["frames"][-1]
                phase("resolve_scene_identity")
                change_empty_stance(np.zeros(2),math.radians(21.),True)
                if not visible_cads() or state["frames"][-1]==state["search_more"]:
                    stop("no_unique_registration_after_turn")
                phase("locate")
                continue
            else:
                stop('missing_view_direction')
        if attempt == 8:
            stop('view_budget')
        walk(shift, yaw)


def high_palms(base):
    return min(matrix(hand(s)['fk'])[2,3]-base[2,3] for s in ('left','right'))>=.12


def final_approach(p):
    # Do not repeat a sideways step that achieved no alignment. A separate
    # forward approach is possible only after a measured lateral transfer.
    if (not state.get('lateral_progress') or state.get('approached')
            or not (.49<=p[0]<=.65 and -.21<=p[1]<=.025)):
        return None
    # Use the observed residual at the current footprint only. The
    # commanded advance is still limited by the observed cup distance.
    gap=state.get('wrist_gap_m')
    distance=min(.183,gap+.084) if gap is not None else .178
    shift=np.array([min(distance,float(np.clip(p[0]-.404,.115,.196))),
                    float(np.clip(p[1]+.123,-.061,.044))])
    state['approached']=True
    phase('approach_after_alignment')
    settle('before')
    change_empty_stance(shift,-.046,True)
    return 'approach'


def pickup_step(p,cleared):
    # Place the open right hand on the cup side of the body. This is a
    # new target in the current body frame, bounded by the observed range.
    if state.get('pickup_step'):
        return final_approach(p) if cleared else None
    if not (.43<=p[0]<=.70 and -.16<=p[1]<=.20):
        return None
    # Take the lateral component first along the visible open front.
    # A long diagonal with low wrists sweeps the left hand into the lip.
    if cleared:
        # Use the available front aisle to align the right shoulder.
        # Limit the forward component near the lip even with high wrists.
        yside=base_lateral('right')
        gap=state.get('wrist_gap_m')
        advance=.112 if gap is None else float(np.clip(.076+.58*gap,.094,.136))
        shift=np.array([float(np.clip(p[0]-.415,0.,advance)),
                        float(np.clip(p[1]+np.clip(-yside+.109,.19,.278),-.125,.281))])
    else:
        shift=np.array([float(np.clip(p[0]-.428,0.,.112)),
                        float(np.clip(p[1]+.185,-.125,.264))])
    if not .15<=np.linalg.norm(shift)<=.34:
        return None
    return alignment_step(shift,-.085 if cleared and shift[1]>.17 else 0.,cleared)


def alignment_step(shift,yaw,cleared):
    state['pickup_step']=True
    phase('pickup_step')
    settle('before')
    # For short-footprint progress only. No old registration can be
    # used for a grasp or a second motion after change_empty_stance.
    now=matrix(robo.observe()['robot']['base_T'])
    obj=state['identities'].get('cup')
    if obj and obj.get('frame_id')==state['frames'][-1]:
        point=matrix(obj['world_T_object'])[:2,3]-now[:2,3]
        fwd=now[:2,0]/np.linalg.norm(now[:2,0])
        state['alignment_target']=[point@fwd,point[1]*fwd[0]-point[0]*fwd[1]]
    change_empty_stance(shift,yaw,cleared)
    state.pop('alignment_target',None)
    if ctx.get('stance_feedback'):
        travel=ctx['stance_feedback'][-1]
        state['lateral_progress']=bool(travel.get('lateral_progress') or
            (travel['meaningful'] and travel['settled_m'][1]>=.085))
    return 'step'


def base_lateral(side):
    base=matrix(state['sample']['robot']['base_T'])
    return float((matrix(hand(side)['fk'])[:3,3]-base[:3,3])@base[:3,1])


def fold_and_approach(base,p):
    # The normal lift may intersect the depth cloud at its first
    # forearm sweep. Preview pulling back instead of repeating the lift.
    if state.get('pickup_step') or not (.48<=p[0]<=.65 and -.12<=p[1]<=.18):
        return None
    # The forearm and knuckles need different arcs. Try to finish high
    # enough to inspect a shoulder transfer from a new, calibrated frame.
    plan=raise_for_step(.116,central=True,folded=True,narrow=True)
    if not plan:
        plan=raise_for_step(.073,central=True,folded=True)
    if not plan:
        plan=raise_for_step(.049,central=True,folded=True,upright=True)
    if not plan:
        plan=tuck_for_step(.087,.254,.106,.17)
    if not plan:
        plan=preview([dict(seconds=1.2,left=dict(use_measured=True),
                           right=dict(use_measured=True))],'retract')
    if not plan:
        return None
    phase('fold_for_pickup')
    execute(plan,free_retract=True)
    settle('before')
    after=robo.observe()['robot']
    measured=matrix(after['base_T'])
    for side,sign in (('left',1.),('right',-1.)):
        fk=matrix(after['hands'][side]['fk'])
        local=measured[:3,:3].T@(fk[:3,3]-measured[:3,3])
        if not (-.065<=local[0]<=.178 and .125<=sign*local[1]<=.33 and -.10<local[2]<.28):
            stop('fold_not_reached')
    if wrists_cleared():
        frame()
        return 'clear'
    # No extra exposure for a small tuck. Only an empty-handed transit
    # is allowed. Transform the same stationary landmark to the measured
    # robot frame, never bind a contact pose to this old image.
    relative=measured[:3,:3].T@(base[:3,3]+base[:3,:3]@p-measured[:3,3])
    return pickup_step(relative,False)


def pickup_adjustment(base,p,shoulder):
    # Only entered after a failed search, before a contact plan is sent.
    # A preview refusal consumes no exposure. Each executed alternative
    # has its own measured postcondition before obtaining a new image.
    if state['vision']['calibration']!='current' or not settled():
        stop('unverified_pickup_pose')
    if shoulder and high_palms(base) and ready_from_clearance(base,p,True):
        return 'shoulder'
    if not state.get('pickup_raise') and not high_palms(base):
        state['pickup_raise']=True
        plan=raise_for_step(.12,central=True,narrow=True) if shoulder else None
        if not plan:
            plan=raise_for_step(.061,central=True)
        if not plan:
            plan=raise_for_step(.031,central=True,retreat=True)
        if plan:
            phase('reposition_hands')
            execute(plan,free_retract=True)
            settle('pickup')
            if not wrists_cleared():
                stop('pickup_posture_not_reached')
            frame()
            return 'clear'
    if shoulder:
        if high_palms(base):
            return pickup_step(p,True)
        return fold_and_approach(base,p)
    return None


def align_open_wrist(base,start,local):
    record=state.pop('loose_basis',None)
    if (not record or record['frame_id']!=state['frames'][-1] or record['side']!='right'
            or not .15<=local[0]<=.26 or not -.235<=local[1]<=-.09 or
            not .105<=local[2]<=.24 or not empty_for_alignment()):
        return False
    q=np.asarray(record['xyzw'])
    if q.shape!=(4,) or not np.isfinite(q).all() or not abs(np.linalg.norm(q)-1.)<.001:
        stop('invalid_grasp_orientation',True)
    x,y,z,w=q/np.linalg.norm(q)
    skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    target=np.eye(3)+2.*(w*skew+skew@skew)
    relative=target@start[:3,:3].T
    trace=relative[0,0]+relative[1,1]+relative[2,2]
    theta=math.acos(float(np.clip(.5*(trace-1.),-1.,1.)))
    if not .68<=theta<=1.43 or not target[:3,0]@base[:3,1]>.68:
        return False
    raw=np.array([relative[2,1]-relative[1,2],relative[0,2]-relative[2,0],relative[1,0]-relative[0,1]])
    turn=raw*theta/(2.*math.sin(theta))
    # A material wrist turn changes the actual finger approach. Require
    # both wrist travel and a large displacement of the longitudinal
    # palm marker. The marker is a geometric reference, not touch data.
    marker=.14
    first=start[:3,3]+marker*start[:3,2]
    for shift in ([-.055,.007,-.024],[-.048,-.017,.009],[-.061,-.032,-.006]):
        travel=base[:3,:3]@shift
        if np.linalg.norm(travel+marker*(target[:3,2]-start[:3,2]))<.107:
            continue
        request=dict(use_measured=True,express='world',delta_m=travel.tolist(),rotvec=turn.tolist())
        plan=preview([dict(seconds=1.36,settle_s=.34,right=request)])
        if not plan:
            continue
        if state.get('risk'):
            # A previous obstruction close to this measured pose and requested
            # motion changes the reference order only. Rebuild the whole plan
            # from the same start, keeping the original total requested time.
            ctx['tracking_alternative']=dict(frame=record['frame_id'],source=state['risk'],
                    kind='translate_then_turn',original_dispatched=False)
            split=[dict(seconds=.60,right=dict(use_measured=True,express='world',delta_m=travel.tolist())),
                   dict(seconds=.76,settle_s=.34,right=dict(express='world',rotvec=turn.tolist()))]
            plan=preview(split)
            if not plan or state.get('risk'):
                continue
        execute(plan)
        settle('wrist')
        end=matrix(robo.observe()['robot']['hands']['right']['fk'])
        rel=end[:3,:3]@start[:3,:3].T
        angle=math.acos(float(np.clip((rel[0,0]+rel[1,1]+rel[2,2]-1.)*.5,-1.,1.)))
        change=float(np.linalg.norm(end[:3,3]+marker*end[:3,2]-first))
        distance=float(np.linalg.norm(end[:3,3]-start[:3,3]))
        if not (angle>=.60 and change>=.10 and distance>=.04 and
                end[:3,0]@base[:3,1]>.64 and np.linalg.norm(end[:3,3]-start[:3,3]-travel)<=.026):
            stop('wrist_orientation_not_reached')
        ctx['open_wrist_alignment']=dict(angle_rad=angle,palm_m=distance,marker_m=change,
                                         frame=record['frame_id'])
        state['wrist_aligned']=True
        frame()
        return True
    return False


def clear_raised_palm(base,p,start,local):
    # A useful alternative for raised wrists. Do not sweep through the
    # torso simply to make the measured hand look more central.
    if (not state.get('transit_checked') or not empty_for_alignment()
            or not (.122<local[0]<.285 and -.26<local[1]<-.088 and .087<local[2]<.255)):
        return False
    # Independently selected empty-hand hypotheses in the current measured frames.
    # New explicit preflight per option. No candidate replay or stance change.
    methods=robo.helper_info("validate_call")
    if methods.get("effect")!="read_only":
        stop("hand_contract_unavailable",True)
    # Present the back of the empty right hand towards the camera. No new
    # contact reference is allowed until a separate measured shutter.
    center_room=-local[1]-.065
    if center_room<.055:
        return False
    # Keep the empty hand away from the target sightline. The estimated
    # end-frustum score never replaces a live preview or following exposure.
    ranked=state.pop("empty_reference",None)
    if ranked:
        if ranked["frame"]!=state["frames"][-1] or state["moved"]:
            stop("expired_empty_reference",True)
        ctx["empty_reference"]=ranked
        indices=ranked["order"][:2]
    else:
        indices=[0,1,2]
    for option in indices:
        row=view_menu[option]
        d=np.array(row[:3])
        if np.linalg.norm(d)<.088 or np.linalg.norm(d)>.109:
            continue
        shift=base[:3,:3]@d
        target=local+d
        if target[0]<.081 or not -.195<target[1]<=-.064 or target[2]>.263:
            continue
        roll,pitch,yaw=row[3:]
        turn=base[:3,:3]@np.array([roll,pitch,yaw])
        right=dict(use_measured=True,express='world',delta_m=shift.tolist(),rotvec=turn.tolist())
        # Keep the nominally idle shoulder clear when introducing the right
        # palm. The free left hand gets its own measured translation. This
        # never owns stance, torso, elbow, motors or the S0 corrective axes.
        left_before=matrix(hand("left")["fk"])
        left_local=base[:3,:3].T@(left_before[:3,3]-base[:3,3])
        if (not .125<left_local[0]<.256 or not .109<left_local[1]<.223
                or not .083<left_local[2]<.213 or not empty_for_alignment()
                or not np.max(abs(fingers("left")))<.085):
            return False
        left_move=base[:3,:3]@np.array([-.010,.032,.012])
        left=dict(use_measured=True,express="world",delta_m=left_move.tolist())
        segments=[dict(seconds=1.58,settle_s=.36,right=right,left=left)]
        bent=bool(ranked and option in ranked.get("bends",[]))
        if bent:
            # The whole unloaded path gets one check and one matching submission.
            # Its terminal right and left targets remain unchanged.
            first=.47*shift+base[:3,:3]@np.array([-.035,-.017,0.])
            if np.linalg.norm(first)>.075 or np.linalg.norm(shift-first)>.083:
                continue
            segments=[dict(seconds=.85,
                         right=dict(use_measured=True,express="world",delta_m=first.tolist(),rotvec=(.31*turn).tolist()),
                         left=dict(use_measured=True,express="world",delta_m=(.47*left_move).tolist())),
                      dict(seconds=.97,settle_s=.40,
                         right=dict(express="world",delta_m=(shift-first).tolist(),rotvec=(.69*turn).tolist()),
                         left=dict(express="world",delta_m=(.53*left_move).tolist()))]
        valid=robo.validate_call("preview_bimanual",dict(segments=segments,clearance_mode="direct"))
        if not valid.get("valid"):
            stop("hand_preview_schema",True)
        plan=preview(segments)
        if not plan or state.get("risk"):
            continue
        ctx["empty_adjustment"]=dict(frame=state["frames"][-1],bent=bent,local_m=d.tolist(),yaw_rad=yaw,pitch_rad=pitch,roll_rad=roll)
        execute(plan)
        settle('pregrasp')
        feedback=robo.observe()["robot"]["hands"]
        actual=matrix(feedback["right"]["fk"])
        left_end=matrix(feedback["left"]["fk"])
        delta_left=left_end[:3,3]-left_before[:3,3]
        side_gain=float(delta_left@base[:3,1])
        error_left=float(np.linalg.norm(delta_left-left_move))
        ctx["free_shoulder"]=dict(frame=state["frames"][-1],
                 left_goal_m=left_move.tolist(),measured_m=delta_left.tolist(),lateral_m=side_gain,
                 residual_m=error_left,unladen=True)
        if (side_gain<.015 or error_left>.037 or
                not np.max(abs(np.array(feedback["left"]["encoder_rad"])-np.array(feedback["left"]["command_rad"])))<=.085):
            stop("left_shoulder_reference_unconfirmed")
        moved=actual[:3,3]-start[:3,3]
        projection=float(moved@shift/np.linalg.norm(shift))
        # Entry attitude is a task-level choice. Verify the actual wrist
        # against the submitted orientation, including roll, and require the
        # dedicated dorsal posture to remain palm-down. Inward holds keep
        # the separate inward criterion.
        theta=float(np.linalg.norm(turn))
        if not (.001<theta<1.4):
            stop("undeclared_wrist_turn",True)
        ax,ay,az=turn/theta
        skew=np.array([[0.,-az,ay],[az,0.,-ax],[-ay,ax,0.]])
        goal=(np.eye(3)+math.sin(theta)*skew+(1.-math.cos(theta))*(skew@skew))@start[:3,:3]
        relative=actual[:3,:3]@goal.T
        miss=math.acos(float(np.clip((relative[0,0]+relative[1,1]+relative[2,2]-1.)*.5,-1.,1.)))
        if (projection<.075 or np.linalg.norm(moved-shift)>.020 or miss>math.radians(8.)
                or (entry_roll_rad<0. and -actual[:3,0]@base[:3,2]<.75)
                or (entry_roll_rad>=0. and actual[:3,0]@base[:3,1]<.65)):
            stop('raised_palm_not_reached')
        ctx["wrist_heading_proof"]=dict(angle_to_request=miss,projected_m=projection,
              final_error_m=float(np.linalg.norm(moved-shift)),roll_goal=entry_roll_rad)
        steady_for_shutter(check_even_if_slow=True,wrist_goal=goal)
        end=settled_right(start,shift,goal,"dorsal",.020,math.radians(8.))
        if (entry_roll_rad<0. and -end[:3,0]@base[:3,2]<.75) or (entry_roll_rad>=0. and end[:3,0]@base[:3,1]<.65):
            stop("settled_palm_axis_lost")
        held_left=matrix(robo.observe()["robot"]["hands"]["left"]["fk"])[:3,3]-left_before[:3,3]
        if held_left@base[:3,1]<.015 or np.linalg.norm(held_left-left_move)>.037:
            stop("settled_left_motion_lost")
        difference=goal@end[:3,:3].T
        residual=.5*np.array([difference[2,1]-difference[1,2],difference[0,2]-difference[2,0],
                             difference[1,0]-difference[0,1]])
        state["settled_wrist_rotation"]=residual.tolist()
        ctx['raised_palm']=dict(projected_m=projection,frame=state['frames'][-1])
        state['wrist_aligned']=True
        frame()
        return True
    return False


def pregrasp(base,p):
    # The task specifies a free approach in front of the registered cup.
    # The Harness has ended walking. Keep the same stance, current finger
    # opening and the original contact, clearance and preview requirements.
    phase('pregrasp')
    if state.get('pregrasped'):
        stop('pregrasp_no_executable_grasp')
    if not settled() or state['vision']['calibration']!='current':
        stop('unverified_pickup_pose')
    state['pregrasped']=True
    start=matrix(hand('right')['fk'])
    local=base[:3,:3].T@(start[:3,3]-base[:3,3])
    if np.linalg.norm(p-local)<.16:
        # Already at the object. An empty-hand approach from a potentially
        # contacting pose is not a substitute for a rejected grasp path.
        stop('no_reachable_cup_grasp')
    if state.get("lead_choice") and state.get("wrist_aligned") and turn_for_grasp(base,entry=True):
        return "align"
    if clear_raised_palm(base,p,start,local):
        return 'pregrasp'
    if state.get("opening_issue") and state.get("transit_checked"):
        stop("no_covered_empty_route")
    if state.get('transit_checked') and align_open_wrist(base,start,local):
        return 'pregrasp'
    if (state.get('transit_checked') and .13<local[0]<.27 and
            -.225<local[1]<-.116 and .09<local[2]<.25 and empty_for_alignment()):
        # Hands already up at the counter. Rather than replay the
        # low-arm path, bring the right wrist into the camera cone.
        for x,y,z,rise in ((.177,-.068,.221,.28),(.151,-.056,.181,.085),
                           (.134,-.073,.226,.4)):
            goal=np.array([min(x,p[0]-.252),y,z])
            if np.linalg.norm(goal-local)<.075:
                continue
            right=dict(use_measured=True,express='world',delta_m=(base[:3,:3]@(goal-local)).tolist(),
                       rotvec=inward_rotation(base,start,-1.,rise).tolist())
            left=matrix(hand('left')['fk'])
            other=base[:3,:3].T@(left[:3,3]-base[:3,3])
            plan=None
            if other[1]<.205 and other[0]>.14:
                # Keep the free left thumb and fingers clear when the
                # right palm is brought toward the camera centre.
                clear=base[:3,:3]@(np.array([.117,.218,.20])-other)
                free=dict(use_measured=True,express='world',delta_m=clear.tolist(),
                          rotvec=inward_rotation(base,left,1.,.19).tolist())
                plan=preview([dict(seconds=1.56,settle_s=.38,right=right,left=free)])
            if not plan:
                plan=preview([dict(seconds=1.38,settle_s=.32,right=right)])
            if not plan:
                continue
            execute(plan)
            settle('pregrasp')
            end=matrix(robo.observe()['robot']['hands']['right']['fk'])
            if (np.linalg.norm(end[:3,3]-start[:3,3])<.075 or
                    (end[:3,3]-start[:3,3])@base[:3,1]<.065):
                stop('pregrasp_not_reached')
            state['centered_wrist']=True
            frame()
            return 'pregrasp'
    paired=False
    for i in (-1,0,-2,1,2,3,4,5):
        if i==5:
            plan=raise_for_step(central=True,working=True)
        else:
            # Keep clear of the near wall and lift the fingertips before
            # the last reach. Only a fresh view may bind the grasp itself.
            goal=np.array([min(.254,p[0]-.253,local[0]+.085),
                           float(np.clip(p[1]-.218,-.190,-.158)),
                           float(np.clip(p[2]+.082,.156,.19))])
            if i==-1:
                # A high wrist led to visible torso recoil. First aim
                # just above the cup centre with a nearly level hand.
                goal[0]=min(.239,local[0]+.068,p[0]-.267)
                goal[1]=float(np.clip(p[1]-.205,-.171,-.145))
                goal[2]=float(np.clip(p[2]+.03,.116,.144))
            if i==-2:
                # If crossing toward the middle swept the palm into the
                # observed lip, first fold back beside the right elbow.
                # Keep the open fingers on the outside of the wrist.
                goal[0]=min(.226,p[0]-.285,local[0]+.054)
                goal[1]=float(np.clip(local[1]+.028,-.215,-.182))
                goal[2]=float(np.clip(p[2]+.095,.164,.20))
            if i==1:
                goal[0]=min(.24,goal[0])
            if i in (2,3):
                goal[0]=min(.212,goal[0])
            if i==4:
                goal[0]=min(goal[0],local[0]-.012)
                goal[1]=-.158
            if goal[0]<.105 or np.linalg.norm(goal-local)<.12:
                continue
            axis=base[:3,0]+.16*base[:3,1]+.34*up
            if i==-1:
                axis=base[:3,0]+.115*base[:3,1]+.105*up
            if i==-2:
                axis=base[:3,0]-.135*base[:3,1]+.66*up
            axis=axis/np.linalg.norm(axis)
            x,y,z=start[:3,2]
            turn=np.array([y*axis[2]-z*axis[1],z*axis[0]-x*axis[2],x*axis[1]-y*axis[0]])
            if np.linalg.norm(turn)<.05:
                continue
            ang=min(1.1,math.acos(float(np.clip(start[:3,2]@axis,-1.,1.))))
            motion=base[:3,:3]@(goal-local)
            rotation=turn*ang/np.linalg.norm(turn)
            if state.get('transit_checked'):
                rotation=inward_rotation(base,start,-1.,.105 if i==-1 else .32)
            if i in (-2,1,2):
                # Lift the fingers clear first, or withdraw toward the
                # forearm first. Both segments must pass as one route.
                if i==-2:
                    via=base[:3,:3]@[-.065,-.013,.014]
                    fraction=.105
                elif i==1:
                    via=base[:3,:3]@[.022,.012,.055]
                    fraction=.46
                else:
                    via=base[:3,:3]@[-.032,.004,.046]
                    fraction=.24
                initial=dict(use_measured=True,express='world',
                             delta_m=via.tolist(),rotvec=(fraction*rotation).tolist())
                final=dict(express='world',delta_m=(motion-via).tolist(),
                           rotvec=((1.-fraction)*rotation).tolist())
                plan=preview([dict(seconds=.66,right=initial),dict(seconds=1.08,settle_s=.32,right=final)])
            else:
                request=dict(use_measured=True,express='world',delta_m=motion.tolist(),rotvec=rotation.tolist())
                plan=None
                if i==0 and not paired and empty_for_alignment():
                    # When one wrist rises, the other forearm can end up
                    # against the lip on the next frame. Lift and tuck it
                    # within the same plan, while both hands are still free.
                    left=matrix(hand('left')['fk'])
                    point=base[:3,:3].T@(left[:3,3]-base[:3,3])
                    if .09<point[0]<.225 and .16<point[1]<.3 and -.06<point[2]<.08:
                        forward=float(np.clip(point[0]-.043,.106,.139))
                        lg=np.array([forward,.194,.163])
                        leftref=dict(use_measured=True,express='world',
                                     delta_m=(base[:3,:3]@(lg-point)).tolist(),
                                     rotvec=(-.68*base[:3,1]-.24*up).tolist())
                        plan=preview([dict(seconds=1.74,settle_s=.40,left=leftref,right=request)])
                if not plan:
                    plan=preview([dict(seconds=1.48,settle_s=.32,right=request)])
                note=state.get('conflict') or {}
                if (not plan and not paired and note.get('requested')=='right'
                        and 'left' in note.get('depth_conflicts',[]) and empty_for_alignment()):
                    # The original uncommanded palm also crossed the depth
                    # surface. A new two-arm path must pass in its entirety.
                    paired=True
                    left=matrix(hand('left')['fk'])
                    back=-.082*left[:3,2]
                    if back@base[:3,0]<-.051:
                        right=dict(request)
                        if 'right' in note['depth_conflicts']:
                            compact=np.array(goal)
                            compact[0]=min(.218,p[0]-.28)
                            compact[2]=float(np.clip(p[2]+.086,.165,.19))
                            right['delta_m']=(base[:3,:3]@(compact-local)).tolist()
                        row=dict(seconds=1.56,settle_s=.34,right=right,
                                 left=dict(use_measured=True,express='world',delta_m=back.tolist()))
                        plan=preview([row])
        if not plan:
            continue
        execute(plan)
        settle('pregrasp')
        end=matrix(robo.observe()['robot']['hands']['right']['fk'])
        if np.linalg.norm(end[:3,3]-start[:3,3])<.10:
            stop('pregrasp_not_reached')
        frame()
        return 'pregrasp'
    # No physical call was issued. Only untried right-hand candidate
    # queries on this same exposure can still be useful at this stage.
    return None


def clear_by_height(base):
    # One substantial unloaded approach. Both projected overlaps must fall.
    # Prediction is only for ordering. Real admission uses the current shutter.
    data=state.pop("height_request",None)
    if (not data or state.get("lead_done") or not state.get("pregrasped") or
         not state.get("wrist_aligned") or not empty_for_alignment() or
         data["frame_id"]!=state["frames"][-1] or not settled() or state.get("moved")):
        return False
    initial=matrix(robo.observe()["robot"]["hands"]["right"]["fk"])
    measured=base[:3,:3].T@(initial[:3,3]-base[:3,3])
    if not np.linalg.norm(measured-np.asarray(data["ref"]))<=.008:
        stop("expired_free_height",True)
    # Sort the already constrained alternatives by incremental rotation
    # against measured hold error. Never adjust a controller reference bias.
    current_error=np.asarray(state.get("settled_wrist_rotation",[0.,0.,0.]))
    if current_error.shape!=(3,) or not np.isfinite(current_error).all() or np.linalg.norm(current_error)>.14:
        stop("wrist_measurement_mismatch",True)
    order=[]
    for k,option in enumerate(data["choices"]):
        w=np.asarray(option["rotation_world"])
        effort=float(current_error@w+.25*(w@w))
        order.append((effort,k))
    order.sort()
    ctx["turn_reserve"]=dict(residual=current_error.tolist(),order=[q[1] for q in order],frame=data["frame_id"])
    for score,choice in order[:2]:
        value=data["choices"][choice]
        translation=np.asarray(value["delta"],float)
        omega=np.asarray(value["rotation_world"],float)
        rule=value.get("early_depth") or {}
        if (not .084<np.linalg.norm(translation)<=.111 or translation[2]<.04
           or omega.shape!=(3,) or not np.linalg.norm(omega)<.20 or not value["arm_margin_m"]>.001
           or value.get("approval") is not False or rule.get("approval") is not False
           or not value.get("image_margin",0.)>=7. or rule.get("sampled_inside")!=0
           or not 0<=value["contact_overlap"]<value["previous_contact"]
           or not 0<=value["entry_overlap"]<value["previous_entry"]
           or not np.linalg.norm(base[:3,:3].T@omega-np.asarray(value["turn_body"]))<=.006):
            stop("bad_free_height",True)
        request=base[:3,:3]@translation
        right=dict(use_measured=True,express="world",delta_m=request.tolist(),rotvec=omega.tolist())
        path=[dict(seconds=1.56,settle_s=.34,right=right)]
        if not robo.validate_call("preview_bimanual",dict(segments=path,clearance_mode="direct")).get("valid"):
            stop("free_height_contract",True)
        proposal=preview(path)
        if not proposal or state.get("risk"):
            continue
        phase("raise_empty_wrist")
        state["lead_done"]=True
        execute(proposal)
        settle("wrist")
        feedback=robo.observe()["robot"]["hands"]["right"]
        after=matrix(feedback["fk"])
        actual=after[:3,3]-initial[:3,3]
        projected=float(actual@request/np.linalg.norm(request))
        rise=float(actual@base[:3,2])
        theta=float(np.linalg.norm(omega))
        orientation=initial[:3,:3]
        if theta>.000001:
            i1,i2,i3=omega/theta
            j=np.array([[0.,-i3,i2],[i3,0.,-i1],[-i2,i1,0.]])
            orientation=(np.eye(3)+math.sin(theta)*j+(1.-math.cos(theta))*(j@j))@orientation
        r=orientation@after[:3,:3].T
        angle=math.acos(float(np.clip(.5*(r[0,0]+r[1,1]+r[2,2]-1.),-1.,1.)))
        ctx["empty_height"]=dict(frame=data["frame_id"],candidate=data["candidate"],
                   rise_m=rise,projected_m=projected,miss_rad=angle,unloaded=True)
        if (not rise>=.035 or not projected>=.075 or not np.linalg.norm(actual-request)<=.026
            or not angle<=.14 or not np.max(abs(np.array(feedback["command_rad"])-np.array(feedback["encoder_rad"])))<=.085):
            stop("unconfirmed_free_height")
        steady_for_shutter(check_even_if_slow=True)
        end=settled_right(initial,request,orientation,"raise",.026,.14)
        if (end[:3,3]-initial[:3,3])@base[:3,2]<.035:
            stop("settled_height_lost")
        frame()
        return True
    return False


def turn_for_grasp(base,entry=False):
    # One substantial, empty rotation to reduce the measured angle to the
    # currently signed grasp. Never use this branch as a grasp or a retry.
    data=state.pop("lead_choice",None)
    if (not data or state.get("lead_done") or not state.get("pregrasped")
        or state.get("moved") or not (state.get("wrist_aligned") or (entry and state.get("transit_checked")))
        or not empty_for_alignment()
        or state["frames"][-1]!=data["frame_id"] or not settled()):
        return False
    left_at_start=None
    together=entry or (state.get("wrist_aligned") and state.get("settled_wrist_rotation")
                      and not state.get("lead_done") and empty_for_alignment())
    if together:
        left_at_start=matrix(robo.observe()["robot"]["hands"]["left"]["fk"])
        nominal_left=base[:3,:3].T@(left_at_start[:3,3]-base[:3,3])
        if not (.125<nominal_left[0]<.256 and .109<nominal_left[1]<.223 and .083<nominal_left[2]<.213):
            return False
        offset_left=base[:3,:3]@np.array([-.010 if entry else -.022,.032,.012])
    pose=matrix(robo.observe()["robot"]["hands"]["right"]["fk"])
    x,y,z,w=np.asarray(data["intended_xyzw"],float)
    skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    orientation=np.eye(3)+2.*(w*skew+skew@skew)
    error=orientation@pose[:3,:3].T
    angle=math.acos(float(np.clip((error[0,0]+error[1,1]+error[2,2]-1.)*.5,-1.,1.)))
    if not .55<angle<2.1:
        return False
    direction=np.array([error[2,1]-error[1,2],error[0,2]-error[2,0],error[1,0]-error[0,1]])/(2.*math.sin(angle))
    # Include distinct midpoints and a separately screened direct route.
    # Use a declared rotation about the measured right hand. Prefer
    # reduced yaw and pitch demands in a similar translational range.
    priority=sorted(data["choices"],key=lambda s: 4.*s["delta"][2]+
             np.linalg.norm(np.asarray(s["rotation_world"]))+
             2.*abs(np.asarray(s["rotation_world"])@base[:3,2])+
             1.5*max(0.,.28-s.get("predicted_reduction_rad",0.)))
    forward_curve=[r for r in priority if r.get("task_rotation") and r["task_rotation"][0]<0.
                     and (r.get("via") or {}).get("relative_mm")==[0,28,-7]]
    priority=forward_curve+[r for r in priority if r not in forward_curve]
    # Prefer compatible displacements with a smaller vertical excursion
    # and adequate camera margin on this exposure. Nominal ranking only.
    compact=[r for r in priority if r["delta"][2]<=.029 and r["delta"][1]>=.078
               and r["image_margin"]>=7. and r.get("via") is None]
    compact.sort(key=lambda r:abs(r["delta"][0]+.020)+.00065*max(0.,22.-r["image_margin"]))
    priority=compact+[r for r in priority if r not in compact]
    for row in priority[:3]:
        d=np.asarray(row["delta"])
        turn=np.asarray(row["rotation_world"])
        scale=row["scale"]
        if (d.shape!=(3,) or turn.shape!=(3,)
            or not .084<np.linalg.norm(d)<.113 or not .315<=np.linalg.norm(turn)<=.55
            or not row["arm_margin_m"]>.001 or not row["image_margin"]>=7.
            or not abs(turn@base[:3,2])<.475):
            stop("invalid_free_orientation",True)
        if "rotation_option" in row:
            index=row["rotation_option"]
            if (entry or not state.get("wrist_aligned") or not state.get("pregrasped")
                 or not state.get("settled_wrist_rotation") or not state.get("frames")
                 or state["frames"][-1]!=data["frame_id"] or state.get("lead_done")
                 or isinstance(index,bool) or not isinstance(index,int) or
                 not 0<=index<len(axis_menu) or axis_menu[index]!=row["task_rotation"]
                 or not np.linalg.norm(base[:3,:3].T@turn-axis_menu[index])<=.006):
                stop("unbound_mixed_axes",True)
            alpha=float(np.linalg.norm(turn))
            i1,i2,i3=turn/alpha
            j=np.array([[0.,-i3,i2],[i3,0.,-i1],[-i2,i1,0.]])
            wanted=np.eye(3)+math.sin(alpha)*j+(1.-math.cos(alpha))*(j@j)
            miss=error@wanted.T
            predicted=angle-math.acos(float(np.clip(.5*(miss[0,0]+miss[1,1]+miss[2,2]-1.),-1.,1.)))
            if (not predicted>=.245 or not 0.<scale<1. or
                not abs(predicted-row["predicted_reduction_rad"])<=.02 or not abs(scale*angle-predicted)<=.02):
                stop("unverified_axis_improvement",True)
        elif (scale not in (.28,.33,.40) or not np.linalg.norm(turn-scale*angle*direction)<.025):
            stop("invalid_free_orientation",True)
        shift=base[:3,:3]@d
        request=dict(use_measured=True,express="world",delta_m=shift.tolist(),rotvec=turn.tolist())
        sections=[dict(seconds=1.90,settle_s=.40,right=request)]
        if row.get("advice_only") is not True:
            stop("unbound_turn_proposal",True)
        via=row.get("via")
        if via is not None:
            step=np.asarray(via.get("first_delta",[]))
            lateral=via.get("relative_mm")
            portion=via.get("fraction")
            allowed=[[0,-25,-7],[-24,0,-6],[-35,-17,0],[-20,18,-6],[-22,25,0],
                     [0,28,-7],[-32,-10,-17],[12,24,4],[-13,-24,-14],[-8,28,14],[8,29,1],[-24,23,-14]]
            if (step.shape!=(3,) or lateral not in allowed or portion not in (.31,.50,.68)
                or via.get("motion_authorized") is not False or not np.linalg.norm(step)<=.075
                or not np.linalg.norm(d-step)<=.083 or not np.linalg.norm(step-.47*d-.001*np.asarray(lateral))<1.e-8):
                stop("invalid_free_turn_midpoint",True)
            via_motion=base[:3,:3]@step
            sections=[dict(seconds=.70,right=dict(use_measured=True,express="world",
                         delta_m=via_motion.tolist(),rotvec=(portion*turn).tolist())),
                      dict(seconds=.76,settle_s=.40,right=dict(express="world",
                         delta_m=(shift-via_motion).tolist(),rotvec=((1.-portion)*turn).tolist()))]
        if together:
            for j in range(len(sections)):
                ratio=1. if len(sections)==1 else (.47 if j==0 else .53)
                other=dict(express="world",delta_m=(ratio*offset_left).tolist())
                if j==0:
                    other["use_measured"]=True
                sections[j]["left"]=other
        if not robo.validate_call("preview_bimanual",dict(segments=sections,clearance_mode="direct")).get("valid"):
            stop("initial_pose_contract",True)
        plan=preview(sections)
        if not plan or state.get("risk"):
            continue
        ctx["lead_command"]=dict(frame=data["frame_id"],candidate=data["candidate"],via=via,action_count=len(sections))
        phase("align_empty_palm")
        state["lead_done"]=True
        execute(plan)
        settle("wrist")
        feedback=robo.observe()["robot"]["hands"]
        actual=matrix(feedback["right"]["fk"])
        if together:
            final_left=matrix(feedback["left"]["fk"])
            change=final_left[:3,3]-left_at_start[:3,3]
            gain=float(change@base[:3,1])
            residual=float(np.linalg.norm(change-offset_left))
            if (gain<.015 or residual>.037 or
                 not np.max(abs(np.array(feedback["left"]["encoder_rad"])-np.array(feedback["left"]["command_rad"])))<=.085):
                stop("left_shoulder_reference_unconfirmed")
            ctx["free_shoulder"]=dict(frame=data["frame_id"],lateral_m=gain,residual_m=residual,unladen=True)
            state["wrist_aligned"]=True
        result=orientation@actual[:3,:3].T
        final=math.acos(float(np.clip((result[0,0]+result[1,1]+result[2,2]-1.)*.5,-1.,1.)))
        moved=actual[:3,3]-pose[:3,3]
        distance=float(shift@moved/np.linalg.norm(shift))
        ctx["approach_rotation"]=dict(initial_rad=angle,final_rad=final,projected_m=distance,
                  offset_m=d.tolist(),frame=data["frame_id"],candidate=data["candidate"])
        if (not distance>=.075 or not np.linalg.norm(moved-shift)<=.026 or not angle-final>=.22
                or not final<=(1.-scale)*angle+.16):
            stop("approach_rotation_unconfirmed")
        steady_for_shutter(check_even_if_slow=True)
        end=settled_right(pose,shift,orientation,"alignment",.026,min(angle-.22,(1.-scale)*angle+.16))
        if together:
            sample=robo.observe()["robot"]["hands"]["left"]
            actual_move=matrix(sample["fk"])[:3,3]-left_at_start[:3,3]
            if (not actual_move@base[:3,1]>=.015 or not np.linalg.norm(actual_move-offset_left)<=.037
                or not np.max(abs(np.array(sample["encoder_rad"])-np.array(sample["command_rad"])))<=.085):
                stop("settled_left_motion_lost")
        frame()
        return True
    return False


def reach_from_pregrasp(base,p,entry):
    # The re-registered cup can still require a different shoulder pose
    # after the hand has risen. Try one free, non-contact reach from here.
    # The other arm, fingers and feet keep their existing targets.
    phase('reach_from_pregrasp')
    if state.get('reached_from_pregrasp') or not settled():
        stop('no_executable_grasp')
    if (entry.get('frame_id')!=state['frames'][-1] or
            entry.get('transition') not in ('compensate','pregrasp','preview')):
        stop('pregrasp_recheck_required')
    if clear_by_height(base):
        return 'raise'
    if turn_for_grasp(base):
        return "align"
    state['reached_from_pregrasp']=True
    start=matrix(hand('right')['fk'])
    local=base[:3,:3].T@(start[:3,3]-base[:3,3])
    lateral_limit=-.007 if state.get('centered_wrist') else -.085
    if not (.11<=local[0]<=.285 and -.225<=local[1]<=lateral_limit and .1<=local[2]<=.24):
        stop('pregrasp_shape_changed')
    tried=False
    too_short=False
    for lift in (.128,.082):
        # Reserve space for wrist, fingers and the visible near wall.
        target=np.array([min(p[0]-.197,local[0]+.145),
                         float(np.clip(p[1]-.146,-.165,-.105)),min(.226,p[2]+lift)])
        if not 0.<target[0]-local[0]<=.15:
            continue
        delta=base[:3,:3]@(target-local)
        request=dict(use_measured=True,express='world',delta_m=delta.tolist(),
                     rotvec=(.31*base[:3,1]).tolist())
        tried=True
        plan=preview([dict(seconds=1.34,settle_s=.32,right=request)])
        if not plan:
            continue
        path=state['travel'].get('right') or {}
        if path.get('stage')!='planned':
            stop('missing_planned_motion',True)
        if path.get('substantial') is not True:
            too_short=True
            continue
        reply=execute(plan)
        settle('reach')
        moved=(reply.get('approach_motion') or {}).get('right') or {}
        end=matrix(robo.observe()['robot']['hands']['right']['fk'])
        if (moved.get('stage')!='measured' or moved.get('substantial') is not True or
                moved.get('within_tolerance') is not True or
                not (end[:3,3]-start[:3,3])@delta>0.):
            stop('pregrasp_reach_not_confirmed')
        frame()
        return 'reach'
    if tried and not too_short and entry.get('transition')=='compensate':
        if high_palms(base) and ready_from_clearance(base,p,True):
            return 'shoulder'
        changed=withdraw_after_pregrasp(base,entry)
        if changed:
            return changed
    if not tried or too_short:
        stop('pregrasp_no_useful_reach')
    stop('pregrasp_reach_blocked')


def empty_for_alignment():
    for side in ('left','right'):
        cmd=np.asarray(hand(side)['command_rad'])
        if (not np.max(np.abs(fingers(side)))<=.085 or
                not np.max(np.abs(cmd-np.asarray(state['rest'][side])))<.01):
            return False
    return True


def withdraw_after_pregrasp(base,entry):
    # One opportunity only, after a genuine pregrasp and a new B74
    # measurement OUTSIDE the approach window. Never after dispatching
    # a grasp, a partial execution, loss of binding or unclear feedback.
    if (state.get('realignment') or state.get('pickup_step') or
            not state.get('pregrasped') or not ctx.get('pickup_adjustments') or
            ctx['pickup_adjustments'][-1]['action']!='pregrasp' or
            ctx['pickup_adjustments'][-1]['after']!=entry.get('frame_id') or
            entry.get('frame_id')!=state['frames'][-1] or
            entry.get('within_tolerance') is not False or entry.get('transition')!='compensate'):
        return None
    if not settled() or not empty_for_alignment():
        stop('empty_hands_not_verified')
    start=matrix(hand('right')['fk'])[:3,3]
    if (start-base[:3,3])@base[:3,0]<.208:
        return None
    phase('withdraw_for_alignment')
    # Stay near the measured forearm positions. Simultaneously folding
    # both arms 8–16 cm back caused a fast knee correction after release
    # of the old reference. Reduce the net reach change and its rate.
    rx=min(.132,float((start-base[:3,3])@base[:3,0])-.121)
    for ry,rz in ((.192,.148),(.211,.121),(.227,.104)):
        row=dict(seconds=1.96,settle_s=.46)
        for side,local in [('left',[.108,.241,.072]),('right',[rx,-ry,rz])]:
            first=matrix(hand(side)['fk'])[:3,3]
            target=base[:3,3]+base[:3,:3]@local
            row[side]=dict(use_measured=True,express='world',delta_m=(target-first).tolist())
            if side=='left':
                row[side]['rotvec']=(-.155*base[:3,1]).tolist()
        plan=preview([row])
        if not plan:
            continue
        execute(plan,free_retract=True)
        settle('alignment')
        last=matrix(robo.observe()['robot']['hands']['right']['fk'])[:3,3]
        if not (start-last)@base[:3,0]>=.10:
            stop('withdrawal_not_confirmed')
        state['realignment']='withdrawn'
        frame()
        return 'withdraw'
    return None


def align_after_withdrawal(base,p,entry):
    # Re-check both the new geometry and the real wrist positions before
    # using the only allowance. The withdrawal itself cannot order a step.
    if (state.get('realignment')!='withdrawn' or state.get('pickup_step') or
            entry.get('frame_id')!=state['frames'][-1] or
            entry.get('within_tolerance') is not False or entry.get('transition')!='compensate' or
            not .46<=p[0]<=.62 or not -.09<=p[1]<=.16 or not empty_for_alignment()):
        stop('alignment_not_confirmed')
    for side,sign in [('left',1.),('right',-1.)]:
        local=base[:3,:3].T@(matrix(hand(side)['fk'])[:3,3]-base[:3,3])
        if not (.01<=local[0]<=.18 and .135<=sign*local[1]<=.295 and .035<=local[2]<=.235):
            stop('withdrawn_shape_changed')
    # Use only this registration. Aim across the counter face toward
    # the working arm, keeping a reserve for the free wrist sweep.
    # A long forward diagonal brings the left wrist into the counter.
    # Use a small advance, with a turn that brings the right shoulder
    # toward the freshly observed cup and sweeps the left hand back.
    forward=float(np.clip(.052+.53*entry['shortfall_m'],.079,.106))
    side=float(np.clip(p[1]+.161,.151,.247))
    turn=float(np.clip(.48*math.atan2(p[1]+.107,p[0]),.036,.165))
    shift=np.array([min(forward,p[0]-.386),side])
    state['realignment']='used'
    alignment_step(shift,turn,True)
    state.pop('pregrasped',None)
    return 'step'


def pickup(cup_id,cup):
    ctx['pickup_adjustments']=[]
    shoulder=False
    for attempt in range(6):
        in_range=False
        entry={}
        base=matrix(state['sample']['robot']['base_T'])
        p=base[:3,:3].T@(cup[:3,3]-base[:3,3])
        query=pickup_query(p,cup_id) or (.27<=p[0]<=.55 and abs(p[1])<=.21)
        if state.get('realignment')=='withdrawn' and .46<=p[0]<=.62 and -.09<=p[1]<=.16:
            query=True
        if query:
            phase('pickup')
            surface(cup_id)
            lifted=grip(cup_id,'right',[delta(.74,'right',.093*up)],can_stage=True)
            if lifted:
                return cup,lifted
            evidence=ctx['grasp_search'][-1]
            entry=evidence.get('approach') or {}
            if not entry and evidence.get('blocked'):
                stop('approach_evidence_blocked',True)
            in_range=entry.get('within_tolerance') is True
            shoulder=entry.get('transition')=='compensate'
            if shoulder:
                state['wrist_gap_m']=entry['shortfall_m']
        else:
            # The new pose may lie outside the grasp query window. It may
            # still admit a pose adjustment, never direct contact.
            shoulder=bool(.535<p[0]<=.70 and -.21<=p[1]<=.20)
        if attempt==5:
            stop('pickup_adjustment_budget')
        if state.get('realignment')=='withdrawn':
            if in_range:
                state['realignment']='used'
                state.pop('pregrasped',None)
                action=pregrasp(base,p)
            else:
                action=align_after_withdrawal(base,p,entry)
        elif state.get('pregrasped'):
            action=reach_from_pregrasp(base,p,entry)
        elif in_range:
            action=pregrasp(base,p)
        else:
            action=pickup_adjustment(base,p,shoulder)
        if not action and in_range and query and state.get('pregrasped'):
            previous_search=ctx['grasp_search'][-1]
            phase('alternate_right_grasp')
            alternate=grip(cup_id,'right',[delta(.74,'right',.093*up)],can_stage=True,
                           remaining=previous_search)
            if alternate:
                return cup,alternate
            stop('pregrasp_path_blocked')
        if not action:
            stop('no_reachable_cup_grasp' if query else 'pickup_reach_changed')
        previous=cup_id
        cup_id,cup=registered('cup')
        if (cup_id['object_id']!=previous['object_id'] or
                cup_id['observation_id']==previous['observation_id']):
            stop('pickup_binding_changed',True)
        current=matrix(state['sample']['robot']['base_T'])
        now=current[:3,:3].T@(cup[:3,3]-current[:3,3])
        ctx['pickup_adjustments'].append(dict(action=action,before=previous['frame_id'],
            after=cup_id['frame_id'],cup_m=now.tolist(),query_before=bool(query)))
        if action in ('step','approach'):
            # A fresh footprint admits a fresh posture alignment only.
            # The two displacement allowances are never reset.
            state.pop('ready',None)
            state.pop('pickup_raise',None)
            state.pop('wrist_gap_m',None)
    stop('no_reachable_cup_grasp')


def lift_dwell():
    phase('right_lift_hold')
    initial=robo.observe()['robot']
    origin=matrix(initial['hands']['right']['fk'])
    samples=[]
    prior=initial['time_s']
    for interval in range(4):
        r=call('hold',seconds=.52)
        robot=r['observation']['robot']
        h=robot['hands']['right']
        palm=matrix(h['fk'])
        error=np.asarray(h['command_rad'])-np.asarray(h['encoder_rad'])
        rot=palm[:3,:3]@origin[:3,:3].T
        angle=math.acos(float(np.clip((rot[0,0]+rot[1,1]+rot[2,2]-1.)*.5,-1.,1.)))
        position=float(np.linalg.norm(palm[:3,3]-origin[:3,3]))
        if (r.get('physics_advanced') is not True or robot['time_s']-prior<.52-1.e-6 or
                abs(r.get('seconds',0.)-.52)>1.e-6 or error.shape!=(6,) or not np.isfinite(error).all()):
            stop('lift_hold_unconfirmed',True)
        samples.append(dict(t=robot['time_s'],position_m=position,angle_rad=angle,
                            opposition_rad=float(min(max(error[:2]),max(error[2:])))))
        ctx['right_hold_samples']=samples
        if samples[-1]['opposition_rad']<=.012 or position>.020 or angle>math.radians(10.):
            stop('lift_hold_unstable')
        prior=robot['time_s']


def prepare_natural_stand():
    # Only an empty-hand, fixed-base reference. This initial state may not
    # yet expose the hand landmarks. No object observation or turn is used.
    phase('natural_to_ready')
    if (len(state['frames'])!=1 or not settled() or state.get('moved') or
            state['vision'].get('calibration') not in ('unknown','rig','current')):
        stop('initial_readiness_unconfirmed')
    b=matrix(state['sample']['robot']['base_T'])
    yaw=math.atan2(b[1,0],b[0,0])
    rot=np.array([[math.cos(yaw),-math.sin(yaw),0.],[math.sin(yaw),math.cos(yaw),0.],[0.,0.,1.]])
    level=b.copy()
    level[:3,:3]=rot
    for side,sign in [('left',1.),('right',-1.)]:
        h=matrix(hand(side)['fk'])
        lateral=sign*(rot[:,1]@(h[:3,3]-b[:3,3]))
        if (not .125<lateral<.335 or h[2,3]-b[2,3]>=-.045 or
                h[2,2]>-.8 or -sign*(h[:3,0]@rot[:,1])<.8 or
                np.max(np.abs(fingers(side)))>.085 or np.max(np.abs(hand(side)['command_rad']))>.15):
            stop('unexpected_initial_hand_geometry',True)
    for x,w,z,slope in ((.210,.195,.035,-.09),(.240,.210,.046,-.20),
                        (.190,.200,.046,-.17),(.225,.205,-.010,-.14),(.251,.194,.080,.16)):
        row=dict(seconds=1.92,settle_s=.34)
        # One visibly raised left housing can register the optical frame.
        # The right hand stays unoccupied and still receives full body checks.
        h=matrix(hand('left')['fk'])
        dp=b[:3,3]+rot@np.array([x,w,z])-h[:3,3]
        row['left']=dict(use_measured=True,express='world',delta_m=dp.tolist(),
                         rotvec=inward_rotation(level,h,1.,slope).tolist())
        plan=preview([row])
        if not plan:
            continue
        execute(plan)
        settle('ready')
        final=robo.observe()['robot']
        delta=matrix(final['hands']['left']['fk'])[:3,3]-matrix(hand('left')['fk'])[:3,3]
        if np.linalg.norm(delta)<.09 or delta[2]<.065:
            stop('initial_raise_not_reached')
        ctx['raised_from_natural']=True
        frame()
        return
    stop('initial_raise_not_feasible')


def run():
    phase('locate')
    frame(first=True)
    prepare_natural_stand()
    phase('locate')
    (cup_id, cup), (door_id, door) = locate()
    state['rest'] = {s: list(hand(s)['command_rad']) for s in ('left', 'right')}
    state['radius'] = float(cup_id['profile']['bounds'][1][0])
    if not .01 < state['radius'] < .10:
        stop('invalid_cup_bounds')
    cup,lifted = pickup(cup_id,cup)
    lift_dwell()
    frame()
    item, raised = registered('cup')
    palm = matrix(hand('right')['fk'])
    state['load'] = palm[:3, :3].T @ (raised[:3, 3] - palm[:3, 3])
    palm_travel = np.asarray(lifted['hand_readbacks'][-1]['right']['measured_delta_mm']) / 1000
    if (not raised[2, 3] - cup[2, 3] > .052 or
            not np.linalg.norm(raised[:3, 3] - cup[:3, 3] - palm_travel) <= state['radius'] or
            not np.linalg.norm(state['load']) < .20):
        stop('lift_unconfirmed')
    item, raised = carried()
    if item['object_id']!=cup_id['object_id'] or item['observation_id']==cup_id['observation_id']:
        stop('lift_frame_mismatch',True)
    ctx['right_lift_hold']=dict(frame_id=item['frame_id'],side='right',
                        height_m=float(raised[2,3]-cup[2,3]),no_release=True)
    if development_goal=='right_lift_hold':
        ctx['outcome'].update(status='stage_complete',phase='right_lift_hold',reason='pending_independent_review')
        return
    if development_goal!='complete_oven':
        stop('unknown_development_goal',True)
    phase('clear_sweep')
    if 'door' in visible_cads():
        door_id, door = registered('door')
        fwd, lateral = door[:3, 0], door[:3, 1]
        safe = raised[:3, 3] - .135 * fwd - .195 * lateral + .019 * up
        edge = door_id['profile']['bounds'][0][1]
        safe -= lateral * max(0., (safe - door[:3, 3]) @ lateral - edge + 2 * state['radius'])
    else:
        # Move the verified load away from the counter, beside the measured
        # right shoulder line. This is not clearance to operate the door.
        base = matrix(state['sample']['robot']['base_T'])
        local = base[:3,:3].T @ (raised[:3,3] - base[:3,3])
        side = float(np.clip(local[1]+.16,.04,.26))
        safe = raised[:3,3] + base[:3,:3] @ [-.135,-side,.019]
    transport(item, [dict(seconds=1.2, origin_world_m=safe.tolist(), level=True)])
    frame()
    item, moved = carried()
    door_id, door = registered('door')
    edge = door_id['profile']['bounds'][0][1]
    if (not np.linalg.norm(moved[:3, 3] - safe) <= state['radius'] or
            not (moved[:3, 3] - door[:3, 3]) @ door[:3, 1] < edge - state['radius']):
        stop('payload_not_clear')
    state['closed'] = door
    fwd, lateral = door[:3, 0], door[:3, 1]
    phase('pull')
    # Six incremental rotations about the registered handle's actual pivot.
    pull = []
    last = 0.
    for angle in (.14, .34, .60, .87, 1.16, 1.46):
        pull.append(dict(seconds=.46, left=dict(pivot_m=pivot(door).tolist(),
                          rotvec=((last - angle) * door[:3, 2]).tolist())))
        last = angle
    grip(door_id, 'left', pull)
    frame()
    carried()
    door_id, leaf, angle = opening()
    if angle < 1. or np.linalg.norm(matrix(hand('left')['fk'])[:3, 3] - leaf[:3, 3]) > .20:
        stop('handle_slip_or_short_pull')
    phase('release_handle')
    move([dict(seconds=.4, left=dict(joints_rad=state['rest']['left'])),
          delta(.68, 'left', -.096 * fwd + .018 * lateral + .012 * up)])
    frame()
    if np.max(np.abs(fingers('left'))) > .085:
        stop('handle_not_released')
    phase('insert')
    door_id, leaf, angle = passage()
    item, moved = carried()
    origin = pivot(leaf) - door[:3, :3] @ hinge
    destination = origin + door[:3, :3] @ [.128, .116, -.076]
    mouth = origin + door[:3, :3] @ [-.115, .076, -.015]
    transport(item, [dict(seconds=1.36, origin_world_m=mouth.tolist(), level=True),
                     dict(seconds=1.38, origin_world_m=(destination + .061 * up).tolist(), level=True),
                     dict(seconds=.74, origin_world_m=destination.tolist(), level=True)])
    frame()
    phase('land')
    item, landed = registered('cup')
    if np.linalg.norm(landed[:3, 3] - destination) > state['radius'] or landed[2, 2] < .98:
        stop('landing_not_reached')
    surface(item)
    phase('release_cup')
    move([dict(seconds=.74, right=dict(joints_rad=state['rest']['right'])),
          delta(.54, 'right', -.055 * fwd - .040 * lateral + .006 * up)])
    frame()
    item, released = registered('cup')
    if (np.linalg.norm(landed[:3, 3] - released[:3, 3]) > .012 or
            np.max(np.abs(fingers('right'))) > .085):
        stop('release_unconfirmed')
    surface(item)
    phase('withdraw')
    move([delta(1.34, 'right', -.230 * fwd - .012 * lateral + .035 * up),
          delta(1.02, 'right', -.153 * fwd - .138 * lateral + .048 * up)])
    frame()
    item, placed = registered('cup')
    right = matrix(hand('right')['fk'])[:3, 3]
    if (np.linalg.norm(placed[:3, 3] - released[:3, 3]) > .012 or
            not (right - origin) @ fwd < -.20):
        stop('withdrawal_unconfirmed')
    phase('close')
    close_door()
    phase('verify')
    hold = call('hold', seconds=2.08)
    if hold.get('physics_advanced') is not True or hold.get('seconds', 0) < 2.:
        stop('hold_unconfirmed', True)
    # The CAM4 host permits passive hold alone once the independent judge
    # has accepted. If not yet terminal, check the unloaded panel for rebound.
    if robo.observe()['task'].get('success') is not True:
        frame()
        door_id, leaf, angle = opening()
        if abs(angle) > .08:
            stop('door_rebounded')
    if robo.observe()['task'].get('success') is not True:
        stop('task_unverified')
    ctx['success'] = True
    ctx['outcome'].update(status='verified', reason='public_task_success')


try:
    run()
except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, RuntimeError) as error:
    if not state['stopped']:
        ctx['outcome'].update(status='locked' if state.get('pending') else 'blocked',
                              reason='tool_result_unknown' if state.get('pending') else 'invalid_public_data')
ctx['frames'] = state['frames']
