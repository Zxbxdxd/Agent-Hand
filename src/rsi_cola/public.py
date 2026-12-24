"""Physics-independent public skill contract for program authors."""

import json


def _single_api():
    def obj(properties, required=()):
        return dict(
            type="object", properties=properties, required=list(required), additionalProperties=False
        )

    def call(t, params):
        return dict(description=t, parameters=params)

    vec = lambda n: dict(type="array", items=dict(type="number"), minItems=n, maxItems=n)
    text = dict(type="string")

    def choice(*args):
        return dict(type="string", enum=list(args))

    # The B74 subset valid for this pair of registered surfaces. In particular
    # no hidden trajectory, arbitrary pose binding or automatic closure policy.
    point = obj(
        dict(
            digit=choice("thumb", "index", "middle", "ring", "pinky", "palm"),
            surface=choice("pad", "distal", "proximal", "palm", "any"),
            region=text,
            point_object_m=vec(3),
            normal_object=vec(3),
            distal_direction_object=vec(3),
            tolerance_m=dict(type="number", exclusiveMinimum=0, maximum=0.08),
            angular_tolerance_rad=dict(type="number", exclusiveMinimum=0, maximum=3.141592653589793),
        ),
        ["digit"],
    )
    intent = obj(
        dict(
            role=choice("stabilize", "lift", "turn", "manipulate", "pull", "push", "transfer"),
            loads=dict(
                type="array",
                uniqueItems=True,
                items=choice("gravity", "counter_torque", "lateral", "pull", "push"),
            ),
            avoid_regions=dict(type="array", uniqueItems=True, items=text),
            **{
                k: dict(type="array", items=point, maxItems=16)
                for k in ("required", "preferred", "allowed", "forbidden")
            },
        )
    )
    budget = obj(
        {
            k: dict(type="integer", minimum=1, maximum=n)
            for k, n in dict(
                starts=96, iterations=120, max_candidates=20, timeout_ms=30000, stop_after_valid=20
            ).items()
        }
    )
    target = obj(
        dict(
            candidate=text,
            stage=choice("pregrasp", "grasp", "squeeze"),
            index=dict(type="integer"),
            xyz=vec(3),
            xyzw=vec(4),
            delta_m=vec(3),
            pivot_m=vec(3),
            rotvec=vec(3),
            palm_offset_m=vec(3),
            use_measured=dict(type="boolean"),
            express=choice("world", "palm"),
            joints_rad=dict(anyOf=[vec(6), dict(type="object", additionalProperties=dict(type="number"))]),
        )
    )
    way = obj(
        dict(
            label=text,
            seconds=dict(type="number", minimum=0.04, maximum=15),
            left=target,
            right=target,
            pelvis_delta_m=dict(
                type="array",
                minItems=3,
                maxItems=3,
                items=dict(type="number", minimum=-0.17, maximum=0.17),
                description="本次调用起始骨盆的世界系偏移，米。省略时保留上段参考。",
            ),
        ),
        ["seconds"],
    )
    traj = obj(dict(waypoints=dict(type="array", minItems=1, maxItems=48, items=way)), ["waypoints"])
    return dict(
        observe=call(
            "显式同步采一帧 RGB-D 并用 SAM3＋WAPR 注册所有可见目标。重复静态取景禁止。返回 observation.vision。",
            obj(dict(mode=choice("capture")), ["mode"]),
        ),
        hand_candidates=call(
            "B74 同帧几何候选。检查 found、candidates、issue。候选 id 只在本回合有效。",
            obj(
                dict(
                    observation_id=text,
                    object_id=choice("bottle", "cap"),
                    side=choice("left", "right"),
                    object_region=choice("band", "skirt"),
                    grasp_type=choice("tripod", "tip_pinch", "power_wrap", "hook", "plate_rim"),
                    seed=dict(type="integer", minimum=0, maximum=2**32 - 1),
                    budget=budget,
                    contact_intent=intent,
                ),
                ["observation_id", "object_id", "side", "grasp_type", "object_region"],
            ),
        ),
        preview_bimanual=call(
            "双腕、双足和躯干运动学预演，结合已注册台面，查看 segments 和 goals。只预演，不发动作。", traj
        ),
        plan_bimanual=call(
            "从当前帧左右手候选 ID 列表联合预演。current 只含实测站位的方案，alternative_stances 只含虚拟站位及预测。不会执行或拍照。",
            obj(
                dict(
                    observation_id=text,
                    left=dict(type="array", items=text, minItems=1, maxItems=20, uniqueItems=True),
                    right=dict(type="array", items=text, minItems=1, maxItems=20, uniqueItems=True),
                    stages=dict(
                        type="array", items=choice("pregrasp", "grasp", "squeeze"), minItems=1, maxItems=6
                    ),
                    seconds=dict(
                        type="array",
                        items=dict(type="number", minimum=0.04, maximum=15.0),
                        minItems=1,
                        maxItems=6,
                    ),
                    consider_lowering=dict(type="boolean", default=True),
                    consider_clearance=dict(type="boolean", default=True),
                    max_step_m=dict(type="number", exclusiveMinimum=0, maximum=0.85, default=0.45),
                    max_pairs=dict(type="integer", minimum=1, maximum=40, default=12),
                    max_stances=dict(type="integer", minimum=1, maximum=7, default=4),
                    max_previews=dict(type="integer", minimum=1, maximum=12, default=5),
                    max_results=dict(type="integer", minimum=1, maximum=6, default=3),
                ),
                ["observation_id", "left", "right"],
            ),
        ),
        move_bimanual=call(
            "同时控制两手的手基座姿态及 Revo2 六个手指通道，跟踪整个 waypoints 列表，省略一侧沿用原目标。tracking 为执行末态手部跟踪误差。",
            traj,
        ),
        hold_pose=call(
            "保持当前指令并推进物理，不产生图像。tracking 为保持末态手部跟踪误差。",
            obj(dict(seconds=dict(type="number", minimum=0.02, maximum=10)), ["seconds"]),
        ),
        change_stance=call(
            "根据当前测得的工作区选择平面调整。使用机器人自身坐标系，前为正 X，左为正 Y。",
            obj(
                dict(
                    xy_m=vec(2),
                    yaw_rad=dict(type="number", minimum=-1.6, maximum=1.6),
                    held=dict(type="array", uniqueItems=True, maxItems=2, items=choice("left", "right")),
                ),
                ["xy_m", "yaw_rad", "held"],
            ),
        ),
    )


def _single_handbook(profiles):
    return """这是独立的单程仿真任务。你自己选择双手分工、策略、接近、手型、换抓与纠偏，独立编写从当前初始观测到最终目标的可复用代码。只执行原 Toolkit 内的 Python v2。不要读取文件、场景或物体真值，不用恢复、隐藏策略或人工执行。允许新状态的单帧反馈和有界的自主调整。冻结时无模型，不要写入历史坐标、图片 ID 或候选 ID。
robo.observe() 是最后一份机器人反馈及已采图的缓存，不取图。初始已采集。observation.vision 含 frame_id、worktop、wrist_alignment、objects、unresolved。objects 以物体 id 为键，每项 world_T_object 为 4x4 米制位姿，瓶以底面为原点，盖以中心为原点。绝对绕轴偏航不可观测。wrist_alignment 为 unobserved 时存在三轴各 3 至 5 cm 共同偏差。出现可见手腕时按真实同帧深度和机器人 FK 重新配准。禁止重复静态取帧或平均。主动动作后才可 robo.call('observe',mode='capture')。动作使旧帧标为 stale。robo.observe()['robot'] 有 base_T、q_rad、dq_rad_s 和 hands，每侧含 fk、wrist_fk、command_rad、encoder_rad、goal。不能用物体位置以外的隐藏信息。位置单位 m，角度 rad，四元数 xyzw。
调用 robo.call('hand_candidates', side=..., object_id=..., observation_id=..., grasp_type=...,object_region=...)。瓶的可用区域为 band，盖为 skirt。两手均须实际使用 B74 候选或明确调整的候选。预算字段为 starts、iterations、max_candidates、timeout_ms。可选 contact_intent 支持 required/preferred/allowed/forbidden 逐项指定 digit、surface、region 等。几何解不等于已接触。
每个 waypoints 元素有 seconds 和可选 label、left、right。每侧可传 candidate 动态 id、stage 和 index，pregrasp 有 pre_count 个点，默认 -1；grasp 和 squeeze 各一目标。或用 xyz、xyzw 直接设定手基座世界姿态，joints_rad 是 6 数数组或部分关节名字典。未写字段沿用该手目标。delta_m 是平移，rotvec 是绕世界轴的旋转向量，pivot_m 是世界支点，默认绕手基座，旋转中同步执行平移。express='palm' 可让位移与转轴在手坐标系中表达。palm_offset_m 是局部附加偏移。use_measured=True 仅在本次调用第一点从实测姿势起算。preview_bimanual、move_bimanual 都用 waypoints=列表，segments 返回两侧位置误差毫米、转角误差度、机体倾角和模型间距。几何预演和计算期间继续保持动作。调动前须检查支撑、桌沿、双手互碰和机体倾角。接口拒绝时查看 declined、reason；命令送达不能单独证明目标完成。独立验收只反馈任务完成布尔值。保持和动作不能使计时重置。 
显式 change_stance(xy_m=[前,左],yaw_rad=转角,held=占用手列表) 允许自主调整，单次平移最多 0.85 m，转角在 ±1.6 rad 内。空手传 []，携物传相应手侧。挪步后查看实测和新视野，旧候选失效。
手指通道和范围 """ + json.dumps(profiles, ensure_ascii=False)


def api():
    from .cola_pair import schema

    tools = _single_api()
    tools["hand_pair_candidates"] = schema(tools["hand_candidates"])
    return tools


def handbook(profiles):
    return _single_handbook(profiles) + (
        "\n可选 hand_pair_candidates(left=..., right=...)。一手瓶身、一手瓶盖，使用同一帧。"
        "两侧各自沿用单手请求字段。拧转瓶盖时必须显式给 contact_intent.role='turn' "
        "和 continuation，其中 rotation_axis_object 为瓶盖坐标系的正或负 Z 单位轴，"
        "rotation_rad 为有符号弧度。选择前检查 found、sides 和两侧候选。"
        "几何候选不代表整机可达，另行预演后决定动作。\n"
        "plan_bimanual 接受当前帧的 observation_id 与 left、right 两个候选 id 列表。"
        "可从 hand_pair_candidates 返回的 sides[手侧]['candidates'] 逐个取 id，或从同帧的两个单手请求取得。"
        "可指定 stages 及等长 seconds，默认比较 pregrasp、grasp、squeeze。"
        "current 中逐项给出 feasible、issues、双腕误差、支撑余量和 waypoints。"
        "你可以比较、修改、重新预演，或显式调用 move_bimanual(waypoints=你选的路径)。"
        "alternative_stances 中 stance.xy_m、stance.yaw_rad 为局部挪步建议，未验证行走扫掠。"
        "由你决定是否移动及声明 held，移动后须按新帧重新生成候选。"
        "coverage 说明实际比较范围，max_stances=1 只看原地，不能据此判断其他站位也不可行。"
        "stance_twist 反映骨盆相对双脚或躯干相对骨盆的水平扭转，和倾角分开评估。"
        "assessment 是运动学估计。move_bimanual 与 hold_pose 的 tracking 比较命令和末态手基座 FK，"
        "left、right、right_in_left 各给出位置误差 mm 和角误差 deg。相对误差去除共同刚体位移，不能证明抓牢。"
        "只做预演的调用也会计入计算时间，连续代码可以在同一阶段中按观测分支。"
        "vision.relations 描述同帧的相对几何，depth_issues 解释缺测。"
        "quality.selected_fraction 是保留深度点比例，depth_support_fraction 是拟合后位姿解释的比例。"
        "robot.foot_support 是由关节反馈和电机指令估算的双脚承重，bilateral 为空表示不确定。"
        "几何预演的支撑多边形以两脚落地为前提，不代表实测接触。"
        "运动学指标只表明几何可行，实际接触、滑移及执行进度仍要自己判断。"
    )
