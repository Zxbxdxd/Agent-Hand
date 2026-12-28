"""Rebuild concise engineering notes from verified immutable run indexes."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
from statistics import median
import json
from .metrics import overview,tools,locate,E
from .comparison import flexion
from .transport import T
from . import DEADLINE

TAGS={
"h01":"原 B74 控制组与本体间距复核",
"h02":"双阶段臂展求解",
"h03":"单段过道与提高空手参考",
"h04":"两段进场入口",
"h06":"空手备选与微波炉整程",
"h07":"先检查腕部再选进场手姿",
"h08":"降低调腕高度",
"h12":"停稳后拍摄与开掌重规划",
"h15":"按重新登记的桌沿完成第二段接近",
"h16":"调整横穿距离与到站偏航",
"h18":"终点遮挡排序",
"h20":"快速进场筛选与指腹定位",
"h21":"封存预演参考与前臂复核",
"h22":"调整空手右掌朝向",
"h23":"减小向中间收手的幅度",
"h24":"加大掌心倾角",
"h25":"手腕弯折代价",
"h26":"可见轮廓代价与上部捏取",
"h27":"将桌面约束用于腕部请求",
"h28":"预抓和闭指同时纳入桌面约束",
"h29":"手背朝向相机",
"h30":"单独复核手背姿态",
"h31":"缩窄换站时的手部间距",
"h32":"空手手指朝向候选，因歧义未进入",
"h34":"掌面倾角与指向共同规划",
"h35":"严格的分组光学核验",
"h36":"手背朝上并将调位幅度限制在腕部可达区",
"h37":"深度与视野联合排序，换站受阻未触发",
"h38":"入口加入左手避障姿态，未完成消歧转身",
"h39":"调整观察方向并保留实测转身门槛",
"h40":"先过左侧障碍，再独立调整左手宽度",
"h41":"以当前深度、相机边缘和预抓投影选择空手腕姿",
"h42":"双手同步调位与指向避让",
"h43":"尝试收小左手横移，左前臂在换站时受阻",
"h44":"左手独立抬起，右手朝向采用已测的参考",
"h46":"进一步缩小左手位移，按当前抓姿安排开掌转向",
"h47":"保持抓姿绑定的桌面切向微调",
"h48":"缩小左手上抬幅度并调整右腕偏航",
"h50":"依据首段腕部跟随偏差调整转向位置",
"h51":"将一部分转腕移至空手进场，筛除图像边缘路线",
"h52":"保留腕部终点和时长的两段空手绕行",
"h53":"恢复调位成功时的进场姿态，按深度风险选择绕行",
"h54":"软评分只拟合接近登记杯体的目标点",
"h55":"第一次空手移动时对齐当前签名抓姿",
"h57":"分轴选择空手转角并检查原目标的角度改善",
"h58":"直线与绕行分别排名，起点前臂冲突停止",
"h59":"左手进场半宽调整为 195 毫米",
"h60":"增加右手独立加速选项，初次转身受阻",
"h61":"改用低重投影冲突腕姿，执行前复核拒绝",
"h63":"补足避碰方向并绑定采样与手指时间序列",
"h64":"保持采样绑定并按遮挡改善选抬腕方案",
"h66":"预拍照复核，换站时发现右手与杯体冲突",
"h67":"缩短右手前伸，加入登记物体筛选",
"h68":"在提交前连续核对候选空手换站动作",
"h69":"按手侧复用换站拒绝证据，转身消歧",
"h70":"沿桌面法向调整到站朝向，减少预抓投影重叠",
"h71":"保留到站朝向，优先选择小幅度抬腕",
"h72":"用停稳后的实测转动残差排列空手调整",
"h74":"联合调整站位与到站方向，停稳后复核",
"h75":"肘部网格与同帧深度复核，增加较低指腹位置",
"h76":"降低首次抬腕幅度并缩小转角",
"h77":"按抬高和转角选路，首次调位受阻",
"h78":"在换站中加入右手偏航与较高的手位",
"h79":"按当前深度风险选择双臂同步的空手绕行，本轮选直线",
"h80":"实测开掌区间与相机方向预演，空手绕行遇阻",
"h82":"用右手网格对照直线与绕行，重新分配预抓计算时间",
"h83":"改用第二次转腕的分轴约束",
"h84":"依据入镜情况选择较短入口并考虑调位跟踪情况",
"h85":"首选换站目标向内收 16 毫米，实际选中原宽度备用路线",
"h86":"将收窄目标扩展至备用路线，首段转腕触发保护",
"h87":"优先已通过跟踪的腕姿范围，按位移分散转腕候选",
"h88":"对侧手逐连杆筛选，保留全身复核",
"h89":"对侧手逐连杆筛选，转向无解未进入第二次调位",
"h90":"加入反向转腕，所有进场路线均收窄右手",
"h91":"分开选择腕部位移和转角，首轮调腕触发保护",
"h92":"增加中等宽度换站目标与腕部偏航",
"h93":"双腕不同航点的进场方案",
"h94":"交错进场并优先尝试此前跟踪完成的转角范围",
"h95":"双手进场终点前移 8 毫米，右手向内收 7 毫米",
"h96":"第一次停稳到位，第二次调位实际加入左手平移",
"h97":"中线候选无合格转角，实际上抬备用路径受阻",
"h98":"增加中线转角备选，首次调位受阻未到该阶段",
"h99":"首次空手调位两条路径被深度检查拒绝，未到第二次调位",
"h49":"遮挡起点的提前终止与空手对齐",
}
TERMS={
 "diverging_after_stance":"换站后关节速度增大，停稳检查拒绝",
 "unconfirmed_settled_wrist":"停稳后右手实测未到位","settled_left_motion_lost":"停稳后左手未保持到位",
 "uncovered_measured_origin":"实测手掌起点存在未归属的遮挡","left_shoulder_reference_unconfirmed":"左手调位实测未通过",
 "approach_rotation_unconfirmed":"空手转向实测未通过","pregrasp_path_blocked":"预抓受阻","motion_obstructed":"执行中触发限制",
 "host_motion_declined":"换站未放行","pregrasp_reach_blocked":"调整后无法继续接近",
 "stance_not_reached":"换站位移不足","repeat_uncovered_measured_opening":"同帧起点视野不足",
 "raised_palm_not_reached":"旧姿态条件未通过","missing_view_direction":"目标歧义且没有可靠方向",
 "incomplete_postgait_convergence":"拍摄前未停稳","no_covered_empty_route":"无可执行空手调整",
}
def replace(path,text):
    tmp=path.with_suffix(path.suffix+".part")
    tmp.write_text(text,encoding="utf-8")
    tmp.replace(path)


def build():
    result=overview()
    out=E/"checks"
    runs=result["development_log"]
    window=result["authorization_window"]
    zone=timezone(timedelta(hours=8))
    now=datetime.now(zone).strftime("%Y-%m-%d %H:%M:%S")
    until=datetime.fromtimestamp(DEADLINE,zone).strftime("%Y-%m-%d %H:%M:%S")
    from .timing_review import build as timing_report
    clock=timing_report()
    from .paired_report import build as motion_report
    paired=motion_report()
    from .approach_report import build as approach_report
    grip_data=approach_report()["complete_oven"]
    from .segment_report import build as terminal_report
    terminal=terminal_report()
    from .arm_trend import build as arm_report
    unladen=arm_report()
    from .arrival_feedback import build as arrival_report
    arrival_report()
    from .integrity import build as verify_files
    checks=verify_files()
    from .reference_report import build as reference_report
    references=reference_report()
    from .digit_report import build as digit_report
    screens=digit_report()
    stamps=sorted((E/"releases").glob("*.json"))
    monitored=[json.loads(p.read_text()) for p in stamps]
    labels=grip_data["classifications"]
    old,new=paired['prior'],paired['bound']
    pairs=result["paired"]
    groups=[]
    for row in runs:
        path=locate(row["slot"])
        count=0
        for j,step in enumerate(tools(path),1):
            if step["skill"]!="preview_bimanual" or not any(
                s.get("right",{}).get("candidate")for s in step['args']['segments']):continue
            o=step["output"]
            a=o.get("assessment") or {}
            if a.get("issues")==["view_coverage_insufficient"]:count+=1
        row["grasp_view_only"]=count
        if count:groups.append(row["slot"])
    replace(out/"overview.json",json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    a=flexion()
    lines=[
      "# AgentHand V2 微波炉仿真记录",
      "",
      f"台北时间 {now} 更新。本轮授权截止 {until}。仅列已关闭、已复核完整归档的开发试次。",
      "",
      "## 验收进度",
      "",
      f"- 本次授权 {window['total']} 轮，含提杯阶段 {window['right_lift']} 轮及整程目标 {window['whole']} 轮。{', '.join(window['prior'])} 是上一授权的试次，按各轮封存的授权截止时间区分。",
      f"- 累计 {result['simulations']} 轮独立启动的开发仿真，使用同一登记初态 17203，包含阶段开发与 B74 对照。微波炉整程通过 {result['whole_oven_accepted']}/{result['whole_oven_attempts']}，计时通过 {result['timed_oven']} 轮。",
      f"- 确认右手抓杯的试次 {len(result['grasp_completed'])} 个。按原独立阶段协议通过提杯持稳的试次 {len(result['lift_stage_approved'])} 个。视野为唯一未通过项的抓杯预演出现在 {len(groups)} 轮。",
      f"- [闭指阶段证据](checks/terminal-coverage.json)只统计带右手候选的整程直达请求。{terminal['direct']} 次请求中，闭指段光学覆盖完整 {terminal['closure_covered']} 次，其中该段没有环境冲突记录 {terminal['closure_covered_without_hits']} 次。仅剩前面路径可见性问题 {terminal['only_prior_visibility']} 次。实际提交闭指请求 {terminal['submitted']} 次。上述均不表示手指接触或杯体离桌。",
      f"- 通过预演并进入执行前复核 {result['rechecked']} 次，绑定与复核均通过 {result['rechecked_and_allowed']} 次。后续执行完成 {result['execution_complete']} 次，执行中受阻 {result['execution_obstructed']} 次。计数包含预备动作，不能当作抓杯次数。",
      "- 单次 RGB-D 绑定 SAM3 与 WAPR。手部判断没有压力输入。Metatron S0 仍独占全身 29 轴，采用 37 输入和原生增益、提交历史及保护。仅在仿真内运行，未发真机指令。",
      "- 开发候选不代表推广版本。计时沿用原微波炉全段示范 16.767 秒，包含感知、规划、传输、动作及工具间隔。未设独立提杯子段时限。",
      "",
      f"已进入首次右手抓杯预演的整程试验有 {clock['reached']} 个。其中 {clock['already_over']} 个在该预演返回时已超完整演示时长。累计服务用时下界最小为 {clock['min_s']:.2f} 秒，试次为 {clock['fastest_tag']}。详见[时间分解](checks/timing-floor.json)。每次调用以仿真增量和对外报告的墙钟时间较大者计，考虑毫秒取整，未加服务间隔。独立计时验收以原账本为准。",
      "",
      f"整程试验中，{grip_data['previews']} 次预演带有右手抓姿候选，{grip_data.get('view_blocked',0)} 次报告视野不足。按第一段首个采样点记录，前景阻挡 {labels.get('foreground_depth',0)} 次，超出视野 {labels.get('outside_fov',0)} 次。{grip_data.get('only_view',0)} 次的唯一拒绝项是视野不足。[逐条光学回执](checks/approach-review.json)只统计候选预演，不能用作成功率。",
      "",
      "## 预演和执行前复核",
      "",
      f"修订前共有 {old['n']} 对双臂调用，复核通过 {old['accepted']} 次，两端采样数相同 {old['same_sample_counts']} 次。h61 的原始第 28 和 29 次调用保留在失败账本。",
      f"启用绑定后，共 {new['n']} 对。完整时间序列和手指指令一致 {new['matched_time_law']} 对，复核通过 {new['accepted']} 对，动作执行完成 {new['execution_completed']} 对。不同场景和动作难度未配平，以上为开发记录。[逐对明细](checks/paired-kinematics.json)",
      "",
      f"修复后 {new['recorded_seed_pairs']} 组都保留了规划起点。起点逐字节相同 {new['robot_seed_identical']} 组，双腕轨迹摘要完全相同 {new['wrist_reference_identical']} 组。复核读取新的关节和基座反馈，允许轨迹随测量微调，仍需重算碰撞、视野与动作风险。",
      "",
      f"[双腕参考抽查](checks/reference-comparison.json)中，{references['reconstructed']}/{references['attempted']} 组在两端分别重现了该次原始轨迹摘要。按匹配的每个控制采样点计算，双腕规划参考间最大差异为 {references['max_mm']:.5f} 毫米、{references['max_deg']:.6f} 度。只反映这几组的规划参考变化，不反映实际执行跟踪误差。" if references["reconstructed"] else "当前没有能双向重建的腕部轨迹。",
      "",
      "在 h61 的原始记录中，两次请求一致，实际右掌位移小于 0.018 毫米，但预演采样数从 202 变为复核时的 181。第 148 号采样点首次发现躯干与右腕滚转连杆间距小于 0.5 毫米。复核拒绝后没有下发动作。完整记录见 [h61 审计](experiments/r3-m8661-17203/offline-audit.json)。",
      "",
      "从公开编码器读数重建的轨迹与原始轨迹摘要不同。[几何对照](checks/h61-recheck-gradients.json)说明规划求解器在原生距离读数恰好为零时可能漏用避碰方向。针对有正间距几何证明的情况补回该方向后，仍要从当时实测状态重新求解并使用原检查。之后对预演时间序列、手指起终点和动作选择做绑定。三个独立归档的离线结果见 [h61](checks/h61-bound-timing.json)、[h57](checks/h57-bound-timing.json) 和 [h48](checks/h48-bound-timing.json)。它们不证明历史故障已经逐位复现。",
      "",
      "## 空手手腕跟踪",
      "",
      "按首次申请杯体抓姿后的右腕移动请求顺序统计。每轮第几次请求与预抓阶段编号没有固定对应关系。执行前拒绝、实际跟踪受阻和已完成均保留。[指令、关节余量和停止回执](checks/unladen-actions.json)",
      "",
      *[f"- 第 {a['step']} 次空手调位完成 {a['completed']}/{a['actions']} 次。"for a in unladen],
      "",
      "## 逐轮记录",
      "",
      "调用数按公开工具回执计数。耗时为执行账本的整段耗时，失败时只统计到停止处。复核栏为复核通过次数与进入复核次数。起点和程序不同的试次不能直接作速度对比。",
      "",
      "| 试次 | 本轮变化 | 调用数 | 复核 | 实际耗时（秒） | 仿真时钟（秒） | 停止位置或结果 |",
      "|---|---|---:|---:|---:|---:|---|"]
    for r in runs:
        slot=r["slot"]
        z=r["outcome"].get("reason")
        status=TERMS.get(z,z or r["outcome"].get("status"))
        if r["task_success"]:status="原任务成功，详见独立判据"
        count=r["paired_passed"]+r["paired_failed"]
        lines.append(f"| [{slot}](experiments/{r['run']}/offline-audit.json) | {TAGS.get(slot,'版本见程序摘要')} | {r['calls']} | {r['paired_passed']}/{count} | {r['full_s']:.2f} | {r['simulation_s']:.2f} | {status} |")
    lines.extend(["","## 可复核的计算对照","",
       "1. [本体间距核对](checks/distance-comparison.json)在 36 组离线对照中保持规划轨迹不变，另保留近接、接触和相交反例。已复现数值不一致，历史故障当时没有记录具体碰撞对，无法确认它就是同一个故障。",
       "2. [弯腕代价对照](checks/arm-comparison.json)使用 h16 的一帧。100 个相同请求中，经过臂展、腕部条件及转腕角预筛的有效请求由 37 个增加到 46 个，新增 13 个，丢失 4 个。原始有解请求从 90 个降到 46 个。这些是局部几何结果。",
       "3. [h27 逐区间诊断](checks/h27-intervals.json)只读取原始预演几何。完整检查了闭指段，预抓段为抽样。触碰指腹和杯体产生的投影相交不构成物理触觉，原工具的视野拒绝继续有效。",
       "",
       "4. [视野精细检查](checks/h27-hybrid-strict.json)对已封存的闭指几何做腕部偏移假设检验。额外偏移只用于离线试算，不能凭几何覆盖推断已实际触杯。另见[对照帧](checks/h25-hybrid-strict.json)和[严格逐区间结果](checks/h27-strict.json)。",
       "5. [组合路径诊断](checks/h27-segments.json)保留整段原判和分段结果。该试验只分析已关闭试次中同一帧的机器人几何，物理动作数为零。不能把内收段单独可行当作完整抓杯已获批准。",
       "",
       "6. [h36 原始闭指段](checks/h36-strict.json)实际记录了 986 个连杆与时段组合，逐一复算通过。该次完整预演仍在第一段受阻。没有下发闭指，不能算作完成抓持。",
       "7. 空手手腕排序使用[第一次曝光对照](checks/h36-menu.json)和[另一帧对照](checks/h31-menu.json)。两帧分别复算，未合并位置或深度。只提供待复核的顺序。首选均通过各自的原双臂离线检查。",
       "",
       "8. [起点左肩净空](checks/h40-after.json)复核了实测位姿、首个预演参考和后续采样。左右交换查询顺序并改变查询半径均得到相同负间距。该测量保留为阻塞证据。",
       "9. [双手调位跟随记录](checks/h42-tracking.json)对齐已提交指令和手腕编码器 FK。仅覆盖至中止点。[同类右手单独调位](checks/h40-tracking.json)可供对照。两次右腕参考不同，不能仅据此把受阻归因于增加左手任务。",
       "",
       "10. [h40 闭指段切向试算](checks/h40-tangent.json)与[h44 对照](checks/h44-tangent.json)分别使用固化的手指、预演采样及桌面。切向增量约 0.71 毫米时，两次闭指段均有几何解。用相同编码器状态重算两套路径后，[h40](checks/h40-sidecheck.json)和 [h44](checks/h44-sidecheck.json)仍被预抓起点的视野要求拦下。",
       "11. [左手收臂时序](checks/h43-early.json)在 h43 的单帧前提下比较左手的不同抬起时间，保留原换站检查。预筛通过不能代替独立执行。",
       "",
       "12. [双手同时调位后](checks/h48-after.json)，按新一帧的编码器状态核对同一对左肩和躯干网格，距离约 20.91 毫米。6 毫米截断查询饱和，24 毫米查询与顶点上下界一致。动作本身已完成，随后另一段右手转向受阻。",
       "13. [当前手位遮挡的短检查](checks/h36-b-quick2.json)与[另一份独立曝光](checks/h46-a-quick2.json)均将未归属的深度射线与当前手部凸包核对。返回正半径的内部证据仅能说明本帧直接路径没有完整光学覆盖。不能据此放行其他方案。",
       "",
       "14. [原直线](checks/h49-b-grade.json)和[绕行](checks/h49-b-curve.json)在 h49 的同一帧单独复算。两段空手移动时没有候选接触、手指命令或身体位移请求。所有中间点一起进入原双臂预演。另见[限制预算后的排序](checks/h49-b-bends.json)与[另一帧的复算](checks/h48-b-curve.json)。",
       "",
       "15. [目标像素与 CAD 的差异](checks/h49-b-window.json)仅用于软代价。对同一帧 36 组指腹位置，[原代价](checks/h49-b-arcs.json)和[调低权重](checks/h49-b-softarcs.json)均无解。[仅改变拟合点集](checks/h49-b-focusarcs.json)得到 17 组有解、44 个候选。该数据不表示闭指、提杯或动作成功。全部深度点仍参与原始检查。",
       "16. [腕部反馈](checks/tracking-trend.json)按控制周期和停稳回执记录每只手的偏差。[h53](checks/h53-tracking.json)在两段空手绕行的第二段遇到限制，后续动作没有执行。",
       "",
       "17. [像素配准核对](checks/h36-a-reproject.json)使用左目和 RGB 的同帧几何，复现了调位前 40 个在 RGB 投影中被其他深度点遮住的近手部采样。[调位后](checks/h36-b-reproject.json)为 2 个。没有通过推算重新赋予任何像素归属。",
       "18. [h58 左前臂的深度点](checks/h58-a-obstacle.json)没有可靠的同帧外壳归属。用相同扫掠区间的 3,188 个模型顶点[重新计算](checks/h58-a-hull.json)，点对凸包间距约 1.30 毫米，小于原始 3 毫米间距要求。",
       "",
       "19. [手腕实测轨迹](checks/empty-wrist-feedback.json)分开记录动作结束与实际停稳时的位移和角度。[h63 的规划起点重建](checks/h63-rebuild.json)在已关闭的桌前调位请求上重现了预演和复核各自的双腕参考摘要。",
       "20. [h67 单帧换站复算](checks/h67-strictwalk.json)的参考由公开状态推算。第 1 号路线的离线结果与原现场拒绝不同。新试次将标记点、方向和起点手臂几何留在远端，便于核对。",
       "",
       "21. 在 [h57](checks/h57-b-arrival.json) 和 [h61](checks/h61-b-arrival.json) 记录的单帧上比较朝向，只改变机器人相对登记杯体的方向假设。旧位姿不作为后续动作的物体位置。实际轨迹仍需当前观测和完整预演。",
       "",
       "22. [h70 原始换站参考](checks/h70-stance-archive.json)与选中时的摘要相同。272 个控制周期，完整扫掠结论一致。另有 [h69 第一次](checks/h69-turn1-archive.json)和[第二次搜索转身](checks/h69-turn2-archive.json)，无唯一杯体登记，故只复核参考完整性。",
       "",
       "23. [h71 到站几何预测](checks/h71-b-stationoptics.json)和[换站预演](checks/h71-aislecheck.json)分别检验投影与臂展、进场扫掠。两者均未推进仿真。新站位会重新触发单帧观测和实际抓姿生成。",
       "",
       "24. [h74 肘部复核](checks/h74-b-elbowguard.json)在原封存的两个动作段上对照同次曝光的 15,216 个深度点。左右肘各有 93 和 63 个区间。另在左右肘各段的起点、中间和末端加入单个网格顶点作为合成障碍，12 个负对照均被拒绝。复算没有改变原始试次结果。",
       "",
       "25. [h74 采样点诊断](checks/h74-b-originmotion.json)分开统计已经遮挡的起点和新进入的手部体积。在第 22 个预抓采样点，有 5,028 处射线与连杆几何的组合超出原始开掌范围。组合数包含同一射线与多个连杆相交的情况。抬手后的几何终点可见也不能说明到达路径可见。",
       "",
       "26. [h74](checks/h74-b-toward.json) 和 [h76](checks/h76-b-toward.json) 各用独立的当前帧比较掌面法向与朝向相机的初始移动。对照[第一组](checks/h74-b-rayroutes.json)和[第二组](checks/h76-b-rayroutes.json)三段合并预演。没有一条通过整段审查。未改变对未归属前景、无效测量和分离区间的处理。",
       "",
       "27. [调整换站手姿](checks/h74-lateral-full.json)检查 24 个重建的名义路线，其中 8 个通过原连续扫掠。离线重新推算不能替代已签名换站轨迹。h77 的[直接空手路线](checks/h77-adaptive.json)比较 240 个方案，选出 24 个进一步审查，均遇到深度障碍。",
       "",
       "28. 在 h77 的相同曝光下，按已筛选的终点生成 [738 条两段空手路径](checks/h77-bendmenu.json)，取其中 28 条联合预演，8 条通过。第一段额外向后 35 毫米、向右 17 毫米，再恢复原双腕终点。仍需独立的真实执行和停稳后复核。",
       "",
       "29. [h76 同一抓姿](checks/h76-b-gripcheck.json)与 [h79 同一抓姿](checks/h79-b-gripcheck.json)的真实预演数组均已核对。两次闭指终点的候选网格与原预演网格最大角点差异均小于 0.07 毫米。终点没有投影遮挡，闭指开始时分别有 147 和 199 处手部射线重叠。h76 的 10 组重新优化入口都只剩视野缺口，h79 的 10 组都未找到有效入口。",
       "",
       "30. [h80 原始排序](checks/h80-comfortable.json)中的 9 条直线路径有 4 条通过离线完整预演。[新几何排序](checks/h80-shape.json)在这一帧选回了相同的 4 条。[h77 另一帧](checks/h77-shape.json)则优先提示绕行。二者都以冻结帧的机器人位姿为输入，不修改相机或遮挡判定。",
       "",
       "31. 从相同的封存姿态缩短预抓入口。[h76](checks/h76-b-compact.json) 固定偏移和抓姿，在 18 条方案中有 4 条闭指全程通过光学核对。[h79](checks/h79-b-compact.json) 的另一组同场景候选没有找到可行开掌位置。所有方案仍须通过整段预演。",
       "",
       "32. 在 [h76](checks/h76-b-lateaxis.json) 和 [h79](checks/h79-b-lateaxis.json) 上分别评估改变右腕转轴的方案，均有 22 条通过名义预演。[h82 换站复算](checks/h82-narrower.json)检验 20 种腕部位置。真实跟踪、停稳和遮挡变化必须另看动作回执。",
       "",
       "33. [短入口与朝向相机的组合路径](checks/h76-b-foldroute.json)采用同一完整抓取请求。12 个组合的闭指段均有覆盖证明，但接近段均有视野问题。没有由分段结果推断动作可以放行。",
       "",
       "34. [h85 调位后的原始开掌](checks/h85-b-bound.json)仍有 12 条无法归属的遮挡射线。[h79 右肘余量](checks/h79-b-elbowroom.json)按重新计算的关节参考求得。h85 实际送审方案的余量达到 0.2838 弧度，仍发生腕部跟踪受阻。单一关节余量不足以说明整体可跟踪性。",
       "",
       "35. [右腕小角度搜索](checks/h85-b-reduced-proof.json)与[调节纵向转角](checks/h85-b-tilt.json)保留同一次曝光的所有前景点。两批各 36 条均未通过，横移距离都集中在 39 毫米。[先覆盖不同位移](checks/h85-b-spread.json)的 36 条中有 26 条通过离线运动预演。不能据此认为手腕实际可跟踪。",
       "",
       "36. [h86 对侧手几何](checks/h86-other.json)在同一帧重建原始右手入口，比较整个左手包围盒和带 0.5 毫米额外间隔的逐连杆检查。预抓和闭指各有 2 处与 5 处宽阶段重叠，分开核对后均有正间隔。全身复算仍因遮挡拒绝，没有执行。",
       "",
       "37. [换站反馈](checks/arrival-feedback.json)使用公开的 29 个轴速度。h87 换站后最大值为左踝俯仰 0.514 弧度每秒，保持 0.3 秒后变为左髋俯仰 1.453 弧度每秒，触发原发散退出。相近请求在 h86 的速度正常收敛。仅凭这两个试次不能断言原因来自右手目标宽度。",
       "",
       "38. [第二次空手转腕的左手对照](checks/h85-b-both.json)在 h85 的同一帧中选取 5 组右手动作。每个动作搭配原左手目标或 5 种明确的左腕平移。30 条通过名义预演，不能证明实际腕部跟踪或接触成功。",
       "",
       "39. [备用路线的转腕方向](checks/h89-b-reverse.json)与[分离位置和转角后的方案](checks/h89-b-newaxes.json)均在同一帧测量上计算。36 条反向直线均遇到右手深度冲突。[反向绕行](checks/h89-b-axisbend.json)测试 36 条组合，12 条通过名义预演，仍需实时跟踪。",
       "",
       "40. [换站目标比较](checks/h89-heading.json)、[加入右腕航点](checks/h89-yawingress.json)、[双腕分别安排航点](checks/h89-yawpair.json)使用 h89 的同一次观测与相同的 20 个终点。三组连续扫掠检测通过数分别为 0、2、20。它们都未推进物理仿真。",
       "",
       "41. [h91 调腕预筛](checks/h91-nearprior.json)尝试不同腕部位置。[同一帧完整空手预演](checks/h91-recent.json)对保留的 5 个重点方案判断有 4 个通过，与预筛保留的 4 个相符。筛选参考是由既有运动结果总结的，不能用历史完成率估计新任务成功率。",
       "",
       "42. [到站视野对照](checks/h91-a-stationoptics.json)只比较同一帧中不同站位的投影和肩腕距离。实际 h91 第一帧的[光学起点](checks/h91-a-bound.json)仍有 53 条遮挡射线，尽管所有手部连杆均在视场内。",
       "",
       "43. [同帧改变腕部偏航](checks/h89-heading.json)时，原始 20 条直接路径均遇到右前臂深度冲突。[只改右手进场](checks/h89-yawingress.json)有 2 条通过，[同时指定左手路径](checks/h89-yawpair.json)有 20 条通过。测量来自同一个已关闭试次，不能视作 20 次实际换站。",
       "",
       "44. [h94 停稳后的表现](checks/empty-wrist-feedback.json)与[两次名义参考](checks/h94-a-wristpair.json)分开统计。h94 腕部参考位置差小于 0.009 毫米，但停稳后角度误差为 8.33 度。原 8 度上限仍然生效。根据过往误差选择新腕姿的同帧检查见 [h94](checks/h94-posthold.json) 和 [h91](checks/h91-posthold.json)。",
       "",
       "45. [h96 较低的双臂调整](checks/h96-b-central.json)固定右手已登记的候选方向，左手仍空载并要求独立位移。36 次名义预演通过。首组位移向左 79 毫米、上抬 28 毫米，右肘余量约 0.264 弧度。原先现场第二次调位的余量约 0.025 弧度。实际运动仍可能触发保护。",
       "",
       "46. [同一组中线调位在另一帧的表现](checks/h89-b-central.json)为 3/36，通过者均上抬 28 毫米。h97 现场的最佳转角只能将姿态差缩小约 0.25494 弧度，未达到 0.255 弧度的要求，实际选择原有的抬高备用动作。[加入新转角后的对照](checks/h97-b-centerturn.json)中 34/36 条通过，2 条被本体净空拒绝。没有下调角度改善要求。",
       "",
       "47. [首次调腕的历史反馈](checks/unladen-actions.json)把选取姿态范围时已经看过的记录与后续独立运行分开。历史范围内完成首次动作的 14 轮并没有全部通过停稳复核。h96 第一次调腕停稳后，位置误差约 0.75 毫米，角度误差约 5.89 度。第二次转腕仍遭保护中止。",
       "",
       "48. [h98 的小指几何](checks/h98-screen-digits.json)用同一条空手腕部路径和同一个深度点核对。固定编码器开度时，最小分离下界减去裕量为 −0.023 毫米。保留编码器起点、后续按指令开度估计时为 +0.018 毫米。重算完整预演时为 +0.110 毫米。[h91 无名指反例](checks/h91-screenedge.json)在两种快速估算中都未通过，仍需完整预演才能确定。",
       "",
       f"49. [指令开度预筛](checks/digit-comparison.json)覆盖 6 个已关闭试次的独立曝光、共 {screens['comparisons']} 条候选。其中 {screens['feasible']} 条通过重新计算的完整空手预演。改进前判断相符 {screens['previous']['matches']} 条，改进后 {screens['commanded']['matches']} 条。快捷计算只影响排序。未作为整机版本派发，未修改原始回执。",
       "",
       "50. [最后一轮输入适配检查](checks/h99-digitprobe.json)与 [h98](checks/h98-digitprobe.json)、[h91](checks/h91-digitprobe.json)、[h94](checks/h94-digitprobe.json)都从原始预演的起点关节和已提交手指目标取值，未申请新相机帧。入口默认关闭。[观察器装配估算](checks/observer-size.json)仅用于检查压缩、解码和编译，不是已准入的版本。",
       "",
       "## 追溯",
       "",
       f"- [独立索引核对](checks/closed-integrity.json)覆盖 {checks['closed']} 轮，校验 {checks['review_files']} 份开发模块、{checks['observer_files']} 份观测源码和 {checks['verified_profiles']} 份配置。已提交动作历史核对通过 {checks['history_equal']} 轮，全身参考通过 {checks['body_reference_equal']} 轮，记录完整 {checks['complete_trace']} 轮。",
       "",
       *([f"- 已核对 DEX-AGENT 及交付包 {len(monitored)} 次。最后检查时间 {monitored[-1]['checked_utc']}，对应包为 [{monitored[-1]['latest_package']}](releases/{stamps[-1].name})。交付包摘要与本轮试次的程序版本分别记录。"] if monitored else []),
       "",
       f"- 累计重新核验 {result['verified_members']} 个归档成员，回收 A4 缓存和重复帧 {result['removed_bytes']/1e9:.3f} GB。每个试次的 vault.json 包含完整归档在 A4 项目内的路径及校验信息。",
       "- [跨轮账本](checks/overview.json)包含每次请求的帧、实测腕变化、复核结果、阶段耗时和原始程序摘要。[版本与入口](../../../development/RSI-3.0-OneCode-20261227/hand_consistency/README.zh-CN.md)说明复核方式及能力边界。",
       ""])
    replace(E/"STATUS.zh-CN.md","\n".join(lines))
    return result["simulations"]


if __name__=="__main__":print(build())
