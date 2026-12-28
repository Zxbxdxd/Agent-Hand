"""Short review for the workspace owner. Requires the reverified full index."""
from datetime import datetime,timezone,timedelta
import re
from .metrics import E,read,require
from .status import TAGS,TERMS,replace
from . import DEADLINE


def build():
    root=E/"checks"
    result=read(root/"overview.json")
    paired=read(root/"paired-kinematics.json")["summary"]
    sample=read(root/"reference-comparison.json")["summary"]
    optical=read(root/"terminal-coverage.json")["summary"]
    time=read(root/"timing-floor.json")["summary"]
    shape=read(root/"digit-comparison.json")["summary"]
    coverage=read(root/"approach-review.json")["summary"]["complete_oven"]
    audit=read(root/"closed-integrity.json")["summary"]
    history=read(root/"unladen-actions.json")
    second=[r for r in history["samples"] if r["stage"]==2]
    latched=sum(r["completion"]=="obstructed"for r in second)
    blocked=sum("body_clearance" in str(r.get("issue")) and r["completion"]=="unreported" for r in second)
    window=result["authorization_window"]
    trials=result['development_log']
    passed=[]
    for name,label in (("unit-tests","候选模块"),("rc1-regression","RC1 回归"),("base-regression","原 Harness 回归")):
        log=(root/(name+".log")).read_text()
        match=re.search(r"Ran (\d+) tests in ",log)
        require(match and log.strip().endswith("OK"),"unverified suite")
        passed.append(f"[{label} {match.group(1)} 项](checks/{name}.log)")
    zone=timezone(timedelta(hours=8))
    updated=datetime.now(zone)
    deadline=datetime.fromtimestamp(DEADLINE,zone)
    require(len(trials)==audit['closed']==audit["unique_archives"]==len(list((E/"archive").glob("h??.json"))),
            "refresh sealed index before rendering")
    releases=[read(p) for p in sorted((E/"releases").glob("*.json"))]
    old,new=paired["prior"],paired["bound"]
    whole=[r for r in trials if r["scope"]=="complete-oven"]
    require(len(whole)==result["whole_oven_attempts"]==time["full_attempts"],"partial oven index")
    approved=result["whole_oven_accepted"]
    timed=result["timed_oven"]
    complete=bool(approved and timed)
    lines=["# AgentHand V2 微波炉联调摘要","",
       f"截至台北时间 {updated:%Y-%m-%d %H:%M:%S}，本轮试验授权截止 {deadline:%Y-%m-%d %H:%M:%S}。仅统计已关闭并复核的归档。",
       "",
       f"**微波炉整程独立验收 {approved}/{len(whole)}，计时通过 {timed} 轮。** "+
       ("已达到后续实验的前置条件。" if complete else "未满足 12.22 任务的启动条件，没有导出成功视频或切换公共版本。"),
       "",
       f"本次 8 小时授权内运行 {window['total']} 轮，包括 {window['right_lift']} 轮提杯阶段试验和 {window['whole']} 轮微波炉整程目标试验。累计 {len(trials)} 轮，包含前一授权内的 {', '.join(window['prior'])}。试次使用相同登记初态 17203，比较不同开发版本，不能据此推算对新场景的成功率。",
       "",
       f"整程中共 {coverage['previews']} 次带候选抓杯预演，{coverage['view_blocked']} 次未满足整段可见性，其中 {coverage['only_view']} 次仅剩这一项。下表中闭指统计仅限直达请求，不含由工具进一步展开的接近请求。",
       "",
       "| 要核对的结果 | 证据 |",
       "|---|---|",
       f"| 修复前的采样变化 | {old['n']} 对中有 {old['n']-old['same_sample_counts']} 对采样数变化。h61 执行前复核拒绝，未下发这一动作。 |",
       f"| 修复后的复核 | {new['n']} 对中，{new['matched_time_law']} 对时间序列与手指指令一致，{new['accepted']} 对放行，{new['execution_completed']} 对随后执行完成。包括空手调位。 |",
       f"| 规划空间误差 | {sample['reconstructed']}/{sample['attempted']} 组在两端分别重现原始双腕轨迹摘要。逐点最大位置差 {sample['max_mm']:.5f} 毫米，角度差 {sample['max_deg']:.6f} 度。复核仍用当时的测量重新求解。 |",
       f"| 闭指路径 | 在 {optical['direct']} 条带右手候选的直达预演中，{optical['closure_covered']} 条闭指段可见，{optical['closure_covered_without_hits']} 条该段同时没有环境冲突。仅剩接近段视野问题 {optical['only_prior_visibility']} 条。 |",
       f"| 仿真执行与任务门槛 | 提交直达闭指请求 {optical['submitted']} 次，确认抓杯 {len(result['grasp_completed'])} 轮，独立提杯持稳阶段通过 {len(result['lift_stage_approved'])} 轮。 |",
       f"| 时间 | 首次抓杯预演返回时，有 {time['already_over']}/{time['reached']} 轮已超过完整示范的 {time['demo_s']:.3f} 秒。最短累计服务耗时下界为 {time['min_s']:.2f} 秒。原计时账本没有重置。 |",
       "",
       "## 失败集中在哪里","",
       "1. **整段视野。** 右手起点即使完整入镜，也可能有射线无法确认归属。[h91 的单帧核对](checks/h91-a-bound.json)显示 53 条这样的射线。投影重叠无法直接推断物理接触，未据此放开抓取。原规则仍要求含抓取候选的整条路径可见。单独空手内收的结论没有用于放行抓取。",
       "2. **执行与停稳。** "+ "，".join(f"第 {s['step']} 次空手调位完成 {s['completed']}/{s['actions']} 次" for s in history['steps'])+
       f"。其中第二次调位有 {blocked} 次在提交前复核拒绝，{latched} 次在执行中受到保护中止。[h94 终端数据](checks/empty-wrist-feedback.json)显示右腕调位完成时误差 4.36°，停稳后达到 8.33°，超过原 8° 门槛。执行完成仍须检查停稳结果。",
       "3. **闭指与提杯。** [短入口对照](checks/h76-b-compact.json)中，保持同一候选、闭指形状和腕部偏移，只改预抓入口，4/18 条闭指段光学覆盖完整。[另一个抓姿](checks/h79-b-compact.json)的 18 个入口均未形成可用建议。这些结果没有独立物理验收效力。",
       "",
       "## 最后一次修正的验证边界","",
       f"[空手预筛](checks/digit-comparison.json)在六份独立曝光上对比 {shape['comparisons']} 个候选。保留实测开掌起点，后续使用指令开度，判断与重算的完整预演相符的数量从 {shape['previous']['matches']} 提高至 {shape['commanded']['matches']}。仍漏选 {shape['commanded']['omitted']} 条，未出现预筛可行而完整重算拒绝的情况。该结果只描述本次离线样本，不能替代执行检查。",
       "",
       f"每条空手路径的平均几何预筛耗时从 {shape['previous']['mean_estimate_ms']:.2f} 毫秒变为 {shape['commanded']['mean_estimate_ms']:.2f} 毫秒。仅计单条路径的深度筛选，不包括公共准备、感知和物理执行。两种算法在同一进程中依次运行，没有控制缓存和调度差异。修正仅作为独立仿真模块保留，没有重新派发或发布。",
       "",
       "## 继续联调时优先复核的事项","",
       "先对照 [h85 独立审计](experiments/r3-m8685-17203/offline-audit.json) 和[首段遮挡射线](checks/h85-b-bound.json)，检验在原单帧规则下能否找到可证明可见的手部起点。再单独核对第二次空手调位能否跟踪并停稳。实测腕部未到位前，不宜继续扩大同一帧的末端指腹搜索。仍需整程独立通过才能进入 12.22。",
       "",
       "## 最近的整程试次","",
       "| 试次 | 测试的变更 | 账本耗时 | 终止原因或结果 |",
       "|---|---|---:|---|"]
    for r in whole[-8:]:
        tag=r["slot"]
        cause=r["outcome"].get("reason")
        reason=TERMS.get(cause,cause or r["outcome"].get("status"))
        lines.append(f"| [{tag}](experiments/{r['run']}/offline-audit.json) | {TAGS.get(tag,'手部候选')} | {r['full_s']:.2f} 秒 | {reason} |")
    lines+=["","## 保留的边界和复核入口","",
       "- 本地测试全部通过，分别为"+"、".join(passed)+"。这些测试独立于仿真任务验收。",
       f"- 仿真使用 A4 的空闲 GPU 7。{len(releases)} 次核对 DEX-AGENT，最新核对包为 `{releases[-1]['latest_package']}`。本分支未进行真机控制，也未通过模型 API 派发动作。",
       f"- 原 Metatron S0 独占 29 轴，保留 37 输入、原生增益与保护。{audit['history_equal']}/{audit['closed']} 轮提交历史核对通过。仅用同帧 RGB-D 登记物体和支撑面，没有手指压力输入。手腕反馈使用当前编码器读数。独立验收数据不用于规划。",
       f"- 本次授权内核验 {window['members']:,} 个归档成员，回收 {window['cleanup_bytes']/1e9:.3f} GB。累计 A4 完整归档已核验 {result['verified_members']:,} 个成员，清理本分支已关闭试次的可再生缓存及已核验重复帧 {result['removed_bytes']/1e9:.3f} GB。每轮保留原始证据索引。",
       "- [交互面板](index.html)可筛选仅被接近视野挡住的请求。[完整试验记录](STATUS.zh-CN.md)列出逐轮变更和原始回执。[开发说明](../../../development/RSI-3.0-OneCode-20261227/hand_consistency/README.zh-CN.md)说明如何核对独立候选。",
       "- [预演配对](checks/paired-kinematics.json) · [轨迹摘要复算](checks/reference-comparison.json) · [执行阶段](checks/unladen-actions.json) · [闭指区间](checks/terminal-coverage.json) · [时间下界](checks/timing-floor.json) · [归档与源码](checks/closed-integrity.json)",""]
    replace(E/"RESULT.zh-CN.md","\n".join(lines))
    return dict(whole=len(whole),approved=approved,timed=timed)


if __name__=="__main__":print(build())
