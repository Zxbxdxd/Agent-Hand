"""Build a self-contained Chinese readback from the immutable numerical receipts."""
from html import escape
import re

from .results import D, read, readback
from .baseline import ROOT
from .package import NAME
from ..common import check


def tests(path):
    text=path.read_text()
    check(text.strip().endswith("OK"),"test_failure")
    return int(re.search(r"Ran (\d+) tests",text).group(1))


def report():
    r=readback()
    check(r==read(D/"results.json"),"refresh_results")
    verify=tests(D/"interface-tests.log")
    harness=tests(D/"harness-tests.log")
    edge,normal=r["terminal_challenge"],r["simulated_digit_obstruction"]
    timing=r["compute_only"]
    post=r["post_run"]
    m,n=post["source"],r["active_candidate"]["simulation"]
    cache=post["solve_pair"]
    check(not m["task_accepted"] and not n["task_accepted"],"unexpected_verdict")
    bars=""
    for k,v in sorted(timing.items(),key=lambda t:-t[1]["p95"]):
        scale=max(d["p95"] for d in timing.values())
        bars+=f"""<tr><td><code>{escape(k)}</code></td><td class="track"><div style="width:{100*v['p95']/scale:.2f}%">
        <i style="width:{100*v['p50']/v['p95']:.2f}%"></i></div></td><td>{v['p50']:.3f}</td><td>{v['p95']:.3f}</td></tr>"""
    motion=""
    for a in (m,n):
        motion+=f"""<tr><td>{a['run'][3:8]}</td><td>{a['calls']}</td><td>{a['approved']} / {a['previews']}</td>
        <td>{a['elapsed_s']:.2f} s</td><td>{a['simulated_s']:.2f} s</td>
        <td><code>{escape(a['outcome']['reason'])}</code></td></tr>"""
    comparison=""
    for name,row in (("常规挡块",normal),("末端轻触",edge)):
        s=row["counts"]
        dt=row["elapsed_ms"]
        comparison+=f"""<tr><td>{name}</td><td>{row['trials']}</td><td>{s['tp']} / {s['tp']+s['fn']}</td>
        <td>{s['fp']} / {s['tn']+s['fp']}</td><td>{s['fn']}</td><td>{dt['p50']:.3f} / {dt['p95']:.3f}</td></tr>"""
    code = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>AgentHand V2 · 开发验收</title>
<style>
*{box-sizing:border-box}body{margin:0;font:16px/1.7 system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;background:#f3f6f6;color:#122e39;font-variant-numeric:tabular-nums}
main{max-width:1090px;margin:auto;padding:36px 24px 60px}header{background:#102f3b;border-radius:19px;padding:34px 36px;color:#edf6f4}
header p{margin:8px 0 0;color:#c7dce2;max-width:790px}h1{font-size:clamp(26px,4.3vw,46px);line-height:1.23;margin:24px 0 16px;letter-spacing:-1.1px}
h2{font-size:23px;line-height:1.45;margin:0 0 16px}h3{font-size:18px;margin:22px 0 8px}p{margin:12px 0}
.tag{font:600 13px/1.4 ui-monospace,monospace;letter-spacing:1px;color:#a7e4da}
.pill{float:right;font-size:13px;background:#ffe6cf;color:#803a13;border-radius:20px;padding:4px 13px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:16px 0}
article,section{border:1px solid #dae4e5;background:white;border-radius:16px;padding:25px 28px}
article{padding:22px 24px}article b{display:block;font-size:32px;line-height:1.4;color:#006d65;margin:5px 0}
section{margin:16px 0}small,.muted{color:#486372;font-size:14px}section>small{display:block;margin-top:12px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:15px;text-align:left;white-space:nowrap}
td,th{padding:10px 9px;border-bottom:1px solid #e6edec}th{font-size:13px;color:#47616a;background:#f5f8f8}code{font:14px ui-monospace,"DejaVu Sans Mono",monospace}
.track{width:47%}.track div{display:block;height:11px;background:#a6dcd6;border-radius:2px}.track i{display:block;height:11px;background:#087b71;border-radius:2px}
nav{display:flex;flex-wrap:wrap;gap:18px;margin:24px 0 18px;line-height:1.5}a{color:#05695e;text-decoration:underline;text-underline-offset:3px}
details{margin-top:14px;padding:11px 16px;background:#f1f7f7;border-radius:9px}summary{cursor:pointer;color:#175460;font-weight:600}
.warn{border-left:4px solid #bd5b18;background:#fff6ed;padding:12px 16px;margin-top:16px;color:#753811}
.num{color:#06756b;font-size:14px;margin-right:10px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.8 ui-monospace,monospace;margin:12px 0 0}
@media(max-width:720px){main{padding:14px}header,article,section{padding:18px}.grid{grid-template-columns:1fr;gap:8px}article b{font-size:26px}.pill{float:none;display:inline-block;margin-bottom:12px}.tag{display:block}h1{margin-top:12px}nav{gap:12px}}
@media print{main{padding:0}body{background:white;font-size:12px}nav{display:none}section,header,.grid{break-inside:avoid}*{print-color-adjust:exact}table{font-size:12px}}
</style><main>"""
    code+=f"""
<header><span class="pill">仿真候选 · 未上机</span><span class="tag">RSI 3.0 / ONECODE / RC1</span>
<h1>AgentHand V2 开发验收</h1><p>8 个计算接口可独立接入。两轮整机开发仿真均未提起杯子。第二轮空手对齐通过预演，随后在执行前被原净空保护拒绝。旧 B74 和真机控制保持原绑定。</p></header>
<div class="grid">
<article>受阻检出 · 末端轻触<b>{edge['counts']['tp']} / 24</b><small>漏判 2 次，均为小指</small></article>
<article>同帧批量计算节省<b>{cache["reduction"]:.1%}</b><small>同 9 个请求，候选 ID 和路径一致</small></article>
<article>抓持证据判断中位耗时<b>{timing["inspect_grip"]["p50"]:.2f} ms</b><small>合成请求，未计感知和控制</small></article></div>
<nav><a href="#run">整机仿真</a><a href="#grip">无压力受阻</a><a href="#geometry">路径筛选</a><a href="#speed">服务耗时</a><a href="#check">复核入口</a></nav>
<section id="run"><h2><span class="num">01</span>从局部抓姿到实际执行</h2>
<div class="scroll"><table><thead><tr><th>开发轮次</th><th>调用数</th><th>预演可行 / 总数</th><th>墙钟</th><th>仿真</th><th>停止原因</th></tr></thead><tbody>{motion}</tbody></table></div>
<p>两轮均从初态 17203 开始，保持相同的控制图、模型、预算和独立判据。m8202 只挂载回执诊断，29 个局部抓姿均需要调整肩位。m8203 只更换空手腕姿提案，保留原抓姿求解器。</p>
<div class="warn">两轮均无接触计划派发。实际提杯、任务验收和演示时限均未通过。提前停下的轮次不能计作提速。</div>
<details><summary>展开第 14、15 次调用的差异</summary><p>新预演返回可行，随后同一段在提交前收到 <code>body_clearance</code>。请求动作未造成物理状态变化，仿真在等待计算期间继续走时。没有重发。</p>
<p>两次读回相隔约 0.66 s，右掌位移约 0.0063 mm。以实测手位和原左手目标分别离线复算，均未重现拒绝，具体碰撞部位保持未知。</p></details></section>
<section id="grip"><h2><span class="num">02</span>原 Revo2 控制器 · 独立手部动力学</h2>
<div class="scroll"><table><thead><tr><th>固定手腕工况</th><th>验证次数</th><th>检出 / 实际接触指位</th><th>误报 / 无接触指位</th><th>漏判</th><th>P50 / P95 ms</th></tr></thead><tbody>{comparison}</tbody></table></div>
<p>100 ms 指令和编码器窗口。接触记录单独用于事后核对。轻触实验沿用常规工况的标定，完整保存 36 个测量窗，两次漏判的残差约 0.00056 rad。</p>
<small>每个工况检查 5 个指位。同一手上的手指相关。计算时间不包含积累窗口的时间。受阻检出率不等于抓持成功率。</small></section>
<section id="geometry"><h2><span class="num">03</span>同一张 RGB-D 下的筛选结果</h2>
<p>m8202 最后一帧。新求解器把腕部伸展加入候选生成，不改变既有接触与关节限位。重算没有增加曝光。</p>
<div class="scroll"><table><thead><tr><th>检查</th><th>结果</th><th>含义</th></tr></thead><tbody>
<tr><td>原内核与新朝向</td><td>0 / 37</td><td>无候选满足腕部几何条件</td></tr>
<tr><td>加入腕臂伸展残差</td><td>15 / 15</td><td>15 个 ID 对应 3 条不同轨迹</td></tr>
<tr><td>机器人几何，左手原位</td><td>0 / 3</td><td>左肩或躯干净空不足</td></tr>
<tr><td>机器人几何，左手让位</td><td>9 / 9</td><td>同 3 条轨迹，3 种让位幅度</td></tr>
<tr><td>加入原始深度与视野</td><td>0 / 6</td><td>原位和 30 mm 让位均未通过直接接触预演</td></tr></tbody></table></div>
<details><summary>为何身体几何通过，接触路线仍被拒绝？</summary><p>右手手基在动作开始前已存在无法识别的前景遮挡。直接接近时还出现提前碰杯或肘部与深度障碍冲突。未把未知像素补成可通行空间。</p></details></section>
<section id="speed"><h2><span class="num">04</span>A4 单线程计算耗时</h2>
<div class="scroll"><table><thead><tr><th>接口</th><th>深色 P50 · 浅色 P95</th><th>P50 ms</th><th>P95 ms</th></tr></thead><tbody>{bars}</tbody></table></div>
<small>每接口 96 次固定样本。感知、原始求解和物理运动均单独记账。</small>
<p>同一批 108 个数值起点中可复用 {cache['reused']} 个。总墙钟从 {cache['regular_ms']/1000:.2f} s 降到 {cache['reused_ms']/1000:.2f} s，只复用等价问题的数值结果，不复用审批。</p></section>
<section id="check"><h2><span class="num">05</span>复核与使用范围</h2>
<p>V2 测试 {verify} 项、原 Harness 相关回归 {harness} 项通过。保留两组独立失败回执。现场设备标定、真实滑移检测准确率、手内重抓和完整任务物理验收仍未完成。</p>
<details open><summary>在 RSI_CODE_ws 根目录只读核对</summary><pre>python3 -B scripts/rsi_experiment.py hand v2 --check
python3 -B scripts/rsi_experiment.py hand v2 --test
python3 -B scripts/rsi_experiment.py hand v2 --results</pre></details></section>
<footer class="muted">AgentHand V2 · 2026-12-27 · 开发记录，不提供硬件控制或实验启动功能</footer></main></html>"""
    path=ROOT/"exports"/(NAME+".html")
    path.write_text(code)
    return path


if __name__=="__main__":
    print(report())
