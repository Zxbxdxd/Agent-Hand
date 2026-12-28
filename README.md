# Agent-Hand

面向 Revo2 灵巧手与 G1 双手仿真的 AgentHand 源码快照。手部核心取自 RSI MAIN 公共库 b3 的默认视觉部署。Agent 选择手侧、接触意图和候选，求解器生成手指姿态并检查几何约束。运动执行需要宿主单独授权。

## AgentHand V2 与微波炉联调

[联调摘要](data/validation/agenthand-rc2-20261228/RESULT.zh-CN.md) · [逐轮记录](data/validation/agenthand-rc2-20261228/STATUS.zh-CN.md) · [离线面板](data/validation/agenthand-rc2-20261228/index.html) · [原始审阅包](data/validation/agenthand-rc2-20261228/AgentHand-oven-review.tar.xz)

2026 年 12 月 28 日的开发快照保留了原 b3 入口。**68 轮微波炉整程目标仿真中，独立验收通过 0 轮。** 修复后 51 组预演与执行前复核的采样时序和手指指令一致，其中 38 组动作执行完成，包含空手调位。抓取路径的整段可见性和右腕实际跟踪仍待解决，未确认抓杯或提杯持稳。

| 目录 | 内容 |
| --- | --- |
| [AgentHand V2](development/RSI-3.0-OneCode-20261227/agent_hand_v2) | RC1 手部计算模块、接口契约、示例和测试 |
| [微波炉联调源码](development/RSI-3.0-OneCode-20261227/hand_consistency) | 预演与复核绑定、腕姿筛选、双手调位、候选程序和只读分析 |
| [开发说明](development/RSI-3.0-OneCode-20261227/hand_consistency/README.zh-CN.md) | 计算与执行边界、单帧核查、未派发的手指开度修正 |
| [试次索引](data/validation/agenthand-rc2-20261228/experiments) | 各轮独立审计、版本绑定及原始证据索引 |

克隆后用浏览器打开本地 `data/validation/agenthand-rc2-20261228/index.html` 即可筛选试次。原始审阅包与校验文件放在同一目录。试次编号包含仅装配或未派发的方案，执行数以已关闭的归档为准。

## 离线验证

在仓库根目录使用 Python 3.10。以下命令覆盖手部预演、双手平衡、持稳与放置检查，并验证瓶子资产可以加载。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c CORE.sha256
export PYTHONPATH=extensions:src:examples
python -B -m unittest discover -s tests
python -B -c 'from rsi_cola.public import api; print(list(api()))'
python -B -c 'import mujoco; print(mujoco.MjModel.from_xml_path("examples/cola_cap/bottle.xml").nbody)'
```

### V2 的独立检查

在仓库根目录使用上面的 Python 3.10 虚拟环境。以下检查使用本仓库的手部几何参数、合成夹具和已归档的模拟回执，不连接远端或控制机器人。

```bash
python -m pip install -r requirements-v2.txt
export PYTHONPATH=extensions:src:examples:development/RSI-3.0-OneCode-20261227
python -B -m unittest agent_hand_v2.tests.test_evidence agent_hand_v2.tests.test_planning agent_hand_v2.tests.test_proposals agent_hand_v2.tests.test_reach agent_hand_v2.tests.test_roles agent_hand_v2.tests.test_synthesis
python -B -m unittest discover -s development/RSI-3.0-OneCode-20261227/hand_consistency/tests
(cd data/validation/agenthand-rc2-20261228 && sha256sum -c AgentHand-oven-review.tar.xz.sha256)
```

本次仓库检查覆盖 44 项 V2 离线测试和 273 项联调测试。原始交接文档内的一些链接和命令面向完整 RSI 工作区。其余依赖 RPent、历史任务资产或宿主的集成测试需回到原工作区执行。这里的 `lab/trial.py` 只保留读取文件、计算摘要和断言所需的部分。审阅包没有派发权限。

## 代码入口

| 目录 | 用途 |
| --- | --- |
| [手部核心](extensions/rsi_agent_hand) | 单手求解、起点预检、指腹接触、双手并行候选和放置预演 |
| [整机规划](src/rsi_sim2real) | 联合运动学、站位比较、手臂净空与支撑检查 |
| [双手接口](src/rsi_cola/public.py) | 同帧双手候选、规划、预演和动作的公开契约 |
| [瓶子示例](examples/cola_cap) | 重新拧紧的 30 mm 瓶盖、被动螺纹及仿真宿主适配代码 |
| [编排示例](examples/planning) | 抓取和放置的 v2 阶段片段以及换抓辅助计算 |

手部核心的 82 个文件可通过 CORE.sha256 逐项校验。来源 worker 清单的 SHA-256 为 `43bea41c7e28fd897ea3077b57512c4f283e15ef593436ea61010e3575673c73`。

## 集成边界

使用同一帧视觉注册生成左右手候选。调用 `plan_bimanual` 时，`current` 表示当前站位，`alternative_stances` 是备选站位预测。移动后需要重新观测和生成候选。预演结果不授予运动权限。

示例 XML 可独立加载。仿真脱扣还需在每次物理步前调用 [CapMechanics.before_step](examples/cola_cap/bottle_runtime.py)。完整任务依赖 RSI 宿主、机器人模型、手部资产与视觉服务。仓库包含 V2 仿真审阅资料，未附带运行环境、模型权重、私有现场绑定或完整相机帧与运动轨迹。[集成测试](integration_tests)需要原工作区的历史夹具和宿主依赖，未计入离线单元测试。此快照仅用于仿真研发。
