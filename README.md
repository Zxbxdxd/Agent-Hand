# Agent-Hand

面向 Revo2 灵巧手与 G1 双手仿真的 AgentHand 源码快照。手部核心取自 RSI MAIN 公共库 b3 的默认视觉部署。Agent 选择手侧、接触意图和候选，求解器生成手指姿态并检查几何约束。运动执行需要宿主单独授权。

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

示例 XML 可独立加载。仿真脱扣还需在每次物理步前调用 [CapMechanics.before_step](examples/cola_cap/bottle_runtime.py)。完整任务依赖 RSI 宿主、机器人模型、手部资产与视觉服务。仓库未附带运行环境、模型权重、私有现场绑定或实验数据。[集成测试](integration_tests)需要原工作区的历史夹具和宿主依赖，未计入离线单元测试。此快照仅用于仿真研发。
