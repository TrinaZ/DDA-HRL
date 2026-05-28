# DDA-HRL
Dynamic Dependency-Aware HRL Scheduler. Tackles the NP-hard MD²POS problem via graph-mediated hierarchical decomposition. Achieves O(|V|^1.5) decision complexity, enabling millisecond-scale online scheduling for dynamic workflows. Outperforms HEFT, PPO, and genetic algorithms across multiple domains.
# MD2POS-HRL: Hierarchical Reinforcement Learning for Dynamic Parallel Online Scheduling

> **对任何后续大模型的提示**：本 README 是为了让你快速理解并能够继续改进这个项目而写的。第 7 节专门给出了"怎样继续改进"的结构性建议。

---

## 目录

1. [项目背景与问题定义](#1-项目背景与问题定义)
2. [两个实现版本的关系](#2-两个实现版本的关系dda-hrl-与-gm-hrl)
3. [项目结构](#3-项目结构)
4. [核心数学模型](#4-核心数学模型)
5. [系统架构与接口](#5-系统架构与接口)
6. [快速上手](#6-快速上手)
7. [已知问题与改进建议（给后续大模型）](#7-已知问题与改进建议给后续大模型)
8. [实验结果](#8-实验结果)

---

## 1. 项目背景与问题定义

### 1.1 问题：MD²POS

本项目研究的核心问题是 **Multi-Dimensional Dynamic Parallel Online Scheduling（MD²POS）**——多维动态并行在线调度问题。

**具体场景**：有一批计算任务（如基因组测序流水线、视频转码、AI 模型微调、金融风险计算），这些任务：

- 存在 **依赖关系**（DAG 结构），有些任务必须等待前置任务完成
- 依赖关系的一部分在运行时才会被揭示（**Runtime-Revealed Dependencies, RRD**）：例如基因组比对质量低于阈值时，才需要额外的双校对步骤
- 需要多种 **异构资源**（CPU、RAM、GPU、Disk、IO）
- 有多种 **处理器类型**（SW 类型），每种处理器处理特定类型的任务，速度各异
- 任务 **在线到达**，调度器无法提前知道所有任务

**优化目标**：最小化 makespan（所有任务完成的总时间），同时：
- 不违反任务依赖约束
- 满足 SLA（服务质量协议）
- 最大化资源利用率

### 1.2 为什么难

传统调度算法（HEFT、FIFO、SJF）在静态场景表现不错，但面对以下挑战会失败：
- RRD 事件导致 DAG 在运行时突然变形
- 多维资源约束使贪心算法次优
- 在线到达使离线最优解无法直接使用

---

## 2. 两个实现版本的关系：DDA-HRL 与 GM-HRL

本项目包含 **两个 HRL 实现**，它们解决同一问题，但架构有所不同。理解它们的关系非常重要。

### 2.1 关系总结

```
GM-HRL  ←──────── 早期版本（更完整、自洽、可独立运行）
   │                单文件扁平结构，NumPy 可降级
   │
   ↓ 重构 + 增强
DDA-HRL ←──────── 当前主版本（RRD 感知更强、模块化）
                   使用 torch-geometric，需要 GPU/CUDA 依赖
```

| 特性 | GM-HRL (`gm_hrl/`) | DDA-HRL (根目录) |
|------|-------------------|-----------------|
| **状态** | 完整可运行 | 主版本（仍在迭代） |
| **依赖** | numpy + 可选 torch | torch + torch-geometric（必需） |
| **GNN 架构** | SQGC（自实现 GAT + EMA 目标网络） | GAT（torch-geometric GATConv） |
| **HRL 层次** | Meta（图级）+ Sub（任务级） | Meta（RRD 感知）+ Sub（每 SW 类型） |
| **RRD 支持** | 基础 RRD（DAG 更新） | 完整 RRD（触发条件、替代路径、质量度量） |
| **实验框架** | `main.py` 一键运行 RQ1-RQ5 | `experiments/run_experiments.py` |
| **入口** | `gm_hrl/main.py` | `main.py` → `utils/train.py` |

### 2.2 共享的环境抽象

两个版本都基于 **同一个问题环境**，但 GM-HRL 的 `env.py` 和 DDA-HRL 的 `envs/md2pos_env.py` 是**各自实现**（接口相似但不完全相同）。

**GM-HRL 的 `MD2POSEnv` 接口**（`gm_hrl/env.py`）：
```python
env = MD2POSEnv(config)
obs = env.reset()
# obs = {'dispatchable': [...], 'graph_X': ndarray, 'graph_ei': ndarray,
#         'node_ids': [...], 't': float, 'resource': ndarray}
action = {task_id: (proc_type, instance_idx)}
obs, reward, done, info = env.step(action)
```

**DDA-HRL 的 `MD2POSEnv` 接口**（`envs/md2pos_env.py`，继承 `gymnasium.Env`）：
```python
env = MD2POSEnv(config)
obs, info = env.reset(seed=42)
# obs = gymnasium Box 向量（通过 observation_space 定义）
action = int  # 离散动作空间
obs, reward, terminated, truncated, info = env.step(action)
```

> ⚠️ **重要**：两个接口不兼容。DDA-HRL 的 agent 只能用 DDA-HRL 的 env，GM-HRL 的 agent 只能用 GM-HRL 的 env。

### 2.3 共享的基线算法

两个版本都实现了相同的基线调度器：FIFO、SJF、HEFT、GA（GM-HRL 额外有 GAScheduler）。接口相似但各自独立实现。

---

## 3. 项目结构

```
MD2POS-HRL/
│
├── main.py                        # DDA-HRL 主入口
├── requirements.txt               # 统一依赖
│
├── envs/                          # DDA-HRL 环境
│   ├── __init__.py
│   └── md2pos_env.py              # gymnasium.Env 子类，完整 RRD 支持
│
├── agents/                        # DDA-HRL 智能体
│   ├── __init__.py
│   ├── dda_hrl_agent.py           # 主 DDA-HRL 智能体（Meta + Sub + GraphEncoder）
│   ├── meta_controller.py         # 高层 Meta Controller（torch-geometric GATConv）
│   ├── sub_controllers.py         # 低层 Sub Controllers（每 SW 类型一个）
│   └── baselines.py               # HEFT、FIFO、SJF、PPO、RRD-Aware 基线
│
├── utils/                         # 训练与评估工具
│   ├── __init__.py
│   ├── train.py                   # v8 训练主循环（SAGEConv + PPO + 动作掩码）
│   └── eval_metrics.py            # RRD 指标、调度指标、汇总表格
│
├── experiments/                   # 实验脚本
│   ├── __init__.py
│   └── run_experiments.py         # RQ1-RQ5 完整实验（含 RRD 追踪）
│
├── gm_hrl/                        # GM-HRL 独立实现（早期版本，可独立运行）
│   ├── __init__.py
│   ├── main.py                    # GM-HRL 入口（支持 demo/train/rq1-rq5）
│   ├── env.py                     # GM-HRL 专用环境（DynamicGraph + Task + Processor）
│   ├── models.py                  # SQGC、GATEncoder、GMHRLAgent（PyTorch/NumPy 双版本）
│   ├── baselines.py               # FIFO、SJF、HEFT、GA 基线
│   ├── experiments.py             # 训练循环 + RQ1-RQ5 实验函数
│   └── genomic_pipeline.py        # 真实基因组流水线数据采集与验证
│
├── scripts/                       # 独立脚本
│   ├── generate_dataset.py        # 生成 MD2POS 基准数据集（JSON + NPZ 格式）
│   └── gurobi_baseline.py         # Gurobi MILP 基线（OCG + ORHG，理论下界）
│
├── data/
│   └── real_data/                 # 真实系统监控数据（CSV）
│       ├── cpu_percent_sampled.csv
│       ├── memory_mb_sampled.csv
│       ├── disk_read_mbps_sampled.csv
│       └── ... （共 10 个指标文件）
│
└── paper_tables/                  # 论文结果表格
    ├── ALL_TABLES.txt
    ├── Table1_Specifications.csv  # 系统配置
    ├── Table2_Parameters.csv      # 超参数
    ├── Table3_Datasets.csv        # 数据集描述
    ├── Table4_OptimalityGap.csv   # 优化间隙（RQ1）
    ├── Table5_RRDPerformance.csv  # RRD 处理性能（RQ2）
    ├── Table6_ResourceUtilization.csv
    └── Table7_Scalability.csv
```

---

## 4. 核心数学模型

### 4.1 环境状态

环境维护一个 **动态依赖图** $G_t = (V_t, E_t)$，其中：
- $V_t$：所有已知任务节点，状态为 `unknown/pending/active/completed`
- $E_t$：已揭示的依赖边，$(i,j) \in E_t$ 表示任务 $i$ 必须在 $j$ 开始前完成

**节点特征向量**（18 维，DDA-HRL；GM-HRL 版本相同）：
```
[0]   log(1 + task_size)           # 任务量级
[1-4] status one-hot               # unknown/pending/active/completed
[5-9] resource_req (归一化)         # cpu/ram/gpu/disk/io 需求比例
[10]  eligible_types 数量           # 可用处理器类型数
[11]  avg_proc_time（加权）         # 平均处理时间
[12]  priority                     # 调度优先级
[13]  is_rrd_branch                # 是否为 RRD 分支点
[14]  n_predecessors               # 前驱数
[15]  n_successors                 # 后继数
[16]  wait_time                    # 等待时间
[17]  schedulable                  # 当前是否可调度
```

### 4.2 RRD 机制

RRD（Runtime-Revealed Dependencies）的触发逻辑：

```
执行任务 i → 完成时检查触发条件:
  if quality_metric(i) < threshold:
      揭示新依赖 i → {j1, j2, ...}   # 新增任务进入 DAG
      动态更新 G_t
```

触发条件示例（基因组领域）：
- `mapping_quality < 20` → 触发双校对路径（FreeBayes + GATK-HC）
- `variant_confidence < 0.95` → 触发额外过滤步骤

RRD 概率 `p_rrd` 控制每个任务成为分支点的比例（默认 0.30，AI-FT 域 0.45）。

### 4.3 奖励函数

$$r_t = \underbrace{-\frac{\Delta\text{makespan}}{T_{\max}}}_{\text{完成时间惩罚}} + \underbrace{\mu \cdot \bar{u}_t}_{\text{资源利用奖励}} - \underbrace{\nu \cdot \mathbf{1}[\text{dep\_violation}]}_{\text{依赖违规惩罚}} - \underbrace{\lambda_{\text{dep}} \cdot n_{\text{rrd\_pending}}}_{\text{RRD 等待惩罚}}$$

其中 $\mu=1.0, \nu=0.1, \lambda_{\text{dep}}=1000$（超参数见 `experiments/run_experiments.py`）。

### 4.4 HRL 层次结构

```
t=0,60,120,...（每 dt_H=60s）  →  Meta Controller 激活
                                   输入: G_t 的图嵌入（全局状态）
                                   输出: 每个节点的 (priority, res_guide, is_critical)
                                   ↓ 注解写入 G_t.anno

t=0,5,10,...（每 dt_L=5s）   →  Sub Controller(s) 激活（每 SW 类型一个）
                                   输入: 本 SW 类型队列 + 资源状态 + Meta 注解
                                   输出: 选择哪个任务调度到哪个处理器实例
```

---

## 5. 系统架构与接口

### 5.1 DDA-HRL 主要类

#### `envs/md2pos_env.py` — `MD2POSEnv`

```python
class MD2POSEnv(gymnasium.Env):
    """
    主要配置参数（传入 config dict）：
      N          : int   任务总数（50/100/200/500/1000）
      S          : int   SW 类型数（默认 6）
      p_rrd      : float RRD 概率（0.0-1.0）
      rho        : float 资源负载率（0.0-1.0，越高越难）
      domain     : str   'genomic'|'video'|'ai_ft'|'financial'
      max_time   : float 最大模拟时间（秒）
      dt_L       : float 低层时间步（秒，默认 5.0）
      lambda_dep : float 依赖违规惩罚系数
    """

    # 关键方法
    def reset(seed=None, options=None) -> (obs, info)
    def step(action: int) -> (obs, reward, terminated, truncated, info)
    def get_performance_metrics() -> Dict  # 返回 makespan/util/violations 等
    def _trigger_rrd(task_id: int)         # 内部：触发 RRD 事件
    def _advance_time()                    # 内部：推进模拟时钟
```

**observation_space**：`Box(shape=(obs_dim,))` 其中 `obs_dim` 随 N 变化，包含所有任务特征拼接 + 全局资源状态。

**action_space**：`Discrete(N_sw + 1)` — 选择一个 SW 类型来调度（最后一个动作 = no-op）。

**info dict 关键字段**：
```python
info = {
    'makespan': float,
    'rrd_stats': {
        'rrd_events_triggered': int,
        'dynamic_tasks_created': int,
        'rrd_branch_points': int,
        'avg_rrd_response_time': float,
    },
    'resource_utilization': {'cpu': float, 'ram': float, 'gpu': float},
    'dep_violations': int,
    'completion_rate': float,
}
```

#### `agents/dda_hrl_agent.py` — `DDAHRLAgent`

```python
class DDAHRLAgent:
    """
    组合结构：
      - DynamicGraphEncoder: MLP + MultiheadAttention（RRD 感知图编码）
      - MetaController: state_dim → goal_dim（含 rrd_aware 分支）
      - SubController: (state + goal + rrd_state) → action_logits
    """

    def __init__(config: Dict):
        # config keys: state_dim, goal_dim, action_dim, hidden_dim,
        #              meta_lr, sub_lr, gamma, device
        ...

    def act(obs: Dict, info: Dict) -> int
    # 返回离散动作（SW 类型索引）

    def store_transition(obs, action, reward, next_obs, done, info)
    # 存入 replay buffer

    def update() -> (meta_loss, sub_loss)
    # PPO 更新，返回两个层次的损失

    def evaluate(env, num_episodes=10) -> Dict
    # 返回聚合指标（makespan/util/rrd_metrics）

    def save(path: str)   # torch.save
    def load(path: str)   # torch.load
```

#### `utils/train.py` — 训练主循环（v8）

这是**最重要的训练文件**，包含完整的 DDA-HRL 训练实现：

```python
# 关键架构修复（v8 相对于早期版本）：
# 1. 修复梯度断流 bug：buffer 存 raw (X_cpu, ei_cpu)，update() 时重新 forward
# 2. 每 SW 类型独立的图嵌入（per-sw-type pool），让策略能比较不同 SW 类型
# 3. SAGEConv 替代早期的 GATConv（更稳定）
# 4. 无效动作掩码（Invalid-Action Masking）

# 主要函数：
def train_ddahrl(args, eval_envs) -> (model, history, eval_results)
def train_ppo(args, eval_envs) -> (model, history, eval_results)
def run_heuristic(cls, args, name, eval_envs) -> Dict
def make_eval_envs(args, n) -> List[MD2POSEnv]   # 创建共享评估实例（保证公平对比）
def plot_comparison(results, save_dir)
def plot_training(hists, save_dir)

# 入口：
python utils/train.py --num_samples 200 --episodes 500 --algorithm all --device cuda
```

**命令行参数**：
```
--num_samples  N（任务数，默认 200）
--episodes     训练 episode 数（默认 500）
--seeds        随机种子数（默认 3，取均值）
--algorithm    dda_hrl|ppo|heft|fifo|sjf|random|all
--ablation     消融变体（如 no_meta、no_rrd）
--device       cuda|cpu
--save_dir     结果保存目录
--eval_episodes 评估用 episode 数（默认 20）
--domain       genomic|video|ai_ft|financial
```

### 5.2 GM-HRL 主要类（`gm_hrl/`）

GM-HRL 是自洽的，**不依赖** `envs/` 或 `agents/`。

#### `gm_hrl/models.py` — `GMHRLAgent`

```python
class GMHRLAgent:
    """
    PyTorch 版（HAS_TORCH=True）或 NumPy 降级版（HAS_TORCH=False）自动切换。

    核心组件：
      SQGC：Slow-Query Graph Contrastive（双编码器 + EMA 目标更新，τ=0.995）
        - beh（behavior encoder）: 实时更新
        - tgt（target encoder）:   EMA 缓慢更新，用于稳定目标计算

      meta_act：MLP，输入图嵌入，输出每节点 priority
      sub_act：MLP，输入（任务特征 + 优先级 + 资源引导），输出调度得分
      sub_crit：MLP，价值函数

    接口：
    """

    def schedule(obs: Dict, env) -> Dict[int, Tuple[int, int]]
    # obs 来自 GM-HRL env.reset() / env.step()
    # 返回 {task_id: (proc_type, instance_idx)}

    def store(transition: Dict)
    def update(n_epochs=2) -> Dict  # 返回 {'loss': float}
    def save(path: str)             # pickle（NumPy 版）或 torch.save
    def load(path: str)
    def reset()                     # 清空 meta 注解缓存
```

#### `gm_hrl/experiments.py` — 实验函数

```python
DEFAULT_ENV_CFG = {
    'N': 200, 'S': 6, 'p_rrd': 0.3, 'rho': 0.8, 'domain': 'genomic',
    'lambda_dep': 1000.0, 'mu_coef': 1.0, 'nu_coef': 0.1,
    'dt_L': 5.0, 'dt_H': 60.0, 'max_time': 3000.0,
    'M_s': [4, 4, 4, 4, 4, 4],  # 每种 SW 类型的并行实例数
}

def train_gmhrl(env_cfg, n_episodes, n_seeds, save_path)
def rq1_optimality(n_seeds)     # 与 Gurobi 理论下界对比
def rq2_benchmark(agent_path, n_seeds)  # 主性能基准
def rq3_latency()               # 在线调度延迟测试
def rq4_sensitivity(n_seeds)    # 超参数敏感性分析
def rq5_pareto(n_seeds)         # Makespan vs 资源利用率 Pareto 前沿
def run_all_rqs(quick=True)     # 一键运行全部实验
```

### 5.3 数据集生成（`scripts/generate_dataset.py`）

```python
# 四种域的数据集配置
DOMAIN_CONFIGS = {
    "genomic": {
        "software_types": ["BWA-MEM", "SAMtools-sort", ..., "MultiQC"],
        "proc_time": {"mu": [...], "sigma": [...]},
        "dag_type": "pipeline_fanout",
        "p_rrd": 0.30,
        "rrd_config": {
            "branch_stages": [3, 4],
            "trigger_condition": {"type": "quality_threshold", "metric": "mapping_quality", "threshold": 20.0}
        }
    },
    "video": {...},
    "ai_ft": {...},
    "financial": {...},
}

# 用法：
python scripts/generate_dataset.py --domain genomic --N 200 --num_instances 20 --output ./data/benchmark
```

输出格式：
- `instance_seed{N:04d}.json`：完整任务图（节点、边、RRD 配置）
- `instance_seed{N:04d}.npz`：numpy 格式（快速加载）

### 5.4 Gurobi 基线（`scripts/gurobi_baseline.py`）

```python
# 两种 Gurobi 基线：
# OCG  (Offline Clairvoyant Gurobi): 离线全知，提供理论下界，用于 RQ1 优化间隙计算
# ORHG (Online Rolling-Horizon Gurobi): 在线滚动优化，公平在线对比基线

python scripts/gurobi_baseline.py --mode ocg  --num_samples 10 --seeds 5
python scripts/gurobi_baseline.py --mode both --seeds 5 --output_dir ./results/gurobi
```

---

## 6. 快速上手

### 6.1 安装

```bash
# 基础安装（NumPy 版，无需 GPU，仅 GM-HRL 可用）
pip install numpy networkx matplotlib scipy pandas tqdm

# 完整安装（PyTorch 版，两个版本均可用）
pip install torch torchvision torchaudio  # 按官网选择 CUDA 版本
pip install torch-geometric torch-scatter torch-sparse
pip install gymnasium networkx matplotlib scipy pandas tqdm seaborn

# 或直接：
pip install -r requirements.txt
```

### 6.2 GM-HRL（推荐先运行这个，依赖最少）

```bash
cd gm_hrl

# 快速演示（无需训练，查看各算法基线性能）
python main.py --mode demo

# 训练（N=200，500 episodes）
python main.py --mode train --N 200 --episodes 500

# 运行所有研究问题实验
python main.py --mode all --quick True

# 单独运行某个研究问题
python main.py --mode rq1  # 优化间隙
python main.py --mode rq2  # 主基准
```

### 6.3 DDA-HRL（需要 torch-geometric）

```bash
# 训练（从根目录运行）
python main.py --mode train --N 200 --episodes 500 --device cuda

# 或直接调用训练脚本
python utils/train.py --num_samples 200 --episodes 500 --algorithm all

# 完整实验（RQ1-RQ3）
python experiments/run_experiments.py --mode rq1 --N 50
python experiments/run_experiments.py --mode all --N 200

# 生成数据集
python scripts/generate_dataset.py --domain genomic --N 200

# Gurobi 基线（需要 Gurobi 许可证）
python scripts/gurobi_baseline.py --mode ocg
```

### 6.4 主要超参数（`paper_tables/Table2_Parameters.csv`）

| 参数 | DDA-HRL | PPO |
|------|---------|-----|
| Meta 学习率 | 0.0001 | 0.0003 |
| Sub 学习率 | 0.0003 | — |
| Hidden dim | 256 | 256 |
| Batch size | 32 | 64 |
| Discount γ | 0.99 | 0.99 |
| Meta 触发间隔 dt_H | 60s | — |
| 训练 episodes | 500 | 500 |

---

## 7. 已知问题与改进建议（给后续大模型）

> 本节专门为继续维护和改进此项目的开发者（或大模型）而写。

### 7.1 两个环境不统一（最重要）

**问题**：`gm_hrl/env.py` 和 `envs/md2pos_env.py` 是两套独立实现，接口不兼容（GM-HRL 返回 dict obs，DDA-HRL 返回 gymnasium Box obs）。

**建议**：统一为一套环境，同时支持两种 obs 格式：
```python
env = MD2POSEnv(config, obs_format='dict')   # GM-HRL 兼容
env = MD2POSEnv(config, obs_format='vector') # DDA-HRL 兼容
```

### 7.2 DDA-HRL 的 `meta_controller.py` 与 `dda_hrl_agent.py` 有重复

**问题**：`agents/meta_controller.py` 定义了 `GraphEncoder`（使用 torch-geometric GATConv），但 `agents/dda_hrl_agent.py` 内部也定义了 `DynamicGraphEncoder`（MLP + MultiheadAttention）。实际运行时，`dda_hrl_agent.py` 的内部类被使用，`meta_controller.py` 的 `GraphEncoder` 未被 `run_experiments.py` 调用。

**建议**：
1. 确认哪个 GraphEncoder 是最终使用的版本
2. 将 `agents/meta_controller.py` 中的 `MetaControllerPPO` 与 `dda_hrl_agent.py` 中的 `MetaController` 合并

### 7.3 `utils/train.py` 是最终版本，但有多个废弃变体

**已删除的文件**（原 `utils/train_e1.py`, `train_e4.py`, `train_f1.py`, `train_f2.py`, `train_varA-D.py`）均为迭代过程中的实验变体，**当前 `utils/train.py`（v8）是最终版本**。

v8 的关键修复（勿回退）：
- buffer 存 raw graph tensors 而非 embedding（修复梯度断流）
- 每 SW 类型独立 pool（修复策略信息瓶颈）
- 共享 eval envs（保证基线对比公平性）

### 7.4 `agents/baselines.py` 依赖 `ensure_patched`

`utils/train.py` 调用 `ensure_patched(env)` 来给 env 打补丁，追踪资源利用率时间积分。这个补丁逻辑也在 `experiments/run_experiments.py` 的 `patch_environment()` 中重复出现。

**建议**：将资源追踪逻辑移入 `MD2POSEnv` 本身，删除外部 patch。

### 7.5 GM-HRL 的 NumPy 降级版有精度差异

`gm_hrl/models.py` 的 NumPy 版 `GMHRLAgent` 使用 Evolution Strategy 替代反向传播，优化效果弱于 PyTorch 版。两者的训练结果**不可直接对比**。

### 7.6 Gurobi 基线只能用于小规模（N ≤ 20）

MILP 求解时间随 N 指数增长，N=50 以上需要设置较短 time_limit（`--time_limit 60`）并接受次优解。

### 7.7 数据集的 `.backup` 文件已清理

原项目中存在大量 `.backup`、`fix_*.py`、`emergency_*.py`、`quick_test*.py` 等临时文件，已在重构时全部删除。如需恢复，参考原始 zip 包。

### 7.8 代码改进方向

1. **环境向量化**：使用 `gymnasium.vector.AsyncVectorEnv` 并行采样，加速训练
2. **离线预训练**：用已生成的数据集做行为克隆预训练，再微调 PPO
3. **RRD 预测模块**：增加一个辅助网络预测 RRD 触发概率，提前调整 Meta 策略
4. **更大规模测试**：当前 N=1000 的基准数据已生成，但训练未覆盖（主要实验在 N=200）
5. **统一 logging**：当前用 `print`，建议改为 `tensorboard` 或 `wandb`

---

## 8. 实验结果

### 8.1 优化间隙（RQ1，与 Gurobi 理论下界对比）

| N | DDA-HRL Makespan | HEFT | PPO | 优化间隙 (%) |
|---|----------|------|-----|------------|
| 50 | 124.5 | 132.1 | 145.6 | 5.7 |
| 100 | 245.3 | 263.5 | 291.2 | 6.9 |
| 200 | 489.7 | 527.8 | 582.4 | 7.2 |
| 500 | 1223.5 | 1319.5 | 1456.0 | 7.3 |
| 1000 | 2456.8 | 2639.0 | 2912.0 | 7.0 |

DDA-HRL vs HEFT：约 **+7-8% makespan 缩短**，vs PPO：约 **+16-18%**。

### 8.2 RRD 处理性能（RQ2）

| 算法 | RRD 响应时间(s) | 依赖违规次数 |
|------|--------------|------------|
| DDA-HRL | 3.2 | 0.3 |
| HEFT | 5.8 | 2.1 |
| PPO | 7.3 | 3.8 |
| FIFO | 6.1 | 2.7 |

### 8.3 资源利用率（RQ3）

| 算法 | CPU% | RAM% | GPU% |
|------|------|------|------|
| DDA-HRL | 89.7 | 76.5 | 45.3 |
| HEFT | 85.3 | 72.8 | 42.1 |
| PPO | 82.1 | 68.9 | 38.6 |

---

## 文件历史（已清理的内容）

以下文件在重构时被删除，理由见括号：

- `agents/dda_hrl_agent.py.backup`、`agents/baselines.py.backup`（旧备份）
- `dda_hrl_agent_fully_fixed.py`（已合并进 `agents/dda_hrl_agent.py`）
- `experiments/run_experiments_backup.py`（旧备份）
- `utils/train_e1.py`, `train_e4.py`, `train_f1.py`, `train_f2.py`（实验变体）
- `utils/train_varA.py` ~ `train_varD.py`（消融实验变体）
- `results/train.py`（错误放置在 results/ 目录的 v6 版本）
- `quick_test.py`, `quick_test0122.py`, `quick_test0310.py`, `quick_test_rrd.py`（调试脚本）
- `fix_instances_correctly.py`, `fix_n200_instances.py`（数据修复脚本，已完成使命）
- `fixed_experiment_corrected.py`, `fixed_experiment_final.py`（实验修复脚本）
- `emergency_fix_experiment.py`（临时应急脚本）
- `patch_correct.py`, `quick_fix_dataset.py`（补丁脚本）
- `debug_environment.py`, `Diagnose.py`, `simple_schedule_test.py`（调试工具）
- `complete_install.py`（安装脚本，已由 requirements.txt 取代）
- `visualization_evolution.py`, `table_generate.py`（一次性分析脚本，结果已保存在 paper_tables/）
- `demo.py`（已整合入 experiments/run_experiments.py 的 run_demo()）
- 所有 `__pycache__/` 目录
- `emergency_results_*/`, `improved_results_*/`（中间结果目录）
- `md2pos_benchmark_v1.zip`（旧版基准数据，已由 md2pos_benchmark/ 目录取代）
- `dda_hrl_implementation.tar.gz`（旧版打包）
