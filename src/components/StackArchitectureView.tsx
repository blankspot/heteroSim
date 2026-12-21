import React, { useEffect, useState } from 'react';
import {
  ArrowDown,
  ArrowRight,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Cpu,
  GitBranch,
  Layers,
  Network,
  Play,
  Server,
  SlidersHorizontal,
  Terminal,
} from 'lucide-react';
import type { CatalogResponse, ImageCatalogSummary, SimulationRequest, SimulationRunPayload } from '../types';
import { formatOrchestratorCli } from '../utils/cliCodec';
import { useI18n, type Lang } from '../i18n/I18nContext';

export type ArchitectureLayerKey = 'l4' | 'l3' | 'l2' | 'l1' | 'io_cosim';

interface StackArchitectureViewProps {
  catalog: CatalogResponse;
  simConfig: SimulationRequest;
  latestRun: SimulationRunPayload | null;
  simLoading: boolean;
  onRunQuickSim: () => void;
  onNavigateTab: (
    tab: 'simulator' | 'results' | 'layers' | 'io_modeling' | 'compare' | 'alignment' | 'catalog',
    opts?: { standaloneLayer?: 'l1' | 'l2' | 'l3' | 'l4' }
  ) => void;
}

interface LayerSpec {
  id: ArchitectureLayerKey;
  index: string;
  tierTag: string;
  title: string;
  subtitle: string;
  modulePath: string;
  summary: string;
  inputs: string[];
  mechanisms: Array<{ name: string; detail: string }>;
  outputs: string[];
  fastMode: string;
  cycleMode: string;
  handoffLabel?: string;
  cliExamples: Array<{ label: string; cmd: string }>;
  primaryActionLabel: string;
  secondaryActionLabel: string;
}

function getStackLayers(lang: Lang): LayerSpec[] {
  if (lang === 'zh') {
    return [
      {
        id: 'l4',
        index: '01',
        tierTag: '第 4 层 · 业务与在线推理服务',
        title: '推理服务调度与请求排队引擎',
        subtitle: '业务流量、Prefill/Decode 批处理、KV 块池与 SLO 评估',
        modulePath: 'modules/serving/',
        summary:
          '从用户请求流量到底层单步 GPU 批调度，完整刻画真实在线推理服务行为。直接输出业务核心 KPI：TTFT P50/P99、ITL、单用户交互速率 (Interactivity, tok/s/user)、单卡吞吐、抢占次数及满足 SLO 的 Goodput。',
        inputs: [
          '业务流量画像：ISL/OSL 负载桶、闭环并发或开环 QPS、前缀缓存命中率 (Prefix Cache Hit Rate)',
          '部署与调度策略：同机混部 (Colocated) 或 Prefill/Decode 分离 (PD Disaggregated)、MTP 投机解码步数',
          '来自 L3 的 FrameworkBundle（HBM/KV 容量与算子图）+ 来自 L2 的 OperatorOracle 单步算子耗时',
        ],
        mechanisms: [
          {
            name: 'Continuous Batching 与分块 Prefill 调度',
            detail: '决定每一步的批次组成（Prefill 分块、Decode token 或混合步），并受 max_running_requests 约束。',
          },
          {
            name: 'KV Block 显存池与抢占重算',
            detail: '实时跟踪 HBM 中 KV Block 占用、前缀复用以及高负载水位触发的抢占/重算开销。',
          },
          {
            name: 'PD 分离传输与 Host 启动开销',
            detail: '建模 Prefill 到 Decode 实例间的逐层流水或整块 RDMA KV 传输，以及 HIP-Graph 捕获率与 CPU Host 发射延迟。',
          },
        ],
        outputs: [
          'ServingMetricsReport (JSON)：TTFT/ITL 分位数、交互速率、单卡吞吐、通信占比、KV 占比、抢占次数',
          'SLO 达标 Goodput 边界，并支持与公开 InferenceX 实测基线自动叠加对比',
        ],
        fastMode:
          'SteadyStateServingModel：亚秒级稳态解析求解器，适合大范围多并发、多负载桶快速扫描。',
        cycleMode:
          'SingleNodeServingDES：事件驱动离散事件仿真器 (DES)，逐请求步进到达排队、KV 分配与每迭代批处理过程。',
        handoffLabel: '按步调用 L2 OperatorOracle 查询算子耗时 · 消费 L3 FrameworkBundle',
        cliExamples: [
          {
            label: '独立运行 L4 DES 推理服务并发扫描',
            cmd: 'python3 -m modules.serving.cli --profile inferencex_dsr1_mi300x_sglang_v0519 --mode cycle --concurrencies 9,17,28',
          },
          {
            label: '端到端 4 层联动仿真编排器',
            cmd: 'python3 -m orchestrator run --profile inferencex_dsr1_mi300x_sglang_v0519 --serving-mode cycle --kernel-mode fast',
          },
        ],
        primaryActionLabel: '前往端到端仿真器配置',
        secondaryActionLabel: '打开 L4 服务层沙箱',
      },
      {
        id: 'l3',
        index: '02',
        tierTag: '第 3 层 · 推理框架与计算图',
        title: '框架计算图、HBM 显存预算与启动命令解析',
        subtitle: 'SGLang / vLLM AST 解析、Docker 镜像算子目录与算子 DAG',
        modulePath: 'modules/framework_graph/',
        summary:
          '将推理框架（SGLang 或 vLLM）、模型结构（Dense / MoE / MLA / MTP）与并行切分策略（TP/EP/DP）编译为精确的逐层算子执行 DAG、HBM 显存预算与分段 HIP-Graph 捕获计划。',
        inputs: [
          '公开基准配置、自定义框架覆盖参数、真实启动命令 (--launch-cmd) 或离线提取的 Docker 镜像算子目录',
          '模型结构参数（隐藏维度、MoE 专家数、MLA 潜变量维度、FP8/INT4/BF16 权重精度与 KV 精度）',
          '硬件显存与集群拓扑规格（单卡 HBM 容量、卡数、TP/EP/DP 并行度）',
        ],
        mechanisms: [
          {
            name: 'AST / 启动参数与容器镜像提取',
            detail: '解析 SGLang/vLLM 启动标志、ATOM/TileLang 算子派发策略，以及通过 hsim_image_ingest.py 提取的真实镜像算子清单。',
          },
          {
            name: 'HBM 显存与 KV 容量求解器',
            detail: '将单卡 HBM 精确划分为模型权重、激活与工作区、HIP-Graph 预留空间及可用 KV Cache Block 数量。',
          },
          {
            name: '执行 DAG 与分段 HIP-Graph 规划',
            detail: '综合生成 Prefill/Decode 算子有向无环图、MoE Dispatch/Combine 边界，以及图捕获区与 Eager 执行区切分。',
          },
        ],
        outputs: [
          'FrameworkBundle (JSON)：标准化模型规格、并行拓扑、HBM 显存预算、算子图与后端路由元数据',
          '可视化 PyTorch/算子执行 DAG 与分段 HIP-Graph 结构明细',
        ],
        fastMode:
          '基于已校准 Profile 与 HuggingFace 配置规则综合推导，毫秒级输出完整 FrameworkBundle 与显存预算。',
        cycleMode:
          '严格解析启动 CLI/AST、可选挂载容器 Rootfs / Docker 探测，以及接入 PyTorch Dry-Run 实测张量形状轨迹。',
        handoffLabel: '向下传递 FrameworkBundle (JSON) 给 L2 算子层与 L4 服务层',
        cliExamples: [
          {
            label: '独立提取 L3 FrameworkBundle',
            cmd: 'python3 -m modules.framework_graph.cli --profile inferencex_dsr1_mi300x_sglang_v0519 --mode fast',
          },
          {
            label: '离线提取 Docker 镜像算子目录（纯 CPU 可运行）',
            cmd: 'python3 tools/hsim_image_ingest.py image-ingest --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 --arch gfx942 --out catalog.tar.gz',
          },
        ],
        primaryActionLabel: '浏览基准配置与镜像目录',
        secondaryActionLabel: '打开 L3 框架层沙箱',
      },
      {
        id: 'l2',
        index: '03',
        tierTag: '第 2 层 · 算子 ISA 与通信 IR',
        title: '算子代价预言机、.co 控制流图与 L2-IO 规划器',
        subtitle: 'AMDGPU .co 二进制反汇编、S3 通信 IR 与集合通信算法',
        modulePath: 'modules/kernel_isa/',
        summary:
          '连接高层张量算子与底层 GPU 机器码及片间网络流。对真实 AMDGPU .co / HSACO 二进制进行反汇编构建基本块控制流图 (CFG)，标注设备发起通信原语 (S3 Comm IR)，并规划 AllReduce / AllToAll / KV 传输分阶段通信调度。',
        inputs: [
          '逐算子张量形状（M, N, K、活跃 token 数、KV 长度）及算子后端（AITER / MORI / ATOM / TileLang / RCCL）',
          '真实预编译 AMDGPU .co / .hip_fatbin 二进制（gfx942 / gfx950）及 HSACO 元数据',
          'SystemTopology 互联拓扑与集合通信请求（AllReduce、AllToAll、PD KV 传输）',
        ],
        mechanisms: [
          {
            name: '二进制 .co 反汇编与 CFG 构建',
            detail: '解码 CDNA3/4 机器指令（MFMA、VMEM、LDS、WAITCNT、BARRIER、条件分支），构建带循环标注的基本块控制流图。',
          },
          {
            name: 'S3 通信 IR 语义标注',
            detail: '在 CFG 基本块上叠加结构化通信语义（put、put_signal、get、wait_until、quiet、fence），并折叠自旋等待循环。',
          },
          {
            name: 'L2-IO 集合通信规划与多目标自动调优',
            detail: '生成 Ring / Tree / RHD / OneShot / TwoShot / SHARP 分阶段调度，并编译为紧凑的 .htr 指令追踪流提交给 L1。',
          },
        ],
        outputs: [
          'OperatorOracle 算子延迟/带宽拆解 (KernelCostReport) 返回给 L4 服务调度层',
          '紧凑的 .htr CFG/通信指令流 (TraceJob) + FabricMessageStream 交付给 L1 C++ 微架构引擎',
        ],
        fastMode:
          '校准后的 Roofline + Wave/DVFS + QuickReduce/MORI 解析模型，融合 ATOM/TileLang 后端特征。',
        cycleMode:
          '真实 .co CFG 反汇编、双点循环差分追踪 (.htr) 构建，并直接驱动 L1 C++ 微架构周期级仿真器执行。',
        handoffLabel: '生成 TraceJob (.htr) 与 FabricMessageStream 送入 L1 C++ 微架构',
        cliExamples: [
          {
            label: '独立运行 L2 算子代价预言机',
            cmd: 'python3 -m modules.kernel_isa.cli --profile inferencex_dsr1_mi300x_sglang_v0519 --mode fast',
          },
          {
            label: 'L2-IO 集合通信算法评估与自动调优',
            cmd: 'python3 -m modules.kernel_isa.io_cli --arch mi300x --collective allreduce --bytes 16777216 --algo autotune',
          },
          {
            label: '从 .co 二进制提取 CFG 与 S3 通信 IR',
            cmd: 'python3 -m modules.kernel_isa.src.cfg_inspector --co all_reduce.co --json',
          },
        ],
        primaryActionLabel: '打开 L2 算子与 CFG 沙箱',
        secondaryActionLabel: '打开 Scale-Up IO 协同仿真',
      },
      {
        id: 'l1',
        index: '04',
        tierTag: '第 1 层 · GPU 硬件微架构与互联网络',
        title: 'CDNA3/4 微架构与片间互联仿真引擎',
        subtitle: 'C++17 周期级 CU 流水线、Cache/HBM、SDMA 与 NUNA 互联',
        modulePath: 'modules/microarch/',
        summary:
          '基于 C++17 编写的物理硬件仿真底座 (heterosim_cpu)。精细建模 GPU 计算单元 (CU)、Wavefront 记分牌、VGPR 4-Bank 冲突、L1/L2/HBM 存储层次、多 IOD NUNA 路由、4 级 SDMA 引擎、xGMI/NVLink 交换网络及 RDMA DCQCN/PFC 拥塞控制。',
        inputs: [
          'TraceJob (.htr) 指令流：包含计算指令、远端 LD/ST、因果信号、动态 Ticket 抢占与内存栅栏',
          'SystemTopology 与硬件预设（MI300X 4-IOD、MI355X 2-IOD、NVLink 级单跳交换机或自定义 GPU/IO 规格）',
          '微基准硬件校准参数（calibration.json 与带溯源标记的 calibration_io.json）',
        ],
        mechanisms: [
          {
            name: 'CU 流水线、VGPR Bank 与 SIMT 分支发散',
            detail: '建模 Wavefront 发射调度、MFMA/VALU/SALU 执行管线、VGPR 4-Bank 端口冲突、SQC 指令缓存与记分牌停顿。',
          },
          {
            name: '存储层次、一致性与 NUNA 多 IOD 路由',
            detail: '仿真按 XCD 切分的 L2 Slice、脏数据回写栅栏、MESI/MOESI 目录探测过滤及跨 IOD NUNA 跳数延迟。',
          },
          {
            name: '统一互联、4 级 SDMA 与 QoS 虚拟通道隔离',
            detail: '支持共享时钟互联反压 (--fabric-feedback)、4 级 SDMA 卸载流水、虚拟通道 QoS 隔离及 DCQCN/PFC 流控。',
          },
        ],
        outputs: [
          'MicroarchMetrics：周期数、物理耗时 (µs)、IPC、停顿归因、L1/L2/HBM 命中率、远端访存与互联队列遥测',
          '可导出的 Perfetto 时间轴 Trace 与 ASTRA-sim 3.0 设备发起通信轨道',
        ],
        fastMode:
          '校准后的快速 C++ / 解析路径 (--fidelity fast)，与真实微基准 calibration.json 对齐。',
        cycleMode:
          '严格周期精确 C++17 引擎 (--fidelity cycle --fabric-feedback)，完整开启 VGPR 4-Bank、FR-FCFS HBM、因果信号与分组互联仿真。',
        handoffLabel: '将精确算子周期与互联停顿耗时反馈至 L2 算子层与 L4 服务层',
        cliExamples: [
          {
            label: '运行 C++ 微架构周期级仿真',
            cmd: 'python3 -m modules.microarch.cli --arch mi300x-hf --workload moe-decode --mode cycle',
          },
          {
            label: '运行统一 IO 机制验证与 DSE 套件',
            cmd: 'python3 tools/io_suite.py all',
          },
        ],
        primaryActionLabel: '打开 L1 微架构沙箱',
        secondaryActionLabel: '打开 Scale-Up IO 协同仿真',
      },
      {
        id: 'io_cosim',
        index: 'IO',
        tierTag: '跨层协同 · L2 通信 IR ↔ L1 互联网络',
        title: 'Scale-Up 指令级 IO 协同仿真 (S0–S7)',
        subtitle: 'Persistent MegaMoE、MORI-EP、NUNA 4-IOD、SDMA vs. LSA 与影子同步',
        modulePath: 'modules/kernel_isa/src/io_modeling_studio.py · tools/io_suite.py',
        summary:
          '将 L2 设备发起通信内核（AITER MegaMoE、MORI-EP、Custom/Quick All-Reduce）与 L1 统一 Scale-Up 互联图直接耦合的专项工作台——同时支持毫秒级 Analytic S4–S7 解析评估与真实 C++ heterosim_cpu 指令级执行。',
        inputs: [
          'Scale-Up 统一硬件互联图（MI355X 2-IOD xGMI、MI300X 4-IOD xGMI3 或 8 卡 NVLink 级单跳交换机）',
          '通信内核路径与传输引擎（LSA CU 访存直写、SDMA 引擎卸载或 GDA 网卡直通）',
          'MoE Token 路由偏斜（热点专家 / Zipf / EPLB）、NUNA 端口哈希策略及背景 KV 传输干扰流量',
        ],
        mechanisms: [
          {
            name: '持久化动态 Tile 调度与 Write-Through 同步',
            detail: '建模动态 Ticket/Tile 抢占、Thread-0 Flag 轮询以及 sc0 Write-Through 写穿透，避免约 6 µs 的全卡 L2 脏数据回写开销。',
          },
          {
            name: '路由 Incast、NUNA 跨 IOD 色散与 KV 干扰',
            detail: '精确拆解 6 路停顿：wait_vmcnt、wait_flag_spin、wait_release_ack、wait_hbm、wait_inter_iod 与 QoS 虚拟通道下的 wait_credit。',
          },
          {
            name: '10 项 C++ 机制自动校验与时间轴导出',
            detail: '一键运行 C++ heterosim_cpu 机制回归测试，并导出可直接在 Perfetto / ASTRA-sim 3.0 中查看的交互时间轴。',
          },
        ],
        outputs: [
          '6 路停顿拆解 (µs)、计算-通信重叠率、Rank Incast 系数、NUNA 色散倍数与 C++ 微架构子计数器',
          '可下载的 Perfetto JSON 与 ASTRA-sim 3.0 轨迹文件',
        ],
        fastMode:
          'Analytic S4–S7 协同解析：毫秒级探索路由偏斜、EPLB 均衡、NUNA 端口哈希及 SDMA/LSA 性能拐点。',
        cycleMode:
          'C++ Microarch (heterosim_cpu)：实时编译通信 .htr 指令流并执行真实的因果信号、内存栅栏、动态 Ticket 与互联排队仿真。',
        cliExamples: [
          {
            label: '运行全套 IO 验证与 DSE 套件（M0 + 10 项 C++ 校验 + DSE）',
            cmd: 'python3 tools/io_suite.py all',
          },
          {
            label: '生成 Scale-Up 微基准硬件校准模板 (B1–B7)',
            cmd: 'python3 tools/calibrate_io.py --scaleup-template /tmp/scaleup_b1_b7.json',
          },
        ],
        primaryActionLabel: '打开 Scale-Up IO 协同仿真',
        secondaryActionLabel: '查看 S0 镜像算子资产',
      },
    ];
  }

  return [
    {
      id: 'l4',
      index: '01',
      tierTag: 'Layer 4 · Business & Serving',
      title: 'Inference Serving & Request Scheduler',
      subtitle: 'Traffic, Prefill/Decode Batching, KV Block Pool & SLOs',
      modulePath: 'modules/serving/',
      summary:
        'Models real inference service behavior from user traffic down to per-step GPU batching. Answers business KPIs: TTFT P50/P99, ITL, Interactivity (tok/s/user), Throughput per GPU, Preemptions, and SLO-compliant Goodput.',
      inputs: [
        'Workload traffic: ISL/OSL buckets, closed-loop concurrency or open-loop QPS, prefix cache hit rate',
        'Serving policy: Colocated vs. Prefill/Decode (PD) disaggregated topology, MTP speculative tokens',
        'FrameworkBundle from L3 (HBM/KV capacity & execution DAG) + OperatorOracle step latencies from L2',
      ],
      mechanisms: [
        {
          name: 'Continuous & Chunked-Prefill Scheduler',
          detail: 'Decides per-step batch composition (prefill chunks, decode tokens, mixed steps) and enforces max_running_requests.',
        },
        {
          name: 'KV Block Pool & Preemption',
          detail: 'Tracks real HBM KV block occupancy, prefix reuse, and watermark-triggered recompute/preemption under load.',
        },
        {
          name: 'PD Disaggregation & Host Overhead',
          detail: 'Models layer-pipelined or bulk RDMA KV transfer between prefill and decode pools plus HIP-Graph host launch overhead.',
        },
      ],
      outputs: [
        'ServingMetricsReport (JSON): TTFT/ITL percentiles, Interactivity, Tot/GPU, Comm%, KV%, Preemptions',
        'SLO Pass/Fail Goodput frontier and optional public InferenceX reference comparison',
      ],
      fastMode:
        'SteadyStateServingModel: sub-second mean-field steady-state solver for rapid multi-concurrency and multi-bucket parameter sweeps.',
      cycleMode:
        'SingleNodeServingDES: event-driven discrete-event simulator stepping request arrivals, queue waits, KV allocations, and per-iteration batches.',
      handoffLabel: 'Queries per-step operator cost via OperatorOracle · consumes FrameworkBundle',
      cliExamples: [
        {
          label: 'Standalone L4 DES Serving Sweep',
          cmd: 'python3 -m modules.serving.cli --profile inferencex_dsr1_mi300x_sglang_v0519 --mode cycle --concurrencies 9,17,28',
        },
        {
          label: 'End-to-End 4-Layer Orchestrator',
          cmd: 'python3 -m orchestrator run --profile inferencex_dsr1_mi300x_sglang_v0519 --serving-mode cycle --kernel-mode fast',
        },
      ],
      primaryActionLabel: 'Configure in E2E Simulator',
      secondaryActionLabel: 'Open L4 Serving Sandbox',
    },
    {
      id: 'l3',
      index: '02',
      tierTag: 'Layer 3 · Inference Framework',
      title: 'Framework Graph, HBM Budget & Launch Parser',
      subtitle: 'SGLang / vLLM AST, Docker Image Catalog & Operator DAG',
      modulePath: 'modules/framework_graph/',
      summary:
        'Translates a serving framework (SGLang or vLLM), model architecture (Dense / MoE / MLA / MTP), and parallelism (TP/EP/DP) into an exact per-layer operator DAG, HBM memory budget, and HIP-Graph capture plan.',
      inputs: [
        'Public profile, custom framework overrides, launch command (--launch-cmd), or uploaded Docker image catalog',
        'Model config (hidden_dim, MoE experts, MLA latent dim, FP8/INT4/BF16 precision & KV dtype)',
        'Hardware memory spec (HBM capacity, GPU count, TP/EP/DP parallelism)',
      ],
      mechanisms: [
        {
          name: 'AST / CLI & Container Extraction',
          detail: 'Parses SGLang/vLLM flags, ATOM/TileLang operator dispatch, and real container kernel catalogs (hsim_image_ingest.py).',
        },
        {
          name: 'HBM & KV Capacity Solver',
          detail: 'Partitions GPU HBM into model weights, activations/workspace, CUDA/HIP graph headroom, and usable KV cache blocks.',
        },
        {
          name: 'Execution DAG & Piecewise HIP-Graph',
          detail: 'Synthesizes Prefill/Decode operator graphs, MoE dispatch/combine boundaries, and captured vs. eager graph segments.',
        },
      ],
      outputs: [
        'FrameworkBundle (JSON): normalized model, parallelism, HBM budget, operator graph, and backend routing metadata',
        'Visual PyTorch/Operator DAG and Piecewise HIP-Graph breakdown',
      ],
      fastMode:
        'Calibrated profile + HuggingFace config rule synthesis generating the full FrameworkBundle and HBM budget in milliseconds.',
      cycleMode:
        'Strict launch CLI/AST extraction, optional container rootfs/Docker probe, and PyTorch Dry-Run trace ingestion.',
      handoffLabel: 'Hands off FrameworkBundle (JSON) to L2 Kernel ISA & L4 Serving',
      cliExamples: [
        {
          label: 'Standalone L3 Framework Bundle Extraction',
          cmd: 'python3 -m modules.framework_graph.cli --profile inferencex_dsr1_mi300x_sglang_v0519 --mode fast',
        },
        {
          label: 'Offline Docker Image Catalog Ingest (CPU-only)',
          cmd: 'python3 tools/hsim_image_ingest.py image-ingest --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 --arch gfx942 --out catalog.tar.gz',
        },
      ],
      primaryActionLabel: 'Inspect Profiles & Image Catalogs',
      secondaryActionLabel: 'Open L3 Framework Sandbox',
    },
    {
      id: 'l2',
      index: '03',
      tierTag: 'Layer 2 · Kernel ISA & Comm IR',
      title: 'Operator Cost Oracle, .co CFG & L2-IO Planner',
      subtitle: 'AMDGPU .co Disassembly, S3 Comm IR & Collective Algorithms',
      modulePath: 'modules/kernel_isa/',
      summary:
        'Bridges high-level tensor operators to GPU machine code and network flows. Disassembles real AMDGPU .co / HSACO binaries into Basic-Block CFGs, annotates device-initiated communication primitives (S3 Comm IR), and plans AllReduce/AllToAll/KV collective phases.',
      inputs: [
        'Per-operator tensor shapes (M, N, K, active tokens, KV length) & selected backend (AITER / MORI / ATOM / TileLang / RCCL)',
        'Real precompiled AMDGPU .co / .hip_fatbin binaries (gfx942 / gfx950) and HSACO metadata',
        'SystemTopology & collective request (AllReduce, AllToAll, PD KV transfer)',
      ],
      mechanisms: [
        {
          name: 'Binary .co Disassembler & CFG Builder',
          detail: 'Decodes CDNA3/4 machine instructions (MFMA, VMEM, LDS, WAITCNT, BARRIER, CBR) into loop-annotated basic blocks.',
        },
        {
          name: 'S3 Communication IR Annotation',
          detail: 'Overlays structured comm semantics (put, put_signal, get, wait_until, quiet, fence) onto CFG blocks and folds spin-wait loops.',
        },
        {
          name: 'L2-IO Collective Planner & Multi-Objective Autotune',
          detail: 'Generates Ring / Tree / RHD / OneShot / TwoShot / SHARP phase schedules and builds compact .htr instruction traces for L1.',
        },
      ],
      outputs: [
        'OperatorOracle latency/bandwidth breakdown (KernelCostReport) back to L4 Serving',
        'Compact .htr CFG/Comm instruction trace (TraceJob) + FabricMessageStream down to L1 C++ Engine',
      ],
      fastMode:
        'Calibrated Roofline + Wave/DVFS + QuickReduce/MORI analytic models with ATOM/TileLang backend traits.',
      cycleMode:
        'Real .co CFG disassembly, two-point loop differential tracing (.htr), and direct invocation of the L1 C++ microarch simulator.',
      handoffLabel: 'Emits TraceJob (.htr) & FabricMessageStream into L1 C++ Microarch',
      cliExamples: [
        {
          label: 'Standalone L2 Operator Oracle',
          cmd: 'python3 -m modules.kernel_isa.cli --profile inferencex_dsr1_mi300x_sglang_v0519 --mode fast',
        },
        {
          label: 'L2-IO Collective Evaluation',
          cmd: 'python3 -m modules.kernel_isa.io_cli --arch mi300x --collective allreduce --bytes 16777216 --algo autotune',
        },
        {
          label: 'Extract CFG & S3 Comm IR from .co Binary',
          cmd: 'python3 -m modules.kernel_isa.src.cfg_inspector --co all_reduce.co --json',
        },
      ],
      primaryActionLabel: 'Open L2 Kernel & CFG Sandbox',
      secondaryActionLabel: 'Open Scale-Up IO Co-Sim',
    },
    {
      id: 'l1',
      index: '04',
      tierTag: 'Layer 1 · GPU Silicon & Fabric',
      title: 'CDNA3/4 Microarchitecture & Interconnect Engine',
      subtitle: 'C++17 Cycle-Level CU Pipeline, Cache/HBM, SDMA & NUNA Fabric',
      modulePath: 'modules/microarch/',
      summary:
        'The physical hardware foundation written in C++17 (heterosim_cpu). Simulates GPU Compute Units, wave scoreboards, VGPR 4-bank conflicts, L1/L2/HBM memory hierarchy, multi-IOD NUNA routing, 4-stage SDMA engines, xGMI/NVLink switches, and RDMA DCQCN/PFC congestion.',
      inputs: [
        'TraceJob (.htr) instruction stream with compute, remote LD/ST, causal signals, tickets, and fences',
        'SystemTopology & hardware preset (MI300X 4-IOD, MI355X 2-IOD, NVLink-class switch, or custom GPU/IO spec)',
        'Calibration data (calibration.json & calibration_io.json with provenance tracking)',
      ],
      mechanisms: [
        {
          name: 'CU Pipeline, VGPR Bank & SIMT Divergence',
          detail: 'Models wavefront scheduling, MFMA/VALU/SALU issue pipelines, VGPR 4-bank conflicts, SQC instruction cache, and scoreboard stalls.',
        },
        {
          name: 'Memory Hierarchy, Coherence & NUNA Multi-IOD',
          detail: 'Simulates per-XCD L2 slices, dirty writeback fences, MESI/MOESI directory probe filters, and cross-IOD NUNA hop latency.',
        },
        {
          name: 'Unified Fabric, 4-Stage SDMA & QoS VC Isolation',
          detail: 'Runs shared-clock fabric feedback (--fabric-feedback), 4-stage SDMA offload, virtual-channel QoS isolation, and DCQCN/PFC flow control.',
        },
      ],
      outputs: [
        'MicroarchMetrics: Cycles, Wall µs, IPC, Stall Breakdown, L1/L2/HBM hits, Remote Reqs & Fabric Queue telemetry',
        'Perfetto timeline traces & ASTRA-sim 3.0 device-initiated tracks',
      ],
      fastMode:
        'Calibrated fast C++ / analytical path (--fidelity fast) aligned against microbenchmark calibration.json.',
      cycleMode:
        'Strict cycle-accurate C++17 engine (--fidelity cycle --fabric-feedback) with VGPR 4-bank, FR-FCFS HBM, causal signals, and packet fabric.',
      handoffLabel: 'Feeds calibrated kernel cycles & fabric stalls back up to L2 & L4',
      cliExamples: [
        {
          label: 'Run C++ Microarch Cycle Simulation',
          cmd: 'python3 -m modules.microarch.cli --arch mi300x-hf --workload moe-decode --mode cycle',
        },
        {
          label: 'Run Unified IO Validation & DSE Suite',
          cmd: 'python3 tools/io_suite.py all',
        },
      ],
      primaryActionLabel: 'Open L1 Microarch Sandbox',
      secondaryActionLabel: 'Open Scale-Up IO Co-Sim',
    },
    {
      id: 'io_cosim',
      index: 'IO',
      tierTag: 'Cross-Layer · L2 Comm IR ↔ L1 Fabric',
      title: 'Scale-Up Instruction-Level IO Co-Simulation (S0–S7)',
      subtitle: 'Persistent MegaMoE, MORI-EP, NUNA 4-IOD, SDMA vs. LSA & Shadow Sync',
      modulePath: 'modules/kernel_isa/src/io_modeling_studio.py · tools/io_suite.py',
      summary:
        'Dedicated cross-layer workbench coupling L2 device-initiated communication kernels (AITER MegaMoE, MORI-EP, Custom/Quick All-Reduce) directly to the L1 unified scale-up fabric graph — available in both fast Analytic S4–S7 mode and real C++ heterosim_cpu execution.',
      inputs: [
        'Scale-Up hardware topology (MI355X 2-IOD xGMI, MI300X 4-IOD xGMI3, or 8-GPU NVLink-class single-hop switch)',
        'Kernel path & transport (LSA CU load/store, SDMA engine offload, or GDA NIC direct)',
        'MoE token routing skew (Hot Experts / Zipf / EPLB), NUNA port hash, and background KV transfer load',
      ],
      mechanisms: [
        {
          name: 'Persistent Dynamic Tiles & Write-Through Sync',
          detail: 'Models ticket/tile claiming, thread-0 flag polling, and sc0 write-through stores that avoid ~6 µs full-device L2 dirty writebacks.',
        },
        {
          name: 'Routing Incast, NUNA Dispersion & KV Interference',
          detail: 'Quantifies 6-way stalls: wait_vmcnt, wait_flag_spin, wait_release_ack, wait_hbm, wait_inter_iod, and wait_credit under QoS VC isolation.',
        },
        {
          name: '10-Check C++ Mechanism Verification & Trace Export',
          detail: 'Runs automated C++ heterosim_cpu sanity checks and exports interactive Perfetto JSON & ASTRA-sim 3.0 execution timelines.',
        },
      ],
      outputs: [
        '6-way Stall Breakdown (µs), Compute-Comm Overlap%, Rank Incast, NUNA Dispersion & C++ telemetry',
        'Downloadable Perfetto JSON and ASTRA-sim 3.0 tracks',
      ],
      fastMode:
        'Analytic S4–S7 Co-Sim: instant exploration of routing skew, EPLB, NUNA port hashing, and SDMA/LSA crossover.',
      cycleMode:
        'C++ Microarch (heterosim_cpu): compiles comm .htr traces and executes real causal signals, fences, tickets, and fabric queues.',
      cliExamples: [
        {
          label: 'Run Full IO Validation & DSE Suite (M0 + 10 C++ checks + DSE)',
          cmd: 'python3 tools/io_suite.py all',
        },
        {
          label: 'Calibrate Scale-Up Microbenchmarks (B1–B7)',
          cmd: 'python3 tools/calibrate_io.py --scaleup-template /tmp/scaleup_b1_b7.json',
        },
      ],
      primaryActionLabel: 'Open Scale-Up IO Co-Sim',
      secondaryActionLabel: 'Inspect S0 Image Inventory',
    },
  ];
}

function getWorkflowSteps(lang: Lang) {
  if (lang === 'zh') {
    return [
      {
        num: '1',
        title: '定义推理业务负载',
        desc: '选择模型、GPU 集群、ISL/OSL 负载桶与 SLO 目标',
        actionLabel: '打开仿真器',
        targetTab: 'simulator' as const,
      },
      {
        num: '2',
        title: '运行 4 层端到端仿真',
        desc: '选择 Fast + DES 或 Cycle .co 精度并扫描并发曲线',
        actionLabel: '立即快速运行',
        targetTab: 'run' as const,
      },
      {
        num: '3',
        title: '逐层下钻分析 (L4 → L1)',
        desc: '排查服务排队、框架 DAG、.co 控制流图与 C++ 停顿',
        actionLabel: '进入分层沙箱',
        targetTab: 'layers' as const,
      },
      {
        num: '4',
        title: 'IO 协同仿真与校准验证',
        desc: '分析 MegaMoE/NUNA/SDMA 通信或运行 8 轴基准对齐',
        actionLabel: 'Scale-Up IO',
        targetTab: 'io_modeling' as const,
      },
    ];
  }
  return [
    {
      num: '1',
      title: 'Define Inference Workload',
      desc: 'Select model, GPU cluster, ISL/OSL buckets & SLO targets',
      actionLabel: 'Open Simulator',
      targetTab: 'simulator' as const,
    },
    {
      num: '2',
      title: 'Run 4-Layer Simulation',
      desc: 'Pick Fast + DES or Cycle .co fidelity and sweep concurrency',
      actionLabel: 'Quick Run Now',
      targetTab: 'run' as const,
    },
    {
      num: '3',
      title: 'Drill Down (L4 → L1)',
      desc: 'Inspect Serving queues, Framework DAG, .co CFG or C++ stalls',
      actionLabel: 'Layer Sandbox',
      targetTab: 'layers' as const,
    },
    {
      num: '4',
      title: 'IO Co-Sim & Validation',
      desc: 'Analyze MegaMoE/NUNA/SDMA IO or run 8-Axis alignment',
      actionLabel: 'Scale-Up IO',
      targetTab: 'io_modeling' as const,
    },
  ];
}

export const StackArchitectureView: React.FC<StackArchitectureViewProps> = ({
  catalog,
  simConfig,
  latestRun,
  simLoading,
  onRunQuickSim,
  onNavigateTab,
}) => {
  const { lang, t } = useI18n();
  const [selectedLayer, setSelectedLayer] = useState<ArchitectureLayerKey>('l4');
  const [cliExpanded, setCliExpanded] = useState(false);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [imageCatalogs, setImageCatalogs] = useState<ImageCatalogSummary[]>([]);

  useEffect(() => {
    let active = true;
    fetch('/api/image-catalogs')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (active && d && Array.isArray(d.catalogs)) {
          setImageCatalogs(d.catalogs);
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  const stackLayers = getStackLayers(lang);
  const workflowSteps = getWorkflowSteps(lang);
  const layer = stackLayers.find((l) => l.id === selectedLayer) ?? stackLayers[0];
  const currentOrchestratorCli = formatOrchestratorCli(simConfig);

  const handleCopy = (key: string, text: string) => {
    void navigator.clipboard?.writeText(text).then(() => {
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey((prev) => (prev === key ? null : prev)), 1500);
    });
  };

  const handlePrimaryLayerAction = (id: ArchitectureLayerKey) => {
    if (id === 'l4') onNavigateTab('simulator');
    else if (id === 'l3') onNavigateTab('catalog');
    else if (id === 'l2') onNavigateTab('layers', { standaloneLayer: 'l2' });
    else if (id === 'l1') onNavigateTab('layers', { standaloneLayer: 'l1' });
    else onNavigateTab('io_modeling');
  };

  const handleSecondaryLayerAction = (id: ArchitectureLayerKey) => {
    if (id === 'l4') onNavigateTab('layers', { standaloneLayer: 'l4' });
    else if (id === 'l3') onNavigateTab('layers', { standaloneLayer: 'l3' });
    else if (id === 'l2') onNavigateTab('io_modeling');
    else if (id === 'l1') onNavigateTab('io_modeling');
    else onNavigateTab('catalog');
  };

  const activeLayerModeLabel = (id: ArchitectureLayerKey): string => {
    const prefix = t('Active:', '当前:');
    if (id === 'l4') return `${prefix} ${simConfig.modes.serving}`;
    if (id === 'l3') return `${prefix} ${simConfig.modes.framework_graph}`;
    if (id === 'l2') return `${prefix} ${simConfig.modes.kernel_isa}`;
    if (id === 'l1') {
      return simConfig.modes.kernel_isa === 'fast'
        ? `${prefix} analytic`
        : `${prefix} ${simConfig.modes.microarch}`;
    }
    return t('Analytic / C++ heterosim_cpu', '解析 / C++ heterosim_cpu');
  };

  return (
    <div className="space-y-6">
      {/* Hero Orientation Banner + 4-Step Guided Usage Strip */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
          <div className="space-y-1.5 max-w-3xl">
            <div className="text-xs font-medium text-slate-500">
              {t(
                'Top-Down Simulation Architecture · Business Workload to GPU Silicon',
                '自顶向下全栈仿真架构 · 从推理业务负载直达 GPU 芯片微架构'
              )}
            </div>
            <h2 className="text-xl font-bold tracking-tight text-slate-900">
              {t(
                'How HeteroSim-GPU Models End-to-End LLM Inference',
                'HeteroSim-GPU 端到端大模型推理仿真工作原理'
              )}
            </h2>
            <p className="text-sm text-slate-600 leading-relaxed">
              {t(
                'Follow the stack top-down from serving traffic and SLOs (Layer 4) through framework execution graphs (Layer 3), real AMDGPU kernel ISA and communication IR (Layer 2), down to the C++17 GPU microarchitecture and interconnect fabric (Layer 1). Click any layer below to inspect its mechanism or jump straight into simulation.',
                '顺着仿真栈自顶向下逐层剖析：从在线推理流量与 SLO（第 4 层），经由框架计算图与显存预算（第 3 层）、真实 AMDGPU 算子 ISA 与通信 IR（第 2 层），直达 C++17 GPU 微架构与片间互联（第 1 层）。点击下方任意层级即可查看内部机制，或直接启动仿真。'
              )}
            </p>
          </div>
          <div className="flex items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={() => onNavigateTab('simulator')}
              className="h-9 px-4 inline-flex items-center gap-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap"
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              {t('Configure Simulator', '配置仿真参数')}
            </button>
            <button
              type="button"
              disabled={simLoading}
              onClick={onRunQuickSim}
              className="h-9 px-4 inline-flex items-center gap-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
            >
              <Play className="w-3.5 h-3.5" />
              {simLoading
                ? t('Running Simulation...', '仿真运行中...')
                : t('Run 4-Layer Simulation', '运行 4 层全栈仿真')}
            </button>
          </div>
        </div>

        {/* 4-Step Workflow Guide */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 pt-4 border-t border-slate-100">
          {workflowSteps.map((step) => (
            <button
              key={step.num}
              type="button"
              onClick={() => {
                if (step.targetTab === 'run') onRunQuickSim();
                else if (step.targetTab === 'layers') onNavigateTab('layers', { standaloneLayer: 'l4' });
                else onNavigateTab(step.targetTab);
              }}
              className="text-left p-3.5 rounded-md border border-slate-200 hover:border-slate-400 hover:bg-slate-50/70 transition-colors flex flex-col justify-between gap-2.5 group"
            >
              <div className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-mono font-semibold text-slate-400">
                    {t(`Step ${step.num}`, `步骤 ${step.num}`)}
                  </span>
                  <ArrowRight className="w-3.5 h-3.5 text-slate-400 group-hover:text-slate-900 group-hover:translate-x-0.5 transition-transform" />
                </div>
                <div className="text-sm font-semibold text-slate-900">{step.title}</div>
                <div className="text-xs text-slate-600 leading-snug">{step.desc}</div>
              </div>
              <div className="text-xs font-medium text-slate-900 pt-1">
                {step.actionLabel}
              </div>
            </button>
          ))}
        </div>
      </section>

      {/* Main Interactive Top-Down Architecture Explorer */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left 5 Columns: Top-Down Vertical Stack Diagram */}
        <section
          aria-label={t('Top-down simulation stack', '自顶向下仿真分层图')}
          className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-5 space-y-2.5"
        >
          <div className="flex items-center justify-between pb-2 border-b border-slate-100">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                {t('Top-Down Architecture Map', '自顶向下分层架构图')}
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                {t(
                  'Select a layer to inspect inputs, internal logic & contracts',
                  '点击任意层级查看输入参数、内部工作原理与层间数据契约'
                )}
              </p>
            </div>
            <span className="text-xs font-mono text-slate-500">L4 → L1</span>
          </div>

          <div className="space-y-1">
            {stackLayers.slice(0, 4).map((item, idx) => {
              const active = selectedLayer === item.id;
              const Icon =
                item.id === 'l4'
                  ? Server
                  : item.id === 'l3'
                    ? GitBranch
                    : item.id === 'l2'
                      ? Layers
                      : Cpu;
              return (
                <React.Fragment key={item.id}>
                  <button
                    type="button"
                    onClick={() => setSelectedLayer(item.id)}
                    className={`w-full text-left p-3.5 rounded-md border transition-colors ${
                      active
                        ? 'bg-slate-900 text-white border-slate-900'
                        : 'bg-white text-slate-900 border-slate-200 hover:border-slate-400 hover:bg-slate-50'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <Icon
                          className={`w-4 h-4 shrink-0 ${
                            active ? 'text-rose-300' : 'text-slate-500'
                          }`}
                        />
                        <span
                          className={`text-xs font-mono ${
                            active ? 'text-slate-300' : 'text-slate-500'
                          }`}
                        >
                          {item.tierTag}
                        </span>
                      </div>
                      <span
                        className={`text-[11px] font-mono shrink-0 ${
                          active ? 'text-slate-300' : 'text-slate-500'
                        }`}
                      >
                        {activeLayerModeLabel(item.id)}
                      </span>
                    </div>
                    <div className="text-sm font-semibold mt-1">{item.title}</div>
                    <div
                      className={`text-xs mt-0.5 ${
                        active ? 'text-slate-300' : 'text-slate-600'
                      }`}
                    >
                      {item.subtitle}
                    </div>
                  </button>

                  {idx < 3 && item.handoffLabel && (
                    <div className="flex items-center gap-2 px-3 py-1 text-[11px] text-slate-500">
                      <ArrowDown className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                      <span className="truncate font-mono">{item.handoffLabel}</span>
                    </div>
                  )}
                </React.Fragment>
              );
            })}
          </div>

          {/* Cross-Layer Scale-Up IO Co-Sim Bridge */}
          <div className="pt-3 border-t border-slate-200">
            <button
              type="button"
              onClick={() => setSelectedLayer('io_cosim')}
              className={`w-full text-left p-3.5 rounded-md border transition-colors ${
                selectedLayer === 'io_cosim'
                  ? 'bg-slate-900 text-white border-slate-900'
                  : 'bg-slate-50 text-slate-900 border-slate-200 hover:border-slate-400'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Network
                    className={`w-4 h-4 shrink-0 ${
                      selectedLayer === 'io_cosim' ? 'text-rose-300' : 'text-rose-700'
                    }`}
                  />
                  <span
                    className={`text-xs font-mono ${
                      selectedLayer === 'io_cosim' ? 'text-slate-300' : 'text-slate-500'
                    }`}
                  >
                    {t('Cross-Layer · L2 Comm IR ↔ L1 Fabric', '跨层协同 · L2 通信 IR ↔ L1 互联网络')}
                  </span>
                </div>
                <span
                  className={`text-[11px] font-mono ${
                    selectedLayer === 'io_cosim' ? 'text-slate-300' : 'text-slate-500'
                  }`}
                >
                  S0–S7
                </span>
              </div>
              <div className="text-sm font-semibold mt-1">
                {t('Scale-Up Instruction-Level IO Co-Sim', 'Scale-Up 指令级 IO 协同仿真')}
              </div>
              <div
                className={`text-xs mt-0.5 ${
                  selectedLayer === 'io_cosim' ? 'text-slate-300' : 'text-slate-600'
                }`}
              >
                {t(
                  'MegaMoE · MORI-EP · NUNA Multi-IOD · SDMA vs. LSA · C++ Verification',
                  'MegaMoE · MORI-EP · NUNA 多 IOD · SDMA vs. LSA · C++ 机制校验'
                )}
              </div>
            </button>
          </div>
        </section>

        {/* Right 7 Columns: Selected Layer Mechanism Inspector */}
        <section className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-6 space-y-5">
          {/* Header */}
          <div className="flex flex-wrap items-start justify-between gap-4 pb-4 border-b border-slate-200">
            <div className="space-y-1">
              <div className="text-xs font-mono text-slate-500">
                {layer.tierTag} · {layer.modulePath}
              </div>
              <h3 className="text-lg font-bold text-slate-900">{layer.title}</h3>
              <p className="text-sm text-slate-600 leading-relaxed max-w-2xl">
                {layer.summary}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => handlePrimaryLayerAction(layer.id)}
                className="h-9 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap"
              >
                {layer.primaryActionLabel}
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => handleSecondaryLayerAction(layer.id)}
                className="h-9 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap"
              >
                {layer.secondaryActionLabel}
              </button>
            </div>
          </div>

          {/* Inputs -> Mechanisms -> Outputs */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="space-y-2">
              <h4 className="text-xs font-semibold text-slate-900">
                {t('Inputs to This Layer', '本层输入')}
              </h4>
              <ul className="space-y-1.5 text-xs text-slate-600 leading-relaxed list-disc pl-4">
                {layer.inputs.map((inp, idx) => (
                  <li key={idx}>{inp}</li>
                ))}
              </ul>
            </div>
            <div className="space-y-2">
              <h4 className="text-xs font-semibold text-slate-900">
                {t('Outputs & Contracts', '输出与层间契约')}
              </h4>
              <ul className="space-y-1.5 text-xs text-slate-600 leading-relaxed list-disc pl-4">
                {layer.outputs.map((out, idx) => (
                  <li key={idx}>{out}</li>
                ))}
              </ul>
            </div>
          </div>

          {/* Core Internal Mechanisms */}
          <div className="space-y-2.5 pt-3 border-t border-slate-100">
            <h4 className="text-xs font-semibold text-slate-900">
              {t('How It Works Internally', '内部核心工作机制')}
            </h4>
            <div className="divide-y divide-slate-100 border border-slate-200 rounded-md">
              {layer.mechanisms.map((mech) => (
                <div key={mech.name} className="px-4 py-3 flex flex-col sm:flex-row sm:items-baseline gap-1 sm:gap-4">
                  <div className="text-xs font-semibold text-slate-900 sm:w-52 shrink-0">
                    {mech.name}
                  </div>
                  <div className="text-xs text-slate-600 leading-relaxed">{mech.detail}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Fast vs Cycle Mode Comparison */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
            <div className="p-3.5 bg-slate-50 rounded-md border border-slate-200 space-y-1">
              <div className="text-xs font-semibold text-slate-900">
                {t('Fast Mode (Analytic / Calibrated)', 'Fast 模式（解析 / 已校准）')}
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">{layer.fastMode}</p>
            </div>
            <div className="p-3.5 bg-slate-50 rounded-md border border-slate-200 space-y-1">
              <div className="text-xs font-semibold text-rose-900">
                {t('Cycle Mode (Strict Mechanistic)', 'Cycle 模式（严格机制 / 周期级）')}
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">{layer.cycleMode}</p>
            </div>
          </div>

          {/* Collapsible Power-User CLI Drawer */}
          <div className="border-t border-slate-200 pt-3">
            <button
              type="button"
              onClick={() => setCliExpanded((v) => !v)}
              aria-expanded={cliExpanded}
              className="w-full flex items-center justify-between py-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 transition-colors"
            >
              <span className="inline-flex items-center gap-2">
                <Terminal className="w-3.5 h-3.5 text-slate-500" />
                <span>
                  {t(
                    `Power-User CLI Commands (${layer.cliExamples.length + 1})`,
                    `高阶命令行接口 CLI (${layer.cliExamples.length + 1} 条)`
                  )}
                </span>
              </span>
              <span className="inline-flex items-center gap-1 text-slate-500">
                <span>{cliExpanded ? t('Hide CLI', '收起命令') : t('Show CLI', '展开命令')}</span>
                {cliExpanded ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
              </span>
            </button>

            {cliExpanded && (
              <div className="mt-2.5 space-y-2.5">
                {layer.cliExamples.map((ex, idx) => {
                  const key = `${layer.id}-${idx}`;
                  return (
                    <div key={key} className="space-y-1">
                      <div className="text-[11px] font-medium text-slate-600">{ex.label}</div>
                      <div className="bg-slate-900 text-slate-100 rounded-md px-3 py-2 flex items-center justify-between gap-3">
                        <code className="text-[11px] font-mono text-slate-100 overflow-x-auto whitespace-nowrap">
                          {ex.cmd}
                        </code>
                        <button
                          type="button"
                          onClick={() => handleCopy(key, ex.cmd)}
                          className="h-7 px-2.5 inline-flex items-center gap-1 text-[11px] font-medium bg-slate-800 hover:bg-slate-700 text-slate-100 rounded shrink-0"
                        >
                          {copiedKey === key ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                          {copiedKey === key ? t('Copied', '已复制') : t('Copy', '复制')}
                        </button>
                      </div>
                    </div>
                  );
                })}
                <div className="space-y-1">
                  <div className="text-[11px] font-medium text-slate-600">
                    {t('Current Workspace E2E Orchestrator Command', '当前工作区端到端编排器命令')}
                  </div>
                  <div className="bg-slate-900 text-slate-100 rounded-md px-3 py-2 flex items-center justify-between gap-3">
                    <code className="text-[11px] font-mono text-slate-100 overflow-x-auto whitespace-nowrap">
                      {currentOrchestratorCli}
                    </code>
                    <button
                      type="button"
                      onClick={() => handleCopy('current-orch', currentOrchestratorCli)}
                      className="h-7 px-2.5 inline-flex items-center gap-1 text-[11px] font-medium bg-slate-800 hover:bg-slate-700 text-slate-100 rounded shrink-0"
                    >
                      {copiedKey === 'current-orch' ? (
                        <Check className="w-3 h-3 text-emerald-400" />
                      ) : (
                        <Copy className="w-3 h-3" />
                      )}
                      {copiedKey === 'current-orch' ? t('Copied', '已复制') : t('Copy', '复制')}
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>

      {/* Bottom Readiness Strip */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 divide-y md:divide-y-0 md:divide-x divide-slate-200">
          <div className="pt-2 md:pt-0">
            <div className="text-xs text-slate-500">{t('Active Simulation Target', '当前仿真目标')}</div>
            <div className="text-sm font-semibold text-slate-900 font-mono mt-1 truncate">
              {simConfig.model}
            </div>
            <div className="text-xs text-slate-500 font-mono mt-0.5">
              {simConfig.gpu.toUpperCase()} · {simConfig.parallel} · ISL {simConfig.isl} / OSL {simConfig.osl}
            </div>
          </div>

          <div className="pt-3 md:pt-0 md:pl-4">
            <div className="text-xs text-slate-500">{t('Loaded Benchmark Profiles', '已加载基准配置')}</div>
            <div className="text-sm font-semibold text-slate-900 font-mono tabular-nums mt-1">
              {t(
                `${catalog.profiles.length} profiles · ${catalog.models.length} models`,
                `${catalog.profiles.length} 份配置 · ${catalog.models.length} 个模型`
              )}
            </div>
            <button
              type="button"
              onClick={() => onNavigateTab('catalog')}
              className="text-xs font-medium text-slate-700 hover:text-slate-900 underline mt-0.5"
            >
              {t('Browse Profiles & Kernels', '浏览配置与算子资产')}
            </button>
          </div>

          <div className="pt-3 md:pt-0 md:pl-4">
            <div className="text-xs text-slate-500">{t('Compiled AMDGPU .co Assets', '预编译 AMDGPU .co 算子资产')}</div>
            <div className="text-sm font-semibold text-slate-900 font-mono tabular-nums mt-1">
              {t(
                `${catalog.kernels.total_co_files} built-in · ${imageCatalogs.length} image catalog(s)`,
                `${catalog.kernels.total_co_files} 个内置 · ${imageCatalogs.length} 个镜像目录`
              )}
            </div>
            <div className="text-xs text-slate-500 mt-0.5 truncate">
              {imageCatalogs.length > 0
                ? t(
                    `${imageCatalogs[0].stats?.packed_co_binaries ?? 0} real container .co ready`,
                    `已就绪 ${imageCatalogs[0].stats?.packed_co_binaries ?? 0} 个真实容器 .co 二进制`
                  )
                : t('Upload Docker image catalog in Profiles & Kernels', '可在「配置与算子资产」上传 Docker 镜像目录')}
            </div>
          </div>

          <div className="pt-3 md:pt-0 md:pl-4">
            <div className="text-xs text-slate-500">{t('Latest Simulation Run', '最近一次仿真运行')}</div>
            <div className="text-sm font-semibold text-slate-900 font-mono tabular-nums mt-1 truncate">
              {latestRun ? latestRun.run_id : t('No run in this session', '当前会话暂无运行记录')}
            </div>
            <div className="flex items-center gap-3 mt-0.5 text-xs">
              {latestRun ? (
                <button
                  type="button"
                  onClick={() => onNavigateTab('results')}
                  className="font-medium text-slate-700 hover:text-slate-900 underline"
                >
                  {t('Open Results', '查看详细结果')}
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => onNavigateTab('compare')}
                  className="font-medium text-slate-700 hover:text-slate-900 underline"
                >
                  {t('Compare Fast vs. Cycle', '对比 Fast 与 Cycle 模式')}
                </button>
              )}
              <button
                type="button"
                onClick={() => onNavigateTab('alignment')}
                className="font-medium text-slate-700 hover:text-slate-900 underline"
              >
                {t('8-Axis Alignment', '8 轴对齐基准')}
              </button>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
