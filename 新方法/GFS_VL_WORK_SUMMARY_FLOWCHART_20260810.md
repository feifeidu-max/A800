# GFS-VL / V3U / Adapter 工作汇总（流程图版）

> 本文用流程图梳理：原始 GFS-VL、V3U 优化、Adapter 方法、融合流程、当前瓶颈与下一步。

## 1. 总览

```mermaid
flowchart LR
    A["原始 GFS-VL<br/>外置 VLM 教师 + 学生蒸馏"] --> B["V3U<br/>优化学生伪标签通道"]
    A --> C["Adapter<br/>优化教师 logits 来源"]
    B --> D["融合<br/>Adapter 只改 PS 前 logits"]
    C --> D
    D --> E["Hard Participation<br/>打通训练通道"]
    E --> F["当前最优<br/>HM 0.4452"]
```

一句话：**V3U 管学生怎么学，Adapter 管教师怎么判，Hard Participation 负责把好的修正真正送进学生。**

## 2. 原始 GFS-VL 流程

```mermaid
flowchart TD
    S1["Base 类预训练 PTv3"] --> S2["Novel-Base Mix"]
    S2 --> S3["冻结 3D VLM<br/>生成稠密逐点预测"]
    S3 --> S4["Pseudo-label Selection ｜ PS"]
    S4 --> S5["Adaptive Infilling ｜ AI"]
    S5 --> S6["PTv3 微调"]
    S6 --> S7["测试：Base + Novel"]

    S3 -. "VLM 特征 / 类别名称" .-> S4
    S5 -. "VLM 特征 + 场景 prototype" .-> S6

    style S1 fill:#e8f0fe
    style S3 fill:#fde8e8
    style S5 fill:#fff3cd
```

原始问题：**PTv3 几何知识与 VLM 判断之间没有连接**，VLM 开放词表自由度过大。

## 3. V3U：优化学生端

```mermaid
flowchart TD
    T1["原始 GFS-VL 伪标签"] --> T2["RCPL 候选构造"]
    T2 --> T3["候选类别集合"]
    T3 --> T4{"候选是否可靠？"}
    T4 -->|"可靠"| T5["Hard 监督"]
    T4 -->|"不确定"| T6["Partial-label 监督"]
    T5 --> T7["PTv3 微调"]
    T6 --> T7

    style T4 fill:#fff3cd
    style T6 fill:#d9ead3
```

V3U 要点：

- 保留 GFS-VL 教师流程；
- 不确定区域用 partial loss，而不是强行给 hard 标签；
- baseline 已确定区域保持不变；
- 控制 singleton / candidate cardinality。

## 4. Adapter：优化教师端

```mermaid
flowchart TD
    G1["冻结 PTv3 几何特征"] --> G2["PTv3 投影分支"]
    V1["冻结 VLM 点特征"] --> V2["VLM 投影分支"]
    G2 --> G3["共享空间"]
    V2 --> G3
    G3 --> G4["few-shot Novel prototype 对齐"]
    G4 --> G5["几何与 Novel prototype 匹配"]
    G5 --> G6["adapter_delta_logits"]
    VLM["VLM original logits"] --> G7["adapted_logits<br/>= original + alpha * delta"]
    G6 --> G7
    G7 --> G8["进入 PS / AI"]

    style G3 fill:#d9ead3
    style G6 fill:#fde8e8
    style G7 fill:#fff3cd
```

核心：**rank=8 双分支低秩投影 + LoRA-like 残差校准**，只做小幅稳定修正。

## 5. 融合后的完整流程

```mermaid
flowchart LR
    M1["Novel-Base Mix 场景"] --> M2["冻结 PTv3 特征"]
    M1 --> M3["冻结 VLM 特征 + logits"]
    M2 --> M4["Adapter<br/>共享空间 + 低秩残差"]
    M3 --> M4
    M4 --> M5["adapted logits"]
    M5 --> M6["原有 PS"]
    M6 --> M7["原有 AI"]
    M7 --> M8["V3U / RCPL 目标"]
    M8 --> M9["PTv3 微调"]
    M9 --> M10["测试"]

    M8 -. "Hard Participation<br/>写入 hard 监督" .-> M9

    style M4 fill:#d9ead3
    style M8 fill:#fff3cd
```

## 6. 当前最优效果

| 实验 | mIoU-B | mIoU-N | mIoU-A | HM |
|---|---:|---:|---:|---:|
| strict V3U baseline | 0.6768 | 0.3309 | 0.4037 | 0.4445 |
| v3 fusion full20 | 0.6767 | 0.3310 | 0.4038 | 0.4445 |
| **Hard Participation full20** | **0.6775** | **0.3316** | **0.4044** | **0.4452** |

```mermaid
flowchart LR
    B["baseline HM 0.4445"] -->|"+0.0007"| H["Hard Participation HM 0.4452"]
    B -.->|"±0.0000"| V["v3 fusion HM 0.4445"]
```

## 7. 瓶颈与正在解决的问题

```mermaid
flowchart TD
    P1["教师侧<br/>AI 后 B/H 2.56"] --> P2["净 novel 修正 +21.6k"]
    P2 --> P3["训练通道"]
    P3 --> P4["约 10% 进入 candidate/partial"]
    P4 --> P5["partial loss 占比约 3%"]
    P5 --> P6["学生实际只收到约 0.1%"]
    P6 --> P7["最终 mIoU 几乎不变"]

    P3 -.->|"解决方式"| F1["Hard Participation<br/>直接写入 hard 监督"]
    F1 --> F2["首次四项指标一致为正"]

    style P3 fill:#fde8e8
    style F1 fill:#d9ead3
```

当前问题：**不是 teacher 不够好，而是修正到不了学生**。

## 8. 下一步

```mermaid
flowchart LR
    N1["多 seed 重复<br/>确认 HM ≥ 0.4450"] --> N2["高置信过滤<br/>top-2 overlap 且原为 -1"]
    N2 --> N3["目标 ΔHM ≥ +0.003"]
    N3 --> N4["论文消融 + 伪标签质量分解"]
```

关键实验路径：

```text
hard participation full20:
  logs/ucgra_v3_hard_participation_matched_full20_1gpu_k5_regis1_20260810_run2/

hard participation frozen audit:
  exp/scannet200/ucgra_v3_hard_participation_val_frozen_full_1gpu_k5_regis1_20260810_run1/
```
