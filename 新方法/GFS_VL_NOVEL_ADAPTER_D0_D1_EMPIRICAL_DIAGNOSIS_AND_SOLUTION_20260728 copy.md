flowchart LR
    subgraph "original 侧（GFS-VL 原方法，无 adapter）"
        A1["VLM 出预测"] --> A2["原 PS"] --> A3["原 AI"] --> A4["统计：被判 Novel 的点<br/>对照已知 GT 算对错"]
    end
    subgraph "adapter 侧（加了 adapter）"
        B1["VLM 出预测"] --> B2["Adapter 修正"] --> B3["PS/AI"] --> B4["统计 adapter 的效果"]
    end
    GT["origin_segment<br/>（保留的原始标签）"] -.-> A4
    GT -.-> B4