# N3-A首轮真实冒烟记录

2026-11-07。原始stage为`jobs/smoke`、输出`runs/smoke`，driver2424555，worker2424593。结果**failed**，内部7.6411秒、driver8.7010秒。

代码/权重/几何身份验证及依赖/官方package导入已完成，失败发生于`safe_checkpoint_and_strict_encoder_CPU`：

```text
ValueError: checkpoint config differs from fixed HF config; no override
```

未构建完整模型、未执行GPU forward、未生成特征或分类结果，无GT读取。该失败不是显存问题或研究假设被否定。

证据：[run.json](run.json)、[smoke.log](smoke.log)、[driver记录](smoke.json)、[启动命令与哈希](smoke.launch.json)。此次没有产出manifest.json；下载命令对该缺文件返回错误，其余现存记录已成功取回。未用空manifest替代。

正在独立CPU安全读取已校验权重的config，与公开config给结构化差异；只有证实是等价序列表示/允许的元数据差异，才进行有界适配修复。若实际结构不同则保持阻塞，不强行覆盖配置。原stage与失败目录保留，任何修复后验证使用新版本目录，不覆盖运行历史。
