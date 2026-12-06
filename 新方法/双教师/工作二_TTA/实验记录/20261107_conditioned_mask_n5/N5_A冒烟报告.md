# N5-A 无真值条件掩码冒烟报告

2026-11-07。首次真实运行正常完成，工程冒烟通过；这是运行与映射证据，不是精度改善。

- 场景scene0392_00，原237895点中固定均匀抽10000点，sample原ID完整保存；没有宣称覆盖全场景。
- 仅由源p0生成1正/1负点提示，没有读取评价GT，使用官方predict_masks入口。
- worker summary墙钟11.889593秒，CUDA同步forward0.162123秒，一次forward。
- 输出logits形状[1,1,10000]、质量分[1,1]；有限，sigmoid范围[0.0045950,0.9944938]。
- logit>0掩码覆盖1690点。模型预测质量0.546067，不是真实IoU。
- 正提示点logit4.134546、负提示点logit0.805046：**负点仍被掩码包含**。提示不是硬约束，不能以接口支持负点就宣称可靠排除。该事实保留，未强行清除负点或改阈值。
- 峰值分配2,606,697,984字节（约2.43GiB），峰值保留3,038,773,248字节（约2.83GiB）。整卡实时占用与此不同，不能混称单任务峰值。
- strict加载成功，模型前后SHA均 `05ef23aacf9f87a46d82a597ae79597050ca4fb1bb9b57ecf036c9fa6ff9d637`，RNG恢复。保留原生LayerNorm逐层eps，无apex替换。
- 此次没有测重复性或编码缓存复用，N5-B先做复用等价核验再执行。

证据：[summary](smoke_attempt1/summary.json)、[运行记录](smoke_attempt1/run.json)、[输出封存](smoke_attempt1/output_seal.json)。全局seal SHA `ad2155ac9b2f7dd7b7a3136d4da36a8587f61fbfcb297d586bcf944f745fce20`，包含9个产物。官方权重/源码身份、私有依赖与全部输入/加载记录已保存。

独立saved-output工程审计已一次通过：CPU4，4.846846秒，3962项断言、68文件SHA一致；本地13份副本仅哈希核验同源。10000抽样与8个输入数组逐位重建一致，提示目标类11、正原点84916、负原点86501；620个state键/shape/原safetensors张量digest与前后记录一致，87个LayerNorm元数据一致。输出及负提示仍被包含的行为重算一致。

审计脚本[verify_smoke.py](../../conditioned_mask/verify_smoke.py) SHA `8158a7d63decab086be67455150724b6305fc42d6cde4538fe66b4f3871cc741`；[审计JSON](smoke_attempt1_audit.json)两端SHA `0009845288b775b125a1522e5ab4165dd4369b5c69712902f749455a274c9863`。没有import producer/模型/外仓，没有forward或读取GT。保存证据的一致性不是历史runtime重放；时间、显存及RNG恢复声明未再次动态验证。

下一固定效果方案见[N5-B协议](../../N5_B_语义条件掩码效果探针_20261107.md)。它已在精度结果前固定，含相同外部模型的几何池、去负点和合法负点置乱对照，不能由本冒烟替代。
