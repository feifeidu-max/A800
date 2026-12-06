# 正式 P2 后独立只读审查

审查日期：2026-11-06。审查由独立代理执行，主线程归档其返回结论。审查范围为 `feature_io.py`、`build_memory.py`、`run_eval.py`、`calibrate_and_gate.py`、`joint_solver.py` 及已有测试；没有修改冻结实现，也没有启动远端GPU任务。

**结论：该轮审查未发现足以作废本轮P2配对分割算术结果的阻塞缺陷。** 这不是所有协议均已充分实现的证明。后续失败诊断发现开发仅覆盖8/12基类、且scan-ID分组没有隔离同一物理场景的重扫描，见[追加更正](development_protocol_addendum.md)。此前对开发隔离的概括需限缩；原始正式指标仍保留，P2停止结论不变。

审查确认的主要事项：

- 查询数据路径只读几何字段，合法标签读取器与推理入口分离；57类base-first映射独立用AST对官方类别常量逐项检查一致。
- raw `segment200.npy` 的标签按manifest.classes中的`raw_class_id→class_id`映射；未知/未授权类别为ignore。
- 官方分片、共享前向、模型冻结、场景级随机状态和累计混淆矩阵路径没有发现会推翻P2结果的错误。
- B3去结构、B4固定P求X再profileP、C1 patch内坐标置乱的边界与已有实现说明一致。C1不破坏patch身份和不同patch固定惩罚，因此不能用B3差值单独证明真实几何对应有效。
- 审查代理运行27项不写文件的CPU合成检查，全部通过。这是其额外检查，不替代服务器已有36项测试产物；没有伪造新的测试文件作为证据。

## 发现的成本口径问题

`joint_solver.py`的`timings[arm]`为各计时段之和，并不是完整外层墙钟：

- 第648行附近结束shared计时。
- 第663–666行分配`output_p/active/details`，未进入该臂solve计时。
- 第668–672行进行组切片与权重准备，solve计时从第673行才开始。
- 第698–730行的接受mask和diagnostics整理，位于第697行decode计时结束之后。
- 第731行仅把shared、geometry、solve、decode四段相加。

此外，原共享extractor本身下载并聚合256维特征，成本高于纯官方预测。因此正式gates中的约1.38倍同时存在较慢参考分母和部分遗漏的分子开销，不能写成严格完整端到端效率通过。报告已明确修正；新增独立计时将用外层完整wall核实，不改正式四个core文件。审查代理没有审核或验证该新计时工具，不能把待完成工作写成审计通过。

## 纯原模型计时应遵循的边界

官方 `GFSSemSegTester.one_regis_test` 采用GPU float32的 `[N,57]`概率矩阵，逐片段collate/搬运、原模型logits、softmax、`pred[index] += prob`，再max、最终整型预测回CPU、inverse。官方test loop没有autocast，不能因为训练配置`enable_amp=True`而额外开AMP。

同一场景的稳定随机上下文必须连续包住`prepare_test_data`和全部前向，不能预处理后重新播种。纯source与原共享输出若有差异，必须核对point_id、类别及累计概率margin；只有证据支持时才归为近并列或float32行归一化舍入，不能把任意差异叫浮点误差。

官方tester的原meter开始于DataLoader输出之后，结束时包含GT指标与日志，不能直接当完整推理成本。补测需要统一从预处理开始到原点预测CPU输出结束，GPU事件记录子阶段，外层边界同步；GT、已有预测读取比对、哈希与结果写盘置于计时外并单列。原模型路径不保留256维特征；联合路径则必须包含方法实际需要的特征提取/下载/聚合与完整求解函数开销。

已授权的补测是固定方法的成本审计，不是新的参数搜索或P3扩展。最终结果以实际计时产物为准。
