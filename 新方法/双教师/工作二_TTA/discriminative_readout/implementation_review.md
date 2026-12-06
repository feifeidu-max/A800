# N1部署前审查与启动记录

2026-11-06。只审查新目录`discriminative_readout/`，旧joint/selective方法与结果不变。

- 主线程独立重跑本地8项CPU合成测试，0.578秒，全部通过；服务器Python环境同8项0.225秒，全部通过。
- 独立审查确认：physical-room留出每折重估class/room权重、scaler、均值/Gram/类内协方差；ridge与LDA公式、缺类失败、支持OOF温度、28融合与7纯读出隔离、预测先于GT读取，未发现阻塞。
- 实际缓存生产schema与探针匹配。每类至少2个支持物理房间，当前完整留房间协议没有单房间缺类的先天问题。
- 发现的缺口：core只校验输入内部自洽，未固定开发run与bank manifest根SHA。修复在dispatch：固定此前已审计本地快照的bank/dev/selection三份根SHA；已与服务器实文件核对一致；提交前和worker启动前均强制检查，写入launch记录。独立增量审查通过。
- 两份core保持冻结：run_probe.py `1d6b409501d57779350e8998d12d3fcb8ab93d17a999b66b136071ff74989e5a`，test_probe.py `b7aca998fb9f1185a6df84f33a083260e3d86aca3fcf0d963b9c7c692afd8f9a`。dispatch最终SHA `c1e24c6fcacbb1927c4606600f006e2eade244bcc54dd9f8a9bac626fd99f614`。
- 真实任务已手动提交，远端driver PID2133979，提交时间戳1793978969.8380344。输入固定为selective的bank/dev，输出独立`work2_readout_20261106/runs/N1`。CPU4线程，内部1800秒和外部1830秒上限，不使用GPU。
- 监督每60秒中文状态，显示真实阶段进度/阶段ETA，CPU任务的GPU与显存标为不适用。它不自动启动下一任务。

这些是工程检查，不是方法通过。raw-cosine控制与标准化后的判别器有预处理差异，当前不能据比较单独归因协方差。支持标签已参与源模型训练，base训练开发只验证基础安全性；累计多机制开发选择带来偏倚。支持OOF温度选优后的NLL也只是校准开发量。没有打开锁定7扫描或正式val，没有实际收益结论。
