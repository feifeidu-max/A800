# N11-C：完整合法支持投影缓存的固定协议

2026-11-07。首次全支持投影缓存运行前冻结。N11-A实际捕获与N11-B两个大场景工程及独立保存核验已通过；本阶段仍不读取标签、不拟合、不评价效果。

## 放行前置

新缓存只有在固定scene0078_02的后验CPU算子测费完成后，才由主线程手动启动。该测费仅用已保存source_prob argmax作工程伪目标，每点权重1、λ=1，预算120秒，不能形成精度结论或正式OOF模型；失败不自动改超参。全支持缓存和191折不是自动流水线。

N11-B已核的summary/seal/audit分别为：

- summary `9fbb4e88aa94b905bb4b52c1d1b784e51e260c5e79bb16833d42f690a7bb1fcc`。
- seal `7dcec74d0efb95113843aa0e38a4db4e374ffae0b49675f06e0d9d9fd3b144d5`。
- audit `a7757a29c835ffe55bbd8ef6b51531e5b1755d244de49008d88d5d51b833762a`，passed严格为true，核验器SHA为`1a4b26159421c8b690cbcbe80b6d9bd9e8c4796b560b753d7e81162fe0a8b45b`。

不能用任意passed JSON替代本次身份绑定；审计out_dir为原本地路径，不据路径字符串伪装成另一次审计。

## 数据与模型

冻结7135唯一授权中心，237扫描、191物理房间、57类；bank及manifest SHA继承N11-A/N11-B。只从bank读取scene/point_id/coord，不解压label/patch/feature。原场景只读取coord/color/normal，transforms全−1占位、进model前去标签，所有57类继续输出。

模型固定权重、eval、参数/buffers、config/source SHA、场景seed、官方完整fragment recipe与N11-B一致。每fragment一次完整前向，实际选中行末层输入捕获、重演门、全raw覆盖、访问聚合与输入/RNG状态检查逐项保留。不得用mean feature或mean logits替换逐visit预测。

固定base2/novel90基、原始span双SHA和源锚定受限模型`z=z0+Bη`不改变。正交补冻结；不宣称完整512后验严格等价。

## 全量顺序与复用

按scene升序覆盖全部237扫描。只有已经完成并独立核验的scene0152_02与scene0078_02复用N11-B的projected.npz/parity.json/scene seal三个文件；复制前后逐SHA核对，记录reused_from及原producer身份，不冒称本次重新前向。其余235扫描新提取。

所有场景共享同一个加载的源模型。逐fragment即时保存状态凭证，逐场景完成即提交NPZ/parity/seal，异常不删除既有证据、不拼接未完成全缓存。旧B和A产物不覆盖、不回写。

每scene保留12字段：projected_base、projected_novel、source_logits、bank_row_index、fragment_index、point_id、local_index、visit_count、selected_bank_row_index、selected_point_id、selected_visit_count、source_prob。点级中心行号汇总必须恰7135、无重复或遗漏，各原点访问至少一次、source概率完整。

## 固定资源硬门

- GPU7、4 CPU线程，内层总墙钟**3600秒**，外层**3630秒**。
- 启动前输出所在磁盘可用空间至少**8GiB**。
- 本缓存全部NPZ累计大小不超过**3GiB**，包括复用场景，不通过截断、低精度替换、删除访问或追加预算补救。
- 每片投影/量化/末层重演与N11-B同样检查：atol=rtol=1e−5、argmax0、softmax误差≤1e−5；selected聚合对完整source抽点误差≤1e−6。
- 输入文件与原模型身份、前后RNG/backend一致；basis固定不重新选择。

这些是工程门，不是方法效果门。每scene保留初始化/准备、完整source、捕获重演、投影、聚合、I/O、访问量、缓存字节与峰值资源；全研究成本不能只报缓存后拟合时长。

## 完成与停止

总seal精确716项=5root(runtime/state/input_identity/head_state/basis)+237×3scene(projected/parity/seal)。seal及summary/run/progress本身在artifact集合之外。成功写后检查deadline与完整身份，才标full_cache_completed=true；calibration_allowed=false，不自动拟合。

任一工程门失败记不完整并保留attempt，不自动扩预算或换缓存表示。新attempt需保留失败版本、先证实具体实现错误。本阶段不读取7locked、正式312val或任何真实查询标签。

完整缓存成功并核验后，才能冻结全支持MAP/Laplace的正式权重总量、先验、收敛、计算预算、积分一致性与效果门。N11尚无真实后验精度结果，正式双seed验收目标保持不变。
