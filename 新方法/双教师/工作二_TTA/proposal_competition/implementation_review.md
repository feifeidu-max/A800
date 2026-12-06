# N2-3D部署前验收与当前状态

2026-11-06启动的迭代，实际实现与运行跨至2026-11-07。方法规格见[N2-3D固定计划](../N2_3D_提案竞争实验计划_20261106.md)，无新增网格。

## 输入准备

- 最终prepare SHA `f3965e8a80ac20541cd4c0a4c7fe101016687ee387d12ba859c0e1bf3b8b72ed`；test `a5af1709617a679d8d4407f8a40d93a8ccfa10f479e91af4965fa8b24a47646d`。
- 本地11tests通过2.346秒，服务器11tests通过0.968秒；此前Py3.8不兼容的5通过/2失败记录保留于[工程问题记录](preflight_incidents.md)。
- 独立增量审查通过：Py3.8、真实NumPy scalar/array受限解码、首manifest与timer竞态已修复。DC仍weights-only CPU；proposal只用固定受限解码，无普通pickle回退。
- 固定7dev、DEV/commit/query SHA、原coord逐位比较、实际K0..100、不补齐、不丢空场景、全部输入前后hash与来源partial标识均保留。
- prepare已手动启动：driver PID2292795，提交时间戳1793982959.6662838；CPU4线程，300秒内部＋330秒外部上限，独立输出`runs/prepared`。该阶段不读任何GT。

## 方法与对照

- run_competition SHA `0750a4d0822a3795f3faf48c5cf755a115473e49c7cb0f027688c5873fb39576`；test `50a67f1ae727950f624212cb927ba498f252fe9bdae95d2654c023eaeeb8e9c8`。
- 本地主线程独立10tests通过1.166秒，服务器10tests通过0.318秒。
- 独立静态审查通过，固定数学、单点重叠冲突、去空去重、单/双候选交换、7输出共域及先封存后GT顺序与计划一致。
- 5/7门针对最佳普通对照和DCshuffle；不后验新增单独greedy5/7。主候选累计指标必须胜最佳对照，因而也必须胜greedy。
- exchange至多20次局部搜索，较一次greedy增加计算；不声称全局最优或实际等耗时。DCshuffle只检DC点对齐。

prepare已正常完成，真实CPU10.2534秒，7/7输入冻结，未读取GT或生成预测；manifest SHA `cf45b9787ab47d6bbf921d930fd4488b19e0e72d525fe84273702de61777f2fd`。源与cache路径的符号链接解析如实记录在manifest；文件名/scene白名单仍为7个开发train扫描，目录别名中的val不被用作数据split判断。

方法probe随后由agent手动启动：driver PID2299350，提交时间戳1793983119.5714493；CPU4线程，1200秒内部＋1230秒外部上限，输出`runs/probe`。脚本不自动串起下一任务。方法probe已正常完成，内部墙钟3.9631秒、driver4.0711秒，固定decision=stop。7scene的exchange均未改变same-cost greedy，main base开发IoU+0.2231点但低于probpool+0.2704点，DCshuffle差异仅+0.0135点且只有1/7scene净修正正。未解锁或开展额外效率/正式评测，详见[执行报告](../实验记录/20261106_proposal_n2/N2执行报告.md)。旧cache历史来源不完整、未恢复ISB权重的局限保持不变。
