# N7-A 首次工程冒烟记录

2026-11-07，attempt1。结论：**未通过，停在CLIP文本接口阶段；没有生成完整场景语义分数，没有精度结果。** 此次失败不能用于判断N7互补假设有效或无效。

固定程序版本：smoke `45f735c757ec85012ad507c5e5c641e47f0cd5d2ab2388ab49e460722670779b`；test `62f2da821cba48de550722cd1b91fca74a67828176a4c60749fd9b47c2aeaf4a`；prepare `b4539ec12a8bd5b702dfd9db049518abd173d84327b754710d19138724acb801`。私有runtime共20文件，manifest SHA `1ee0145e9bda86c0c2c5fea11c9d0feebe3c11aa0439954143148640f2bfa0bf`。本地10项合成CPU测试3.008秒、服务器Torch2.1同10项2.501秒，均通过；这些测试没有覆盖此次完整CLIP部署错误。

首次执行GPU7、CPU4，内部180秒/外210秒，driver PID2934182、child PID2934184。实际worker在7.900643秒记录failed，dispatcher8.704104秒结束、rc1。监督下一次60秒轮询显示的68秒为启动至观察终态时间，**不是实验实际运行68秒**；监督器后续已改为终态采用job.elapsed_seconds，原attempt1日志保留。

已生成的证据：

- GPU体素小例6点/3体素，每点恰一次、坐标映射一致，mode4均值与NumPy参考最大绝对误差 `1.1920928955078125e-7`，producer记录passed。
- 固定legacy权重完成受限CPU读取，413键全部分配，410骨干/适配器键实际载入，3辅助项明确封存。
- 场景几何预处理输入、模型前状态已保存。
- 在 `official_CLIP_B16_text_only_GPU7` 阶段捕获 `RuntimeError: Method 'forward' is not defined.`，随后failed。没有完整文本编码回执、完整场景输出或output_seal。

首次runner只保存异常类型和文本，未保存traceback。随后在固定JIT权重上进行一次CPU只读方法检查：CVD为空、同句柄核size/SHA、没有encode/GPU调用或图修改，复现了确切报错。旧代码用`hasattr(module, 'graph')`及`.graph`遍历子模块；Torch的graph属性内部固定取forward，首个无forward子模块为`visual.transformer.resblocks.0.attn.out_proj`，其实际方法列表为空。改为按`_c._method_names()`枚举实际方法后可读取407个方法图，原encode_text存在且设备常量为cuda:0。证据见`preflight/jit_diagnosis_attempt1.json`。

后续工程修复只替换方法枚举并补错误堆栈，加入含无forward子模块的合成回归；不修改官方JIT图。原attempt1输出、日志与代码均保留，修复仅新attempt；模型、词表、输入和科学门不变。支持缓存启动门保持关闭。

本记录根据producer保存产物和job终态整理；失败产物没有经过完整成功结果审计，不冒称已经独立验证完整模型链。
