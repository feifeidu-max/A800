# N2输入准备器部署前测试记录

真实准备阶段尚未启动；本记录保留部署前工程失败，不与方法效果混淆。

## 首次服务器测试

服务器pointcept Python3.8.20，运行`python -I -B test_prepare.py`：7tests，5通过、2失败，耗时0.209秒。

两失败为：

- `test_synthetic_seven_scene_freeze_and_provenance`：main返回1。
- `test_real_sha_gate_and_posthash_mutation_failure`：期待后验hash变化提示，实际先遇到`'PosixPath' object has no attribute 'is_relative_to'`。

原因是Python3.8未提供该Path接口，非真实数据异常。v1prepare SHA `689348350f122de2a375c8431a21fe5dfef3a0fbcfac3793dd734855e33e93f3`，test SHA `175adf07137daf43568499e3183ef656f24ad430b8b9edb0d2cc61de7d87e481`；远端副本留存`work2_proposal_20261106/prepare_v1/`。作者已将路径包含判断换为等价parents判断，本地7test重测通过，但尚未完成最终服务器复测。

## 实际序列化格式阻塞

输入审查进一步指出：真实ISB conf使用NumPy标量，默认Torch2.1 `weights_only=True`无法直接加载；原fixture全Python float，没有覆盖该实际格式。不能放宽为普通pickle/`weights_only=False`。当前正实现proposal专用受限解码器：仅识别torch zip中唯一data.pkl，精确NumPy scalar/dtype/ndarray构造白名单、拒绝所有persistent ID和未知global、无解包、大小上限及数值schema检查。DC32张量继续使用`weights_only=True,map_location=cpu`。新增NumPy标量/数组和未知reduce拒绝的合成测试。

这是读取旧数据格式的兼容处理，输入标签权限、算法、候选或评价网格不变。最终prepare SHA `f3965e8a80ac20541cd4c0a4c7fe101016687ee387d12ba859c0e1bf3b8b72ed`、test SHA `a5af1709617a679d8d4407f8a40d93a8ccfa10f479e91af4965fa8b24a47646d`。本地11tests通过2.346秒，服务器Python3.8/Torch2.1同11tests通过0.968秒。

另发现并修复首次manifest preparing写入与超时线程使用相同临时文件的竞态：两者同RLock串行，超时退出放finally保证终止；首次写延迟与计时器重叠、终态写失败均纳入合成子进程测试。无真实输入阶段在修复期间运行。

方法实现未变：run_competition SHA `0750a4d0822a3795f3faf48c5cf755a115473e49c7cb0f027688c5873fb39576`、test `50a67f1ae727950f624212cb927ba498f252fe9bdae95d2654c023eaeeb8e9c8`，本地主线程10tests通过1.166秒，服务器10tests通过0.318秒。静态审查符合固定计划，无阻塞。
