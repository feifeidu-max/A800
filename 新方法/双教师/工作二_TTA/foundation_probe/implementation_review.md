# N3-A冒烟部署前检查

未运行真实forward，以下仅为部署前事实。

- `smoke_sonata.py`冻结SHA `d11e1b7d1a0f19b364d9ffb50898b1545b1b525b23109f1fa07186886e2f7c1d`；`test_smoke.py`冻结SHA `ce35913fb0e960a040bee657c596b3dc6dc6f44f5a61894213ca4269d5f3ba8b`。
- 本地主线程独立7tests通过0.369秒，服务器Python3.8独立7tests通过0.160秒；测试不导入Torch/官方模型，不将此称为CUDA兼容通过。
- 权重与config服务器sha256sum匹配官方/固定记录。官方源码保持不改；source受信前校验12runtime.py及无额外py/pyc。
- 固定`scene0392_00`全237895点、180秒、CVD7，GPU7专属共享锁由dispatch持有整个child生命周期。外部210秒保护只终止本次进程组。
- 启动前GPU7整卡读数：0%利用率，8958MiB已用，81920MiB总，72265MiB空闲，UUID `GPU-dba07b47-cd1f-ee6a-5831-9da05744791f`；该读数不是本任务显存，不杀已有进程。
- 官方模型eval仍shuffle_orders，runner固定RNG；显式eval/frozen/inference_mode；参数bufferhash与BN专项前后对比；层级1088和原点inverse逐级检查。
- 无损特征输出grid_feat+inverse，原点N×1088通过索引恢复，不需要重复落盘同体素特征。无分类结果、无GT读取。

独立适配审查完成后，首轮真实冒烟7.641秒在CPU配置检查失败，依赖导入已通过但未forward。诊断与严格6extras适配见首失败记录和N3-A报告。第二次新stage已通过真实全景前向：13.3557秒，160916网格/237895原点/1088维全finite。模型453状态前后相等，BN_modules为空。独立CPU40项/1.798秒验收全部通过，raw-grid逐点误差0。

第二次代码SHA dd714623e44d8bd37ff25c4704ad6eb03788b4ca1545aece166fd896ccae9b86，test4f48295c51ff326a89dfd752c7af6f316cd0e1dccdf22289dfb37ce39dbbcb45；服务器10tests通过0.160秒。首失败源码保留code_smoke_attempt1，官方代码不变。后续B1另立cache文件，不改完成的smoke。
