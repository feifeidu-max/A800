# N4 固定关系迁移探针实现验收

2026-11-07。此记录只证明实现与运行条件的验收，不代表研究假设有效。固定科学协议见上级目录 `N4_跨类别支持关系学习探针_20261107.md`。

## 已完成的验证

- 实现作者本地可信 `python -B`：9/9 CPU 合成测试通过，1.659 秒。当地 `python -I` 导入 Torch 因现有 `typing_extensions` 缺失失败；未修改或安装环境。
- 主线程服务器现有 pointcept Python 3.8，`python -I -B code/test_probe.py`：9/9 通过，0.506 秒。含 Python 3.8 兼容、三模型参数量与训练重复性、episode 全局房间隔离、整房间候选排除、房间等权、八输出封存后评价、对照并列规则及预算 finally。
- 独立代理静态审查：固定 run/test SHA 精确匹配；指定训练、数据、评价与预算边界未发现阻塞。审查没有运行真实数据或重复合成测试。
- 调度器原版发现一项阻塞：子进程启动后 `save(state, info)` 异常会提前释放 GPU 锁而未清理子进程。原版保留为 `dispatch_probe.preflight_v1.py`，原 SHA `27cb706c2fb6050cddc6849108e044d6738ab6d107236c67c3d337ffc723e565`。
- 主线程修复：锁内 `try/finally` 覆盖子进程创建后的状态写入与等待，异常或超时先对自己的进程组 SIGTERM、等待，必要时 SIGKILL 并回收，再退出锁作用域；已退出的子进程只回收，不发信号。
- 服务器 `python -I -B code/test_dispatch.py`：3/3 通过，0.007 秒。状态写入故障测试启动临时 CPU 子进程，在写入失败后核验发终止信号时临时锁仍持有、子进程已回收、最终锁可再次获取。另两项检查超时升级和已结束进程不发信号。

## 冻结文件

| 文件 | SHA256 |
|---|---|
| run_probe.py | 898513ce9a39d7064f41c4abbe22bf14bada94dea43d37f7b9a16cead31083f1 |
| test_probe.py | c719dbb8304b44a94c14755a319608547c538cb55d0312be16eb5fc7be130f20 |
| dispatch_probe.py | e7666f1fcef52c066627c7a91271051a844f8b0ab050d3dfd9f0f0436ce65e2f |
| test_dispatch.py | bc5eeccf957895ab84c923d746c58bf9b74c106f19c5efa6e94c44a8e913b8a9 |
| supervise_probe.py | 27a3569adabe29c52cf18d366e6d321783c7099c380f31060972d6c943733f42 |

调度修复的增量独立审查已返回：无阻塞项。已核对两个新SHA、原快照及未变科学代码；未重复执行测试。主线程随后手动启动真实实验，调度器PID 2664359，仍使用固定900秒内部/930秒外部预算。实验科学设置未因工程修复改变。正式运行状态以远端 `jobs/probe.json` 和 `runs/probe/run.json` 为准。

## 结果接口

两 seed 各一个 `seed_<seed>/predictions.npz`，含四分支 `scores[4,5544,57]` 和 `predictions[4,5544]`，顺序为 raw cosine、线性关系、特征映射 cosine、主非线性关系。候选池7073行不是逐查询房间实际候选；后者在 `candidate_room_indices.npz`。

两 seed 全部输出与模型/训练记录共18个产物一次封存后，评估器重读授权 bank 的5544行标签。`evaluation.npz` 的 `cm[2,4,57,57]` 前12个真实类别行应为零。`summary.json` 的继续条件只针对关系模块未训练类别的支持库诊断，不能报告为正式语义分割 HM 或基类保留。
