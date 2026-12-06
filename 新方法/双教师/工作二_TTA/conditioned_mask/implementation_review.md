# N5-A 工程前置记录

2026-11-07。所有记录均为真实操作；模型前向尚未运行。原始官方代码/权重与旧失败输出保留。

## 私有扩展构建

固定torkit3d commit `235ecf60497271136f5552cb45bb7cf75ab1cb09`。归档56329B，SHA `a59c8eedfdfbb60ae263c1ef7e0a440dd14249f20560ee811051e9cc11a4e281`，62源码文本118436B，完整回执SHA `5729518644a822fb7068924d5c94f5c3b8af12c5e1f8b8b66040a3c72cffbe60`。独立源审无构建阻塞，没发现外部下载或自定义安装命令。

私有构建脚本首审发现异常清理只看pip父进程，可能遗留ninja/nvcc后代；原版保留build_private_torkit.preflight_v1.py。修为按精确进程组非Z/X成员判断、TERM等待/KILL升级、最终回收直接child。服务器真实子进程测试1/1通过0.234秒，增量审查无阻塞。

- 修复builder SHA `127c7d7d3820118844efcf5d1267c822e36d071f18e89e9c708a8da04333fc96`。
- 测试SHA `9ff1591996ec30d9a9e68749e7ac27dc89e19a958ef175fd4b0a69cea85431a7`。
- 构建实际成功：101.468898秒，CPU4、CUDA11.8、GCC11、架构8.0，无GPU前向，no-index/no-deps/no-build-isolation，只安装到任务私有target。
- wheel SHA `09295d118b62872dcbb5f2eec2f0f841202ea363c462d7ac24aae3a2f80c1592`。
- dependency_manifest SHA `f55f71f71c883ab5e32e48975f38f2dad879b80e6cad26e1435567a8383b4ab8`，35个py/so文件，statuscompleted。包动态import尚待冒烟，不能把编译成功当模型运行成功。
- 远端构建 `work2_conditioned_mask_20261107/build/torkit_attempt1`；私有target `dependencies/torkit3d_235e_v1`；原pointcept site-packages未修改。

## 运行副本回执差异

prepare_runtime首次服务器执行失败：official source receipt SHA mismatch。它在复制官方模块之前拒绝，未执行模型。

独立比较实际字节：本地回执10039B、267个CRLF、SHA `be350f87cdc205b1d0f73c758f82f2fd99d8c01ad652a9276d157209cb95a342`；Linux生成回执9772B、0个CRLF、SHA `98640f6dcaa9e2ee6a6449e173cd3b6ddfd693033f6a6b11bf76829fe9f9370a`。两者JSON完全相等、LF归一后逐字节相等；各官方源文件不变。

修复只传送已冻结本地回执字节，保留服务器原件为assets/official_25f4_fb2c_v1/source_receipt.linux_generated.json，本地差异原件为conditioned_mask_assets/metadata_v1/source_receipt_remote_v1.json。未放宽RECEIPT_SHA、未重写官方源码。第二次prepare成功，9文件，仅三文件添加future annotations，其他逐字节不变，executed=false。

## 冒烟实现验收

首版prepare/smoke/test分别SHA：

- `1ec55066d00e5cc4c9806ec192f8e17c2da5425487e9d493794a80d5240fe6dd`
- `dd2d60aa1ad6a1d7a2ff23fa0db22e0628d704ae6a95c6e58e0492bb33989d74`
- `d6a3f00f13d65cbffe97d8df5f8faf9bf8915effddf3648caf1b7f15143d7a36`

本地8测试0.498秒、服务器8测试0.284秒全部通过。独立静态审查发现成功提交阶段跨180秒可能绕过内部硬门：锁内只在写入前检查，写入跨deadline后completed可让watchdog退出。原版三文件保留preflight_v1。

修复后在全部成功终态写完时再次查deadline，并用success_verified防止watchdog依据暂态completed放行。新增测试分别延迟summary/run/progress成功写入跨deadline，均要求rc2和明确budget_exhausted。本地9/9通过1.937秒，服务器9/9通过1.520秒。新smoke SHA `be782de27468cc53b84bc36c29e17ab1d68b3ad7ae419fb6ff71262d6be97765`，test SHA `c24cf0ad67caddd60125c3dc383716a02d1f69511b615adfcd5a346be754def5`；prepare不变。增量静态审查无阻塞，已手动启动smoke_attempt1，driver PID2776259，submitted_unix1793997222.4631894；内部180秒/外210秒，后台只读监督已挂。结果待终态，不把启动或测试通过当真实forward成功。

## N5-A真实终态与B准备

smoke_attempt1已真实rc0完成：summary11.889593秒、forward0.162123秒，10000点有限输出；完整报告在实验记录/20261107_conditioned_mask_n5/N5_A冒烟报告.md。独立saved-output工程审计进行中。负提示点仍logit>0，作为模型行为局限保留，不改阈值。

N5-B方案已通过独立方法学预审并冻结，作者正在实现run_probe.py/test_probe.py。已先独立审dispatch_probe.py与supervise_probe.py，未发现阻塞，SHA分别 `c38cbdc17092245129e3059575e561623cda7dcc3521dc68819f5456ea96b298`、`fec9d6349e656df13e223d1836827a4c0ee449dc5dab90e6dbb767bc07cd6f38`。两脚本已部署，固定900/930秒、GPU7锁、五项输入根身份、八个CLI参数及手动下一阶段；B已冻结：run_probe.py SHA `6d08808d7aba8456119beeb81b9bc024a53c42b6e554e0a68e83eac961920103`，test_probe.py SHA `8c468d0b72f843013ad55fd7e43ff27a86b15489f4bd059e9e3901e0856549a2`。本地9/9测试2.201秒、服务器9/9测试0.957秒通过。A helper未改变，49产物exact seal测试、最大合法置乱穷举对照、统一57类后处理、allclose与threshold复用门、全原点强对照判据及最终deadline已覆盖。独立主代码审查无阻塞。主线程已手动启动真实B，driver PID2798851，submitted_unix1793998131.9914248；GPU7/CPU4、内部900秒/外930秒，后台中文监督已挂。结果待终态，不根据运行中数据调整协议。
