# GPU1真实接入与第四、第五注册并行执行记录

2026-11-08。用户新增GPU1使用权，最终关注HM提升；原始协议及科学选择规则保留，设备与并行安排见[补充记录](../../GPU1接入与双卡并行执行补充记录_20261108.md)。

## GPU1接入已验证

新版本全部写到独立远端路径，旧GPU7运行代码未改。原环境CPU设备/异常状态恢复检查3/3通过，耗时0.081秒；本地调度路由mock9项通过。真实CUDA检查确认CVD=1、PCI_BUS_ID、进程内cuda:0，对应GPU UUID `GPU-432d3f3f-18ad-2345-f164-ef7b0bbac83d`，A800-SXM4-80GB，最小平方和结果5.0。该检查不加载模型、不读取GT，不代表数学效果验证或跨设备逐位一致。

新manifest为远端`plans_v1/regis5_code_manifest_gpu1_v1.json`，SHA256 `0689daed3099eac44d8f38f03299f42bf02cb9e5ce0e6f8c666a250a2be4e8ee`。

| 独立远端成员 | SHA256 |
|---|---|
| gpu1_runtime_v1/cache_runtime.py | 72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7 |
| gpu1_code_support_v1/build_support.py | 022dbf51db09d8a24a5137bd825a2b0a94c737a3eeebf607ae608b4f89b12bc5 |
| gpu1_code_v1/run.py | cb4b808eaa205b9f089e165ef24a0c6076937794af4a1258e2a08d14c21b58d0 |
| gpu1_code_evaluate_v1/evaluate.py | da67622c96441e33065784c77e95aaf8f6e40a65edd8e1acc8e08a260de13c5a |
| code_dispatch_gpu1_v1/dispatch_gpu1.py | e23b5e55e317d288226e72a71c364a4b5aa22b5d3fc945536ee4c9f690757529 |
| supervision_gpu1_v1/supervise_gpu1.py | 7d947687e58cbb4a0d61d9c937be614d8355e2e3cae3b0360554f0007d9e2a39 |
| plans_v1/bind_phase_gpu1.py | 6f8d2198fac63847dda5b627d7d400f23907f9659a2da2937fe6ea05d279d310 |

GPU1版本支持、选择查询及评价执行器与原版本逐行差异仅为新设备运行helper摘要；helper真实检查设备1并记录physical_gpu=1。阶段绑定器对应新文件路径，CPU评价仍空CVD。源账本、第五注册完整312计划、原协议SHA保持原始值，不宣称设备变更后所有输出逐位相同。

## 第四注册GPU7

完整支持建库完成：7109唯一点、236训练扫描、190物理房间；Base1529点、Novel5580点，57类全部覆盖，每类2–5物理房间；7280出现次数，去重171。源模型state `2da7141a2ff4db5018f3577a0b36241bb9976a7d9205ab106cb17a66dfc3c76a`。支持源前向4494片段，2136.783746秒，未更新源模型、未读取queryGT。

支持选择完成：1710次OOF闭式求解加3正强度终拟合和1零更新终拟合，共1714次；9温度，11.751953秒。源加权OOF NLL为0.7407724342017483。

| 分支 | λ_rel | T | α | 选中OOF NLL |
|---|---:|---:|---:|---:|
| linear | 0.01 | 0.0606978052413814 | 0.4 | 0.7063489230651274 |
| random_linear | 0.01 | 0.06250337330118515 | 0.4 | 0.707471041902368 |
| random_relu | 0.01 | 0.07376209146978921 | 0.2 | 0.7166100044453745 |

查询预检完成，14.333010秒、9片段；源/zero精确一致，invalid特征0，模型前后state同，新拟合/温度拟合/源更新0，queryGT未读取。完整seed20261106运行已手动启动，driver1191401，预算内10800/外10830秒；首轮监督确认推进。尚无第四注册完整评价HM。

封存与绑定：

- 支持seal：`f60c9785cc8fb87dcfa9cece5075d7f3cf1b78c54248100c919ff58805e68570`。
- 选择seal：`51012e08c0bf31644c4e940032865f77f02aa333786546d55e0499336761c9ad`。
- 查询预检seal：`b5e2d902508fe377594401a649718d18b2b7f89d2403af049edf8e0919c787e3`。
- selectbinding SHA：`62e389f132d48fe91c2123b1abf6be2c1c96e2dd14ba8c71b666fb57b734a99d`。
- querybinding SHA：`406e88a21b024ec3ff18a506cdacdd1ea2d9c32df17546c32422f1aa5e05e681`。

三个完成阶段各6个封存成员已下载到独立目录并核同。完整预测完成后先取真实seal核验，再由主控手动运行seed20261107，两份封存齐后才独立CPU评价。

## 第五注册GPU1

真实支持预检完成：scene0000_02、16授权点、3片段、13.807402秒，fit0/update0/queryGTfalse。运行记录physical_gpu=1，模型state `2330454cba5a174b18c061fd69331c52c48a75195848d5fb2ace2f70d49a9908`，对应本注册完整双教师学生。

支持预检seal `1275061cc6ea6d5663770650ccd79dfc0d49c5e6f23d0c0f158f655657ce5c03`，6成员已归档核同。完整支持建库由主控手动启动，运行名`regis5_support_full_seed20261106_attempt1`，driver1196898；GPU1、CPU4，内7200/外7230秒，独立gpu1.lock。probe确认alive、error=false，scene0000_02开始片段前向。完整点数、房间数、选择参数和新HM尚未知。

成功后使用新GPU1绑定器及新manifest核支持seal，手动select→querybinding→查询预检→两个完整预测→独立CPU评价，不能复用其他注册判别器或提前读取GT。每阶段真实终态后由主控手动启动下一阶段。

## Markdown大小处理已完成

4份长文拆分为短主入口及可复原分卷，原始SHA、分卷顺序和每卷SHA保存在各自index.json；重建原始字节与SHA全部一致。没有改动sealed输入，未重复1895成员保存审计。通用报告器今后自动拆分明细，单md严格低于240000字节。最终工作区656份Markdown中超限0，最大199394字节。后续更新同样检查大小。
