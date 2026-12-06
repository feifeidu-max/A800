# 独立Sonata表征探针

状态：N3-A可执行性和N3-B1缓存完整性通过；N3-B2信息比较**stop_B2**。这套固定投影读出没有合格的外部融合配置，保留资源与完整结果，不继续调层/温度/网格。

- [冒烟报告](../实验记录/20261107_foundation_n3/N3_A冒烟报告.md)
- [B1/B2运行记录](../实验记录/20261107_foundation_n3/B1_B2执行记录.md)
- [完整B2结果与停止解释](../实验记录/20261107_foundation_n3/N3_B2执行报告.md)
- [固定计划](../N3_B_独立特征缓存与信息探针_20261107.md)

核心文件：smoke_sonata/test_smoke（单景适配）、cache_sonata/test_cache（同7135支持点/244scene独立特征）、readout_probe/test_readout（12融合+4pure、support-onlyOOF校准）。dispatch与supervise逐阶段手动运行，禁止自动把失败阶段串到下一阶段。

真实成本：smoke成功13.356秒；B1 GPU7 75.852秒、244forward；B2 CPU4 121.331秒。都不是正式全量部署时延，不能用这些数字宣称历史≤2倍目标通过。

数据与来源：官方Sonata独立资源，已核代码commit/HF revision/官方权重SHA；官方自监督配置含评估场景无标签曝光。无queryGT拟合、无锁定/正式val访问；原sourcecache不变。1088→256有损投影与source256→256旋转只匹配输出维度，不等信息。

审计：smoke40项通过；B1支持逐行/7dev映射/244commit与529文件hash通过；B2 12245项、42封存产物/81hash、119CM/112纠损、OOF统计/T全部一致。审计不重新拟合/前向，范围与限制均记录在JSON。

[紧凑归档](../实验记录/20261107_foundation_n3/archive_download/compact_evidence.tar.gz)327文件、46918403字节，SHA `5455a9cb474dbd58c819f43590f754e5078e9a882d2869891cde091297388ab9`，逐成员验证通过且不解包/执行。273个feature/score大文件保留服务器并由manifest/seal绑定；不在归档里的下载权重另由官方SHA和下载receipt追溯。

远端根：`/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_foundation_20261107`。首smoke失败与预算竞态修复前源码保留；旧joint/selective/N1/N2目录未改。
