# N6-B单视图外部语义信息探针执行报告

2026-11-07。真实首次正常完成，固定结论 `stop_N6_B`：原定conf0.25等设置下检测数为0，没有形成可回投的外部语义证据。不会降低阈值、换视角、改词表或挑实例救回该版本。

## 实际运行

system Python3.10、GPU7、CPU4，完整57词表文本编码一次、官方eval warmup一次、语义图像推理一次。worker9.672779秒；runtime7.341148秒、文本3.993594秒、warmup0.202508秒、图像推理同步0.038312秒。两次图像输入张量均[1,3,640,640]（warmup及实际）；有效原图仍固定640×480，经retina mask回原图域。峰值分配1,259,340,800字节，峰值保留1,543,503,872字节。

所有数据先封存，再读取source probability和既有合法base标签。主程序正常完成不等于语义信息有效。

## 结果与固定评价域

- V（几何可见原点）=32845；其中合法base评价点28345，实际出现base索引1/4/6/9/10/11，共6类。
- C（至少一个检测覆盖的原点）=0；合法base点也是0。因此C宏/微准确率为**未定义null**，不能说C准确率0。
- V内外部所有点均无证据-1，按预定规则计错，external及标签错配负控macro/micro均0；这是无覆盖的计分结果，不是已生成类别判断全部错误。
- source同V的宏准确率96.908005%、micro98.786382%。这些是单场景同域base accuracy，不是全数据mIoU/HM。
- C至少1合法base点门失败，C相对source/错配+1pp门失败，V宏/微不低source门失败，固定stop。

## 解释范围

零检测证明这套固定渲染、词表、模型和阈值的完整输出链未提供可用外部标签；它不能单独证明模型完全没有语义信息，也不能把失败唯一归为43.52%孔洞或合成域差。没有保存pre-NMS候选分数，因此不能区分低置信拒绝、类别本体/近义竞争、检测覆盖偏好等因素。当前只做不重新前向的接口检查与保存证据审计，确认是否有明确实现错误；科学协议不改。

主checkpoint是固定官方Module pickle、Apple文本受限weights_only加载，四处离线改动均在新runtime副本，未改原pointcept/system包。必要set_classes/fuse/重参数化和warmup计入记录；模型状态比较起点在初始化后。

## 证据

- [固定N6-B协议](../../N6_B_单视图外部语义信息探针_20261107.md)。
- [真实汇总](semantic_attempt1/summary.json)、[封存](semantic_attempt1/prediction_seal.json)、[计时](semantic_attempt1/timings.json)。
- seal SHA `eb451a648b46bd3b44db6e1d8e6560e1b20c84d746cdd1935b1f72927df961c8`，exact9个评价前产物。
- runtime manifest SHA `6fb151920bfbcc81e9513400a27e17916996ad32a94b040e75bcf17be62d02d2`，dependency manifest SHA `7efee61cdff66858a56d384d955789cbff7d935ebfb624a19f7c7038017f0922`。
- run_semantic_probe SHA `a2defe8edc99348b0bac9d8e99de723c1919526d1b828c471628c5f8ba28e84f`，test `bd01ae9d3c37f9d7563098f57f6c16510dbbe1403c362df26ea1dc05f60f5ac6`，prepare `cb735a0b9198a3f8d2d4f373be6ce1f834a7d6b02e56f5227c189720d719f320`；local9tests0.707秒/server9tests0.288秒，限定静态审无阻塞。

一次有限只读接口排查未发现可确证的显著错用：57类名字与词表一致、PE[1,57,512]FP32、三层分类卷积输出均57，set_classes/fuse后的state与推断后相同；AutoBackend保留names且不再次fuse，NMS按57类且无隐式class过滤。PIL RGB→loader BGR→preprocess RGB成对转换，uint8只除255一次；640×480上下各80像素填114至640×640，retina回原图域，half=False。该检查没有再forward、没有读取GT，不能据此证明合成域差就是根因。

独立saved-output审计已一次passed：CPU4、1.614643秒、5066项断言、1513文件SHA（包含895runtime及586私有依赖）；本地13副本SHA一致。exact9seal、32845可见原点与C空集、external全−1、57文本嵌入及已初始化230条state、6组12×58混淆矩阵均重算一致。6个presentbase类的分母分别5191/6004/3486/184/6112/7368，合28345；C指标null与V未知错计的stop全部独立复现。

审计脚本[verify_semantic.py](../../render_semantics/verify_semantic.py) SHA `b97352bd6426754a2d6a7593aacdc431402df38f77f537a13df9e5980e05a00b`；[审计JSON](semantic_attempt1_audit.json)两端SHA `eb57b059c9449a78249eed919b8032f0fd995246fbf6f903f0889c3cbacb5c57`。没有模型重放/训练或额外检测；预处理tensor及preNMS logits未保存，不能排除一切隐藏部署问题或证明唯一失败原因。版本已封存。

首次摘要提取脚本因domains内含标量误当字典失败，已只修摘要工具类型判断；真实producer/指标/封存未变。当前未达任何正式效果目标。
