# N11-B：受限原分类头投影缓存的固定工程测费

2026-11-07。首次本阶段模型运行前固定。N11-A真实捕获及独立线性复算已经通过；本阶段不读取支持标签、不拟合、不做效果评价、不直接启动全237场景缓存或191折。

## 固定模型定义

原两个末线性层总512参数。由原型正负射线隐藏特征构造固定正交基，基来自N11-A后一次无GT数值核查，SVD相对阈值1e−8，base基为2维、novel为90维。固定子空间共92维，正交补保持源权重不变。

设参数偏移为η=(η_b,η_n)，其中η_b∈R²、η_n∈R⁹⁰。每次实际fragment访问的源logits记为z₀；由真实隐藏输入分别投影得到B_b[12,2]及B_n[45,90]。后续明确使用受限适配模型：base logits=z₀,base+B_bη_b，novel logits=z₀,novel+B_nη_n。

零偏移时直接使用捕获z₀，精确恢复source。此模型本身是预先定义的受限原头适配，不称完整512维参数后验的严格等价实现。N11-A单场景投影残差非零、半径10误差界约2.34e−5，不能用源参数点parity掩盖后验邻域近似。

参数后验在同一η空间保留完整联合协方差；该坐标系中的对角协方差控制须明确标注基依赖，不能混称57类独立logit方差。

## 只由结构确定的两个场景

固定读取已核N7支持缓存manifest与对应commit的元数据，按raw_points降序、scene升序选最大原点场景；按bank_rows数量降序、scene升序选最大支持中心场景；去重但不补选。

| 顺序 | 场景 | 原点数 | 授权中心数 | 官方fragment数 | 旧记录最大访问数 |
|---|---|---:|---:|---:|---:|
| 1 | train/scene0152_02 | 424636 | 32 | 50 | 32 |
| 2 | train/scene0078_02 | 85615 | 379 | 9 | 9 |

这些数值仅决定工程对象，不用标签选择场景。预计支持访问上界分别1024及3411，实际值由本次测量，不假设等于上界。

## 输入身份与推理

继承N11-A固定checkpoint/config/参数/buffers/FrozenExtractor/bank身份，GPU7、CPU4，seed20261106及原场景seed，完整官方source recipe保持。每fragment仅一次完整源前向，捕获实际选中行末linear输入，校验与N11-A相同的三hook、浮点重演门、全raw覆盖与selected聚合。

只读bank scene/point_id/coord和原场景coord/color/normal，不解压bank标签，不读取segment200.npy。原点身份逐位校验；输入文件SHA前后保持；参数/buffers及RNG/backend保持。

固定basis输入：span_report.json SHA256 `1d0c641bec493acfd9c3044ee3e71ebf3916013b9ce9bae92c008c633de1066b`；span_arrays.npz SHA256 `d7248ada32499b9e4c593c709f3cfc294b4da8008648084e8ff95edfbdf87de5`。basis在float64验证正交性，每次投影用实际hidden的float64副本，再保存float32系数；不由当前场景重新SVD或选秩。

逐访问保存projected_base[V,12,2]、projected_novel[V,45,90]、source_logits[V,57]及bank行号、原point_id、local_index、fragment_index、visit编号。点级保存selected bank/id/count/source概率。不能先按原点平均投影或logits，后续概率须逐visit计算再按原规则聚合。

## 固定工程硬门

- 原最后层selected重演逐元素atol=rtol=1e−5、argmax差异0、softmax最大误差≤1e−5；不在结果后放宽。
- float64投影及保存float32量化后，用原末权重重构的源logits满足同一数值门，argmax差异0。报告原hidden投影残差与量化误差；不把这些检查解释为完整参数后验等价。
- η=0的源锚定输出直接等于捕获source logits，不靠重构近似替代。
- 全raw至少访问一次，selected至少访问一次；selected逐visit概率聚合对完整source抽点最大误差≤1e−6、argmax全同。
- 真实片段/访问身份、三hook、模型与输入SHA、RNG/backend均通过；所有必要数据先保存再成功终态。
- 固定总预算内完成两个场景；内层600秒、外层630秒，不自动加时。

每场景独立提交NPZ、逐fragment凭证、成本和seal；失败保留已完成场景，不拼接不完整全支持缓存。代码、basis与输入身份由immutable launch绑定。

## 成本与下一步

逐场景报告初始化、完整source含捕获、CPU投影/量化、重演、原点聚合、I/O、总墙钟、实际访问数、NPZ字节和CUDA峰值。不能把小头费用当完整部署开销。

既有237场景完整source总耗时2488.88秒，4693 fragments。依据各场景支持数乘其maxvisits的访问上界129233，actual hidden float32上界约7.54GB；固定2+90维分头投影每访问16296字节，系数上界约2.11GB，尚须加source logits、身份和凭证，均不是实际全量大小。

只有本工程及保存核验通过后，才根据已测费用冻结全支持缓存预算与随后MAP/Hessian/积分的小规模成本检查。工程通过不自动放行191折、不读7locked或本轮312val、不替代研究效果门。
