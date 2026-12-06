# 方法总览图简报

## 1. 图的定位
CSCWD 双栏方法总览，504 × 210 pt。采用 AI 论文的阶段流程与模型结构结合形式，针对三维点云少样本分割。上行为每次注册执行一次的支持侧设置，下行为跨查询场景复用的推理。

## 2. 内容与来源
- 人工授权的带标签支持点及其物理场景标识（外部输入）；图内场景卡和点均为示意，不是实验图像或预测。
- 冻结源模型（已有），上、下泳道的编码器与源预测头代表同一个源模型，二者均冻结，支持和查询各使用同一次前向所得特征与源概率。
- 新增：按类别、类别内物理场景、场景内点分配权重；支持侧折外加权岭回归及校准；选择 γ、T、α，在 α>0 时以全部支持重新拟合 W。
- 新增：查询特征经过校准读出得到概率，再与源概率融合，输出基类和新类联合空间的预测。

## 3. 路径
1. 人工标注与物理场景标识送到类别/场景均衡；相同支持送入冻结编码器，特征到达均衡岭读出，源概率进入支持侧折外选择。
2. 5-shot 按物理场景逐一留出；1-shot 按类内点两折。折外分数和源概率用于选定 γ、T、α；α>0 时用全部支持重拟合 W，α=0 时原源输出不变。
3. 同一个冻结模型处理查询，查询特征与共享 W、T 生成读出概率；源概率绕过读出，按 α 融合后预测基类及新类。

## 4. 核心论点
已有人工标注在网络训练后再次用于明确改变最终决策层，而不是首次学习新类、无监督测试时适配、更新编码器或更新源预测头。

## 5. 布局与来源
双泳道、三环节，灰蓝表示冻结源模型，青绿表示权重和新增读出，暖色表示支持侧选择/校准。参考 `neurips24-0087_fig1` 的支持/查询特征共享和重复数据对象；`iclr25-0140_fig1` 的成对输入与视觉分流；外领域 `icml24-0022_fig1` 的冻结模型标识和单一前向主线。采用自行绘制的示意场景卡与点，不复制参考图的内容。

## 6. 明确的假设
- 「冻结源模型」的两次描绘表示同一模型和同一参数，而非两个独立模型；依据主稿方法节。
- 支持点属于可用的基类与新类联合空间，基类支持来自授权训练标注；源模型可能在原训练中使用过这些标注。
- 源概率的支持侧用途仅为折外超参数选择的融合损失，查询标签不参与选择和拟合。
- 类内两折不暗示两个独立物理场景，五样本的留出单位为整个物理场景。
- 点和卡片仅编码输入和输出的结构，不是论文结果；可选重建不放入本总览图。

## 7. 图注草案
Support-guided readout for frozen indoor 3D perception. For each support registration, human-provided labels and physical scene IDs determine class- and scene-balanced weights. Support-side held-out predictions select the ridge regularization, temperature, and source/readout mixing weight; the readout is refitted on all support points when its selected weight is positive. At inference, a shared frozen source model supplies query features and source probabilities, which are fused with calibrated readout probabilities for joint base–novel prediction. Scene cards and points are schematic.
