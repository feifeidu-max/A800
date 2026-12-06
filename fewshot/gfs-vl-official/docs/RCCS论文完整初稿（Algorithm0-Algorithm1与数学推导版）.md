# Risk-Controlled Candidate Supervision for Generalized Few-shot 3D Point Cloud Segmentation

生成时间：2026-05-22  
文档类型：论文完整初稿，含 Algorithm 0 原 GFS-VL 流程、Algorithm 1 RCCS 方法、数学公式、训练目标与反向传播解释  
当前状态：可作为论文正文起稿使用；引用编号、1-shot/10-shot 新结果与最终图表仍需后续补齐

## 摘要

广义少样本三维点云语义分割要求模型在只有少量新类支持样本的情况下，同时识别训练阶段已有的 base 类和新注册的 novel 类。现有 GFS-VL 框架利用 3D 视觉语言模型生成密集伪标签，并用少样本支持原型对这些伪标签进行筛选和补全，从而显著缓解 novel 类标注稀缺问题。然而，这类方法的监督信号具有明显的不对称风险：base 类通常已有较强决策边界，而 novel 类伪标签依赖少量支持样本、3D VLM 的开放词汇相似度以及场景级补全，错误的 novel hard pseudo-label 一旦进入交叉熵训练，会被当作确定真值放大，并可能破坏已有 base/novel 边界。

本文提出 Risk-Controlled Candidate Supervision，简称 RCCS，一种面向广义少样本三维分割的候选监督风险路由框架。RCCS 不把 VLM 产生的新类证据直接写成单一 hard label，而是先基于 support prototype 构造 novel candidate set，再根据候选的风险将其路由到 hard、partial 或 ignore 三种训练通道。具体而言，我们保留强基线已有的可靠伪标签，仅在 baseline ignore 区域引入 novel candidate supervision；对与强 base evidence 冲突的 novel singleton，RCCS 阻止其进入 hard-label loss；对 dynamic candidate、static candidate 和 teacher evidence 一致的高风险点，RCCS 将其恢复为低权重 partial-label supervision。该设计把不确定的新类证据从“是否使用”问题转化为“以多强监督强度、通过何种损失通道使用”的问题。

在 ScanNet200 与 ScanNet++ 的 5-shot 实验中，RCCS guard 主线在 ScanNet200 上取得 0.4425 HM，高于 GFS-VL 论文口径的 0.4312；在 ScanNet++ 上，evidence-aware soft retention 将 HM 均值从 guard 的 0.3178 提升到 0.3193，并把 split 间 HM 标准差从 0.0207 降至 0.0125。进一步的低权重软保留诊断表明，被 guard 拦截的 candidate bucket 中确实包含可恢复的新类证据，但其有效性依赖候选质量和数据集分布。整体结果说明，在 VLM 辅助的 generalized few-shot 3D segmentation 中，关键并不是生成更多 novel pseudo-label，而是控制不确定候选监督如何进入训练目标。

## 1. Introduction

三维点云语义分割是室内场景理解、机器人感知、增强现实和三维地图构建中的基础任务。传统全监督分割模型依赖大量逐点标注，并且输出空间通常固定。当真实应用中不断出现新的物体类别时，为每个类别重新收集大规模标注并重新训练模型并不现实。少样本三维语义分割试图用每个 novel 类的少量 support samples 完成新类适配，但标准 few-shot 设定通常只预测 novel 类，不能在推理时同时保留已有 base 类能力。Generalized few-shot point cloud semantic segmentation，简称 GFS-PCS，则要求模型在适配 novel 类后，同时预测 base 与 novel 类，因此更接近真实部署需求。

原 GFS-VL 方法针对 GFS-PCS 中 novel 类知识稀缺的问题，引入 3D vision-language model，简称 3D VLM，来提供开放词汇三维语义知识。GFS-VL 的核心思想是：3D VLM 可以为训练场景中的点生成密集但有噪声的 pseudo-label，而 few-shot support samples 虽然稀疏但相对准确。GFS-VL 通过 support prototype 对 3D VLM raw pseudo-label 进行筛选，再通过 adaptive infilling 补全被过滤后仍可能属于 novel 类的区域，并使用 novel-base mix 将支持样本嵌入训练场景。这一流程使 sparse support knowledge 和 dense VLM knowledge 形成互补。

然而，GFS-VL 的标签表达仍主要围绕 hard pseudo-label 展开：一个未知点要么被赋予某个具体 novel 类，要么被忽略。对于少样本场景，这种表达方式存在根本风险。首先，support prototype 由极少数样本估计，类内变化不足；其次，3D VLM 的点级预测会继承视觉语言对齐误差、三维重建噪声和室内细粒度类别歧义；最后，base 类决策边界已经由大规模 base training 学到，错误 novel label 可能会覆盖或侵蚀这些已有证据。尤其危险的是 base-conflicting novel singleton：候选生成器只给出一个 novel 类，看似确定，但 baseline 或 teacher 同时对某个 base 类给出强证据。如果直接把这个 singleton 写成 hard pseudo-label，交叉熵会把错误 novel 类当作确定真值，梯度会持续把模型推向错误方向。

本文的出发点是：VLM 产生的 novel evidence 不应被简单 harden，也不应被粗暴丢弃。它首先是一种带风险的候选证据，然后才可能成为训练监督。我们因此提出 RCCS，将候选监督划分为三种训练通道。可信的 singleton 可以进入 hard-label loss；模糊但有价值的多候选集合进入 partial-label loss；与强 base evidence 冲突且缺乏额外支持的 singleton 被 block 或 ignore。这样，RCCS 不是简单增加一个损失项，而是重新定义了候选伪标签进入训练目标的方式。

本文贡献如下。

1. 我们系统分析了原 GFS-VL 的算法逻辑，将其整理为 Algorithm 0，包括 base pretraining、3D VLM pseudo-label selection、adaptive infilling、novel-base mix 和 fine-tuning 目标。
2. 我们提出 RCCS，将 RCPL-style candidate proposal 与 supervision routing 区分开：RCPL 回答哪些 novel 类可能成立，RCCS 回答这些候选应当进入 hard、partial 还是 ignore 通道。
3. 我们识别 base-conflicting novel singleton 是强 GFS-VL baseline 上的关键噪声形态，并提出 candidate quality gate 阻止其被错误 harden。
4. 我们进一步提出 evidence-aware soft retention，在 dynamic/static/teacher 多源证据一致时，将部分被 block 的候选恢复为低权重 partial-label supervision。
5. 我们在 ScanNet200 与 ScanNet++ 上进行 split-level、paired evaluation、训练统计和类别级分析，展示 candidate quality control 比单纯增加 candidate coverage 更重要。

## 2. Related Work

### 2.1 Generalized Few-shot 3D Point Cloud Segmentation

少样本三维点云分割通常通过 support set 构造类别原型，并根据 query point feature 与 prototype 的距离或相似度完成 novel 类预测。早期方法主要关注 prototype learning、support-query interaction 和 query feature refinement。Generalized few-shot segmentation 进一步要求模型在没有推理阶段 support prompt 的情况下同时识别 base 与 novel 类，这使模型必须平衡 base retention 与 novel adaptation。GFS-VL 继承这一设定，并将 3D VLM 的开放词汇知识引入训练阶段，为 novel 类提供更密集的伪监督。

### 2.2 3D Vision-Language Models and Pseudo-labeling

3D VLM 通过对齐三维点云特征与语言文本特征，使模型具备开放词汇识别能力。由于三维文本配对数据稀缺，许多 3D VLM 依赖 2D VLM 蒸馏、多视角图像投影或 region-level 语言监督。这类模型能覆盖训练标签外的新语义，但其输出通常噪声较高，尤其在室内细粒度类别、边界区域、小物体和遮挡区域。GFS-VL 的贡献是用 few-shot support prototype 对 3D VLM raw pseudo-label 进行校准，从而降低直接使用 raw prediction 的错误累积。

### 2.3 Partial-label Learning and Candidate Supervision

Partial-label learning 处理的是训练样本标签不唯一的问题：给定候选集合而不是单一标签，模型只需把概率质量分配到候选集合内部。对于 VLM 伪标签场景，partial-label learning 可以避免把不确定 top-1 prediction 强行写死。然而，partial label 本身并不天然安全。如果候选集合包含系统性 false positives，partial-label loss 仍会把概率质量推向错误集合。因此，本文重点不是简单地把 hard label 换成 partial label，而是控制 candidate set 的质量、冲突形态和训练通道。

## 3. Problem Setup

设 base class set 为 \(\mathcal{C}^{b}\)，novel class set 为 \(\mathcal{C}^{n}\)，两者互斥：

\[
\mathcal{C}^{b} \cap \mathcal{C}^{n} = \emptyset,\qquad
\mathcal{C} = \mathcal{C}^{b}\cup \mathcal{C}^{n}.
\]

对于 base training scene，输入点云为

\[
X^{b}=\{x_i\}_{i=1}^{N},
\]

其监督标签为

\[
Y^{b}=\{y_i^{b}\}_{i=1}^{N},\qquad
y_i^{b}\in \mathcal{C}^{b}\cup\{\varnothing\},
\]

其中 \(\varnothing\) 表示 ignore 或 background-like unlabeled region。在 GFS-PCS 中，novel support set 为

\[
\mathcal{D}_{support}^{n}=\{(X_{c,k}^{n},Y_{c,k}^{n})\mid c\in \mathcal{C}^{n}, k=1,\ldots,K\},
\]

每个 novel 类只有 \(K\) 个支持样本。目标是在 fine-tuning 后得到 segmentor \(g_{\theta}\)，使其对 test scene 中每个点输出

\[
p_{\theta}(y_i=c\mid x_i),\qquad c\in\mathcal{C}^{b}\cup\mathcal{C}^{n}.
\]

评价指标包括 base mIoU、novel mIoU、all-class mIoU 和 harmonic mean：

\[
\mathrm{HM}=\frac{2\cdot \mathrm{mIoU}_{base}\cdot \mathrm{mIoU}_{novel}}
{\mathrm{mIoU}_{base}+\mathrm{mIoU}_{novel}}.
\]

HM 能同时反映 base retention 与 novel adaptation，避免模型只偏向 base 或只偏向 novel。

## 4. Revisiting GFS-VL as Algorithm 0

本节将原 GFS-VL 的流程整理为 Algorithm 0。这里的“原论文方法”仅指 GFS-VL，不包括本文后续提出的 RCPL/RCCS。

### 4.1 Segmentor and Base Pretraining

GFS-VL 使用一个标准三维分割器，由 backbone \(\Phi\) 和 linear classification head \(H\) 组成。对 base scene \(X^{b}\)，backbone 输出点级特征：

\[
F = \Phi(X^{b}) \in \mathbb{R}^{N\times D},
\]

base classifier 输出 base logits 或概率：

\[
P^{b} = H^{b}(F)\in \mathbb{R}^{N\times |\mathcal{C}^{b}|}.
\]

训练首先在 base classes 上进行 pretraining，使模型学习稳定的三维几何与 base semantic decision boundary。fine-tuning 阶段再加入 novel classification head，使模型输出空间扩展到 \(\mathcal{C}^{b}\cup\mathcal{C}^{n}\)。

### 4.2 Support Prototype Extraction with 3D VLM

设 3D VLM 为 \(\Theta\)，其视觉编码器为 \(\Theta_v\)。对 novel support sample \(X_c^n\)，3D VLM 输出点级 VLM feature：

\[
F_c^n=\Theta_v(X_c^n)\in \mathbb{R}^{N_c\times D_v}.
\]

GFS-VL 使用 masked average pooling 得到 novel class support prototype：

\[
p_c=
\frac{\sum_{i=1}^{N_c} F_{c,i}^{n}\cdot \mathbf{1}[Y_{c,i}^{n}=c]}
{\sum_{i=1}^{N_c}\mathbf{1}[Y_{c,i}^{n}=c]},
\qquad c\in\mathcal{C}^{n}.
\]

这一步的含义是：少量 support sample 虽然稀疏，但其 mask 标注精确，因此可以作为筛选 3D VLM raw prediction 的语义锚点。

### 4.3 Prototype-guided Pseudo-label Selection

对 base training scene \(X^{b}\)，GFS-VL 使用包含 base 与 novel 的全部 class names 作为 prompt，输入 3D VLM 得到 raw prediction：

\[
\hat{Y}=\Theta(X^{b}; \mathcal{C}^{b}\cup\mathcal{C}^{n}).
\]

对 raw prediction 中出现的每个 novel class \(c\)，从当前 scene 中被预测为 \(c\) 的点提取 predicted prototype：

\[
u_c = F_{pool}(X^{b}, \mathbf{1}[\hat{Y}=c]).
\]

然后比较 scene predicted prototype \(u_c\) 与 support prototype \(p_c\) 的 cosine similarity。若 raw prediction 是 base 类，或者 novel prediction 与 support prototype 相似度低于阈值 \(\tau\)，则该点被过滤为 ignore：

\[
\hat{y}_i \leftarrow
\begin{cases}
\varnothing, & \hat{y}_i\in\mathcal{C}^{b},\\
\varnothing, & \hat{y}_i\in\mathcal{C}^{n}\ \mathrm{and}\ \mathrm{sim}(u_{\hat{y}_i},p_{\hat{y}_i})<\tau,\\
\hat{y}_i, & \mathrm{otherwise}.
\end{cases}
\]

随后，将筛选后的 reliable novel pseudo-label 填入 base label 的 ignore/background 区域：

\[
Y'_{i}=
\begin{cases}
Y_i^b, & Y_i^b\neq\varnothing,\\
\hat{Y}_i, & Y_i^b=\varnothing.
\end{cases}
\]

这一步是 GFS-VL 的关键：它不直接相信 3D VLM 的 raw prediction，而是用 few-shot support prototype 过滤掉与 support evidence 不一致的新类伪标签。

### 4.4 Adaptive Infilling

Pseudo-label selection 会过滤大量低质量 prediction，但也会留下未标注区域，其中可能包含被 3D VLM 漏掉或部分误标的 novel object。GFS-VL 因此构造 adaptive prototype set 来补全这些区域。

设当前经过 selection 后的 label map 为 \(Y'\)。对其中已经存在的 novel 类 \(c\)，提取当前 scene prototype：

\[
v_c=F_{pool}(X^{b}, \mathbf{1}[Y'=c]).
\]

对每个 novel 类构造 adaptive prototype：

\[
m_c=
\begin{cases}
v_c, & c \in \mathcal{C}^{n}(Y'),\\
p_c, & \mathrm{otherwise}.
\end{cases}
\]

对仍为 ignore 的点 \(i\)，计算其 VLM feature \(f_i=\Theta_v(X^b)_i\) 与所有 \(m_c\) 的相似度：

\[
S_{i,c}=\mathrm{sim}(f_i,m_c),\qquad c\in\mathcal{C}^{n}.
\]

如果最高相似度超过阈值 \(\delta\)，则将该点补为对应 novel hard pseudo-label：

\[
Y_i''=
\begin{cases}
\arg\max_{c\in\mathcal{C}^{n}} S_{i,c}, & \max_{c}S_{i,c}\geq \delta,\\
\varnothing, & \mathrm{otherwise}.
\end{cases}
\]

Adaptive infilling 的直观作用是：如果当前 scene 中已经有可靠 novel prediction，则使用 scene-adaptive prototype；如果没有，则回退到 support prototype。这比只依赖 support prototype 更能适应当前场景，但最终输出仍然是单一 hard pseudo-label。

### 4.5 Novel-Base Mix

GFS-VL 还提出 novel-base mix，将 novel support object 嵌入 base training scene，以增强 novel 类训练信号并保留局部上下文。给定 support sample \(X_c^n\) 及其 mask \(Y_c^n\)，先裁剪 novel local object：

\[
X^{n}_{local},Y^{n}_{local}=F_{crop}(X_c^n,Y_c^n).
\]

然后在 base scene 与 novel local crop 的 XY 平面角点之间选取一对 opposing corners，计算平移向量：

\[
T=L_b-L_{local}^{n}.
\]

将 novel local crop 平移后与 base scene 合并，得到 mixed training scene。与简单 object paste 或 Mix3D 不同，novel-base mix 的设计动机是保持 novel object 与 base scene 的空间邻接关系，使模型能学习 novel 类在真实室内上下文中的 appearance 与 geometry。

### 4.6 Training Objective and Backpropagation in GFS-VL

GFS-VL fine-tuning 阶段使用 refined hard pseudo target \(Y''\) 训练分割器。若点 \(i\) 的目标为 \(y_i\neq\varnothing\)，标准交叉熵损失为：

\[
\mathcal{L}_{CE}(i)=-\log p_{\theta}(y_i\mid x_i).
\]

对 logits \(z_{i,k}\) 的梯度为：

\[
\frac{\partial \mathcal{L}_{CE}(i)}{\partial z_{i,k}}
=p_{\theta}(k\mid x_i)-\mathbf{1}[k=y_i].
\]

这意味着，如果 pseudo-label \(y_i\) 是错误的，训练仍会把错误类别当作确定真值：目标类别的 logit 被持续拉高，其他类别被压低。因此，在 GFS-VL 中，pseudo-label selection 和 adaptive infilling 的质量直接决定 fine-tuning 是否稳定。本文的 RCCS 正是从这一点出发：不是所有 novel evidence 都应该进入 hard-label channel。

### Algorithm 0: GFS-VL Pseudo-label Calibration and Fine-tuning

```text
Input:
  Base training scene X_b with base labels Y_b
  Novel support set D_support^n
  3D VLM Theta with visual encoder Theta_v
  Segmentor g_theta = H(Phi(.))
  Selection threshold tau and infilling threshold delta

Stage 1: Base pretraining
  Train Phi and base head H_b on base classes C_b.

Stage 2: Support prototype extraction
  For each novel class c in C_n:
      Extract VLM features F_c^n = Theta_v(X_c^n)
      Compute support prototype p_c by masked average pooling.

Stage 3: Pseudo-label selection
  For each base training scene X_b:
      Prompt 3D VLM with all class names C_b union C_n.
      Obtain raw point predictions Y_hat.
      For each novel class c predicted in Y_hat:
          Compute scene predicted prototype u_c.
          Keep predictions of class c only if sim(u_c, p_c) >= tau.
      Remove base-class VLM predictions and low-similarity novel predictions.
      Merge reliable novel pseudo-labels into ignore regions of Y_b to obtain Y'.

Stage 4: Adaptive infilling
  Extract scene prototypes v_c from novel labels already present in Y'.
  For each novel class c:
      Use m_c = v_c if c appears in Y', otherwise use support prototype p_c.
  For each unlabeled point i:
      Compute similarity to all m_c.
      If max_c sim(f_i, m_c) >= delta:
          Assign the argmax novel class as hard pseudo-label.
      Else:
          Keep the point ignored.
  Obtain refined hard target Y''.

Stage 5: Novel-base mix and fine-tuning
  Crop novel support objects and paste them into base scenes while preserving local context.
  Fine-tune the segmentor on mixed scenes with hard cross-entropy over Y''.

Output:
  A GFS-PCS segmentor predicting both base and novel classes.
```

## 5. From GFS-VL to RCCS

GFS-VL 已经解决了一个重要问题：如何把 3D VLM 的 dense but noisy knowledge 接入 GFS-PCS 训练。本文进一步关注另一个问题：当 VLM-derived novel evidence 不确定时，它应该以什么形式进入训练目标？

直接 top-1 hard pseudo-label 的风险可以从交叉熵梯度看清楚。若某点真实类别为 base \(b\)，但 novel pseudo-label 错误写成 \(n\)，则

\[
\frac{\partial \mathcal{L}_{CE}}{\partial z_{i,n}}=p_{\theta}(n\mid x_i)-1 < 0,
\]

梯度下降会提高 novel 类 \(n\) 的 logit；同时对真实 base 类 \(b\)，

\[
\frac{\partial \mathcal{L}_{CE}}{\partial z_{i,b}}=p_{\theta}(b\mid x_i)>0,
\]

梯度下降会降低 base 类 \(b\) 的 logit。这就是错误 novel singleton 对 strong base evidence 破坏性很高的原因。

RCCS 的核心转变是：把 novel evidence 表达为 candidate set，并根据风险选择训练通道。形式上，对每个 baseline ignore point \(i\)，候选生成器给出：

\[
\mathcal{C}_i \subseteq \mathcal{C}^{n}.
\]

然后 RCCS 定义 routing function：

\[
r_i = R(i,\mathcal{C}_i,E_i)\in\{\mathrm{hard},\mathrm{partial},\mathrm{ignore}\},
\]

其中 \(E_i\) 表示 base evidence、teacher evidence、dynamic/static candidate consistency 等辅助证据。RCCS 的贡献不只是构造 \(\mathcal{C}_i\)，而是学习或设计 \(R(\cdot)\)：什么候选能成为 hard target，什么候选只能弱监督，什么候选应被 block。

## 6. Method: Risk-Controlled Candidate Supervision

### 6.1 Baseline-preserving Incremental Supervision

RCCS 首先保留 baseline 已经确定的非 ignore label：

\[
\tilde{y}_i=y_i^{base},\qquad \mathrm{if}\ y_i^{base}\neq\varnothing.
\]

只在 baseline ignore 区域引入 novel candidate supervision：

\[
\mathcal{I}_{unk}=\{i\mid y_i^{base}=\varnothing\}.
\]

该设计非常关键。强 GFS-VL baseline 已经能为许多 base 或 reliable novel 区域提供可用 hard supervision。如果 RCCS 覆盖这些标签，即使 partial-label 更“温和”，也可能把强监督变弱。因此，RCCS 把 novel candidate 视为 incremental signal，而不是 replacement signal。

### 6.2 RCPL-style Risk-calibrated Candidate Proposal

RCCS 使用 RCPL-style candidate proposal 作为候选生成基元。对 novel class \(c\)，support prototype 为 \(p_c\)。对点 \(i\) 的 VLM feature \(f_i\)，定义 nonconformity score：

\[
s_c(x_i)=1-\mathrm{cos}(f_i,p_c)
+\lambda\max_{c'\in\mathcal{C}^{n},c'\neq c}\mathrm{cos}(f_i,p_{c'}).
\]

第一项表示点 \(i\) 不像类 \(c\) 的程度；第二项表示该点容易被其他 novel 类混淆的程度；\(\lambda\) 控制类间混淆惩罚强度。

对 support set 中属于 class \(c\) 的点计算 score distribution，并取分位数阈值：

\[
q_c=\mathrm{Quantile}\left(\{s_c(x):x\in\mathrm{support}(c)\},1-\alpha\right).
\]

候选集合为：

\[
\mathcal{C}_i=\{c\in\mathcal{C}^{n}\mid s_c(x_i)\leq q_c\}.
\]

候选集合的基本解释如下：

\[
\begin{cases}
|\mathcal{C}_i|=0: & \mathrm{ignore},\\
|\mathcal{C}_i|=1: & \mathrm{singleton\ candidate},\\
2\leq|\mathcal{C}_i|\leq K_{max}: & \mathrm{partial\ candidate\ set},\\
|\mathcal{C}_i|>K_{max}: & \mathrm{too\ ambiguous,\ ignore}.
\end{cases}
\]

这一步回答“哪些 novel 类可能成立”。但它还不回答“这些可能性是否足以成为 hard supervision”。后者由 RCCS 的 risk routing 决定。

### 6.3 Candidate Quality Gate

RCCS 的主干是 candidate quality gate。我们定义 base-conflict indicator：

\[
B_i=\mathbf{1}\left[\max_{b\in\mathcal{C}^{b}}p_T(b\mid x_i)\geq \gamma_b\right],
\]

其中 \(p_T\) 可以来自 baseline model、teacher prediction 或训练前模型输出，\(\gamma_b\) 是强 base evidence 阈值。实际实现中，base-conflict 也可由 baseline hard label、teacher base confidence、candidate 与 base evidence 的冲突关系共同判断。

若一个点满足：

\[
B_i=1,\qquad |\mathcal{C}_i|=1,
\]

则它是 base-conflicting novel singleton。普通 RCPL 会倾向于把 singleton 转成 hard pseudo-label；RCCS 则阻止它进入 hard-label loss：

\[
r_i=
\begin{cases}
\mathrm{ignore}, & B_i=1\ \mathrm{and}\ |\mathcal{C}_i|=1,\\
\mathrm{hard}, & B_i=0\ \mathrm{and}\ |\mathcal{C}_i|=1,\\
\mathrm{partial}, & 2\leq|\mathcal{C}_i|\leq K_{max}.
\end{cases}
\]

这个规则看似简单，但它抓住了实验中最危险的噪声桶。singleton 并不总是可靠；当它与 strong base evidence 冲突时，它的“唯一性”可能只是候选生成器的过度自信，而不是语义确定性。

### 6.4 Evidence-aware Soft Retention

Candidate quality gate 是保守的。它能避免高风险 singleton hardening，但也可能误杀部分真实 novel evidence。实验显示，被 block 的 base-conflicting singleton 中确实存在一小部分可恢复信号。因此，RCCS 进一步设计 evidence-aware soft retention。

设 dynamic candidate set 为 \(\mathcal{C}_i^{dyn}\)，static candidate set 为 \(\mathcal{C}_i^{sta}\)，teacher novel top-2 set 为 \(\mathcal{T}_i^{top2}\)。对本来会被 guard block 的点，如果满足：

\[
\mathcal{C}_i^{dyn}=\{c\},
\]

\[
2\leq|\mathcal{C}_i^{sta}|\leq K_{max},\qquad c\in\mathcal{C}_i^{sta},
\]

\[
c\in\mathcal{T}_i^{top2},
\]

则该点不再进入 hard loss，而是使用 static candidate set 作为低权重 partial supervision：

\[
r_i=\mathrm{partial},\qquad
\mathcal{C}_i=\mathcal{C}_i^{sta},\qquad
w_i=\rho,\quad 0<\rho<1.
\]

这一步的含义是：多源证据一致时，该点可能包含 novel 信息；但由于它仍与 base evidence 冲突，所以不能被写成 hard label，只能以较低权重进入 partial-label channel。

### 6.5 Training Objective

RCCS 的训练点分为 hard set \(\mathcal{H}\)、partial set \(\mathcal{P}\) 和 ignored set \(\mathcal{G}\)。hard set 包括 baseline preserved labels 和未冲突 singleton pseudo-label：

\[
\mathcal{L}_{hard}
=-\frac{1}{|\mathcal{H}|}\sum_{i\in\mathcal{H}}\log p_{\theta}(\tilde{y}_i\mid x_i).
\]

partial set 使用 candidate-set loss：

\[
\mathcal{L}_{partial}
=-\frac{1}{|\mathcal{P}|}\sum_{i\in\mathcal{P}}w_i
\log\sum_{c\in\mathcal{C}_i}p_{\theta}(c\mid x_i).
\]

总损失为：

\[
\mathcal{L}_{RCCS}
=\mathcal{L}_{hard}+\beta_{pl}\mathcal{L}_{partial}.
\]

对于普通 partial candidate，\(w_i=1\)；对于 soft-retained high-risk candidate，\(w_i=\rho\)，例如实验中的 0.35 或 0.20 诊断设置。

### 6.6 Why Partial-label Loss Changes Gradient Behavior

对 hard pseudo-label，交叉熵只允许一个目标类别正确。对 partial-label loss：

\[
\mathcal{L}_{partial}(i)=-\log S_i,\qquad
S_i=\sum_{c\in\mathcal{C}_i}p_{\theta}(c\mid x_i).
\]

其对 logit \(z_{i,k}\) 的梯度为：

\[
\frac{\partial \mathcal{L}_{partial}(i)}{\partial z_{i,k}}
=
\begin{cases}
p_{\theta}(k\mid x_i)-\frac{p_{\theta}(k\mid x_i)}{S_i},
& k\in\mathcal{C}_i,\\
p_{\theta}(k\mid x_i),
& k\notin\mathcal{C}_i.
\end{cases}
\]

因此 partial loss 不强制模型在候选集合内部立即选出唯一类别，而是鼓励模型把概率质量移入候选集合，同时压低候选集合外类别。这正适合 novel evidence 尚不确定的点。RCCS 进一步通过 routing 控制哪些点有资格进入 partial channel，避免把系统性错误 candidate set 当作安全监督。

### Algorithm 1: Risk-Controlled Candidate Supervision

```text
Input:
  Baseline pseudo target Y_base
  Point features f_i
  Novel support prototypes {p_c}
  Teacher or baseline evidence p_T
  Dynamic candidate generator C_dyn(.)
  Static candidate generator C_sta(.)
  Max candidate size K_max
  Base-conflict threshold gamma_b
  Soft-retain weight rho

For each point i:
  if Y_base[i] is not ignore:
      Preserve Y_base[i] as hard target.
      Add i to hard set H.
      continue

  Construct dynamic candidate set C_i^dyn using support-calibrated thresholds.

  if |C_i^dyn| == 0 or |C_i^dyn| > K_max:
      Ignore point i.
      continue

  if |C_i^dyn| == 1:
      Let c be the only class in C_i^dyn.
      Compute base-conflict indicator B_i.

      if B_i == 0:
          Use c as hard pseudo-label.
          Add i to hard set H.

      else:
          Construct static candidate set C_i^sta.
          Obtain teacher novel top-2 set T_i^top2.

          if 2 <= |C_i^sta| <= K_max
             and c in C_i^sta
             and c in T_i^top2:
              Use C_i^sta as partial label with weight rho.
              Add i to partial set P.
          else:
              Block singleton-to-hard conversion.
              Ignore point i.

  else if 2 <= |C_i^dyn| <= K_max:
      Use C_i^dyn as partial label with weight 1.
      Add i to partial set P.

Optimize:
  L_RCCS = L_hard(H) + beta_pl * L_partial(P)

Output:
  Fine-tuned generalized few-shot 3D segmentor.
```

## 7. Experiments

### 7.1 Experimental Setting

本文当前实验主要基于 GFS-VL 的 ScanNet200 与 ScanNet++ benchmark。ScanNet200 口径包含 57 类，其中 40 个 novel 类；ScanNet++ 口径包含 30 类，其中 18 个 novel 类。训练采用 GFS-VL 的 base pretraining 与 20 epoch fine-tuning 口径，主实验使用 5-shot support setting，并在 regis1-regis5 五个 support split 上评估均值和方差。核心指标为 mIoU、Base mIoU、Novel mIoU、HM、mAcc 和 allAcc。

当前论文主线结果采用如下方法命名：

| 名称 | 论文解释 | 实验版本 |
|---|---|---|
| GFS-VL paper | 原论文算法，即 Algorithm 0 | paper result |
| RCCS guard | base-conflicting singleton guard | v3J |
| RCCS soft retention | guard + evidence-aware soft retention | v3U |
| RCCS low-weight retention | soft retention with lower retained partial weight | v3AO / w020 |

### 7.2 Main 5-shot Results

| Dataset | Method | mIoU | Base | Novel | HM | 结论 |
|---|---|---:|---:|---:|---:|---|
| ScanNet200 | GFS-VL paper | 0.3923 | 0.6757 | 0.3167 | 0.4312 | 原文 5-shot 口径 |
| ScanNet200 | RCCS guard | 0.4022 | 0.6839 | 0.3271 | 0.4425 | 当前最稳定主干 |
| ScanNet200 | RCCS soft retention | 0.4006 | 0.6824 | 0.3255 | 0.4407 | 方差更低但均值略低于 guard |
| ScanNet++ | GFS-VL paper | 0.3702 | 0.6005 | 0.2166 | 0.3182 | 原文 5-shot 口径 |
| ScanNet++ | RCCS guard | 0.3678 | 0.5934 | 0.2174 | 0.3178 | 接近 paper，Novel 略高 |
| ScanNet++ | RCCS soft retention | 0.3723 | 0.6053 | 0.2170 | 0.3193 | HM 略高于 paper 与 guard |

ScanNet200 上，RCCS guard 的 full5 平均 HM 为 0.4425，高于 GFS-VL paper 的 0.4312。这说明仅阻断 base-conflicting singleton hardening 就能稳定改善 base/novel trade-off。ScanNet++ 上，RCCS guard 均值接近 paper，而 soft retention 把 HM 提升到 0.3193，略高于 paper 0.3182，也略高于 guard 0.3178。

### 7.3 Split-level Stability

| Dataset | Method | HM mean | HM std | HM min | HM max |
|---|---|---:|---:|---:|---:|
| ScanNet200 | RCCS guard | 0.4425 | 0.0091 | 0.4329 | 0.4571 |
| ScanNet200 | RCCS soft retention | 0.4407 | 0.0057 | 0.4307 | 0.4477 |
| ScanNet++ | RCCS guard | 0.3178 | 0.0207 | 0.2908 | 0.3374 |
| ScanNet++ | RCCS soft retention | 0.3193 | 0.0125 | 0.3013 | 0.3392 |

Soft retention 的价值不只体现在均值。在 ScanNet++ 上，它将 HM std 从 0.0207 降至 0.0125，并把 worst split 从 0.2908 提升到 0.3013。这说明被 guard block 的候选桶中存在一些可恢复 novel evidence，合理的弱保留可以降低极端 split 失败。

### 7.4 Diagnostic Study: Retention Weight

为判断 soft retention 的失败来自触发条件错误还是监督强度过大，我们保持 v3U 触发条件不变，仅将 retained partial weight 从 0.35 降至 0.20。

| Dataset | Splits | Guard HM | Soft-retain w035 HM | Soft-retain w020 HM | 结论 |
|---|---|---:|---:|---:|---|
| ScanNet200 | regis1/2/5 | 0.4375 | 0.4388 | 0.4469 | 降权修复负向 split 并保留正向收益 |
| ScanNet++ | regis1/3/4 | 0.3232 | 0.3187 | 0.3309 | regis4 大幅受益，但 regis1 仍失败 |

ScanNet200 的结果支持“监督强度过大”解释：w020 在三个目标 split 上均高于 w035，且平均 HM 高于 guard。ScanNet++ 的结果更复杂：w020 修复 regis3 并显著放大 regis4 收益，但 regis1 继续恶化。这说明 ScanNet++ 中还存在触发质量问题，不能只靠全局降权解决。

### 7.5 Training Statistics and Mechanistic Interpretation

| Dataset | Method | candidate size | candidate size on ignore | partial to hard | hard supervision | base reject | cand conf | cand margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ScanNet200 | RCCS guard | 0.3576 | 1.2192 | 0.0088 | 0.7029 | 0.2320 | 0.2871 | 0.0431 |
| ScanNet200 | RCCS soft retention | 0.3588 | 1.2155 | 0.0091 | 0.7001 | 0.2285 | 0.2906 | 0.0434 |
| ScanNet++ | RCCS guard | 0.9321 | 2.1097 | 0.0281 | 0.5528 | 0.3859 | 0.3008 | 0.0512 |
| ScanNet++ | RCCS soft retention | 0.9562 | 2.1384 | 0.0276 | 0.5491 | 0.3895 | 0.2919 | 0.0476 |

ScanNet++ 的 candidate supervision 明显更重：candidate size 更大，hard supervision 比例更低，base reject 更高。因此，同样的 soft-retain 机制在 ScanNet++ 上会产生更强的决策边界扰动。这解释了为什么 ScanNet200 上 guard 更稳，而 ScanNet++ 对 evidence quality 更敏感。

Soft retention 的触发比例很小，但影响很大：

| Dataset | soft retain on ignore | retain to base-conflict singleton | teacher top2 agree | soft-retain weight mean |
|---|---:|---:|---:|---:|
| ScanNet200 | 0.0003 | 0.2364 | 0.5160 | 0.1806 |
| ScanNet++ | 0.0005 | 0.1757 | 0.5526 | 0.1934 |

这说明 soft retention 并不是简单增加 candidate coverage。它恢复的是一个极窄但高杠杆的风险桶：原本会被 guard block 的 base-conflicting singleton。该桶常位于 base/novel 边界、小物体、细粒度类别或上下文强相关区域，因此少量改变也可能带来明显类别级 IoU 波动。

## 8. Discussion

### 8.1 Candidate Quality Is More Important Than Candidate Quantity

RCCS 的实验结果说明，在 GFS-VL 这种强 baseline 上，方法收益不来自更激进地生成 novel pseudo-label，而来自更准确地决定候选监督的训练通道。若候选可靠，它可以 harden；若候选模糊，它应进入 partial-label loss；若候选与强 base evidence 冲突，它不应被 harden。这个结论也解释了为什么 v3U 并没有明显增大 candidate size，却能改变 split variance 和类别级收益分布。

### 8.2 Why ScanNet++ Is Harder

ScanNet++ 的 novel 类更细、场景更复杂、候选集合更密，partial supervision 对训练目标的影响也更大。相同的 routing rule 在 ScanNet200 上像轻量局部修正，在 ScanNet++ 上则可能直接改变 base/novel decision boundary。因此，ScanNet++ 的失败不是简单说明 RCCS 无效，而是揭示了 VLM-derived candidate evidence 的数据集依赖性。下一步需要引入 adaptive retention weight、teacher-margin gate、class-risk gate 或 region consistency，进一步区分可恢复证据与触发噪声。

### 8.3 Positioning 1-shot, 5-shot and 10-shot

GFS-VL 原论文报告 1-shot 与 5-shot。当前 RCCS 主结果主要集中在 5-shot，因此后续需要补齐 1-shot 诊断，并构造严格遵循原文 support construction 口径的 10-shot。若 1-shot 结果较差，不能简单回避，而应解释为候选源质量瓶颈：RCCS 控制的是候选监督进入训练的风险，不负责从极少支持样本中凭空生成可靠 novel evidence。若 10-shot 中 RCCS 收益更明显，则可以形成更完整的 shot-scaling 叙事：当 support 数量增加、candidate quality 提升时，风险控制监督路由更能发挥作用。

## 9. Limitations

当前初稿仍有几个明确边界。

1. RCCS 的现有强证据主要来自 5-shot；1-shot 与 10-shot 曲线仍需补齐。
2. Soft retention 在 ScanNet++ 上表现 split-dependent，说明固定触发条件和固定权重还不是最终形态。
3. 当前公式将 base-conflict 抽象为 teacher/base confidence 阈值，最终论文需要对照代码实现给出更精确的判定细节。
4. 本文尚未引入真正 region-level consistency，当前 gate 仍主要基于 point-level candidate 与 teacher evidence。
5. 当前引用仍为占位，正式投稿前需要补全 GFS-VL、GW、CAPL、attMPTI、PIFS、COSeg、RegionPLC、OpenScene、PTv3、ScanNet200、ScanNet++ 等文献条目。

## 10. Conclusion

本文提出 RCCS，一种用于 generalized few-shot 3D point cloud segmentation 的风险控制候选监督框架。不同于将 3D VLM 伪标签直接转换为 hard target，RCCS 将 novel evidence 视为带风险的候选集合，并根据 base evidence、candidate cardinality 和多源一致性将其路由到 hard、partial 或 ignore 通道。通过阻断 base-conflicting novel singleton 的 hardening，RCCS 在 ScanNet200 上稳定提升 5-shot HM；通过 evidence-aware soft retention，RCCS 进一步揭示被 block 的候选桶中存在可恢复 novel evidence，并在 ScanNet++ 上改善 worst-split behavior。本文的核心结论是：在 VLM 辅助的少样本三维分割中，真正重要的不是产生更多 novel pseudo-label，而是让不确定候选以合适的风险和强度进入训练。

## Appendix A. Claim-Evidence Map

| Claim | Evidence | Status |
|---|---|---|
| GFS-VL 使用 support prototype 筛选 3D VLM raw pseudo-label | GFS-VL PDF Method 4.2，公式 (3)-(6) | supported |
| GFS-VL 使用 adaptive infilling 补全 filtered/unlabeled novel region | GFS-VL PDF Method 4.3，公式 (7)-(9) | supported |
| GFS-VL 使用 novel-base mix 保留 novel support context | GFS-VL PDF Method 4.4 与 supplementary Algorithm 1 | supported |
| RCCS guard 的核心是阻断 base-conflicting singleton hardening | 原因分析56/57 与当前实验命名 v3J | supported by project evidence |
| ScanNet200 上 RCCS guard full5 HM 高于 paper | 原因分析56，ScanNet200 v3J mean HM 0.4425 vs paper 0.4312 | supported |
| ScanNet++ 上 soft retention 降低 HM 方差 | 原因分析56，HM std 0.0207 -> 0.0125 | supported |
| soft retention 不是简单增加 candidate coverage | 原因分析56 训练统计，candidate size 变化很小 | supported |
| 1-shot/10-shot 曲线可支撑候选质量随 shot 增加而增强的叙事 | 行动路线6，目前仍需实验结果 | needs evidence |

## Appendix B. 待补图表

1. Pipeline figure：Algorithm 0 GFS-VL 到 Algorithm 1 RCCS 的流程图。
2. Risk routing figure：hard、partial、ignore 三通道示意图。
3. Main table：GFS-VL paper、RCCS guard、RCCS soft retention 在 ScanNet200/ScanNet++ 的 full5 对比。
4. Split stability table：mean/std/min/max。
5. Candidate statistics table：candidate size、partial_to_hard、base_reject、soft_retain ratio。
6. Shot-scaling figure：1-shot、5-shot、10-shot 下 baseline 与 RCCS 的 HM/Novel/Base 曲线。
7. Class-level delta bar chart：soft retention 帮助和伤害的类别。

## Appendix C. 正式论文引用占位

正式论文中至少需要补齐以下引用：

```text
[GFS-VL] Generalized Few-shot 3D Point Cloud Segmentation.
[GW] Generalized few-shot point cloud segmentation via geometric words.
[CAPL] Co-occurrence/prototype learning for generalized few-shot segmentation.
[attMPTI] Few-shot 3D point cloud semantic segmentation.
[PIFS] Generalized few-shot semantic segmentation baseline.
[COSeg] Correlation optimization for few-shot segmentation.
[RegionPLC] Region-level 3D-language association / 3D VLM.
[OpenScene] Open-vocabulary 3D scene understanding.
[PTv3] Point Transformer V3.
[ScanNet200] ScanNet200 dataset.
[ScanNet++] ScanNet++ dataset.
```
