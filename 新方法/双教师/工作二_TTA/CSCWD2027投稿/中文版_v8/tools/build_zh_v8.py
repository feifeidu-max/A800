"""Apply the v17-to-v18 English changes (symbol-by-symbol rewrite) to the Chinese edition."""
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
zh = (HERE / '../中文版_v7/main_zh.tex').read_text(encoding='utf-8')

R = []

R.append((r'''% CSCWD 2027 中文阅读版 v7（对应英文版 2026-11-28 修订，
% 本地基准：english_v17/main.tex）''',
          r'''% CSCWD 2027 中文阅读版 v8（对应英文版 2026-11-28 修订，
% 本地基准：english_v18/main.tex）'''))

R.append((r'''\caption{两阶段支持引导读出。\textbf{支持建立：}利用冻结特征和类别—场景权重拟合岭回归，根据留出的支持样本选择正则化强度、温度和融合权重，随后在全部支持样本上重新拟合。\textbf{查询推理：}将校准后的读出概率与源预测头的概率融合。两个阶段共享参数 $\mathbf W$、$T$ 和 $\alpha$。}''',
          r'''\caption{支持引导读出。在建立阶段，类别—场景权重均衡岭回归拟合；留出的支持样本在全部支持重拟合之前选定正则化强度、温度 $T$ 和读出权重 $\alpha$。查询场景复用拟合得到的矩阵 $\mathbf W$、$T$ 和 $\alpha$，融合读出概率与源概率。}'''))

R.append((r'''协作者在标注室内扫描数据时，可以注册某个新类的少量样例，同时在其他房间中继续使用熟悉的类别。在广义少样本三维点云分割（GFS-PCS）~\cite{gfsvl,hop3d}中，每组支持注册为每个新类指定 $K$ 个带标注的扫描或数据块（即 $K$ 样本），同时还可使用已有的基类训练标注。查询扫描中的每个原始点都须从 $\mathcal Y=\mathcal Y_{\rm b}\cup\mathcal Y_{\rm n}$ 中获得一个标签，其中基类集合与新类集合互不相交。用 $1,\ldots,C$ 对这 $C=|\mathcal Y|$ 个类别编号。''',
          r'''在广义少样本三维点云分割（GFS-PCS）~\cite{gfsvl,hop3d} 中，每组支持注册为每个新类指定 $K$ 个带标注的扫描或分块（即 $K$ 样本），并可使用基类的训练标注。每个查询点都必须从 $\mathcal Y=\mathcal Y_{\rm b}\cup\mathcal Y_{\rm n}$ 中获得一个标签，其中 $\mathcal Y_{\rm b}$ 与 $\mathcal Y_{\rm n}$ 是互不相交的基类与新类集合。我们以 $1,\ldots,C$ 为这 $C=|\mathcal Y|$ 个类别编号；集合两侧的竖线表示其基数。'''))

R.append((r'''将查询扫描记为 $\mathcal P=\{(\mathbf u_j,\mathbf a_j)\}_{j=1}^{N_q}$，其中 $N_q$ 为原始点数，$\mathbf u_j\in\R^3$ 为点的位置，$\mathbf a_j$ 包含颜色和表面法线。设 $\mathbf p_j^{\rm out}$ 为点 $j$ 的最终概率行向量，则其标签为 $\hat y_j=\arg\max_{c\in\mathcal Y}p_{j,c}^{\rm out}$，其中 $c$ 为类别索引。查询标签仅用于评估：$\mathrm{HM}=2BN/(B+N)$ 取基类与新类平均 IoU 的调和平均，以兼顾两类表现，$B$ 和 $N$ 分别表示这两组类别的平均 IoU。''',
          r'''查询扫描 $\mathcal P=\{(\mathbf u_j,\mathbf a_j)\}_{j=1}^{N_q}$ 包含 $N_q$ 个原始点。点 $j$ 具有坐标 $\mathbf u_j\in\R^3$ 和观测属性 $\mathbf a_j$，包括颜色与表面法线。其最终概率行向量 $\mathbf p_j^{\rm out}$ 的每个分量对应一个类别：$p_{j,c}^{\rm out}$ 为类别 $c$ 的概率。预测标签 $\hat y_j=\arg\max_{c\in\mathcal Y}p_{j,c}^{\rm out}$ 取概率最大的类别。查询标签仅用于评价。基类与新类的平均 IoU 分别记为 $B$ 与 $N$；二者的调和平均为 $\mathrm{HM}=2BN/(B+N)$（两者均为零时取零）。'''))

R.append((r'''源模型已经使用注册的新类支持样本进行过训练。我们固定其参数 $\theta$，并利用允许使用的标注构建支持库 $\mathcal S=\{(\mathbf x_i,y_i,g_i)\}_{i=1}^{N_s}$。对于 $N_s$ 个支持点中的每个点，$\mathbf x_i\in\R^{1\times d}$ 为冻结特征行向量，$y_i$ 为标签，$g_i$ 为物理场景标识，$\mathbf p_i^0$ 为源模型在 $C$ 个类别上的概率行向量。为在不改变表征的前提下复用这些支持样本，我们拟合联合线性读出 $\mathbf W\in\R^{d\times C}$：''',
          r'''我们冻结已在注册支持样本上完成训练的源模型的参数 $\theta$。其带标注的支持库为 $\mathcal S=\{(\mathbf x_i,y_i,g_i)\}_{i=1}^{N_s}$。对 $N_s$ 个支持点中的点 $i$，$\mathbf x_i\in\R^{1\times d}$ 是由 $d$ 维冻结特征构成的实数行向量，$y_i\in\mathcal Y$ 为其类别，$g_i$ 为其物理场景。上标 $0$ 表示冻结预测头：$\mathbf p_i^0$ 是它给出的 $C$ 个类别的概率行向量。联合线性读出矩阵 $\mathbf W\in\R^{d\times C}$ 求解如下岭回归问题'''))

R.append((r'''其中，$d$ 为特征维度，$\mathbf e_{y_i}$ 为独热编码的目标行向量，$w_i$ 为非负的支持点权重，满足 $\sum_i w_i=1$，$\rho>0$ 为岭正则化强度。式中的两种范数分别为欧氏范数和 Frobenius 范数。需要确定的是，如何为不同场景提供的不均衡证据赋权，如何控制对少数几个房间的拟合程度，以及如何将读出分数与源预测概率结合。''',
          r'''独热行向量 $\mathbf e_{y_i}$ 仅在类别 $y_i$ 处为 1，其余为 0。非负权重 $w_i$ 在全部支持点上求和为 1。欧氏范数 $\|\cdot\|_2$ 度量每行的拟合误差；Frobenius 范数 $\|\cdot\|_{\rm F}$ 以强度 $\rho>0$ 惩罚 $\mathbf W$ 的规模。'''))

R.append((r'''图~\ref{fig:overview} 区分了支持建立与查询推理两个阶段。在建立阶段，类别与场景权重均衡证据，留出支持样本的分数引导岭正则化强度的选择，校准则在选定融合权重之前确定读出的置信度。在全部支持上重新拟合后，读出与冻结预测头对相同的查询特征打分，二者的概率在执行相应协议所需的重建之前完成混合。''',
          r'''图~\ref{fig:overview} 中的支持建立阶段产出三个供所有查询场景共享的参数：重新拟合的读出矩阵 $\mathbf W$、分数温度 $T$ 和读出概率权重 $\alpha$。类别—场景权重均衡拟合；留出的支持样本确定其正则化与校准。推理时，两个预测头对同一特征打分，然后进行概率融合。'''))

R.append((r'''对某个房间进行稠密采样，可能会使其采样点对拟合产生过大的影响。设 $\mathcal G_c=\{g_i:y_i=c\}$ 为包含类别 $c$ 的物理场景集合，$R_c=|\mathcal G_c|$ 为场景数，$n_{c,g}$ 为场景 $g$ 中选取的类别 $c$ 的点数，统计时合并该场景的所有扫描与数据块。令''',
          r'''对类别 $c$，令 $\mathcal G_c=\{g_i:y_i=c\}$ 为其支持场景集合，$R_c=|\mathcal G_c|$ 为场景数。对场景 $g\in\mathcal G_c$，$n_{c,g}$ 统计该场景全部扫描与分块中选取的类别 $c$ 点数。支持点 $i$ 的权重为'''))

R.append((r'''由此，每个类别获得总权重 $1/C$，并在包含该类的各个场景间均分，不受采样点密度影响。将特征与目标分别按行堆叠为矩阵 $\mathbf X$ 和 $\mathbf Y$，并令 $\mathbf D=\operatorname{diag}(w_1,\ldots,w_{N_s})$。记 $\mathbf G=\mathbf X^\top\mathbf D\mathbf X$、$\mathbf Q=\mathbf X^\top\mathbf D\mathbf Y$（$\top$ 表示转置），则式~\eqref{eq:objective} 可通过下式求解：''',
          r'''每个类别获得总权重 $1/C$，并在其各场景间均分。$\mathbf X\in\R^{N_s\times d}$ 与 $\mathbf Y\in\R^{N_s\times C}$ 的行分别为支持特征与独热目标。$N_s\times N_s$ 矩阵 $\mathbf D=\operatorname{diag}(w_1,\ldots,w_{N_s})$ 的对角线上为各点权重，其余为零。我们构造 $d\times d$ 的加权特征 Gram 矩阵 $\mathbf G=\mathbf X^\top\mathbf D\mathbf X$ 和 $d\times C$ 的特征—目标交叉乘积 $\mathbf Q=\mathbf X^\top\mathbf D\mathbf Y$，其中 $\top$ 表示转置。在惩罚 $\rho=\rho_\gamma$ 下，式~\eqref{eq:objective} 的解 $\mathbf W_\gamma$ 满足'''))

R.append((r'''其中，$\mathbf I_d$ 为单位矩阵，以 $\mathbf G$ 的对角元素均值为尺度，将相对强度 $\gamma>0$ 换算为岭正则化强度（$\operatorname{tr}$ 表示矩阵的迹）。我们直接在维度为 $d=256$ 的原始特征上以双精度（FP64）求解，不做中心化或归一化，也不设截距。只需拟合 $dC$ 个系数：57 个类别对应 14,592 个系数，30 个类别对应 7,680 个系数。''',
          r'''其中 $\mathbf I_d$ 为 $d$ 维单位矩阵，$\operatorname{tr}$ 对对角元素求和。将 $\mathbf G$ 的对角均值乘以相对强度 $\gamma>0$，即得绝对岭惩罚 $\rho_\gamma$。我们在 $d=256$ 的原始特征上以双精度求解，不做中心化、归一化，也不设截距：共 $dC$ 个系数，57 类时为 14,592 个，30 类时为 7,680 个。'''))

R.append((r'''为在未参与读出拟合的点上评估新增读出，五样本设置下每一折均留出一个完整的物理场景，涵盖该场景中的所有扫描、数据块和类别。在一样本设置下，我们分别对每个类别的点按原始坐标、扫描名称和原始点索引的字典序排序。各类的前半部分组成一折（点数为奇数时前半部分多取一个点），其余部分组成另一折。这种划分允许同一场景的点出现在不同折中。五样本设置要求每个类别至少覆盖两个场景，一样本设置要求每个类别至少包含两个不同的原始点。每个训练折均须包含全部类别。对每个 $\gamma\in\Gamma=\{0.01,0.1,1\}$，我们在训练折上重新计算 $w_i$ 和 $\rho_\gamma$，并为留出的点计算分数：''',
          r'''五样本设置下，每一折从新的读出拟合中留出一个物理场景（含其全部扫描、分块和类别）。一样本设置下，我们对每个类别的点按原始坐标、扫描名称和原始点索引的字典序排序：前半部分构成一折（点数为奇数时前半部分多取一个点），其余构成另一折。这两折可以共用同一场景。我们要求五样本时每类至少覆盖两个场景、一样本时每类至少有两个不同的原始点，且每个训练折都保留全部类别。对候选集 $\Gamma=\{0.01,0.1,1\}$ 中的每个相对惩罚 $\gamma$，我们在训练折上重新计算 $w_i$ 与 $\rho_\gamma$。折外分数行向量 $\mathbf z_i^\gamma$ 为留出点 $i$ 在每个类别上的一个分数：'''))

R.append((r'''其中，$f(i)\in\{1,\ldots,F\}$ 为点 $i$ 所在折的编号，$F$ 为总折数，上标 $(-f(i))$ 表示仅在其余各折上拟合。对于分数行向量 $\mathbf z$ 和温度 $T$，令 $S_T(\mathbf z)_c=\exp(z_c/T)/\sum_{k=1}^C\exp(z_k/T)$ 表示类别 $c$ 的概率，其中分母对类别索引 $k$ 求和。我们采用完整支持库的权重，利用各读出自身的折外分数校准其置信度~\cite{guo2017}：''',
          r'''共 $F$ 折，$f(i)\in\{1,\ldots,F\}$ 为包含点 $i$ 的折，上标 $(-f(i))$ 表示不含该折的拟合。对分数行向量 $\mathbf z$，$z_k$ 是其在类别 $k$ 上的分量。温度 $T>0$ 时，softmax 给出类别 $c$ 的概率 $S_T(\mathbf z)_c=\exp(z_c/T)/\sum_{k=1}^C\exp(z_k/T)$，其中 $\exp$ 为自然指数。对每个 $\gamma$，拟合的温度 $T_\gamma$ 使全部 $N_s$ 个折外预测的损失最小~\cite{guo2017}：'''))

R.append((r'''我们以逆温度 $1/T\in[10^{-4},10^4]$ 为变量求解：先根据区间两端的导数判断最优解是否位于边界；若不在边界，则进行 80 次二分迭代。随后，将校准后的概率行向量与源预测融合：''',
          r'''以 $y_i$ 为下标的方括号取出观测标签对应的概率；$\log$ 为自然对数。校准使用完整支持库的权重。逆温度 $1/T\in[10^{-4},10^4]$ 的端点导数可判断最优解是否位于边界；若不在边界，则进行 80 次二分。对候选集 $\mathcal A=\{0,0.05,0.1,0.2,0.4\}$ 中的读出权重 $\alpha$，点 $i$ 的混合类别分布为'''))

R.append((r'''对各个读出权重 $\alpha\in\mathcal A=\{0,0.05,0.1,0.2,0.4\}$，我们比较真实支持标签的加权负对数似然 $-\sum_iw_i\log p_{i,y_i}^{\gamma,\alpha}$（取自然对数）。由于各候选共用仅采用源预测的端点 $\alpha=0$，不同的候选方案共有 13 个。若多个候选的损失与最小值之差不超过 $10^{-12}$，则优先选择较小的 $\alpha$，其次选择较大的 $\gamma$。只有当选中方案相较于仅采用源预测所降低的损失超过这一容差时，才使用融合预测，否则保留源预测。星号表示选定值：若 $\alpha^*>0$，则在全部支持样本上重新计算权重和岭回归统计量，重新拟合 $\mathbf W_{\gamma^*}$，并保留 $T_{\gamma^*}$ 和 $\alpha^*$ 供所有查询扫描使用。''',
          r'''我们以加权负对数似然 $-\sum_iw_i\log p_{i,y_i}^{\gamma,\alpha}$ 最小化来选出 $(\gamma^*,\alpha^*)$，其中 $p_{i,y_i}^{\gamma,\alpha}$ 是 $\mathbf p_i^{\gamma,\alpha}$ 在候选组合 $(\gamma,\alpha)$ 下对应观测类别 $y_i$ 的分量。共享的源端点 $\alpha=0$ 使不同候选共 13 个。损失与最小值之差在 $10^{-12}$ 以内时优先较小的 $\alpha$，其次较大的 $\gamma$；除非选定的混合比源预测改善超过该容差，否则保留源预测。星号标记选定值。当 $\alpha^*>0$ 时，我们在全部支持上重新计算权重与岭回归统计量，并重新拟合 $\mathbf W_{\gamma^*}$。该矩阵及其校准温度 $T_{\gamma^*}$ 与 $\alpha^*$ 即图~\ref{fig:overview} 中复用的参数。'''))

R.append((r'''用 $m$ 表示编码器处理的查询单元索引。对冻结模型进行一次前向计算，即可同时得到该单元的特征 $\mathbf x_m^{\rm q}$ 和源预测概率行向量 $\mathbf p_m^{0,\rm q}$。为将模型已学到的类别预测与本组支持注册提供的证据相结合，我们在同一基类与新类联合词表上融合概率：''',
          r'''设 $\mathcal C$ 为编码器处理的查询单元集合，$m$ 为其中一个单元的索引。上标 $\mathrm q$ 标记同一次前向计算给出的查询特征 $\mathbf x_m^{\rm q}$ 与冻结预测头概率 $\mathbf p_m^{0,\rm q}$。融合概率行向量 $\mathbf p_m^{\rm unit}$ 以权重 $1-\alpha^*$ 取源预测、$\alpha^*$ 取读出：'''))

R.append((r'''若选定的是仅采用源预测的端点，则直接取 $\mathbf p_m^{\rm unit}=\mathbf p_m^{0,\rm q}$。无需针对查询数据另行拟合。''',
          r'''若选中的是源端点，则直接取 $\mathbf p_m^{\rm unit}=\mathbf p_m^{0,\rm q}$，无需针对查询数据的任何拟合。'''))

R.append((r'''令 $\pi(j)$ 将原始点 $j$ 映射到集合 $\mathcal C$ 中对应的查询单元，并令 $r=|\mathcal P|/|\mathcal C|$。映射得到的概率行向量为 $\mathbf p_j=\mathbf p_{\pi(j)}^{\rm unit}$。对于恒等映射协议（$r=1$），原样保留该概率，即 $\mathbf p_j^{\rm out}=\mathbf p_j$。当 $r>1$ 时，同一单元中的各点继承相同的概率；我们利用邻近且表面相容的锚点细化这些复制到各点的概率。

每个单元 $m$ 取其中索引最小的原始点 $a(m)=\min\{j:\pi(j)=m\}$ 作为锚点，其概率行向量为 $\mathbf p_m^{\rm rep}=\mathbf p_{a(m)}$。上横线用于标记锚点的坐标、颜色和法线。对于点 $j$，$\mathbf v_j$ 为缩放至 $[0,1]$ 的 RGB 颜色，$\mathbf n_j$ 为记录的法线。我们从 $0.03$~m 范围内选取最近的至多三个锚点，构成候选集 $\mathcal N_j$。记位移为 $\mathbf t_{jm}=\mathbf u_j-\bar{\mathbf u}_m$，定义距离 $d_{jm}=\|\mathbf t_{jm}\|_2$、法向一致性 $q_{jm}=|\mathbf n_j^\top\bar{\mathbf n}_m|$ 和平面偏移''',
          r'''逆映射 $\pi(j)$ 给出原始点 $j$ 在 $\mathcal C$ 中被指派的单元。比值 $r=|\mathcal P|/|\mathcal C|$ 是平均每个单元对应的原始点数。复制单元预测即得初始行向量 $\mathbf p_j=\mathbf p_{\pi(j)}^{\rm unit}$。在恒等映射协议（$r=1$）下，$\mathbf p_j^{\rm out}=\mathbf p_j$。当 $r>1$ 时，我们用邻近且表面相容的锚点细化这些复制的行向量。

锚点编号 $a(m)=\min\{j:\pi(j)=m\}$ 取指派给单元 $m$ 的编号最小的原始点；其代表概率行向量为 $\mathbf p_m^{\rm rep}=\mathbf p_{a(m)}$。点 $j$ 的 $\mathbf v_j$ 为缩放至 $[0,1]$ 的 RGB 颜色，$\mathbf n_j$ 为记录的法线。上横线标记锚点属性：$\bar{\mathbf u}_m$、$\bar{\mathbf v}_m$、$\bar{\mathbf n}_m$ 分别是 $a(m)$ 处的坐标、颜色与法线。候选集 $\mathcal N_j$ 包含 $0.03$~m 内最近锚点（至多三个）对应的单元编号。对 $m\in\mathcal N_j$，$\mathbf t_{jm}=\mathbf u_j-\bar{\mathbf u}_m$ 为锚点指向该点的位移，$d_{jm}=\|\mathbf t_{jm}\|_2$ 为其长度，$q_{jm}=|\mathbf n_j^\top\bar{\mathbf n}_m|$ 为法向一致性的绝对值。平面偏移 $h_{jm}$ 是位移在两个法向 $\mathbf n$ 上投影绝对值中的较小者：'''))

R.append((r'''当 $\|\mathbf n_j\|_2>0$、$q_{jm}\ge0.8660254$ 且 $h_{jm}\le0.01$~m 时，指示量 $\delta_{jm}$ 取 1，否则取 0。被剔除的锚点不再补选。记颜色距离为 $b_{jm}=\|\mathbf v_j-\bar{\mathbf v}_m\|_2$，则候选锚点的权重为''',
          r'''当 $\|\mathbf n_j\|_2>0$、$q_{jm}\ge0.8660254$ 且 $h_{jm}\le0.01$~m 时，二值门控 $\delta_{jm}$ 取 1，否则取 0。被剔除的锚点不再补选。记 RGB 颜色距离为 $b_{jm}=\|\mathbf v_j-\bar{\mathbf v}_m\|_2$，则锚点 $m$ 对点 $j$ 的未归一化核权重 $\kappa_{jm}$ 为'''))

R.append((r'''空间、颜色和法向的尺度参数分别为 $\sigma_u=0.02$~m、$\sigma_v=0.10$ 和 $\sigma_n=0.10$。若总权重 $s_j=\sum_{m\in\mathcal N_j}\kappa_{jm}>0$，则邻域概率行向量为 $\tilde{\mathbf p}_j=\sum_{m\in\mathcal N_j}\kappa_{jm}\mathbf p_m^{\rm rep}/\max(s_j,\varepsilon)$，其中分母下限为 $\varepsilon=10^{-300}$；若 $s_j=0$，则保留原概率，即 $\tilde{\mathbf p}_j=\mathbf p_j$。原始点的最终概率行向量取重建结果 $\mathbf p_j^{\rm B}$：''',
          r'''空间、颜色和法向的尺度参数分别为 $\sigma_u=0.02$~m、$\sigma_v=0.10$ 和 $\sigma_n=0.10$。记总锚点权重 $s_j=\sum_{m\in\mathcal N_j}\kappa_{jm}$。当 $s_j>0$ 时，邻域估计为 $\tilde{\mathbf p}_j=\sum_{m\in\mathcal N_j}\kappa_{jm}\mathbf p_m^{\rm rep}/\max(s_j,\varepsilon)$，分母下限为 $\varepsilon=10^{-300}$；否则 $\tilde{\mathbf p}_j=\mathbf p_j$。混合系数 $\beta$ 决定该估计与复制行向量的占比。上标 $\mathrm B$ 表示重建分支，其最终点概率为'''))

R.append((r'''\caption{全场景比较（\%）。读出行中加粗的分数为所列少样本方法中的列最优。HOP3D（文献结果）给出原论文报告的成绩~\cite{hop3d}；高亮的 HM 增益以“HOP3D（本文源模型）”这一匹配的关闭读出对照为基准，使用未舍入的差值计算。B／N／A 分别为基类、新类和全部类别的平均 IoU。}''',
          r'''\caption{全场景比较（\%）。加粗标记所列少样本方法中的列最大值（含并列）；全监督结果仅作参照、不参与排名。HOP3D（文献结果）给出原论文报告的成绩~\cite{hop3d}。带底纹的 HM 增益（百分点）在舍入前比较读出与“HOP3D（本文源模型）”在同一批冻结权重上的差异。B／N／A 分别为基类、新类和全部类别的平均 IoU。}'''))

R.append((r'''GFS-VL~\cite{gfsvl} & 40.92 & 43.12 & 29.47 & 31.82 & 68.48 & 29.18 & 37.45 & 67.57 & 31.67 & 39.23 & 61.39 & 19.42 & 36.21 & 60.05 & 21.66 & 37.02 \\
HOP3D（文献结果）~\cite{hop3d} & 43.42 & 45.52 & 29.32 & 34.34 & 68.45 & 31.80 & 39.52 & 67.36 & 34.38 & 41.32 & 61.72 & 19.23 & 36.23 & 62.40 & 23.70 & 39.18 \\''',
          r'''GFS-VL~\cite{gfsvl} & 40.92 & 43.12 & 29.47 & 31.82 & 68.48 & 29.18 & 37.45 & \textbf{67.57} & 31.67 & 39.23 & 61.39 & 19.42 & 36.21 & 60.05 & 21.66 & 37.02 \\
HOP3D（文献结果）~\cite{hop3d} & 43.42 & \textbf{45.52} & 29.32 & 34.34 & 68.45 & 31.80 & 39.52 & 67.36 & \textbf{34.38} & \textbf{41.32} & 61.72 & 19.23 & 36.23 & 62.40 & 23.70 & 39.18 \\'''))

R.append((r'''配对 HM 增益（百分点） & \cellcolor{readoutbest}\textbf{+0.600} & \cellcolor{readoutbest}\textbf{+0.817} & \cellcolor{readoutbest}\textbf{+2.552} & \cellcolor{readoutbest}\textbf{+4.847} & \multicolumn{12}{l}{\emph{同一批权重、注册与查询前向计算下，读出开启减去关闭的结果。}} \\''',
          r'''配对 HM 增益（百分点） & \cellcolor{readoutbest}+0.600 & \cellcolor{readoutbest}+0.817 & \cellcolor{readoutbest}+2.552 & \cellcolor{readoutbest}+4.847 & \multicolumn{12}{l}{\emph{同一批权重、注册与查询前向计算下，读出开启减去关闭的结果。}} \\'''))

R.append((r'''\textbf{基准。}ScanNet200~\cite{scannet200} 在 312 个验证扫描中涵盖 12 个基类和 45 个新类。ScanNet++~\cite{scannetpp} 在 50 个高保真验证场景中涵盖 12 个基类和 18 个新类，其查询映射为多对一。种子 10、20、30、40 和 50 定义了五组一样本与五样本注册。基类支持样本取自训练标注；新类支持样本遵循各注册的类别—扫描或类别—分块范围。每类至多抽取八个半径 0.5 m 的局部块，每块至多 16 个获准使用的点，随后去重。

\textbf{比较对象。}表~\ref{tab:main} 涵盖原型扩展（PIFS~\cite{pifs}）、标签传播（AttMPTI~\cite{attmpti}）、支持—查询相关性（COSeg~\cite{coseg}）、几何词（GW~\cite{gw}）、视觉—语言监督（GFS-VL~\cite{gfsvl}）和分层正交原型（HOP3D~\cite{hop3d}）。我们列出原始 HOP3D 成绩作为参照，并在本文冻结的复现模型~\cite{du2026} 上度量读出增益：对每组支持注册，在同一次查询前向计算中比较开启与关闭读出两种预测。


\textbf{实现。}本文的 HOP3D 复现模型使用 PTv3~\cite{ptv3}、颜色与法线输入，输出 256 维特征。推理在覆盖全部点的球形裁剪内对概率和特征取平均（0.02 m 体素，每块至多 102,400 个点）。ScanNet++ 保留 0.01 m 预采样的逆映射。拟合与校准使用双精度；查询推理在单张 A800 上禁用混合精度和 TF32（PyTorch 2.1.0，CUDA 11.8）。

\textbf{指标。}预测完成后，独立评价器根据每次运行在整个验证集上的混淆矩阵计算 B、N、A 和 HM，排除标记为忽略的标签，并将并集为空的类别的 IoU 记为零。先在每组注册内对推理种子 20261106 和 20261107 取平均，再对各组注册等权平均。配对增益使用未经舍入的分数。''',
          r'''\textbf{基准。}ScanNet200~\cite{scannet200} 有 12 个基类和 45 个新类（312 个验证扫描）；ScanNet++~\cite{scannetpp} 有 12 个和 18 个（50 个验证场景）。五组注册（种子 10、20、30、40、50）按类别及扫描或分块指定一样本或五样本的新类支持样本。基类标签来自训练。每类至多采样八个半径 0.5 m 的局部块，每块至多 16 个获准使用的原始点，随后去重。

\textbf{比较对象。}表~\ref{tab:main} 包含原型扩展（PIFS~\cite{pifs}）、标签传播（AttMPTI~\cite{attmpti}）、支持—查询相关性（COSeg~\cite{coseg}）、几何词（GW~\cite{gw}）、视觉—语言监督（GFS-VL~\cite{gfsvl}）和分层原型（HOP3D~\cite{hop3d}）。已发表的 HOP3D 分数提供背景参照；增益则在本文冻结的复现模型~\cite{du2026} 上，用相同的支持样本与查询前向计算比较读出开启与关闭。

\textbf{实现。}冻结的 PTv3~\cite{ptv3} 从颜色与法线生成 256 维特征。我们在覆盖全部点的球形裁剪内对特征与概率取平均（0.02 m 体素，每块至多 102,400 个点）。ScanNet++ 保留 0.01 m 预采样的逆映射。拟合与校准使用双精度；推理在单张 A800 上禁用混合精度与 TF32（PyTorch 2.1.0，CUDA 11.8）。

\textbf{指标。}预测完成后，独立评价器根据每次运行的完整验证集混淆矩阵计算 $B$、$N$、全类平均 IoU（$A$）和 HM。忽略的标签不参与计算；并集为零的类别记为零分。每项指标先在每组注册内对种子 20261106 和 20261107 取平均，再对各组注册等权平均；增益使用未舍入的配对分数。'''))

R.append((r'''读出使 HOP3D 在全部 20 组“设置—注册”配对中都得到改善（图~\ref{fig:gains} 左侧）。一样本／五样本设置下，ScanNet200 上的平均 HM 增益为 0.600／0.817 个点，ScanNet++ 上为 2.552／4.847 个点（表~\ref{tab:main}）。在 ScanNet++ 五样本设置下，新类 IoU（23.79 升至 28.16）与基类 IoU（61.72 升至 64.49）共同促成 HM 从 34.339 升至 39.186。在 ScanNet200 五样本设置下，新类 IoU 从 33.39 升至 34.31，基类 IoU 从 67.04 变为 67.08。''',
          r'''HOP3D 在全部 20 组“设置—注册”配对中都得到改善（图~\ref{fig:gains} 左侧）。一样本／五样本的 HM 增益在 ScanNet200 上为 0.600／0.817，在 ScanNet++ 上为 2.552／4.847（表~\ref{tab:main}）。在 ScanNet++ 五样本设置下，新类 IoU（23.79 升至 28.16）与基类 IoU（61.72 升至 64.49）同时提高，使 HM 从 34.339 升至 39.186。在 ScanNet200 五样本设置下，新类 IoU 从 33.39 升至 34.31，基类 IoU 保持在 67 附近（67.04 至 67.08）。'''))

R.append((r'''\textbf{向第二种训练来源迁移。}我们的第二个冻结 PTv3 源模型是双教师论文~\cite{du2026} 的学生模型，该论文已被 PDCAT 2026 录用，目前正在出版流程中。其教师模型使用支持场景的完整标注进行校准，并使用训练标注完成 ScanNet200 的噪声审计。''',
          r'''\textbf{向第二种训练来源迁移。}我们的第二个冻结 PTv3 源模型是先前双教师研究~\cite{du2026} 中的学生模型。其教师模型使用支持场景的完整标注进行校准，并使用训练标注完成 ScanNet200 的噪声审计。'''))

R.append((r'''\caption{本文 HOP3D 复现模型在五样本设置下的点云局部裁剪。读出能够区分（a）白板与窗框、（b）水槽与架子，以及（c）办公椅与普通椅。四列均采用相同的裁剪区域与相机视角；计算目标类 IoU 时计入了当前视角下被遮挡的有效点。}''',
          r'''\caption{匹配的 HOP3D 五样本局部裁剪：（a）白板与窗框、（b）水槽与架子、（c）办公椅与普通椅。目标类 IoU 统计裁剪区内全部有效原始点，包括当前视角下被遮挡的点。}'''))

R.append((r'''\textbf{逐点的标签变化。}图~\ref{fig:qualitative} 使用 HOP3D 五样本设置下的第~1 组注册和推理种子 20261106，并固定裁剪区域与相机视角。白板（ScanNet++ \texttt{21d970d8de}）的目标类 IoU 从 44.70 升至 88.51，水槽（ScanNet++ \texttt{3864514494}）从 6.29 升至 62.71，办公椅（ScanNet200 \texttt{scene0575\_02}）从 4.38 升至 84.86。在水槽示例中，许多原先被标为架子的点改判为水槽；当有人提及水槽时，共享地图需要能区分这两种物体。''',
          r'''\textbf{逐点的标签变化。}在固定的裁剪与相机视角下（HOP3D 五样本、第~1 组注册、种子 20261106），图~\ref{fig:qualitative} 显示目标类 IoU 的变化：白板（ScanNet++ \texttt{21d970d8de}）从 44.70 升至 88.51，水槽（ScanNet++ \texttt{3864514494}）从 6.29 升至 62.71，办公椅（ScanNet200 \texttt{scene0575\_02}）从 4.38 升至 84.86。水槽上许多点的标签由架子改为水槽，使共享地图在有人提到水槽时能够识别该设施。'''))

R.append((r'''\textbf{支持加权、校准与融合。}表~\ref{tab:ablation} 报告了本文 HOP3D 复现模型在选参时使用的指标，即支持样本的加权折外负对数似然（NLL）。各变体采用相同的折划分与评价权重，并各自在允许的范围内选参。在 ScanNet200／ScanNet++ 上，均匀拟合的五样本 NLL 为 0.908／1.011；各类别等权时降至 0.864／0.934，在各类别内进一步均衡房间权重后降至 0.862／0.932。不做温度校准时，NLL 为 0.925／1.228。仅使用读出（$\alpha=1$）时，一样本支持集上的 NLL 最低；在五样本设置下，融合将纯读出的 NLL 从 1.065／0.967 降至 0.862／0.932。相比冻结源模型，完整读出使 ScanNet++ 的一样本 NLL 降低了 42.4\%。''',
          r'''\textbf{支持加权、校准与融合。}表~\ref{tab:ablation} 使用 HOP3D 的选参准则：支持样本的加权折外负对数似然（NLL）。各变体在相同的折划分与评价权重上重新选择其允许的参数。ScanNet200／ScanNet++ 上的五样本 NLL：均匀拟合为 0.908／1.011，类别均衡为 0.864／0.934，类别—场景均衡为 0.862／0.932。去掉温度校准则为 0.925／1.228。仅用读出（$\alpha=1$）时一样本 NLL 最低；五样本下融合把 1.065／0.967 降至 0.862／0.932。在 ScanNet++ 一样本设置下，完整读出使源 NLL 降低 42.4\%。'''))

R.append((r'''\caption{本文 HOP3D 复现模型的组件消融：报告所选参数对应的加权折外 NLL（$\downarrow$），对五组注册取平均。“类别”和“场景”表示是否在拟合时均衡相应权重；“温度”和“融合”表示是否进行温度校准、是否融合源模型预测。所有变体采用相同的验证权重与折划分。}''',
          r'''\caption{本文 HOP3D 复现模型的组件消融：所选参数对应的加权折外 NLL（$\downarrow$），对五组注册取平均。“类别”／“场景”表示拟合均衡；“温度”／“融合”表示校准与源模型融合。$\checkmark$、$\times$ 与 -- 分别表示启用、禁用与不适用。所有变体共享评价权重与折划分。}'''))

R.append((r'''\textbf{特征表示与读出容量。}表~\ref{tab:capacity} 给出了两组各自配对的比较，均使用同一冻结的双教师学生模型，设置为 ScanNet200 五样本。使用原始特征时 HM 为 46.705，逐点 L2 归一化后为 46.492。在归一化前进行支持加权中心化，HM 达到 46.778，在五组注册中有两组优于原始特征。通过随机投影将特征从 256 维扩至 512 维，HM 为 46.703；再加 ReLU 后为 46.680。原始特征读出只需一半的系数（14,592 对 29,184），即可达到相当的水平。''',
          r'''\textbf{特征表示与读出容量。}在 ScanNet200 五样本设置下（表~\ref{tab:capacity}），双教师读出在原始特征上取得 46.705 HM，逐点 L2 归一化后为 46.492，归一化前做支持加权中心化为 46.778（在两组注册中优于原始特征）。在另一组配对测试中，512 维随机投影得到 46.703 HM，加 ReLU 后为 46.680。原始特征以一半的系数（14,592 对 29,184）达到同等水平。'''))

R.append((r'''\textbf{跨查询映射的邻域重建。}ScanNet++ 中每个查询单元对应 1.16--1.77 个原始点。我们在双教师学生模型上，于五样本设置的 24 个开发场景中选定 $\beta=0.75$，随后使用推理种子 20261106 在全部 50 个验证场景上进行评估（表~\ref{tab:reconstruction}）。重建使一样本／五样本的 HM 分别提高 0.221／0.206 个点，五组注册均有提升。该比较只采用一个推理种子，因此与采用两个种子的主要结果分开报告。ScanNet200 则采用恒等映射。在 ScanNet200 的 27 个开发扫描上，我们另以五样本、单组注册比较了概率平滑、特征平滑和分组融合，HM 的变化分别为 $+0.002$、$-0.009$ 和 $+0.025$ 个点。''',
          r'''\textbf{跨查询映射的邻域重建。}在 ScanNet++（$r=1.16$--$1.77$）上，我们在 24 个五样本开发场景中选定了 $\beta=0.75$。在全部 50 个场景上评价，双教师学生模型在一样本／五样本下分别获得 0.221／0.206 个 HM 点，五组注册均有提升（表~\ref{tab:reconstruction}；种子 20261106，与双种子主要结果分开报告）。ScanNet200 使用恒等映射。在五样本、单组注册的 27 个开发扫描上，概率平滑、特征平滑和分组融合分别使 HM 变化 $+0.002$、$-0.009$ 和 $+0.025$ 个点。'''))

R.append((r'''Q. Du, Y. Chen, and C. Chen, ``Efficient dual-teacher consensus distillation with reliability-aware re-weighting for generalized few-shot 3D semantic segmentation,'' accepted for publication in \emph{Proc. PDCAT 2026}, forthcoming.''',
          r'''Q. Du, Y. Chen, and C. Chen, ``Efficient dual-teacher consensus distillation with reliability-aware re-weighting for generalized few-shot 3D semantic segmentation,'' accepted for PDCAT 2026.'''))

for old, new in R:
    assert zh.count(old) == 1, ('replacement target not unique/missing: ' + old[:70])
    zh = zh.replace(old, new)

assert zh.count(r'\begin{document}') == 1 and zh.count(r'\end{document}') == 1
for env in ('figure*', 'table*', 'table', 'tabular*', 'equation', 'align',
            'thebibliography', 'enumerate', 'abstract', 'IEEEkeywords'):
    b, e = zh.count(r'\begin{' + env + '}'), zh.count(r'\end{' + env + '}')
    assert b == e, (env, b, e)
cites = [c.strip() for g in re.findall(r'\\cite\{([^}]+)\}', zh) for c in g.split(',')]
keys = re.findall(r'\\bibitem\{([^}]+)\}', zh)
assert set(cites) == set(keys) and len(keys) == len(set(keys)) == 20
labels = re.findall(r'\\label\{([^}]+)\}', zh)
refs = re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', zh)
assert set(refs) <= set(labels), set(refs) - set(labels)
graphics = re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}', zh)
assert graphics == ['fig1.pdf', 'registration_gains.pdf', 'qualitative_comparison.pdf'], graphics
assert zh.count(r'\cellcolor{readoutbest}\textbf{+') == 0

dest = HERE / 'main_zh.tex'
assert not dest.exists(), 'use a fresh output name'
dest.write_text(zh, encoding='utf-8', newline='\n')
print({'out': str(dest), 'bytes': dest.stat().st_size,
       'sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
       'replacements': len(R)})
