# 英文引言：两种版本

文中编号与本次英文主稿的参考文献一致。两个版本均保留润色前的前两段；三条贡献依次回应第二段的三个挑战。

## 非合并版（六个自然段）

3D point cloud semantic segmentation provides object labels for indoor navigation, manipulation, and human–computer interaction. People and robotic tools can share these labels as contextual information for coordination [1]. Diverse real environments require recognition beyond a predefined vocabulary, yet pointwise annotation demands reasoning about 3D structure, occlusion, and object boundaries. Extending perception with a few labeled examples therefore supports collaboration at a practical annotation cost. Generalized few-shot 3D point cloud segmentation (GFS-PCS) addresses this requirement by recognizing base and novel categories together from limited novel-class supports [2, 3].

The task presents three connected challenges. First, support evidence is uneven: classes differ in point counts, scene coverage, and within-scene populations, while neighboring points often describe the same object. Second, a few scenes cover limited appearance, geometry, and context; closely fitting them can reinforce scene-specific relations. Third, base and novel categories compete in a common label space with different supervision and prior knowledge. Adaptation must therefore balance evidence, control finite-support fitting, and coordinate base–novel decisions.

Few-shot segmentation methods transfer labels by relating query features to multiple support prototypes or by aggregating support–query correlations [4, 5]. In the generalized setting, vision–language supervision supplements sparse manual labels [2], while hierarchical orthogonal prototypes organize base and novel categories [3]. These approaches improve what the segmenter learns from limited annotations.

A different question remains once the segmenter is fixed: how should another classifier fitted to those annotations influence its predictions? An unweighted fit lets the most densely sampled room dominate a class. Its accuracy on the fitting points says little about how well its decisions carry to other rooms. Adding its raw scores to the source scores makes their relative influence depend on scale; replacing the source prediction altogether discards the original classifier's evidence.

A support label has two uses. During training it helps shape a representation; afterward it identifies which class should win at a particular location in that feature space. We therefore focus on the decision rule rather than the encoder. Evidence from distinct rooms should count separately, and a change to a source prediction should earn its weight on labeled points outside the new classifier's fitting set.

Our support-guided readout separates support setup from query inference (Fig. 1). First, class and scene weights prevent point density from determining a room’s influence within a class. Second, held-out support predictions determine the strength of ridge regularization. Third, the same predictions determine the readout temperature and its weight alongside the frozen head. After an all-support refit, the resulting classifier serves every query scene. A separate neighborhood step refines probabilities replicated by downsampling. On ScanNet++ [7] five-shot, the full readout raises HM from 34.339 to 39.186 on the same frozen HOP3D reproduction.

## 合并版（五个自然段，正式稿采用）

3D point cloud semantic segmentation provides object labels for indoor navigation, manipulation, and human–computer interaction. People and robotic tools can share these labels as contextual information for coordination [1]. Diverse real environments require recognition beyond a predefined vocabulary, yet pointwise annotation demands reasoning about 3D structure, occlusion, and object boundaries. Extending perception with a few labeled examples therefore supports collaboration at a practical annotation cost. Generalized few-shot 3D point cloud segmentation (GFS-PCS) addresses this requirement by recognizing base and novel categories together from limited novel-class supports [2, 3].

The task presents three connected challenges. First, support evidence is uneven: classes differ in point counts, scene coverage, and within-scene populations, while neighboring points often describe the same object. Second, a few scenes cover limited appearance, geometry, and context; closely fitting them can reinforce scene-specific relations. Third, base and novel categories compete in a common label space with different supervision and prior knowledge. Adaptation must therefore balance evidence, control finite-support fitting, and coordinate base–novel decisions.

Support–query matching transfers labels from examples to query points [4, 5]. In the generalized setting, vision–language supervision [2] supplements sparse annotations, while hierarchical prototypes [3] organize base and novel classes during training. We ask a complementary question: once the model has trained on the supports, what can those same labels still contribute to its predictions?

The frozen head retains distinctions learned across training scenes; the supports identify which labels should win at known points in feature space. An unweighted fit would let dense rooms dominate, and confidence on the fitting points would offer little basis for trusting that fit elsewhere. We therefore adapt the decision rule while retaining the source head.

Three design choices follow (Fig. 1). First, we weight the ridge fit by class and physical scene to balance the evidence. Second, we choose its regularization using supports held out from the fit. Third, the scores on those supports determine the readout temperature and its weight alongside the frozen head. After refitting on all supports, the same rule serves every query scene. A separate neighborhood step refines probabilities replicated by query downsampling.

## 主要贡献（正式稿接在合并版之后）

1. **Class–scene balance.** Our weighting rule gives every class an equal share of the fit and divides that share equally among its physical scenes. More points from one room therefore do not increase its total weight within the class.
2. **Regularization with few scenes.** We select ridge regularization by predicting supports excluded from the readout fit: entire rooms at five shots and deterministic within-class point folds at one shot. One refitted classifier then serves all queries in the registration.
3. **Calibrated base–novel decisions.** A support-selected mixture combines the readout with the frozen head over their shared vocabulary. On matched HOP3D [3] checkpoints, the complete readout raises HM by 0.600 and 0.817 points on ScanNet200 [6] at one and five shots, and by 2.552 and 4.847 on ScanNet++ [7]; all 20 setting–registration pairs improve.
