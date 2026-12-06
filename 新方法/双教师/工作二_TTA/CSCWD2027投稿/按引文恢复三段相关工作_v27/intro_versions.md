# 英文引言：两种版本

文中编号与本次英文主稿的参考文献一致。两版沿用原引言前两段的论述，只微调段末措辞；三条贡献依次回应第二段的三个挑战。

## 非合并版（六个自然段）

3D point cloud semantic segmentation provides object labels for indoor navigation, manipulation, and human–computer interaction. People and robotic tools can share these labels as contextual information for coordination [1]. Diverse real environments require recognition beyond a predefined vocabulary, yet pointwise annotation demands reasoning about 3D structure, occlusion, and object boundaries. Extending perception with a few labeled examples therefore supports collaboration at a practical annotation cost. Generalized few-shot 3D point cloud segmentation (GFS-PCS) addresses this requirement by recognizing base and novel categories together from a small set of annotated novel-class supports [2, 3].

The task presents three connected challenges. First, support evidence is uneven: classes differ in point counts, scene coverage, and within-scene populations, while neighboring points often describe the same object. Second, a few scenes cover limited appearance, geometry, and context; closely fitting them can reinforce scene-specific relations. Third, base and novel categories compete in a common label space with different supervision and prior knowledge. Adaptation must therefore balance evidence, limit overfitting to the available support scenes, and coordinate decisions across base and novel classes.

Few-shot segmentation methods transfer labels by relating query features to multiple support prototypes or by aggregating support–query correlations [4, 5]. In the generalized setting, vision–language supervision supplements sparse manual labels [2], while hierarchical orthogonal prototypes organize base and novel categories [3]. These approaches improve what the segmenter learns from limited annotations.

A different question remains once the segmenter is fixed: how should another classifier fitted to those annotations influence its predictions? An unweighted fit lets the most densely sampled room dominate a class. Its accuracy on the fitting points says little about how well its decisions carry to other rooms. Adding its raw scores to the source scores makes their relative influence depend on scale; replacing the source prediction altogether discards the original classifier's evidence.

A support label has two uses. During training it helps shape a representation; afterward it identifies which class should win at a particular location in that feature space. We therefore focus on the decision rule rather than the encoder. Evidence from distinct rooms should count separately, and a change to a source prediction should earn its weight on labeled points outside the new classifier's fitting set.

Support-Guided Classifier Adaptation (SGCA) separates support setup from query inference (Fig. 1). First, class and scene weights prevent point density from determining a room’s influence within a class. Second, held-out support predictions determine the strength of ridge regularization. Third, the same predictions determine the adapted classifier’s temperature and its weight alongside the frozen head. After an all-support refit, the resulting classifier serves every query scene. A separate neighborhood step refines probabilities replicated by downsampling. On ScanNet++ [7] five-shot, SGCA raises HM from 34.339 to 39.186 on the same frozen HOP3D reproduction.

## 合并版（五个自然段，正式稿采用）

3D point cloud semantic segmentation provides object labels for indoor navigation, manipulation, and human–computer interaction. People and robotic tools can share these labels as contextual information for coordination [1]. Diverse real environments require recognition beyond a predefined vocabulary, yet pointwise annotation demands reasoning about 3D structure, occlusion, and object boundaries. Extending perception with a few labeled examples therefore supports collaboration at a practical annotation cost. Generalized few-shot 3D point cloud segmentation (GFS-PCS) addresses this requirement by recognizing base and novel categories together from a small set of annotated novel-class supports [2, 3].

The task presents three connected challenges. First, support evidence is uneven: classes differ in point counts, scene coverage, and within-scene populations, while neighboring points often describe the same object. Second, a few scenes cover limited appearance, geometry, and context; closely fitting them can reinforce scene-specific relations. Third, base and novel categories compete in a common label space with different supervision and prior knowledge. Adaptation must therefore balance evidence, limit overfitting to the available support scenes, and coordinate decisions across base and novel classes.

Support–query matching transfers labels from examples to query points [4, 5]. In the generalized setting, vision–language supervision [2] supplements sparse annotations, while hierarchical prototypes [3] organize base and novel classes during training. We ask a complementary question: once the model has trained on the supports, what can those same labels still contribute to its predictions on query data?

The frozen head retains distinctions learned across training scenes; the supports identify which labels should win at known points in feature space. An unweighted fit would let dense rooms dominate, and confidence on the fitting points would offer little basis for trusting that fit elsewhere. We therefore adapt the decision rule while retaining the source classifier.

We introduce Support-Guided Classifier Adaptation (SGCA; Fig. 1). First, we balance the ridge fit across classes and physical scenes. Second, we choose its regularization using supports held out from the fit. Third, scores on those same supports determine the temperature of the adapted classifier and its weight alongside the frozen head. After refitting on all supports, SGCA applies the same decision rule to every query scene; a neighborhood step refines the probabilities copied back to original points that share a single downsampled unit.

## 主要贡献（正式稿接在合并版之后）

1. **Class–scene balance.** We give each class equal weight and divide its share among the rooms that contain it. For a given class, a room with many labeled points receives the same total weight as any sparsely annotated room.
2. **Regularization with few scenes.** We select the ridge penalty on held-out supports: entire rooms at five shots and within-class point folds at one shot. We refit on the full support bank and reuse the fit across all queries.
3. **Calibrated base–novel decisions.** SGCA combines the two classifiers over their shared vocabulary using a weight selected on held-out supports. On matched HOP3D [3] checkpoints, it raises HM by 0.600 and 0.817 points on ScanNet200 [6] at one and five shots, and by 2.552 and 4.847 on ScanNet++ [7]. Each of the 20 setting–registration pairs shows higher query HM.
