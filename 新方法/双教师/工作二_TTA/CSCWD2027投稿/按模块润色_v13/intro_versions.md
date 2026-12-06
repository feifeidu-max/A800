# 英文引言：两种版本

文中编号与本次英文主稿的参考文献一致。

## 非合并版（六个自然段）

A person and a robot consulting the same indoor map need an object name as well as a location: a whiteboard marked as a window frame is hard to refer to, even if its position is correct. Such semantic labels provide context for coordination [1]. Generalized few-shot 3D point cloud segmentation (GFS-PCS) extends a map's vocabulary from a few labeled examples of novel categories. Each point in a new scan must receive one label from the union of the base and novel classes [2, 3]. This lets annotations made in a few rooms serve a larger collection of scans.

Thousands of points on the same board describe one object in one room. The same number of points spread across several rooms captures a different range of appearances, shapes, and surroundings. Classes differ both in how many points they occupy and in how many rooms contain them. A further difficulty arises at prediction time: a novel category has to compete for each point against base categories learned from much more supervision.

Few-shot segmentation methods transfer labels by relating query features to multiple support prototypes or by aggregating support–query correlations [4, 5]. In the generalized setting, vision–language supervision supplements sparse manual labels [2], hierarchical orthogonal prototypes organize base and novel categories [3], and agreement between semantic and instance teachers provides training targets [6]. These approaches improve what the segmenter learns from limited annotations.

A different question remains once the segmenter is fixed: how should another classifier fitted to those annotations influence its predictions? An unweighted fit lets the most densely sampled room dominate a class. Its accuracy on the fitting points says little about how well its decisions carry to other rooms. Adding its raw scores to the source scores makes their relative influence depend on scale; replacing the source prediction altogether discards the original classifier's evidence.

A support label has two uses. During training it helps shape a representation; afterward it identifies which class should win at a particular location in that feature space. We therefore focus on the decision rule rather than the encoder. Evidence from distinct rooms should count separately, and a change to a source prediction should earn its weight on labeled points outside the new classifier's fitting set.

Our support-guided readout turns this idea into a setup step and a query step (Fig. 1). During setup, a ridge classifier gives each class equal weight and divides that weight equally among its physical scenes. Held-out predictions determine regularization, temperature, and the readout's share of the final probability before a refit on all supports. At query time the readout and the frozen head score the same features. When an inverse map copies one prediction to several original points, a separate neighborhood reconstruction refines the copied probabilities. On ScanNet++ [8] five-shot, the main readout improves HM by 4.794 points on the dual-teacher source and 4.847 on the HOP3D reproduction, without new annotations.

## 合并版（五个自然段，正式稿采用）

A person and a robot can agree on a location in an indoor map yet refer to different objects if a whiteboard is labeled as a window frame. Pointwise semantic labels supply context for such coordination [1], but annotating every new room is costly. Generalized few-shot 3D point cloud segmentation (GFS-PCS) asks a system to label a new scan with both familiar base categories and novel categories specified by a few annotated examples [2, 3].

A densely scanned board supplies thousands of points but just one example of how that object looks in a particular room. Classes differ in point count and in the number of rooms that represent them; a handful of scenes cannot cover the geometries and surroundings of every query. Moreover, each point receives one label, so a novel category must compete directly with better-supervised base categories.

Support–query matching transfers labels between examples and query points [4, 5]; vision–language supervision [2] and hierarchical prototypes [3] help a model learn base and novel categories together. Once training ends, a different question remains: what can the same annotations still contribute to a frozen model? An unweighted classifier fitted to its features gives dense rooms more influence, and its fit to those rooms offers no independent basis for trusting it elsewhere. Replacing the source head also discards the distinctions learned during training.

We treat the original head and the annotations as two sources of evidence about the same decision. The head brings distinctions learned across training scenes; the supports identify which labels should win at known locations in feature space. This suggests changing the rule that assigns labels, with the influence of the change determined by how well it predicts supports outside its fitting set.

Figure 1 separates this decision into support setup and query inference. A class- and scene-balanced ridge fit prevents point density from setting a room's influence. Held-out support predictions determine regularization, temperature, and the weight given to the readout alongside the frozen head. After a refit on all supports, the same rule serves every query scene. A separate neighborhood step refines original-point probabilities when downsampling has replicated a prediction across points.

## 主要贡献（正式稿接在合并版之后）

1. We give classes, not individual point counts, equal influence on the readout, and divide each class's weight equally among its support rooms. Support predictions held out from fitting determine how far the new decision rule departs from the frozen head.

2. We show that annotations retain value after the source has trained on them. With the dual-teacher source [6], reuse adds 0.399/0.722 HM points on ScanNet200 [7] and 2.549/4.794 on ScanNet++ [8] at one/five shot; across both this source and HOP3D, 39 of 40 source–registration pairs improve.
