## 3 Methods

### 3.1 Task and component roles

Generalized few-shot 3D point cloud segmentation (GFS-PCS) assigns every query point a label from a common vocabulary of base and novel classes. A support registration specifies which annotated examples are available: the one- and five-shot settings provide one or five labeled scans or blocks per novel class, alongside base-class training annotations. The two components act at different times. Dual-teacher distillation from the PDCAT study [[PDCAT]] changes the supervision used to train a Point Transformer V3 (PTv3) student [[PTV3]]. Support-Guided Classifier Adaptation (SGCA) [[SGCA]] leaves that student frozen and changes how its features are read. The SGCA manuscript already evaluated this combination. Here it defines the segmentation pipeline whose placement and dependencies are examined, not a new accuracy experiment.

### 3.2 Preparing the student offline

Teacher outputs are prepared for historical training scenes, not for incoming rooms. RegionPLC [[REGIONPLC]] supplies vision-language semantic predictions, while Open3DIS [[OPEN3DIS]] supplies instance-based predictions. Agreement proposes a point label but does not guarantee its correctness. The retained consensus points, called anchors, must also clear separate cutoffs on the semantic teacher's highest probability and its lead over the second-highest probability, as well as a class-specific cutoff on raw instance confidence. Leave-one-scene-out isotonic calibration estimates the reliability of instance scores using correctly and incorrectly predicted points from the fully annotated support scenes. The anchor bank stores the agreed labels and calibrated confidence, aligned with the training point indices [[PDCAT]].

A separate rule suppresses semantic pseudo-labels for novel classes with both low instance-teacher precision and high predicted point counts. For ScanNet200 [[SC200]], this class list used an audit of approximately 1,200 annotated training scenes. In student training, the weighted CE on the merged valid labels gives more influence to confident anchors and compensates for differences in expected supervised points across classes. High-noise pseudo-labels are downweighted. A novel anchor can fill an unlabeled point but cannot replace a native base label. This preserves base targets, not necessarily base gradients. The teachers and the anchor bank are not part of the student's query graph. The shot count describes the novel supports; it does not bound all annotations used in historical teacher calibration or auditing.

### 3.3 Fitting and applying the frozen readout

SGCA fits one readout per support registration from the same permitted training annotations, without updating the encoder or its original head [[SGCA]]. For each fit, let $\mathcal I$ index its support points. Point $i$ has a frozen feature row $\mathbf x_i$ of dimension $d=256$, a label $y_i$ from the $C$ classes, and a scene identifier $g_i$. For class $c$, $R_c$ counts its represented physical scenes, and $n_{c,g}$ counts its retained points in scene $g$. The weight $w_i=1/(C R_{y_i}n_{y_i,g_i})$ gives equal mass to each class and divides that mass evenly among its scenes. The $d$-by-$C$ readout matrix $\mathbf W$ minimizes

$$
\sum_{i\in\mathcal I}w_i\|\mathbf x_i\mathbf W-\mathbf e_{y_i}\|_2^2
+\frac{\gamma}{d}\left(\sum_{i\in\mathcal I}w_i\|\mathbf x_i\|_2^2\right)\|\mathbf W\|_{\mathrm F}^2.
$$

Here $\mathbf e_{y_i}$ is the one-hot row for label $y_i$, $\|\cdot\|_2$ is the Euclidean norm, $\|\cdot\|_{\mathrm F}$ is the Frobenius norm, and $\gamma$ is the relative ridge penalty, scaled by the mean weighted feature energy per dimension. The fit uses raw features and no intercept.

For out-of-fold (OOF) scoring, five-shot fits hold out one physical scene at a time, including all its scans and blocks. One-shot fits instead split each class's points deterministically into two folds, which can share a scene. Each fitting subset must retain all classes, and its weights and penalty scale are recomputed. The holdout applies to the ridge fit only: the frozen source may already have learned from these supports. For each $\gamma$ in $\{0.01,0.1,1\}$, a scalar temperature $T$ is fitted by minimizing weighted negative log-likelihood of the support labels on OOF scores. The full support bank supplies the evaluation weights. That same criterion selects the ridge strength and a mixture weight $\alpha$ in $\{0,0.05,0.1,0.2,0.4\}$ against the original head. If no mixture improves on the original head beyond the selection tolerance of $10^{-12}$, it is retained. Otherwise the selected readout is refitted on all supports, while the selected $T$ and $\alpha$ are kept fixed.

For a query unit with feature row $\mathbf x$ and source probability row $\mathbf p_0$, both obtained from the same backbone pass, the output probability row is

$$
\mathbf p=(1-\alpha)\mathbf p_0+\alpha\,\operatorname{softmax}(\mathbf x\mathbf W/T),
$$

where softmax exponentiates the entries and normalizes their sum to one. The readout is bypassed at $\alpha=0$. Probabilities are mapped back to original points before taking the highest-probability label. ScanNet200 uses the direct mapping; when several points share a unit, the inherited ScanNet++ [[SCPP]] reconstruction can refine copied probabilities using nearby anchors with compatible surfaces and colors [[SGCA]]. These are query geometry representatives, not the training anchors.

### 3.4 Placement and data boundaries

Figure 1 depicts the proposed placement, not a field installation. An authorized preparation environment holds the historical scans, annotations, teacher caches, anchor banks, and labeled supports. A gateway receives the student checkpoint, runtime configuration, and a decision package containing the readout, temperature, mixture weight, and class order. A head-only update assumes the checkpoint, feature interface, and class order are still compatible. Teachers, training anchors, and the support bank are not needed for room-level queries.

In the local design, the sensing node sends the room point cloud to the gateway over the site network. When the map is consumed on site, the gateway need not send the raw query to the preparation environment. This is a consequence of placing inference at the gateway, and holds for the original head as well as for SGCA. It does not imply zero site traffic or constrain what must be sent when a map is consumed centrally. Historical training data access is a separate boundary from routine query handling.

### 4.1 Accuracy protocol

The inherited benchmarks use 312 ScanNet200 validation scans (12 base and 45 novel classes) [[SC200]] and 50 ScanNet++ validation scenes (12 base and 18 novel classes) [[SCPP]], each at one and five shots with five support registrations. Query reference labels are used by the evaluator after prediction. The fixed ScanNet++ reconstruction setting was selected separately on 24 development scenes; its evaluation on all 50 scenes is not an untouched holdout for that choice [[SGCA]]. The evaluator derives per-class IoU from full-scene confusion counts: the numerator is the number of correctly predicted points of that class and the denominator is the union of its predicted and reference points. Ignored labels are excluded and the SGCA evaluation assigns zero to a class with zero union. The means over base, novel, and all evaluated classes are $B$, $N$, and $A$, respectively. The balanced score is $\mathrm{HM}=2BN/(B+N)$, taken as zero if both group means vanish.

Three HOP3D [[HOP3D]] entries must be distinguished: scores reported by its authors, the local reproduction with its original head, and that same reproduction with SGCA. Only the last two form a readout pair. The dual-teacher student is a separate frozen source and is likewise paired against its own unchanged head. Each SGCA pair uses identical weights, supports, query inputs, and inference seed. Each metric is averaged over the two inference seeds within a registration, then equally across registrations; gains are taken from paired scores before rounding [[SGCA]]. The PDCAT training comparison instead pairs separately trained models on shared support splits and averages their split-level metrics [[PDCAT]].

Training-stage scores are from the PDCAT main and paired-split comparisons; the HOP3D readout scores and the dual-teacher readout scores are from the SGCA main comparison and second-source analysis, respectively. These are previously reported full-validation results. The two studies' gains are not added or obtained by subtracting across their tables, and device-cost room replays are not an accuracy evaluation.
