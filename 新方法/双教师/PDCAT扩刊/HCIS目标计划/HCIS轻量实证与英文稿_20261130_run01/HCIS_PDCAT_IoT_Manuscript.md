% Separating Training Supervision from Query Traffic in Few-Shot 3D Segmentation for Indoor IoT

**Research article · PDCAT 2026 extension**

**Author and affiliation information to be confirmed before submission**

## Abstract

An indoor Internet of Things (IoT) installation can use room-scale point clouds to maintain semantic maps for occupants and service robots. Extending a map to previously unsupported object categories raises two distinct costs: preparing reliable labels and running an adapted model where the data are collected. We separate these costs in a two-stage design. A dual-teacher procedure prepares supervision for a student before deployment, and a support-guided linear classifier subsequently adapts decisions without updating that student's backbone. We audit the original data files, serialize practical deployment assets, and benchmark the query path separately from registration. Across 1,201 matched ScanNet200 training scenes, the anchor files occupy 873.48 MB, or 18.55% of the 4.708 GB of geometry and appearance inputs. Packing the identical files and their manifest with gzip reduces the archival stream from 874.59 to 12.68 MB with verified recovery of all 1,202 members. The ScanNet200 decision package occupies 123,076 bytes when the compatible student is already resident. For context, the previously evaluated dual-teacher student gained 4.794 harmonic mean IoU points on ScanNet++ five-shot after adaptation; on three ScanNet200 scans, the corresponding adaptation path increased mean three-scan A800 latency from 15.74 to 25.02 s. In an isolated replay of one held-out room, all 145,650 predicted labels matched the associated frozen reference. These measurements distinguish compact updates from the nonzero workload of local inference.

**Keywords:** indoor Internet of Things; edge computing; point cloud semantic segmentation; generalized few-shot learning; deployment payload

## 1. Introduction

An indoor depth-sensing node can capture the outline of a whiteboard, but an application that uses the board as a landmark needs a semantic label. Room, object and floor labels can support this kind of interaction: hierarchical semantic maps have been used for human-directed indoor robot navigation [1], while household object retrieval illustrates a different service that consumes spatial labels [2]. A building operator does not necessarily have dense annotations for every class that a new room contains. Nor does each captured room have to be forwarded to a central server if a site already maintains its own map. What is less clear is what the site must receive before it can label a new room, and how much local execution is added when the class vocabulary is adapted.

Prior edge systems show why placement, payload and computation should be reported separately. Camera configuration and processing choices can improve visual analytics under a budget [3] [4] [5]; on-chip accelerators introduce resource competition between online adaptation and inference [6]. Studies of commercial mobile-edge latency and task-specific data representations likewise show that an application payload is not an observed network delay [7] [8]. In our setting, a point cloud, an offline training label bank and a fitted readout are also different objects. For example, dividing an anchor archive by the size of a raw scan cannot establish how much traffic a segmentation service would save.

Generalized few-shot 3D point cloud segmentation jointly predicts base and novel categories from sparse new-class support, rather than identifying only the novel classes at test time [9] [10]. Our PDCAT conference work introduced dual-teacher agreement and reliability weighting for the student during training [11]. A separate conference submission developed Support-Guided Classifier Adaptation (SGCA) for a frozen student's inference [12]. Their accuracy evidence is the starting point of this extension, not its new experimental result. The deployment question remains even for a working pair of methods: which state belongs to a training installation, which state belongs to a site gateway, and which operations scale with each query?

We extend the PDCAT work in three ways. First, we partition assets and operations by phase and device, specifying when a decision-only update is valid. Second, we measure an aligned training inventory and a lossless transport representation of the same supervision, and we serialize the decision package and query payloads on a common accounting boundary. Third, we report single-pipeline latency and memory for a matched frozen student, and test the isolated query path against archived predictions where possible. The site gateway is a deployment design; the measurements are based on public indoor scans and a laboratory A800 system, not a field deployment or a certificate of privacy. Our central finding is that a small adaptation package and a substantial per-query processing cost can coexist.

## 2. Related Work

### 2.1. Indoor semantic mapping and the physical site

Language-grounded maps organize observations so a human instruction can refer to a spatial entity. Hierarchical open-vocabulary scene graphs represent rooms and objects at different levels [1]. Open-vocabulary 3D perception can also support household object retrieval in a mobile robot demonstration [2]. These systems motivate an indoor deployment setting; they do not establish that room scans can be analyzed by the same point model or at the same rate. We focus on the upstream segmentation service and use room scans as its unit of work, not on continuous camera frames or robot navigation success.

### 2.2. Sparse supervision and classifier adaptation

Early few-shot point-cloud segmentation transfers classes from support examples through multiple prototypes and propagation [13]. Revisiting that protocol exposed the need to distinguish support and query data and to control background and point distributions [14]. GFS-VL applies visual-language labels to generalized segmentation, while HOP3D organizes class prototypes so base and novel classes can compete in one vocabulary [9] [10]. Open-world systems use image- or text-derived guidance at the region, point or instance level [15] [16] [17] [18]. Transfer by a fitted readout is also useful as a test of a frozen 3D representation [19], while incremental methods using scene-context prototypes address a different evaluation protocol [20]. This guidance is useful for a stronger student but is not intrinsically a query dependency. The PDCAT method addresses how two teacher streams supervise the student; SGCA addresses how a fixed representation uses labeled support again at prediction time. The two stages therefore raise different questions about model placement.

### 2.3. Edge processing and the scope of privacy claims

Coordinating neural inference and adaptation on low-power devices is an active systems problem [6] [5]. Unlike video-analytics work that changes capture, encoding or the query plan [3] [4] [8], our comparison fixes the segmentation task and counts required objects crossing a site boundary. Edge-computing surveys distinguish local processing from communication and orchestration [21]; dedicated privacy systems further require an explicit threat model and mechanisms such as data transformation or protected computation [22] [23] [24]. Keeping a query local is narrower. It avoids one transmission dependency under the stated placement, but the local semantic map, exported state and facility layout may still disclose information. We report what the pipeline requires and do not claim differential privacy or anonymity.

## 3. Method and Placement

### 3.1. Task and component roles

Generalized few-shot 3D point cloud segmentation (GFS-PCS) assigns every query point a label from a common vocabulary of base and novel classes. A support registration specifies which annotated examples are available: the one- and five-shot settings provide one or five labeled scans or blocks per novel class, alongside base-class training annotations. The two components act at different times. Dual-teacher distillation from the PDCAT study [11] changes the supervision used to train a Point Transformer V3 (PTv3) student [25]. Support-Guided Classifier Adaptation (SGCA) [12] leaves that student frozen and changes how its features are read. The SGCA manuscript already evaluated this combination. Here it defines the segmentation pipeline whose placement and dependencies are examined, not a new accuracy experiment.

### 3.2. Preparing the student offline

Teacher outputs are prepared for historical training scenes, not for incoming rooms. RegionPLC [15] supplies vision-language semantic predictions, while Open3DIS [16] supplies instance-based predictions. Agreement proposes a point label but does not guarantee its correctness. The retained consensus points, called anchors, must also clear separate cutoffs on the semantic teacher's highest probability and its lead over the second-highest probability, as well as a class-specific cutoff on raw instance confidence. Leave-one-scene-out isotonic calibration estimates the reliability of instance scores using correctly and incorrectly predicted points from the fully annotated support scenes. The anchor bank stores the agreed labels and calibrated confidence, aligned with the training point indices [11].

A separate rule suppresses semantic pseudo-labels for novel classes with both low instance-teacher precision and high predicted point counts. For ScanNet200 [26], this class list used an audit of approximately 1,200 annotated training scenes. In student training, the weighted cross-entropy on the merged valid labels gives more influence to confident anchors and compensates for differences in expected supervised points across classes. High-noise pseudo-labels are downweighted. A novel anchor can fill an unlabeled point but cannot replace a native base label. This preserves base targets, not necessarily base gradients. The teachers and the anchor bank are not part of the student's query graph. The shot count describes the novel supports; it does not bound all annotations used in historical teacher calibration or auditing.

### 3.3. Fitting and applying the frozen readout

SGCA fits one readout per support registration from the same permitted training annotations, without updating the encoder or its original head [12]. For each fit, let $\mathcal I$ index its support points. Point $i$ has a frozen feature row $\mathbf x_i$ of dimension $d=256$, a label $y_i$ from the $C$ classes, and a scene identifier $g_i$. For class $c$, $R_c$ counts its represented physical scenes, and $n_{c,g}$ counts its retained points in scene $g$. The weight $w_i=1/(C R_{y_i}n_{y_i,g_i})$ gives equal mass to each class and divides that mass evenly among its scenes. The $d$-by-$C$ readout matrix $\mathbf W$ minimizes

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

where softmax exponentiates the entries and normalizes their sum to one. The readout is bypassed at $\alpha=0$. Probabilities are mapped back to original points before taking the highest-probability label. ScanNet200 uses the direct mapping; when several points share a unit, the inherited ScanNet++ [27] reconstruction can refine copied probabilities using nearby anchors with compatible surfaces and colors [12]. These are query geometry representatives, not the training anchors.

### 3.4. Placement and data boundaries

Figure 1 depicts the proposed placement, not a field installation. An authorized preparation environment holds the historical scans, annotations, teacher caches, anchor banks, and labeled supports. A gateway receives the student checkpoint, runtime configuration, and a decision package containing the readout, temperature, mixture weight, and class order. A head-only update assumes the checkpoint, feature interface, and class order are still compatible. The query execution uses no teacher predictions, training anchor arrays or support features. Our audit loader also retains a registration list for the identity check; that list is distinct from the labeled support point bank.

In the local design, the sensing node sends the room point cloud to the gateway over the site network. When the map is consumed on site, the gateway need not send the raw query to the preparation environment. This is a consequence of placing inference at the gateway, and holds for the original head as well as for SGCA. It does not imply zero site traffic or constrain what must be sent when a map is consumed centrally. Historical training data access is a separate boundary from routine query handling.

![](figures/deployment.png){width="157mm"}

**Figure 1.** Proposed placement for indoor room-scale segmentation. Historical training and support registration occur in the authorized preparation environment. The site gateway receives an initial installation and, while the student remains compatible, a separate decision update. Dashed arrows show the proposed site path, which was not tested in a building. The laboratory replay checked the local query dependency.

## 4. Evaluation Protocol

### 4.1. Accuracy protocol

The inherited benchmarks use 312 ScanNet200 validation scans (12 base and 45 novel classes) [26] and 50 ScanNet++ validation scenes (12 base and 18 novel classes) [27], each at one and five shots with five support registrations. Query reference labels are used by the evaluator after prediction. The fixed ScanNet++ reconstruction setting was selected separately on 24 development scenes; its evaluation on all 50 scenes is not an untouched holdout for that choice [12]. The evaluator derives per-class IoU from full-scene confusion counts: the numerator is the number of correctly predicted points of that class and the denominator is the union of its predicted and reference points. Ignored labels are excluded and the SGCA evaluation assigns zero to a class with zero union. The means over base, novel, and all evaluated classes are $B$, $N$, and $A$, respectively. The balanced score is $\mathrm{HM}=2BN/(B+N)$, taken as zero if both group means vanish.

Three HOP3D [10] entries must be distinguished: scores reported by its authors, the local reproduction with its original head, and that same reproduction with SGCA. Only the last two form a readout pair. The dual-teacher student is a separate frozen source and is likewise paired against its own unchanged head. Each SGCA pair uses identical weights, supports, query inputs, and inference seed. Each metric is averaged over the two inference seeds within a registration, then equally across registrations; gains are taken from paired scores before rounding [12]. The PDCAT training comparison instead pairs separately trained models on shared support splits and averages their split-level metrics [11].

Training-stage scores are from the PDCAT main and paired-split comparisons; the HOP3D readout scores and the dual-teacher readout scores are from the SGCA main comparison and second-source analysis, respectively. These are previously reported full-validation results. The two studies' gains are not added or obtained by subtracting across their tables, and device-cost room replays are not an accuracy evaluation.

### 4.2. Storage and payload experiment

We fix ScanNet200 five-shot registration 1 before inspecting bytes. Its training-bank manifest lists 1,201 scenes and 174,350,109 point rows. For each listed scene, the audit matches its identifier and point count to the three student input arrays: 32-bit floating point coordinates, 8-bit RGB values and 32-bit floating point normals. All three shapes must equal the listed row count by three channels. The audit reads headers and file sizes, not query labels. Let $B_g$ be the sum of these input file sizes and $B_a$ the sum of the corresponding anchor NPZ file sizes, where NPZ is the NumPy archive format. We report $100 B_a/B_g$ as a storage proportion, not as a compression rate. The anchor files preserve the original point indices by storing a class identifier, confidence and source field per row, including rows with no retained anchor. The scene-list manifest is reported separately. Camera streams, teacher checkpoints and offline teacher predictions are excluded from both $B_g$ and $B_a$.

For a lossless comparison, we serialize the same 1,201 NPZs and their manifest in a fixed-metadata USTAR stream. Let $B_t$ be the bytes in that stream and $B_z$ the bytes after gzip level 6. The reduction $100(1-B_z/B_t)$ uses the same content as numerator and denominator. Verification streams the archive back and compares a SHA-256 digest of every recovered member; it does not re-run the teachers or discard any low-confidence row.

The deployment ledger separately records initial assets, resident-model updates and query messages. For each of three held-out scans, we serialize the model's three geometry arrays as one uncompressed USTAR object and the final class at each input row as one unsigned byte. The receiver already shares the class order and row order. For a central placement we count these two application payloads; for both site-local placements the map is consumed locally, so neither payload needs to cross the site boundary. The central test is an accounting counterfactual with the same segmentation contract and inputs, not a measured network session, a proposed codec, or a comparison of Internet service providers. A transport header, encryption, retry or periodic map synchronization would change the on-wire totals. Site-local capture traffic between a sensor and its gateway is out of scope.

### 4.3. Execution cost and isolated replay

We use ScanNet200 five-shot registration 1, the frozen dual-teacher checkpoint and query seed 20261106 throughout this resource comparison. The three scenes were fixed at representative point counts (91,978, 145,650 and 200,947); the unit is one complete scan, processed a fragment at a time with batch size one. The two historical A800 rounds each ran three arms in separate processes: (i) the student with its original classifier, (ii) the same student with collection of final-layer features but still emitting the original classifier's result and (iii) the student with features and the calibrated SGCA readout. Arms (i) and (iii) are real alternatives, with no precomputed query features. Arm (ii) is diagnostic. Because the scan seed, preprocessing and checkpoint are fixed, comparing (ii) against (i) isolates the feature path and comparing (iii) against (ii) bounds the additional cost of scoring, verification within the readout, and fusion. The measured online interval includes local input, preprocessing, backbone forwards, aggregation and labels written, followed by accelerator synchronization. Model loading, support selection and building the readout are not per-scan operations. The first timed scene can include lazy kernel initialization; we do not treat these rounds as a hardware throughput benchmark. Historical labels and probability digests were checked against their sealed reference branches. No query label was used for profiling.

For one more direct check of the data boundary, we export the fitted 256-by-57 readout, calibration and class ordering without the teacher or anchor files. The middle room is fixed by the same historical list. We ran its 11 fragments on the restored A800 under a separate process network namespace with no external interface or IPv4 route. The loader used the original hash-verified checkpoint, a minimal configuration derived from the frozen recipe, the serialized readout and the registered scene-list metadata for identity checks. The geometry reader supplies coordinates, colors and normals only. A Python file-access audit bars the known label and training-bank paths; no teacher process or refitting is started. We compare the original probability branch from the same forward pass and the final SGCA branch with their respective sealed labels and probability digests. This is a dependency and prediction replay, not an additional independent resource round. Independent counts use the exact byte lengths of serialized assets, not parameter counts multiplied by a guessed tensor type. Full sparse-backbone FLOPs are not estimated; for the added dense multiplication, a scene with $n$ valid feature vectors uses $n\times256\times57$ multiply-accumulates. This count excludes feature handling, softmax and fusion.

## 5. Results

### 5.1. Quality evidence inherited from the conferences

**Table 1. Existing generalized few-shot results, not new end-device tests.** Values are HM in percent. The first three rows retain the distinction between the publicly reported HOP3D result, our local source, and adaptation of that exact source. The last two rows report the frozen dual-teacher checkpoints and their adapted versions. The present study did not rerun the full benchmark.

| Source and decision rule | ScanNet200 1-shot | ScanNet200 5-shot | ScanNet++ 1-shot | ScanNet++ 5-shot |
|---|---:|---:|---:|---:|
| HOP3D (reported) [10] | 43.42 | 45.52 | 29.32 | 34.34 |
| HOP3D (local source) [12] | 43.152 | 44.578 | 31.100 | 34.339 |
| HOP3D (local source) + SGCA [12] | 43.752 | 45.394 | 33.652 | 39.186 |
| Dual-teacher student, source [12] | 43.238 | 45.983 | 31.581 | 34.374 |
| Dual-teacher student + SGCA [12] | 43.637 | 46.705 | 34.130 | 39.167 |

The original PDCAT training comparison reported 45.98 versus 44.56 HM on ScanNet200 five-shot, with an improvement in all five registrations [11]. These figures use the PDCAT evaluation procedure. The inference comparison in Table 1 uses its own frozen executions and must not be differenced against PDCAT scores. Adaptation raises mean HM on the dual-teacher sources by 0.399, 0.722, 2.549 and 4.794 points in table order. Nineteen of the twenty paired registrations improve; there is a negative ScanNet200 one-shot registration. The corresponding HOP3D improvements are 0.600, 0.817, 2.552 and 4.847 points, with twenty of twenty positive [12]. These differences are calculated before rounding. The largest gains in both sources occur on ScanNet++ five-shot, but the adapted dual-teacher mean on that setting does not exceed the adapted HOP3D mean. The evidence supports complementarity in the pipeline, not an additive or uniformly superior accuracy claim.

The existing SGCA diagnostics also inform the deployment choice [12]. For HOP3D in the five-shot settings, class–scene weighting reduces the support out-of-fold negative log-likelihood, compared with uniform weighting, from 0.908 to 0.862 on ScanNet200 and 1.011 to 0.932 on ScanNet++. This is a support confidence diagnostic, not a query HM ablation. On the dual-teacher ScanNet200 five-shot student, mean HM is 46.705 with the raw features and 46.778 with support-centered normalization; the latter is higher in only two registrations. Doubled-width random projection gives 46.703 with a linear readout or 46.680 with a rectifier. We keep the original raw classifier rather than expand its state. The separate neighborhood reconstruction addresses duplicate mapped predictions only on ScanNet++. Under its single-seed protocol the prior gains are 0.221 and 0.206 HM points at one and five shots. They are not added to Table 1 or timed in the present ScanNet200 experiment.

### 5.2. What takes space, and what crosses the site boundary

**Table 2. Measured storage for 1,201 matching training scenes, ScanNet200 five-shot registration 1.** Decimal units. The two storage objects are not substitutes for one another. Fixed-metadata USTAR and gzip encode the same archive members.

| Asset | Size (bytes) | Accounting scope |
|---|---:|---|
| Input coordinates | 2,092,355,036 | Student input, one 3-vector per point |
| Input colors | 523,204,055 | Student input, one RGB triplet per point |
| Input normals | 2,092,355,036 | Student input, one 3-vector per point |
| Total student inputs | 4,707,914,127 | Same 1,201 scenes |
| Anchor NPZ files | 873,475,181 | 18.5533% of student inputs |
| Anchor files plus manifest | 873,659,590 | 18.5573% of student inputs |
| Uncompressed USTAR stream | 874,588,160 | Identical 1,202 members |
| Gzip-compressed stream | 12,683,859 | 98.5497% smaller; 1,202 of 1,202 hashes match |

The offline bank has 4,117,620 retained anchor positions among the 174,350,109 original rows of this registration. Its dense layout and repeated values help explain the large compression of an otherwise uncompressed file representation. This is not evidence that the original point cloud can be reconstructed from 12.68 MB, or that gzip improves segmentation. The PDCAT five-registration archive figure is about 4.37 GB in the original directory-size convention; it refers to different calibrations of the same scene set, not to how much an inference site receives. The compressed archive is useful only if the supervision bank needs to move between training installations that can pair it with exactly the matching input rows.

**Table 3. Serialized query payload for central processing, measured at the application layer.** Return labels are unsigned 8-bit class IDs for the same point order. When a gateway computes and retains the map locally, these messages are unnecessary across the site boundary, both with and without SGCA.

| Query scene | Input points | Geometry USTAR upload (bytes) | Label return (bytes) |
|---|---:|---:|---:|
| scene0552_01 | 91,978 | 2,488,320 | 91,978 |
| scene0088_01 | 145,650 | 3,942,400 | 145,650 |
| scene0549_01 | 200,947 | 5,437,440 | 200,947 |
| Three scans | 438,575 | 11,868,160 | 438,575 |

The serialized readout is **123,076 bytes**, including the coefficients, the class order, the temperature, the mixture weight and the matching checkpoint digest. The raw 14,592 double-precision coefficients account for 116,736 of these bytes. The model-only export contains 60,412,928 parameters and takes 241,830,614 bytes with its buffers and serialization metadata. Together with a 3,042-byte recipe, 4,965 bytes of registration metadata and the readout, the staged cold-start assets total 241,961,697 bytes before framing. This excludes the preinstalled executable runtime. The export omits the rest of the training checkpoint; the compatibility replay itself uses the original checkpoint. The hot-update figure assumes a matching student, preprocessing recipe and class order already installed. A model change requires a new initial transfer; the 123,076-byte payload cannot be applied to an arbitrary student. These updates occur at registration or refresh, not at the rate of query capture. The two local designs avoid the same type of geometric upload. It is compute placement, not SGCA, that avoids this repeated input message; SGCA contributes the measurable update cost and the different prediction rule.

### 5.3. What adaptation adds to execution

**Table 4. A800 server reference under paired conditions.** Mean of two wall-clock repetitions per scene; the final column is the mean of the two three-scene totals. All rows use the identical dual-teacher student on each scene.

| Query path | 91,978 points (s) | 145,650 points (s) | 200,947 points (s) | Three scans (s) |
|---|---:|---:|---:|---:|
| Student with original classifier | 2.26 | 3.20 | 10.28 | 15.74 |
| Student collecting features, original classifier | 3.18 | 4.78 | 14.62 | 22.58 |
| Student with SGCA | 3.61 | 5.62 | 15.79 | 25.02 |

The adapted query path takes 1.59 times as long as the uninstrumented original student across these scans. The feature path contributes 6.84 s of the 9.28 s absolute difference between the aggregate means; this separates overhead from gathering and combining features from the overhead of the small matrix multiplication. The student backbone itself has not changed. The original and adapted processes reach the same measured peak allocated device memory on each scan, approximately 12.23, 18.44 and 19.61 GiB. This does not mean memory cost is the same on the host. At the end of the largest scan in the two rounds, the peak process resident memory reached 1.68–1.70 GiB for the original classifier and 2.76–2.80 GiB for the adapted path. Framework-reserved accelerator memory was separate from allocated memory and reached approximately 49.57 GiB in this single-process sequence; the two figures must not be added. Those peaks are properties of this implementation and workload, not minimum requirements for a compatible edge device. They are reasons to present a room-scale gateway design rather than claim an embedded board or frame-rate deployment.

### 5.4. Prediction parity without a remote query path

The isolated replay processes the middle scene with the frozen student and the newly serialized decision package. Both the source branch and SGCA reproduce 145,650 of 145,650 point labels; a SHA-256 digest over each full float32 probability array also matches the corresponding reference. The branches are compared with their own outputs, not with one another or the human labels. Runtime opens recorded for geometry and trial identity consist of the three input arrays, registration list and readout. The kernel network namespace has only loopback and an unrouted tunnel placeholder, so the application run did not depend on a remote teacher, support cache or network inference service. The original data disk and installed libraries are local prerequisites. This single replay took 8.51 s after initialization; differences from Table 4 include its start conditions and verification setup. It is not averaged with the historical rounds.

## 6. Discussion and Limitations

**Match the payload to the operation.** An installation with access to historical training geometry can archive or transport the teacher-derived labels separately. A site that only performs inference has no such requirement. In that case the initial cost is installing a compatible student and runtime; a decision update moves only the fitted state for that student. The size of an update is therefore a useful systems metric even though it neither guarantees adaptation accuracy on a new site nor makes the query computations cheap. For a building with multiple sensors, successive site-local scans do not incur the counterfactual per-scan upload when the service ends at the site; a centralized monitoring design with remote map consumption may have a different result. This distinction makes the ledger applicable without assuming that one placement is universally best.

**Separate evidence about accuracy and capacity.** The quality comparison uses five support registrations and, for the inference study, two prediction seeds per registration. It is not an evaluation of new buildings collected by deployed sensors. Target devices, accelerators and preprocessing can change latency, host memory and numerical reproducibility. Table 4 is a controlled server reference at one setting, not a device-selection rule. With three scans and two repeated rounds we cannot estimate tail latency or generalize to sensor streams. We did not profile energy, wide-area transmission, in-service concurrent sensors, or joint performance with a robot. We also did not optimize the backbone, crop size or numeric precision. Those would change both resource and quality comparisons and require a separate evaluation.

**Data minimization is scoped.** The deployment design places historical teacher processing in a training environment already authorized to use its data. Sensor capture and segmentation of a new room are separate from that process. The isolated replay establishes this query dependency for one configuration and room, not empirical network behavior or security of a production building. A locally saved map or an exported point-level class array may still reveal what objects are present or how a room is organized. An operator must separately decide which outputs to retain or share, and apply the site's access and retention policy. We did not study reconstruction attacks, train across private buildings, or infer privacy protection from the size of the files.

## 7. Conclusion

The role of supervision changes between training, registration and everyday prediction. For an indoor IoT segmentation service, the dual-teacher archive can stay with the training worker, while a compatible inference site can receive a compact decision state along with its resident student. On a fixed 1,201-scene training inventory, anchor files make up 18.55% of the student geometry inputs and can be losslessly packaged as a 12.68 MB archive. A separate 123,076-byte decision update is enough to represent the fitted state for the tested configuration, but running that state adds visible feature-collection and fusion costs. Measuring the archive, per-site update and online computation separately makes it clear which parts can be moved, which data the site can keep, and what still must be validated on target gateway hardware.

## Declarations

**Related publications and originality.** This article extends the PDCAT 2026 paper [11]. The description and accuracy of the support-guided inference method also overlap with a separate CSCWD 2027 submission [12]. Tables of inherited accuracy identify that origin. The aligned file inventory, lossless archive verification, serialized communication ledger and the isolated replay are the added evidence for this article. A related-manuscripts disclosure and any invitation-specific documentation are required before submission.

**Data availability.** ScanNet200 and ScanNet++ are accessible from their dataset providers subject to their respective terms [26] [27]. This study did not collect personal data or new recordings. The per-scene byte inventory, archive verification, selected query manifests and resource-measurement summaries accompany the working manuscript for verification. Model weights, teacher outputs and point-cloud assets are not redistributed with this manuscript.

**Ethics statement.** The reported experiments use existing research benchmarks and contain no new recruitment, intervention or on-site data collection.

**Author contributions, funding and competing interests.** The author list, contribution roles, applicable funding and competing-interest declarations must be confirmed with the authors before submission.

**Writing assistance.** An AI assistant helped implement the asset audit and prepare and format the manuscript. The authors will review and take responsibility for the content before submission.

## References

[1] A. Werby, C. Huang, M. Büchner, A. Valada, and W. Burgard, “Hierarchical open-vocabulary 3D scene graphs for language-grounded robot navigation,” in *Robotics: Science and Systems XX*, 2024, article 077. doi: 10.15607/RSS.2024.XX.077.

[2] P. Liu, Y. Orru, J. Vakil, C. Paxton, N. M. M. Shafiullah, and L. Pinto, “Demonstrating OK-Robot: What really matters in integrating open-knowledge models for robotics,” in *Robotics: Science and Systems XX*, 2024, demonstration 091. doi: 10.15607/RSS.2024.XX.091.

[3] M. Wong, M. Ramanujam, G. Balakrishnan, and R. Netravali, “MadEye: Boosting live video analytics accuracy with adaptive camera configurations,” in *Proc. USENIX NSDI*, 2024, pp. 549–568. <https://www.usenix.org/conference/nsdi24/presentation/wong> (accessed 30 November 2026).

[4] Y. Zhang, X. Zhang, G. Ananthanarayanan, A. Iyer, Y. Shu, V. Bahl, Z. M. Mao, and M. Chowdhury, “Vulcan: Automatic query planning for live ML analytics,” in *Proc. USENIX NSDI*, 2024, pp. 1385–1402. <https://www.usenix.org/conference/nsdi24/presentation/zhang-yiwen> (accessed 30 November 2026).

[5] W. Wang, L. Mi, S. Cen, H. Dai, Y. Li, X. Fu, and Y. Liu, “Region-based content enhancement for efficient video analytics at the edge,” in *Proc. USENIX NSDI*, 2025, pp. 613–633. <https://www.usenix.org/conference/nsdi25/presentation/wang-weijun> (accessed 30 November 2026).

[6] M. Ramanujam, Y. Dai, K. Jamieson, and R. Netravali, “Remembrall: Leaning into memory for accurate video analytics on system-on-chip GPUs,” in *Proc. USENIX NSDI*, 2026, pp. 1959–1974. <https://www.usenix.org/conference/nsdi26/presentation/ramanujam> (accessed 30 November 2026).

[7] X. Zhang and D. Kim, “Enabling SLO-aware 5G multi-access edge computing with SMEC,” in *Proc. USENIX NSDI*, 2026, pp. 1759–1776. <https://www.usenix.org/conference/nsdi26/presentation/zhang-xiao> (accessed 30 November 2026).

[8] X. Chen, Z. Feng, W. Zhao, J. Ding, K. Sun, and X. Zhang, “From bits to tokens: Knowledge-driven generative communication of multimodal data,” in *Proc. USENIX NSDI*, 2026, pp. 191–207. <https://www.usenix.org/conference/nsdi26/presentation/chen-xingyu> (accessed 30 November 2026).

[9] Z. An et al., “Generalized few-shot 3D point cloud segmentation with vision-language model,” in *Proc. IEEE/CVF CVPR*, 2025, pp. 16997–17007. doi: 10.1109/CVPR52734.2025.01584.

[10] Y. Zhao, F. Zhao, Z. Zhang, S. Wu, Y. Lin, and Y. Li, “Learning hierarchical orthogonal prototypes for generalized few-shot 3D point cloud segmentation,” arXiv:2603.19788, 2026; listed in the ICME 2026 program. <https://arxiv.org/abs/2603.19788> (accessed 30 November 2026).

[11] Q. Du, Y. Chen, and C. Chen, “Efficient dual-teacher consensus distillation with reliability-aware re-weighting for generalized few-shot 3D semantic segmentation,” accepted for PDCAT 2026.

[12] Q. Du, “SGCA: Support-guided classifier adaptation for generalized few-shot 3D point cloud segmentation,” manuscript submitted to CSCWD 2027, 2026.

[13] N. Zhao, T.-S. Chua, and G. H. Lee, “Few-shot 3D point cloud semantic segmentation,” in *Proc. IEEE/CVF CVPR*, 2021, pp. 8869–8878. doi: 10.1109/CVPR46437.2021.00876.

[14] Z. An et al., “Rethinking few-shot 3D point cloud semantic segmentation,” in *Proc. IEEE/CVF CVPR*, 2024, pp. 3996–4006. doi: 10.1109/CVPR52733.2024.00383.

[15] J. Yang, R. Ding, W. Deng, Z. Wang, and X. Qi, “RegionPLC: Regional point-language contrastive learning for open-world 3D scene understanding,” in *Proc. IEEE/CVF CVPR*, 2024, pp. 19823–19832. doi: 10.1109/CVPR52733.2024.01874.

[16] P. Nguyen et al., “Open3DIS: Open-vocabulary 3D instance segmentation with 2D mask guidance,” in *Proc. IEEE/CVF CVPR*, 2024, pp. 4018–4028. doi: 10.1109/CVPR52733.2024.00385.

[17] R. Ding et al., “PLA: Language-driven open-vocabulary 3D scene understanding,” in *Proc. IEEE/CVF CVPR*, 2023, pp. 7010–7019. doi: 10.1109/CVPR52729.2023.00677.

[18] S. Peng et al., “OpenScene: 3D scene understanding with open vocabularies,” in *Proc. IEEE/CVF CVPR*, 2023, pp. 815–824. doi: 10.1109/CVPR52729.2023.00085.

[19] X. Wu et al., “Sonata: Self-supervised learning of reliable point representations,” in *Proc. IEEE/CVF CVPR*, 2025, pp. 22193–22204. <https://openaccess.thecvf.com/content/CVPR2025/html/Wu_Sonata_Self-Supervised_Learning_of_Reliable_Point_Representations_CVPR_2025_paper.html> (accessed 30 November 2026).

[20] V. Thengane et al., “SCOPE: Scene-contextualized incremental few-shot 3D segmentation,” in *Proc. CVPR Findings*, 2026, pp. 7371–7380. doi: 10.1109/CVPRF71909.2026.00707.

[21] W. Shi, J. Cao, Q. Zhang, Y. Li, and L. Xu, “Edge computing: Vision and challenges,” *IEEE Internet of Things Journal*, vol. 3, no. 5, pp. 637–646, 2016. doi: 10.1109/JIOT.2016.2579198.

[22] F. Cangialosi, N. Agarwal, V. Arun, J. Jiang, S. Narayana, A. Sarwate, and R. Netravali, “Privid: Practical, privacy-preserving video analytics queries,” in *Proc. USENIX NSDI*, 2022, pp. 209–228. <https://www.usenix.org/conference/nsdi22/presentation/cangialosi> (accessed 30 November 2026).

[23] J. Yuan, Z. Wang, T. Yuan, J. Zhang, and R. Qian, “Pimo: Memory-efficient privacy protection in video streaming and analytics,” *Multimedia Systems*, vol. 30, article 137, 2024. doi: 10.1007/s00530-024-01337-5.

[24] A. Joseph and V. Ganapathy, “SoK: Evaluation of methods for privacy preserving edge video analytics,” in *Information Systems Security (ICISS 2025)*, LNCS 16380, 2026, pp. 389–410. doi: 10.1007/978-3-032-13714-2_24.

[25] X. Wu et al., “Point Transformer V3: Simpler, faster, stronger,” in *Proc. IEEE/CVF CVPR*, 2024, pp. 4840–4851. doi: 10.1109/CVPR52733.2024.00463.

[26] D. Rozenberszki, O. Litany, and A. Dai, “Language-grounded indoor 3D semantic segmentation in the wild,” in *Proc. ECCV*, LNCS 13693, 2022, pp. 125–141. doi: 10.1007/978-3-031-19827-4_8.

[27] C. Yeshwanth, Y.-C. Liu, M. Nießner, and A. Dai, “ScanNet++: A high-fidelity dataset of 3D indoor scenes,” in *Proc. IEEE/CVF ICCV*, 2023, pp. 12–22. doi: 10.1109/ICCV51070.2023.00008.
