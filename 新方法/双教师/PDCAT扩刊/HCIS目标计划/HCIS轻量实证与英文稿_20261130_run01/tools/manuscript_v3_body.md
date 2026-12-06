% Compact Classifier Updates for Site-Local Few-Shot 3D Segmentation in Indoor IoT

**Research article · PDCAT 2026 extension**

**Author and affiliation information to be confirmed before submission**

## Abstract

Indoor Internet of Things (IoT) gateways can turn room scans into semantic maps. Recognizing categories with few annotations introduces two demands: fitting better class decisions and running them near the sensor. We separate these operations. Two teachers prepare supervision offline, and Support-Guided Classifier Adaptation (SGCA) fits a calibrated readout to the frozen student's support features. For a matching student, the ScanNet200 decision update occupies **123,076 bytes**. An isolated A800 replay of one room reproduces all **145,650 point labels** in each of the source and adapted branches, along with each complete probability digest. In paired A800 profiling, feature collection and aggregation account for 6.84 s of the 9.28 s added across three scans. The training supervision follows its own schedule: a lossless **12.68 MB** archive recovers all 1,202 members byte for byte. The preparation environment keeps the training assets, the update channel carries the fitted rule, and the site executes room-scale prediction where the map is used.

**Keywords:** indoor Internet of Things; site-local inference; point cloud semantic segmentation; generalized few-shot learning; classifier updates

## 1. Introduction

When an occupant asks a service robot to go to the whiteboard, the sensing system must recognize the board as the same landmark the occupant uses. A depth sensor can capture the outline while the map labels it as a window frame. Semantic maps connect geometry to decisions about places and objects, as demonstrated in language-guided navigation and household retrieval [[HOVSG]] [[OKROBOT]]. A local map service must maintain those decisions as the objects of interest change, even when each newly registered category has few labeled examples.

Generalized few-shot 3D point cloud segmentation (GFS-PCS) provides a setting in which that requirement can be measured. A model assigns labels from both base and novel classes to an entire query scan, using a small registered support set for the novel classes [[GFSVL]] [[HOP3D]]. For an indoor Internet of Things (IoT) gateway, an accuracy score answers one question. The installation also needs to know what must cross the site boundary when the model is installed, when its decisions are updated, and when a room is scanned. Work on edge analytics shows how capture, processing and placement affect visual services [[MADEYE]] [[VULCAN]] [[REGEN]] [[REMEM]]; work on mobile-edge latency and task-oriented communication distinguishes serialized data volume from link performance [[SMEC]] [[BITS]]. For room-scale segmentation, the useful unit of comparison is therefore the asset required by each operation.

We train and deploy at different times. The PDCAT method uses two teachers to prepare consensus supervision and train a student [[PDCAT]]. Support-Guided Classifier Adaptation (SGCA) uses the registered annotations again to fit an independent decision rule over the student's fixed features [[SGCA]]. The classifier and its calibration travel together as a package bound to the deployed checkpoint and class order. The site processes a new room with the student and the fitted rule. It does not need to rebuild the supervision bank or refit on query points. Figure 1 shows the corresponding placement for a site that consumes its own map.

This extension contributes three pieces of evidence. **Update and replay.** We serialize the fitted decision rule as a **123,076-byte package** and recover the same predictions as the original implementation, down to the full probability digest for a 145,650-point scan. **Asset accounting.** We match the training supervision to the exact 1,201 scenes it labels, verify a lossless **12.68 MB archive**, and count the application payloads for centralized and site-local placement. **Execution cost.** On matched A800 runs, we separate feature collection from the fitted readout and identify where its online overhead occurs. The prior PDCAT and classifier-adaptation results provide the supervised training and accuracy basis; the deployment measurements and isolated replay are the contribution of this extension.

## 2. Related Work

### 2.1. Scene representations for indoor services

Language-grounded navigation systems organize space into levels such as floor, room and object [[HOVSG]]. Mobile household systems use a different interface: an instruction selects an object that a robot must locate and retrieve [[OKROBOT]]. Both depend on what categories a map can distinguish in a captured space. We study the segmentation stage for room scans: the output is a point-level label field that a local service can consume.

### 2.2. Supervision for generalized few-shot segmentation

Few-shot segmentation transfers a class from support examples using multiple prototypes or support–query propagation [[ATTMPTI]]. Benchmark revisions have shown that background composition and point sampling change what those comparisons measure [[COSSEG]]. GFS-VL augments sparse supports with vision-language labels, while HOP3D organizes base and novel classes through hierarchical prototypes [[GFSVL]] [[HOP3D]]. Region-level language supervision, 2D masks and cross-modal feature alignment supply complementary evidence for 3D learning [[REGIONPLC]] [[OPEN3DIS]] [[PLA]] [[OPENSCENE]]. In our pipeline that evidence belongs to student training. Its deployment counterpart is a fitted decision rule: linear probes test frozen representations [[SONATA]], and scene-context prototypes support incremental few-shot learning under a different protocol [[SCOPE]]. The interface studied here fixes the student's shared vocabulary and packages a calibrated linear readout for that vocabulary.

### 2.3. Placement and data movement in edge analytics

Edge systems place computation near the source or vary the work sent to each tier [[EDGE]]. Recent systems compare camera configurations, placement of inference operators and content-dependent preprocessing [[MADEYE]] [[VULCAN]] [[REGEN]], or split resources between inference and adaptation on mobile hardware [[REMEM]]. We hold the segmentation contract fixed and distinguish one-time installation, occasional classifier updates and per-room query payloads. Local placement removes the need for a central query request when its consumers are at the site. Mechanisms that protect a shared output, such as differential privacy, masking or protected computation, address a separate question [[PRIVID]] [[PIMO]] [[SOK]].

## 3. Method

### 3.1. Offline supervision and a frozen student

Generalized few-shot 3D point cloud segmentation (GFS-PCS) assigns each query point one of $C$ classes in a shared base–novel vocabulary. One- and five-shot registrations provide one or five labeled examples per novel class through registered full scenes or blocks. Historical base-labeled scenes supply base-class supervision. The sensing service consumes the point labels over the entire query scene.

Two teacher streams prepare the training targets before deployment [[PDCAT]]. RegionPLC [[REGIONPLC]] supplies language-conditioned semantic predictions and Open3DIS [[OPEN3DIS]] supplies instance predictions mapped to point labels. An anchor requires class agreement and semantic top-score and top-two-margin gates. Each semantic cutoff is the tenth percentile on correct calibration points. Leave-one-scene-out isotonic calibration on fully annotated support scenes gives instance reliability scores. Class-specific thresholds are chosen on the calibrated agreement scores with a precision target of 0.55 and at least 20 retained points, then applied to raw instance confidence. The aligned anchor bank stores the agreed class and calibrated reliability.

A Point Transformer V3 (PTv3) student [[PTV3]] learns from these targets with reliability- and scarcity-dependent anchor weights. On ScanNet200 [[SC200]], an audit of 1,200 labeled training scenes estimates instance-teacher precision. Novel classes with precision below 0.50 and at least 200,000 predicted points receive a raw weight of 0.4 on their online semantic pseudo-labels. Novel anchors can fill unlabeled points while native base labels retain precedence. The teachers and anchor bank remain preparation-stage assets; the trained student serves queries. The shot count describes registered novel-class examples, while teacher calibration and the training audit have their own annotation scopes.

### 3.2. Support-guided decision fitting

Support-Guided Classifier Adaptation (SGCA) fits a readout to the frozen student's raw features [[SGCA]]. For each class, the registered support bank uses up to eight 0.5 m radius patches with up to 16 authorized original points per patch; duplicate points are removed. Let $i$ index a point in the fit's support set $\mathcal I$. Its feature is the row vector $\mathbf x_i\in\mathbb R^d$, where $d=256$, its class is $y_i$, and its physical scene is $g_i$. For any class $c$, $R_c$ counts the scenes represented in the fit, and $n_{c,g}$ counts its support points in scene $g$. We weight each point by $w_i=(C R_{y_i}n_{y_i,g_i})^{-1}$. Thus each class has equal total weight, shared evenly among its scenes. With relative regularization $\gamma>0$, the $d\times C$ coefficient matrix $\mathbf W$ minimizes

$$
\sum_{i\in\mathcal I} w_i\|\mathbf x_i\mathbf W-\mathbf e_{y_i}\|_2^2
+\rho_\gamma\|\mathbf W\|_{\mathrm F}^2,\qquad
\rho_\gamma=\frac{\gamma}{d}\sum_{i\in\mathcal I} w_i\|\mathbf x_i\|_2^2.
$$

Here $\mathbf e_{y_i}$ is the one-hot row for $y_i$, $\|\cdot\|_2$ is the Euclidean norm and $\|\cdot\|_{\mathrm F}$ the Frobenius norm. The scale $\rho_\gamma$ expresses the ridge penalty in units of the mean weighted feature energy per dimension. The fit uses no intercept.

Selection uses out-of-fold support predictions. At five shots, a fold holds out all points of one physical scene. At one shot, each class's points are sorted lexicographically by original coordinates, scan name and point index and divided into two point folds. Each fit retains all classes and recomputes its weights and ridge scale. The folds withhold examples from the readout fit; the frozen source retains what it learned from the supports. For each $\gamma\in\{0.01,0.1,1\}$, calibration selects $T\in[10^{-4},10^4]$ by weighted negative log-likelihood of the held-out labels. Using the full support bank's weights, the same criterion selects $\gamma$ and $\alpha\in\{0,0.05,0.1,0.2,0.4\}$, including the source endpoint $\alpha=0$. Within $10^{-12}$ of the minimum, smaller $\alpha$, then larger $\gamma$, are preferred. The source is retained unless the mixture improves on it by more than that tolerance. For $\alpha>0$, we refit $\mathbf W$ on all retained support points and fix $\mathbf W$, $T$ and $\alpha$ for the registration.

### 3.3. The query interface

A query obtains both a feature row $\mathbf x$ and a source probability row $\mathbf p_0$ from the same student. For full-coverage crops, the implementation aggregates feature and probability contributions at each unit before it applies the readout. The returned probability row over the $C$ classes is

$$
\mathbf p=(1-\alpha)\mathbf p_0+\alpha\operatorname{softmax}(\mathbf x\mathbf W/T).
$$

Softmax maps the calibrated scores to a probability row. When $\alpha=0$, or the feature is unusable, the source probabilities are retained. ScanNet200 uses a direct point mapping. On ScanNet++ [[SCPP]], each original point first inherits the probability row of its presampled unit. An optional reconstruction collects the three nearest representatives within 0.03 m, or fewer if available. Normal agreement and plane offset gate the candidates, and color enters the soft kernel weight. The neighborhood estimate has a mixing weight of 0.75; a point with no qualifying representative retains its inherited probabilities [[SGCA]]. These representatives come from query geometry, separate from the training anchor bank. The highest-probability class supplies the output label.

### 3.4. Installation and updates at the site

The preparation environment exports the model and the inference recipe for initial installation. It also exports a registration-specific decision package: $\mathbf W$, $T$, $\alpha$, the ordered class vocabulary and the source checkpoint digest. Loading the decision package requires the matching checkpoint, feature interface and class order. The update changes the decision rule within that interface. A different backbone, feature recipe or class vocabulary requires the corresponding model and configuration. The audit loader retains the registration list for trial-identity verification, separate from support features and labels.

In the proposed placement, depth sensors provide query geometry to an indoor gateway over the site's network. The gateway consumes the same inputs and emits the same ordered labels that a centralized service would produce with that recipe. With point labels consumed at the site, the gateway computes the result without sending the room input to a central inference service. This placement works with the original classifier as well as the fitted readout. The package makes the decision update separable from the source model; site-local execution makes the query separable from central traffic.

![](figures/deployment_v3.png){width="157mm"}

**Figure 1.** Preparation, installation and query paths for an indoor Internet of Things gateway. A first installation carries the student and its inference assets. A subsequent update for a compatible student carries the fitted decision package. Dashed arrows denote proposed on-site data and update paths. An isolated A800 replay verifies the query path at the granularity of individual point labels and complete probability arrays.

## 4. Evaluation Protocol

### 4.1. Placement and accounting units

We fix the serialized objects and use a site boundary that encloses the sensors, gateway and map consumer. In the centralized arrangement, the gateway sends a room's coordinate, color and normal arrays in an uncompressed USTAR archive. The central service returns one unsigned 8-bit class identifier per input point, preserving row order. We serialize the label messages from archived query predictions under the same segmentation contract. In the site-local arrangements, points are processed by the original or adapted classifier inside that boundary. The deployment ledger distinguishes the staged installation files, the compatible-model update and the application messages for each room. It excludes network headers, retries and traffic within the site; an off-site map consumer would add its own output messages.

The training-storage comparison is independent of this placement. We align the ScanNet200 five-shot registration 1 bank against the three student input arrays for every scene ID and match the point counts and array shapes. Let $B_g$ be the sum of coordinate, RGB and normal file sizes and $B_a$ the total size of the associated anchor NPZ files. The inventory ratio $100B_a/B_g$ compares the two objects on the same scene set. Camera streams, teacher predictions and checkpoints are outside that ratio. To measure compression of the supervision itself, we serialize those same anchor NPZ files and their manifest with fixed USTAR metadata. If $B_t$ and $B_z$ denote the resulting USTAR stream and its gzip-level-6 encoding in bytes, the compression reduction is $100(1-B_z/B_t)$. Every recovered file is checked against the original SHA-256 digest.

### 4.2. Isolated replay and paired resource profiling

The resource comparison fixes the dual-teacher checkpoint, ScanNet200 five-shot registration 1, inference seed 20261106 and crop recipe. Full-coverage spherical crops use 0.02 m voxels and at most 102,400 points per crop, processed one crop at a time. The archived A800 profile covers three scenes at fixed size quantiles: 91,978, 145,650 and 200,947 points. Two rounds execute each arm in a separate process: **source**, which outputs the original classifier; **source with feature collection**, which also collects and aggregates the final features; and **adapted**, which uses these features in Support-Guided Classifier Adaptation (SGCA). The first and third arms are the operating alternatives. The middle arm measures the feature path with the original prediction rule. The synchronized online interval counts file input, preprocessing, model execution, aggregation and label output. Model and support preparation are separate operations. A timed scene can include first-use accelerator initialization.

The isolated replay loads the original hash-verified checkpoint, the derived inference recipe, registration metadata and the serialized readout. It processes the middle scene in an A800 network namespace without an externally routed interface. The geometry reader opens coordinates, colors and normals; a file-access audit blocks known label and training-bank paths. The original probabilities and the adapted probabilities from this execution are compared with their respective reference branches using ordered label arrays and probability digests. This run tests package compatibility and local dependencies. Table 3 reports the separately paired latency evidence.

### 4.3. Full-scene quality comparison

The existing accuracy evaluations cover 312 ScanNet200 validation scans (12 base and 45 novel classes) [[SC200]] and 50 ScanNet++ validation scenes (12 base and 18 novel classes) [[SCPP]] at one and five shots, with five support registrations per setting. Query reference labels enter the evaluator after the predictions are sealed. For each class, IoU divides correctly assigned points by the union of its predicted and reference points; ignored labels are excluded. Let $B$ and $N$ denote the means over the base and novel classes. Their harmonic mean is $\mathrm{HM}=2BN/(B+N)$, with value zero when both group means vanish. A class with zero union receives zero in this protocol.

The PDCAT training comparison holds support registrations fixed and compares separately trained students [[PDCAT]]. To measure the classifier response, paired results hold student weights, support registration, query inputs and seed fixed. Metrics are first averaged over the two inference seeds within each registration, then across the five registrations [[SGCA]]. The HOP3D reference reported by its authors [[HOP3D]] provides context; the locally reproduced source and its adapted counterpart form the pair. We calculate every adaptation difference within such a pair before rounding. The optional ScanNet++ reconstruction uses a separate single-seed evaluation: its weight was chosen on 24 scenes included in the 50-scene result. This diagnostic is reported apart from the main accuracy table.

## 5. Results

### 5.1. A compact update reproduces the original decisions

The ScanNet200 decision package is **123,076 bytes**. Its 14,592 double-precision coefficients occupy 116,736 bytes; the remainder stores the temperature, mixture weight, class order, checkpoint digest and serialization metadata. The staged first installation is 241,961,697 bytes: a 241,830,614-byte inference checkpoint export (60,412,928 parameters plus buffers and serialization), a 3,042-byte recipe, a 4,965-byte registration list and the readout. Relative to these staged files, a compatible-model update is **0.051% of the first-installation volume**. The comparison assumes the executable runtime is already installed. The byte inventory uses the inference checkpoint export, while the replay loads the original checkpoint to match the reference.

The isolated replay reproduces **145,650 of 145,650 labels** in the middle-sized room for each of the source and adapted branches. The SHA-256 digest of each complete float32 probability array also matches its own archived reference. The process loaded the geometry fields, model, recipe, decision package and registration identity metadata. It completed the query without starting a teacher, refitting the classifier or accessing a remote inference service. In this configuration, the dependency on historical supervision ends once the student and decision package are prepared.

### 5.2. Byte accounting separates training and query traffic

Across **1,201 matched training scenes**, the anchor NPZ files occupy 18.55% of the byte volume of the three student input arrays (Table 1). The bank stores 4,117,620 retained anchor positions among 174,350,109 point rows and preserves alignment with every original row. The dense representation contains repeated values. Encoding the identical 1,202-file USTAR archive with gzip reduces its size by **98.55%**; all member digests agree after decoding. This gain measures packing the offline labels and manifest. The geometry files remain a distinct asset, and the inference site does not need this archive. The five-registration inventory of approximately 4.37 GB in PDCAT describes separate calibrations rather than a single installation [[PDCAT]].

**Table 1. Storage on the matched ScanNet200 five-shot training set.** The input arrays, the training-label bank and the lossless archive describe different accounting units. The two archive rows encode identical content.

| Asset | Bytes | Accounting scope |
|---|---:|---|
| Input coordinates | 2,092,355,036 | 1,201 scenes |
| Input colors | 523,204,055 | Same scene and point order |
| Input normals | 2,092,355,036 | Same scene and point order |
| Total student inputs | 4,707,914,127 | Coordinates, colors and normals |
| Anchor NPZ files | 873,475,181 | 18.5533% of student inputs |
| Anchor files plus manifest | 873,659,590 | 18.5573% of student inputs |
| Uncompressed USTAR stream | 874,588,160 | 1,202 archive members |
| Gzip-compressed stream | **12,683,859** | **98.5497% smaller**, all hashes verified |

For the three reference queries, a central service receives 11,868,160 application bytes of geometry and returns 438,575 bytes of point labels (Table 2). With both computation and map consumption inside the site, the two local arrangements require neither of these per-query messages across the site boundary. This is the difference attributable to **placement**. The fitted readout changes the labeled output while adding its separate 123,076-byte update for the matching model. By counting updates and queries on different schedules, the ledger exposes which traffic recurs as scans accumulate.

**Table 2. Application payload under the centralized placement.** Geometry is serialized as USTAR; returns are ordered unsigned 8-bit labels from the corresponding stored predictions. The figures exclude protocol overhead and describe the stated message contract.

| Query scene | Input points | Geometry upload (bytes) | Label return (bytes) |
|---|---:|---:|---:|
| scene0552_01 | 91,978 | 2,488,320 | 91,978 |
| scene0088_01 | 145,650 | 3,942,400 | 145,650 |
| scene0549_01 | 200,947 | 5,437,440 | 200,947 |
| All three | 438,575 | 11,868,160 | 438,575 |

### 5.3. Feature collection accounts for most of the online increase

On the paired A800 profile, collecting and aggregating features adds **6.84 s** to the three-scan total. Scoring and fusion with the readout path bring the total increase to **9.28 s**, from 15.74 to 25.02 s (1.59×). The diagnostic arm attributes the larger share to preparing the features used by the readout (Table 3). For a query with $n$ valid feature rows, dense readout multiplication uses $ndC$ multiply-accumulates; it is a separate cost from feature transfer, aggregation, softmax and fusion. This breakdown identifies where runtime changes can have the most effect without changing the fitted decision rule.

**Table 3. Query latency on one A800 under matched inputs and checkpoint.** Values are the mean of two wall-clock measurements. The feature-collection arm retains the source decision rule to separate its preparation cost from the full adaptation path.

| Query path | 91,978 points (s) | 145,650 points (s) | 200,947 points (s) | Three scans (s) |
|---|---:|---:|---:|---:|
| Original classifier | 2.26 | 3.20 | 10.28 | 15.74 |
| Original classifier with feature collection | 3.18 | 4.78 | 14.62 | 22.58 |
| Adapted classifier with feature collection | 3.61 | 5.62 | 15.79 | 25.02 |

Measured device allocation peaks coincide for the original and adapted paths on the matched scenes: 12.23, 18.44 and 19.61 GiB. On the largest scan, peak process resident memory is 1.68–1.70 GiB for the original rule and 2.76–2.80 GiB for the adapted rule. The framework reserves up to 49.57 GiB in the measured sequence; the reserved pool includes the allocated portion. These figures distinguish host feature storage from device allocation. The separate isolated replay took 8.51 s after initialization and verifies output compatibility under its own start conditions.

### 5.4. Frozen readouts improve shared-vocabulary decisions

The PDCAT training comparison raises ScanNet200 five-shot HM from 44.56 to 45.98, with all five matched registrations improving [[PDCAT]]. The fixed-checkpoint comparison answers a different question: how much the support-guided decision rule adds after the student has been trained. In the prior full-scene results (Table 4), the dual-teacher source gains 0.399, 0.722, 2.549 and **4.794 HM points** across the four settings, and 19 of 20 registrations improve. The remaining registration is on ScanNet200 one-shot. The paired gains on the local HOP3D source are 0.600, 0.817, 2.552 and **4.847** points, with gains in all 20 registrations [[SGCA]]. In particular, the largest mean gains for both sources occur on ScanNet++ five-shot. This result supports using the same decision mechanism over features learned from different training sources. Each gain is measured relative to its own frozen model rather than a number from another study.

**Table 4. Previously reported full-scene quality (HM, %).** HOP3D reported values give external context. Adaptation pairs compare the two local source models with their own fitted readouts; they use matched weights and query inputs. The A800 cost profile is a separate ScanNet200 measurement.

| Source and decision rule | ScanNet200 1-shot | ScanNet200 5-shot | ScanNet++ 1-shot | ScanNet++ 5-shot |
|---|---:|---:|---:|---:|
| HOP3D (reported) [[HOP3D]] | 43.42 | 45.52 | 29.32 | 34.34 |
| HOP3D (local source) [[SGCA]] | 43.152 | 44.578 | 31.100 | 34.339 |
| HOP3D (local source) + fitted readout [[SGCA]] | 43.752 | 45.394 | 33.652 | 39.186 |
| Dual-teacher student (source) [[SGCA]] | 43.238 | 45.983 | 31.581 | 34.374 |
| Dual-teacher student + fitted readout [[SGCA]] | 43.637 | 46.705 | 34.130 | 39.167 |

The registered class–scene weighting improves held-out support calibration for HOP3D: at five shots its support negative log-likelihood changes from 0.908 to 0.862 on ScanNet200 and from 1.011 to 0.932 on ScanNet++ relative to uniform weighting [[SGCA]]. For the dual-teacher ScanNet200 five-shot source, the 256-dimensional raw readout reaches 46.705 HM. Centering and normalization give 46.778, and 512-dimensional projections give 46.703 with a linear readout or 46.680 with a rectifier. The raw configuration represents the tested decision rule with half the projection-based coefficient count. On ScanNet++, the separate geometry reconstruction contributes 0.221 and 0.206 HM points on one and five shots, respectively, under its single-seed protocol. Table 4 and the resource profile use the core readout without that reconstruction increment.

## 6. Deployment Implications

**Updates are inexpensive when the model is resident.** A site can refresh decisions within the supported class order by receiving the readout and calibration for its installed model. It can schedule this update when registered annotations become available. The offline archive is useful to a separate training installation that shares the exact geometry ordering. This design assigns the two transfers to their consumers instead of treating the label bank as an inference dependency.

**Feature handling sets the local compute budget.** A compact update places a small load on the update channel; the gateway still pays for the features it extracts from every scene. The diagnostic timing arm isolates the dominant added operation. The measured A800 figures describe the tested room sizes and the fixed inference recipe. A target-gateway capacity decision should use the same timing and memory breakdown on that device, including its crop distribution and concurrency. The reported three-scan profile measures neither link latency nor live multi-sensor throughput.

**The site boundary follows the map consumer.** The replay shows that the trained prediction path is self-contained for the tested room once its local inputs are in place. A site-local map can serve users without query uploads to a preparation server. Remote map consumption changes the output messages, and the map itself can expose category or layout information. Access and retention controls therefore apply to local outputs as well as any onward messages. The deployment design specifies data dependencies; the A800 evaluation establishes what that path executes under isolation.

## 7. Conclusion

Indoor few-shot segmentation has three distinct schedules: preparing the student, updating its decisions and labeling each room. Our design assigns a separate asset to each. The tested update fits in **123,076 bytes** for a matching student, and the isolated query reproduces all **145,650** point labels and the corresponding probability digest. The training supervision packs losslessly to **12.68 MB** and stays off the query path. Separating these assets lets an indoor perception service update its classifier and keep room-scale prediction with the local map consumer.

## Declarations

**Relation to earlier work.** This article extends the dual-teacher training conference paper [[PDCAT]] and uses the classifier-adaptation method and prior accuracy evaluations described in a separate CSCWD 2027 submission [[SGCA]]. The extension adds the placement analysis, matched storage audit, lossless packaging verification, serialized deployment and query accounting, paired resource breakdown and isolated dependency replay. The manuscript identifies the provenance of each prior accuracy result.

**Data availability.** ScanNet200 and ScanNet++ are available from their providers under their respective terms [[SC200]] [[SCPP]]. The supporting records contain the per-scene byte audit, archive verification, query manifest and replay checks. Model weights, teacher outputs and dataset files are governed by their respective access terms and are not redistributed with the manuscript.

**Ethics statement.** The experiments use existing research benchmarks and involve no new participant recruitment, intervention or field data collection.

**Author contributions, funding and competing interests.** These declarations and author information are subject to author confirmation before submission.

**Writing assistance.** An AI assistant assisted with implementation of the asset audit and manuscript preparation. Responsibility for the final content rests with the authors.
