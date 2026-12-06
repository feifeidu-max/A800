% Separating Training Supervision from Query Traffic in Few-Shot 3D Segmentation for Indoor IoT

**Research article · PDCAT 2026 extension**

**Author and affiliation information to be confirmed before submission**

## Abstract

An indoor Internet of Things (IoT) installation can use room-scale point clouds to maintain semantic maps for occupants and service robots. Extending a map to previously unsupported object categories raises two distinct costs: preparing reliable labels and running an adapted model where the data are collected. We separate these costs in a two-stage design. A dual-teacher procedure prepares supervision for a student before deployment, and a support-guided linear classifier subsequently adapts decisions without updating that student's backbone. We audit the original data files, serialize practical deployment assets, and benchmark the query path separately from registration. Across 1,201 matched ScanNet200 training scenes, the anchor files occupy 873.48 MB, or 18.55% of the 4.708 GB of geometry and appearance inputs. Packing the identical files and their manifest with gzip reduces the archival stream from 874.59 to 12.68 MB with verified recovery of all 1,202 members. The ScanNet200 decision package occupies 123,076 bytes when the compatible student is already resident. For context, the previously evaluated dual-teacher student gained 4.794 harmonic mean IoU points on ScanNet++ five-shot after adaptation; on three ScanNet200 scans, the corresponding adaptation path increased mean three-scan A800 latency from 15.74 to 25.02 s. {{REPLAY_ABSTRACT}} These measurements distinguish compact updates from the nonzero workload of local inference.

**Keywords:** indoor Internet of Things; edge computing; point cloud semantic segmentation; generalized few-shot learning; deployment payload

## 1. Introduction

An indoor depth-sensing node can capture the outline of a whiteboard, but an application that uses the board as a landmark needs a semantic label. Room, object and floor labels can support this kind of interaction: hierarchical semantic maps have been used for human-directed indoor robot navigation [[HOVSG]], while household object retrieval illustrates a different service that consumes spatial labels [[OKROBOT]]. A building operator does not necessarily have dense annotations for every class that a new room contains. Nor does each captured room have to be forwarded to a central server if a site already maintains its own map. What is less clear is what the site must receive before it can label a new room, and how much local execution is added when the class vocabulary is adapted.

Prior edge systems show why placement, payload and computation should be reported separately. Camera configuration and processing choices can improve visual analytics under a budget [[MADEYE]] [[VULCAN]] [[REGEN]]; on-chip accelerators introduce resource competition between online adaptation and inference [[REMEM]]. Studies of commercial mobile-edge latency and task-specific data representations likewise show that an application payload is not an observed network delay [[SMEC]] [[BITS]]. In our setting, a point cloud, an offline training label bank and a fitted readout are also different objects. For example, dividing an anchor archive by the size of a raw scan cannot establish how much traffic a segmentation service would save.

Generalized few-shot 3D point cloud segmentation jointly predicts base and novel categories from sparse new-class support, rather than identifying only the novel classes at test time [[GFSVL]] [[HOP3D]]. Our PDCAT conference work introduced dual-teacher agreement and reliability weighting for the student during training [[PDCAT]]. A separate conference submission developed Support-Guided Classifier Adaptation (SGCA) for a frozen student's inference [[SGCA]]. Their accuracy evidence is the starting point of this extension, not its new experimental result. The deployment question remains even for a working pair of methods: which state belongs to a training installation, which state belongs to a site gateway, and which operations scale with each query?

We extend the PDCAT work in three ways. First, we partition assets and operations by phase and device, specifying when a decision-only update is valid. Second, we measure an aligned training inventory and a lossless transport representation of the same supervision, and we serialize the decision package and query payloads on a common accounting boundary. Third, we report single-pipeline latency and memory for a matched frozen student, and test the isolated query path against archived predictions where possible. The site gateway is a deployment design; the measurements are based on public indoor scans and a laboratory A800 system, not a field deployment or a certificate of privacy. Our central finding is that a small adaptation package and a substantial per-query processing cost can coexist.

## 2. Related Work

### 2.1. Indoor semantic mapping and the physical site

Language-grounded maps organize observations so a human instruction can refer to a spatial entity. Hierarchical open-vocabulary scene graphs represent rooms and objects at different levels [[HOVSG]]. Open-vocabulary 3D perception can also support household object retrieval in a mobile robot demonstration [[OKROBOT]]. These systems motivate an indoor deployment setting; they do not establish that room scans can be analyzed by the same point model or at the same rate. We focus on the upstream segmentation service and use room scans as its unit of work, not on continuous camera frames or robot navigation success.

### 2.2. Sparse supervision and classifier adaptation

Early few-shot point-cloud segmentation transfers classes from support examples through multiple prototypes and propagation [[ATTMPTI]]. Revisiting that protocol exposed the need to distinguish support and query data and to control background and point distributions [[COSSEG]]. GFS-VL applies visual-language labels to generalized segmentation, while HOP3D organizes class prototypes so base and novel classes can compete in one vocabulary [[GFSVL]] [[HOP3D]]. Open-world systems use image- or text-derived guidance at the region, point or instance level [[REGIONPLC]] [[OPEN3DIS]] [[PLA]] [[OPENSCENE]]. Transfer by a fitted readout is also useful as a test of a frozen 3D representation [[SONATA]], while incremental methods using scene-context prototypes address a different evaluation protocol [[SCOPE]]. This guidance is useful for a stronger student but is not intrinsically a query dependency. The PDCAT method addresses how two teacher streams supervise the student; SGCA addresses how a fixed representation uses labeled support again at prediction time. The two stages therefore raise different questions about model placement.

### 2.3. Edge processing and the scope of privacy claims

Coordinating neural inference and adaptation on low-power devices is an active systems problem [[REMEM]] [[REGEN]]. Unlike video-analytics work that changes capture, encoding or the query plan [[MADEYE]] [[VULCAN]] [[BITS]], our comparison fixes the segmentation task and counts required objects crossing a site boundary. Edge-computing surveys distinguish local processing from communication and orchestration [[EDGE]]; dedicated privacy systems further require an explicit threat model and mechanisms such as data transformation or protected computation [[PRIVID]] [[PIMO]] [[SOK]]. Keeping a query local is narrower. It avoids one transmission dependency under the stated placement, but the local semantic map, exported state and facility layout may still disclose information. We report what the pipeline requires and do not claim differential privacy or anonymity.

{{METHODS}}

### 4.2. Storage and payload experiment

We fix ScanNet200 five-shot registration 1 before inspecting bytes. Its training-bank manifest lists 1,201 scenes and 174,350,109 point rows. For each listed scene, the audit matches its identifier and point count to the three student input arrays: 32-bit floating point coordinates, 8-bit RGB values and 32-bit floating point normals. All three shapes must equal the listed row count by three channels. The audit reads headers and file sizes, not query labels. Let $B_g$ be the sum of these input file sizes and $B_a$ the sum of the corresponding anchor NPZ file sizes, where NPZ is the NumPy archive format. We report $100 B_a/B_g$ as a storage proportion, not as a compression rate. The anchor files preserve the original point indices by storing a class identifier, confidence and source field per row, including rows with no retained anchor. The scene-list manifest is reported separately. Camera streams, teacher checkpoints and offline teacher predictions are excluded from both $B_g$ and $B_a$.

For a lossless comparison, we serialize the same 1,201 NPZs and their manifest in a fixed-metadata USTAR stream. Let $B_t$ be the bytes in that stream and $B_z$ the bytes after gzip level 6. The reduction $100(1-B_z/B_t)$ uses the same content as numerator and denominator. Verification streams the archive back and compares a SHA-256 digest of every recovered member; it does not re-run the teachers or discard any low-confidence row.

The deployment ledger records initial assets, resident-model updates and query messages separately. We serialize the geometry of each of three held-out scans as an uncompressed USTAR object. We serialize the corresponding archived predictions as unsigned 8-bit class IDs in input row order. A receiver already sharing the class and row order would need these two payloads for central processing. Both site-local placements instead retain the map on site. This comparison counts application bytes, not network traffic: it excludes transport headers, retries, map synchronization and sensor-to-gateway traffic.

### 4.3. Execution cost and isolated replay

We use ScanNet200 five-shot registration 1, the frozen dual-teacher checkpoint and query seed 20261106 throughout this resource comparison. The three scenes were fixed at representative point counts (91,978, 145,650 and 200,947); the unit is one complete scan, processed a fragment at a time with batch size one. The two historical A800 rounds each ran three arms in separate processes: (i) the student with its original classifier, (ii) the same student with collection of final-layer features but still emitting the original classifier's result and (iii) the student with features and the calibrated SGCA readout. Arms (i) and (iii) are real alternatives, with no precomputed query features. Arm (ii) is diagnostic. Because the scan seed, preprocessing and checkpoint are fixed, comparing (ii) against (i) isolates the feature path and comparing (iii) against (ii) bounds the additional cost of scoring, verification within the readout, and fusion. The measured online interval includes local input, preprocessing, backbone forwards, aggregation and labels written, followed by accelerator synchronization. Model loading, support selection and building the readout are not per-scan operations. The first timed scene can include lazy kernel initialization; we do not treat these rounds as a hardware throughput benchmark. Historical labels and probability digests were checked against their sealed reference branches. No query label was used for profiling.

For one more direct check of the data boundary, we export the fitted 256-by-57 readout, calibration and class ordering without the teacher or anchor files. The middle room is fixed by the same historical list. {{REPLAY_METHOD}} Independent counts use the exact byte lengths of serialized assets, not parameter counts multiplied by a guessed tensor type. Full sparse-backbone FLOPs are not estimated; for the added dense multiplication, a scene with $n$ valid feature vectors uses $n\times256\times57$ multiply-accumulates. This count excludes feature handling, softmax and fusion.

## 5. Results

### 5.1. Quality evidence inherited from the conferences

**Table 1. Existing generalized few-shot results, not new end-device tests.** Values are HM in percent. The first three rows retain the distinction between the published HOP3D result, our local source, and adaptation of that exact source. The last two rows report the frozen dual-teacher checkpoints and their adapted versions. The present study did not rerun the full benchmark.

| Source and decision rule | ScanNet200 1-shot | ScanNet200 5-shot | ScanNet++ 1-shot | ScanNet++ 5-shot |
|---|---:|---:|---:|---:|
| HOP3D (published) [[HOP3D]] | 43.42 | 45.52 | 29.32 | 34.34 |
| HOP3D (local source) [[SGCA]] | 43.152 | 44.578 | 31.100 | 34.339 |
| HOP3D (local source) + SGCA [[SGCA]] | 43.752 | 45.394 | 33.652 | 39.186 |
| Dual-teacher student, source [[SGCA]] | 43.238 | 45.983 | 31.581 | 34.374 |
| Dual-teacher student + SGCA [[SGCA]] | 43.637 | 46.705 | 34.130 | 39.167 |

The original PDCAT training comparison reported 45.98 versus 44.56 HM on ScanNet200 five-shot, with an improvement in all five registrations [[PDCAT]]. These figures use the PDCAT evaluation procedure. The inference comparison in Table 1 uses its own frozen executions and must not be differenced against PDCAT scores. Adaptation raises mean HM on the dual-teacher sources by 0.399, 0.722, 2.549 and 4.794 points in table order. Nineteen of the twenty paired registrations improve; there is a negative ScanNet200 one-shot registration. The corresponding HOP3D improvements are 0.600, 0.817, 2.552 and 4.847 points, with twenty of twenty positive [[SGCA]]. These differences are calculated before rounding. The largest gains in both sources occur on ScanNet++ five-shot, but the adapted dual-teacher mean on that setting does not exceed the adapted HOP3D mean. The evidence supports complementarity in the pipeline, not an additive or uniformly superior accuracy claim.

The separate optional neighborhood reconstruction in SGCA is evaluated only where an inverse map from presampling duplicates predictions on ScanNet++ [[SGCA]]. That result uses a different, single-seed evaluation; it is not added to the table or timed in the ScanNet200 resource experiment.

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

The serialized readout is **123,076 bytes**, including the coefficients, the class order, the temperature, the mixture weight and the matching checkpoint digest. The raw 14,592 double-precision coefficients account for 116,736 of these bytes. {{COLD_STUDENT_SENTENCE}} The hot-update figure assumes a matching student, preprocessing recipe and class order already installed. A model change requires a new initial transfer; the 123,076-byte payload cannot be applied to an arbitrary student. These updates occur at registration or refresh, not at the rate of query capture. The two local designs avoid the same type of geometric upload. It is compute placement, not SGCA, that avoids this repeated input message; SGCA contributes the measurable update cost and the different prediction rule.

### 5.3. What adaptation adds to execution

**Table 4. A800 server reference under paired conditions.** Mean of two wall-clock repetitions per scene; the final column is the mean of the two three-scene totals. All rows use the identical dual-teacher student on each scene.

| Query path | 91,978 points (s) | 145,650 points (s) | 200,947 points (s) | Three scans (s) |
|---|---:|---:|---:|---:|
| Student with original classifier | 2.26 | 3.20 | 10.28 | 15.74 |
| Student collecting features, original classifier | 3.18 | 4.78 | 14.62 | 22.58 |
| Student with SGCA | 3.61 | 5.62 | 15.79 | 25.02 |

The adapted query path takes 1.59 times as long as the uninstrumented original student across these scans. The feature path contributes 6.84 s of the 9.28 s absolute difference between the aggregate means; this separates overhead from gathering and combining features from the overhead of the small matrix multiplication. The student backbone itself has not changed. The original and adapted processes reach the same measured peak allocated device memory on each scan, approximately 12.23, 18.44 and 19.61 GiB. This does not mean memory cost is the same on the host. At the end of the largest scan in the two rounds, the peak process resident memory reached 1.68–1.70 GiB for the original classifier and 2.75–2.80 GiB for the adapted path. Framework-reserved accelerator memory was separate from allocated memory and reached approximately 49.57 GiB in this single-process sequence; the two figures must not be added. Those peaks are properties of this implementation and workload, not minimum requirements for a compatible edge device. They are reasons to present a room-scale gateway design rather than claim an embedded board or frame-rate deployment.

{{REPLAY_RESULTS}}

## 6. Discussion and Limitations

**Match the payload to the operation.** An installation with access to historical training geometry can archive or transport the teacher-derived labels separately. A site that only performs inference has no such requirement. In that case the initial cost is installing a compatible student and runtime; a decision update moves only the fitted state for that student. The size of an update is therefore a useful systems metric even though it neither guarantees adaptation accuracy on a new site nor makes the query computations cheap. For a building with multiple sensors, successive site-local scans do not incur the counterfactual per-scan upload when the service ends at the site; a centralized monitoring design with remote map consumption may have a different result. This distinction makes the ledger applicable without assuming that one placement is universally best.

**Separate evidence about accuracy and capacity.** The quality comparison uses five support registrations and, for the inference study, two prediction seeds per registration. It is not an evaluation of new buildings collected by deployed sensors. Target devices, accelerators and preprocessing can change latency, host memory and numerical reproducibility. Table 4 is a controlled server reference at one setting, not a device-selection rule. With three scans and two repeated rounds we cannot estimate tail latency or generalize to sensor streams. We did not profile energy, wide-area transmission, in-service concurrent sensors, or joint performance with a robot. We also did not optimize the backbone, crop size or numeric precision. Those would change both resource and quality comparisons and require a separate evaluation.

**Data minimization is scoped.** The deployment design places historical teacher processing in a training environment already authorized to use its data. Sensor capture and segmentation of a new room are separate from that process. {{REPLAY_BOUNDARY}} A locally saved map or an exported point-level class array may still reveal what objects are present or how a room is organized. An operator must separately decide which outputs to retain or share, and apply the site's access and retention policy. We did not study reconstruction attacks, train across private buildings, or infer privacy protection from the size of the files.

## 7. Conclusion

The role of supervision changes between training, registration and everyday prediction. For an indoor IoT segmentation service, the dual-teacher archive can stay with the training worker, while a compatible inference site can receive a compact decision state along with its resident student. On a fixed 1,201-scene training inventory, anchor files make up 18.55% of the student geometry inputs and can be losslessly packaged as a 12.68 MB archive. A separate 123,076-byte decision update is enough to represent the fitted state for the tested configuration, but running that state adds visible feature-collection and fusion costs. Measuring the archive, per-site update and online computation separately makes it clear which parts can be moved, which data the site can keep, and what still must be validated on target gateway hardware.

## Declarations

**Related publications and originality.** This article extends the PDCAT 2026 paper [[PDCAT]]. The description and accuracy of the support-guided inference method also overlap with a separate CSCWD 2027 submission [[SGCA]]. Tables of inherited accuracy identify that origin. The aligned file inventory, lossless archive verification, serialized communication ledger and isolated replay measurements (where available) are the added evidence for this article. A related-manuscripts disclosure and any invitation-specific documentation are required before submission.

**Data availability.** ScanNet200 and ScanNet++ are accessible from their dataset providers subject to their respective terms [[SC200]] [[SCPP]]. This study did not collect personal data or new recordings. The per-scene byte inventory, archive verification, selected query manifests and resource-measurement summaries accompany the working manuscript for verification. Model weights, teacher outputs and point-cloud assets are not redistributed with this manuscript.

**Ethics statement.** The reported experiments use existing research benchmarks and contain no new recruitment, intervention or on-site data collection.

**Author contributions, funding and competing interests.** The author list, contribution roles, applicable funding and competing-interest declarations must be confirmed with the authors before submission.

**Writing assistance.** An AI assistant helped implement the asset audit and prepare and format the manuscript. The authors will review and take responsibility for the content before submission.
