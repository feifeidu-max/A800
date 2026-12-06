from pathlib import Path
import hashlib
import json
import re
import sys


def fresh(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        f.write(value)


def main(root):
    tool = root / 'tools'
    body = (tool / 'article_base.md').read_text(encoding='utf-8')
    methods = (tool / 'methods_part.md').read_text(encoding='utf-8').strip()
    evidence = root / 'evidence'
    storage = json.loads((evidence / 'storage_and_query.json').read_bytes())
    archive = json.loads((evidence / 'archive_roundtrip.json').read_bytes())
    r = json.loads((evidence / 'replay.json').read_bytes())
    pack = json.loads((evidence / 'query_bundle_01/manifest.json').read_bytes())
    assert storage['storage']['student_npy_total_bytes'] == 4707914127
    assert storage['storage']['anchor_npz_total_bytes'] == 873475181
    assert storage['storage']['bank_files_bytes'] == 873659590
    assert archive['uncompressed_tar_bytes'] == 874588160 and archive['compressed_tar_bytes'] == 12683859
    assert archive['members_verified'] == 1202
    assert sum(x['geometry_ustar_bytes'] for x in storage['query_examples']) == 11868160
    assert sum(x['points'] for x in storage['query_examples']) == 438575
    assert pack['readout_bytes'] == 123076 == r['incremental_decision_package_bytes']
    assert r['scene'] == 'scene0088_01' and r['points'] == 145650
    assert r['net_namespace_changed'] and r['ipv4_route_entries'] == 0
    assert all(v['different_labels'] == 0 and v['exact_probability_digest'] for v in r['comparisons'].values())
    cold = r['exported_student_only_bytes'] + r['inference_recipe_bytes'] + r['registration_list_bytes'] + r['incremental_decision_package_bytes']
    fig = ('![](figures/deployment.png){width="157mm"}\n\n'
           '**Figure 1.** Proposed placement for indoor room-scale segmentation. Historical training and support '
           'registration occur in the authorized preparation environment. The site gateway receives an initial '
           'installation and, while the student remains compatible, a separate decision update. Dashed arrows show '
           'the proposed site path, which was not tested in a building. The laboratory replay checked the local query dependency.\n\n')
    methods = methods.replace('## 3 Methods', '## 3. Method and Placement')
    methods = re.sub(r'^(### [\d.]+) (\S)', r'\1. \2', methods, flags=re.M)
    methods = methods.replace('### 4.1. Accuracy protocol', '## 4. Evaluation Protocol\n\n### 4.1. Accuracy protocol')
    methods = methods.replace('Teachers, training anchors, and the support bank are not needed for room-level queries.', 'The query execution uses no teacher predictions, training anchor arrays or support features. Our audit loader also retains a registration list for the identity check; that list is distinct from the labeled support point bank.')
    methods = methods.replace('## 4. Evaluation Protocol', fig + '## 4. Evaluation Protocol')
    methods = methods.replace('weighted CE on the merged valid labels', 'weighted cross-entropy on the merged valid labels')
    replacements = {
        'METHODS': methods,
        'REPLAY_ABSTRACT': 'In an isolated replay of one held-out room, all 145,650 predicted labels matched the associated frozen reference.',
        'REPLAY_METHOD': (
            'We ran its 11 fragments on the restored A800 under a separate process network namespace with no external interface or IPv4 route. '
            'The loader used the original hash-verified checkpoint, a minimal configuration derived from the frozen recipe, '
            'the serialized readout and the registered scene-list metadata for identity checks. The geometry reader supplies '
            'coordinates, colors and normals only. A Python file-access audit bars the known label and training-bank paths; '
            'no teacher process or refitting is started. We compare the original probability branch from the same forward pass '
            'and the final SGCA branch with their respective sealed labels and probability digests. This is a dependency and '
            'prediction replay, not an additional independent resource round.'),
        'COLD_STUDENT_SENTENCE': (
            f'The model-only export contains {r["parameters_in_student"]:,} parameters and takes {r["exported_student_only_bytes"]:,} bytes with its buffers and serialization metadata. '
            f'Together with a {r["inference_recipe_bytes"]:,}-byte recipe, {r["registration_list_bytes"]:,} bytes of registration metadata and the readout, '
            f'the staged cold-start assets total {cold:,} bytes before framing. This excludes the preinstalled executable runtime. '
            'The export omits the rest of the training checkpoint; the compatibility replay itself uses the original checkpoint.'),
        'REPLAY_RESULTS': (
            '### 5.4. Prediction parity without a remote query path\n\n'
            'The isolated replay processes the middle scene with the frozen student and the newly serialized decision package. '
            'Both the source branch and SGCA reproduce 145,650 of 145,650 point labels; a SHA-256 digest over each '
            'full float32 probability array also matches the corresponding reference. The branches are compared with their own '
            'outputs, not with one another or the human labels. Runtime opens recorded for geometry and trial identity consist '
            'of the three input arrays, registration list and readout. The kernel network namespace has only loopback and an '
            'unrouted tunnel placeholder, so the application run did not depend on a remote teacher, support cache or network '
            'inference service. The original data disk and installed libraries are local prerequisites. '
            f'This single replay took {r["single_replay_online_s"]:.2f} s after initialization; differences from Table 4 include its start '
            'conditions and verification setup. It is not averaged with the historical rounds.'),
        'REPLAY_BOUNDARY': 'The isolated replay establishes this query dependency for one configuration and room, not empirical network behavior or security of a production building.'
    }
    for key, value in replacements.items():
        label = '{{' + key + '}}'
        assert body.count(label) == 1, key
        body = body.replace(label, value)
    assert '{{' not in body
    body = body.replace('HOP3D (published)', 'HOP3D (reported)').replace('the published HOP3D result', 'the publicly reported HOP3D result')
    body = body.replace('2.75–2.80 GiB', '2.76–2.80 GiB')
    body = body.replace('and isolated replay measurements (where available)', 'and the isolated replay')
    body = body.replace('model where the data are collected.', 'model where the data are collected.')
    before = 'The separate optional neighborhood reconstruction in SGCA is evaluated only where an inverse map from presampling duplicates predictions on ScanNet++ [[SGCA]]. That result uses a different, single-seed evaluation; it is not added to the table or timed in the ScanNet200 resource experiment.'
    after = ('The existing SGCA diagnostics also inform the deployment choice [[SGCA]]. For HOP3D in the five-shot settings, '
             'class–scene weighting reduces the support out-of-fold negative log-likelihood, compared with uniform weighting, '
             'from 0.908 to 0.862 on ScanNet200 and 1.011 to 0.932 on ScanNet++. This is a support confidence diagnostic, not a '
             'query HM ablation. On the dual-teacher ScanNet200 five-shot student, mean HM is 46.705 with the raw features and '
             '46.778 with support-centered normalization; the latter is higher in only two registrations. Doubled-width random '
             'projection gives 46.703 with a linear readout or 46.680 with a rectifier. We keep the original raw classifier '
             'rather than expand its state. The separate neighborhood reconstruction addresses duplicate mapped predictions '
             'only on ScanNet++. Under its single-seed protocol the prior gains are 0.221 and 0.206 HM points at one and five shots. '
             'They are not added to Table 1 or timed in the present ScanNet200 experiment.')
    assert before in body
    body = body.replace(before, after)
    pool = json.loads((tool / 'references.json').read_bytes())
    order = {}
    def assign(m):
        key = m[1]
        if key not in pool:
            raise ValueError(f'Unknown reference {key}')
        n = order.setdefault(key, len(order) + 1)
        return f'[{n}]'
    body = re.sub(r'\[\[([A-Z0-9]+)\]\]', assign, body)
    assert '[[' not in body
    recent = sum(bool(pool[k]['year'] and pool[k]['year'] >= 2024) for k in order)
    assert recent * 2 >= len(order)
    bibliography = '\n\n'.join(f'[{i}] {pool[k]["text"]}' for k, i in order.items())
    final = body.rstrip() + '\n\n## References\n\n' + bibliography + '\n'
    fresh(root / 'HCIS_PDCAT_IoT_Manuscript_v2.md', final)
    ret = {'reference_count': len(order), 'archive_works_2024_to_2026': recent, 'reference_order': list(order),
           'figure_count': final.count('**Figure 1.**'), 'table_count': len(re.findall(r'\*\*Table [0-9]+\.', final)),
           'manuscript_utf8_sha256': hashlib.sha256(final.encode()).hexdigest(), 'cold_assets_bytes': cold}
    fresh(root / 'review/manuscript_v2_data_checks.json', json.dumps(ret, indent=2) + '\n')
    print(json.dumps(ret, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
