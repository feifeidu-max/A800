import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from decimal import Decimal


def load_json(path):
    return json.loads(path.read_bytes())


def write_new(path, text):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)


def numeric_rows(text):
    rows = []
    for line in text.splitlines():
        if not line.startswith('|'):
            continue
        cells = line.strip('|').split('|')
        if not re.fullmatch(r'[\d,.]+', cells[1].strip().strip('*')):
            continue
        values = [c.strip().replace('**', '') for c in cells[1:]]
        rows.append(tuple(v for v in values if re.fullmatch(r'[\d,.]+', v)))
    return sorted(rows)


def main(root, name, body_file):
    root = root.resolve()
    tools = root / 'tools'
    evidence = root / 'evidence'
    prior = root / 'HCIS_PDCAT_IoT_Manuscript_v2.md'
    old = prior.read_bytes()
    assert hashlib.sha256(old).hexdigest() == '01d5094f0730a7eafd10b5defdab82448b3b9e4b591605f0a29cad7b2f553a59'
    replay = load_json(evidence / 'replay.json')
    s = load_json(evidence / 'storage_and_query.json')
    r = load_json(evidence / 'archive_roundtrip.json')
    m = load_json(evidence / 'query_bundle_01/manifest.json')
    body = body_file.read_text(encoding='utf-8')
    abstract = body.split('## Abstract\n\n', 1)[1].split('\n\n**Keywords:', 1)[0]
    assert 120 <= len(abstract.split()) <= 210
    assert '4.794' not in abstract and '123,076' in abstract
    assert '145,650' in abstract and '12.68 MB' in abstract
    assert '4.794' in body and '4.847' in body
    assert '14,592' in body and '6.84 s' in body and '9.28 s' in body
    assert not re.search(r'\b(?:unfortunately|regrettably|merely|only|still lags)\b', body, re.I)
    assert not re.search(r'^#+ .*\?$', body, re.M)
    # Verify every numeric table cell, including the storage scope column.
    assert numeric_rows(old.decode('utf-8')) == numeric_rows(body)
    assert replay['points'] == 145650 and replay['fragments'] == 11
    assert replay['ipv4_route_entries'] == 0 and replay['net_namespace_changed']
    assert all(x['different_labels'] == 0 and x['exact_probability_digest'] for x in replay['comparisons'].values())
    assert r['uncompressed_tar_bytes'] == 874588160 and r['compressed_tar_bytes'] == 12683859
    assert r['members_verified'] == 1202
    assert s['storage']['train_scenes'] == 1201 and s['storage']['points'] == 174350109
    assert s['storage']['student_npy_total_bytes'] == 4707914127
    assert s['storage']['anchor_npz_total_bytes'] == 873475181
    assert sum(x['geometry_ustar_bytes'] for x in s['query_examples']) == 11868160
    assert sum(x['example_dense_uint8_labels_bytes'] for x in s['query_examples']) == 438575
    assert m['readout_bytes'] == replay['incremental_decision_package_bytes'] == 123076
    cold = sum(replay[k] for k in ('exported_student_only_bytes', 'inference_recipe_bytes',
                                  'registration_list_bytes', 'incremental_decision_package_bytes'))
    assert cold == 241961697
    ratio = Decimal(replay['incremental_decision_package_bytes']) / Decimal(cold) * 100
    assert f'{ratio:.3f}%' in body and f'{cold:,}' in body
    assert replay['deployed_coefficient_count'] == 14592 and replay['parameters_in_student'] == 60412928
    file_sha = hashlib.sha256((root / 'figures/deployment_v3.png').read_bytes()).hexdigest()

    refs = load_json(tools / 'references.json')
    order = {}

    def number(match):
        key = match[1]
        if key not in refs:
            raise KeyError(key)
        return f'[{order.setdefault(key, len(order) + 1)}]'

    body_final = re.sub(r'\[\[([A-Z0-9]+)\]\]', number, body)
    assert '[[' not in body_final and len(order) == len(refs) == 27
    recent = sum(bool(refs[k]['year'] and refs[k]['year'] >= 2024) for k in order)
    assert recent == 17
    final = body_final.rstrip() + '\n\n## References\n\n'
    final += '\n\n'.join(f'[{n}] {refs[k]["text"]}' for k, n in order.items()) + '\n'
    md = root / (name + '.md')
    raw = root / 'review' / (name + '_raw.docx')
    docx = root / (name + '.docx')
    assert not any(p.exists() for p in (md, raw, docx))
    write_new(md, final)
    write_new(root / 'review' / (name + '_checks.json'), json.dumps({
        'table_numeric_rows_match_v2': True, 'abstract_words': len(abstract.split()),
        'reference_count': len(order), 'recent_published_references': recent,
        'reference_order': list(order), 'decision_update_percent_of_staged_install': float(ratio),
        'replay_label_count_per_branch': replay['points'], 'figure_sha256': file_sha,
        'manuscript_sha256': hashlib.sha256(final.encode('utf-8')).hexdigest()}, indent=2) + '\n')
    subprocess.run([shutil.which('pandoc') or 'pandoc', '--from=markdown', '--to=docx',
                    '--resource-path=.', '--metadata=lang:en-US', md.name, '-o', str(raw)],
                   check=True, cwd=root)
    spec = importlib.util.spec_from_file_location('hcis_format', tools / 'format_docx.py')
    formatter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(formatter)
    formatter.format_doc(raw, docx, table_layout=(
        (.36, .22, .42), (.25, .19, .29, .27),
        (.41, .1475, .1475, .1475, .1475), (.37, .1575, .1575, .1575, .1575)))
    print(f'{name}: {len(order)} references ({recent} recent), {len(abstract.split())} abstract words')


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
