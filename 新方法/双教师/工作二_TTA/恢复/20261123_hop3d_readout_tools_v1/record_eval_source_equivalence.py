"""Record exact, newline-normalized differences for evaluation-source provenance."""
import ast
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
BUNDLE = HERE / '20261118_server_recovery_package_a2/payload/raw_four_settings/bundle_v1'
OFFICIAL = Path('C:/Ai/a800/fewshot/HOP3D_official_20260626')
pairs = {
    'model_default': (BUNDLE / '实验记录/20261109_scannetpp_raw/source_readonly_attempt1/model_default.py',
                      OFFICIAL / 'pointcept/models/default.py'),
    'test_transform': (BUNDLE / '实验记录/20261109_scannetpp_raw/source_inverse_readonly_attempt1/transform.py',
                       OFFICIAL / 'pointcept/datasets/transform.py')}
r = {'schema_version': 1, 'runtime_source_is_recovery_repo': True,
     'reference_is_hop3d_official_local_snapshot': True, 'files': {}}
for key, (actual, ref) in pairs.items():
    a, b = actual.read_text(encoding='utf-8'), ref.read_text(encoding='utf-8')
    diff = '\n'.join(difflib.unified_diff(a.splitlines(), b.splitlines(),
                                       fromfile=str(actual), tofile=str(ref), lineterm=''))
    row = {'actual_path': str(actual), 'reference_path': str(ref),
           'actual_sha256': hashlib.sha256(actual.read_bytes()).hexdigest(),
           'reference_sha256': hashlib.sha256(ref.read_bytes()).hexdigest(),
           'normalized_diff': diff}
    if key == 'model_default':
        names = ('RegisTrainSegmentor',)
        parsed_a, parsed_b = ast.parse(a), ast.parse(b)
        row['class_ast_equal'] = {}
        for name in names:
            ca = next(n for n in parsed_a.body if isinstance(n, ast.ClassDef) and n.name == name)
            cb = next(n for n in parsed_b.body if isinstance(n, ast.ClassDef) and n.name == name)
            equal = ast.dump(ca, include_attributes=False) == ast.dump(cb, include_attributes=False)
            row['class_ast_equal'][name] = equal
            if not equal:
                raise ValueError('model implementation differs')
    r['files'][key] = row
out = HERE / '20261123_hop3d_source_equivalence_v1.json'
with out.open('x', encoding='utf-8') as stream:
    json.dump(r, stream, ensure_ascii=False, indent=2)
print('model class AST equal:', r['files']['model_default']['class_ast_equal'])
print('source difference evidence:', str(out))
print(r['files']['model_default']['normalized_diff'])
print(r['files']['test_transform']['normalized_diff'])
