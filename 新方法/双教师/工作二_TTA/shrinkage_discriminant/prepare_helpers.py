#!/usr/bin/env python3
"""Create fresh local deployment helpers from reviewed bounded implementations."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'feature_preprocess'
ROOT_OLD = 'work2_feature_preprocess_20261108'
ROOT_NEW = 'work2_shrinkage_discriminant_20261109'
for name in ('deploy_files.py', 'bind_stage.py', 'fetch_stage.py', 'collect_result.py'):
    source = (OLD / name).read_text(encoding='utf-8')
    source = source.replace(ROOT_OLD, ROOT_NEW)
    if name == 'collect_result.py':
        source = source.replace("for v in ('raw', 'l2', 'cl2')", "for v in ('raw', 'shrinkage', 'isotropic')")
        source = source.replace("('alpha', 'lambda_rel', 'temperature', 'baseline_nll', 'selected_nll', 'improvement')", "('alpha', 'lambda_rel', 'rho', 'temperature', 'baseline_nll', 'selected_nll', 'improvement') if k in value['variants'][v]")
    if name == 'fetch_stage.py':
        source = source.replace('250_000_000', '500000000').replace('100_000_000', '200_000_000').replace('50_000_000', '100_000_000').replace('500000000', '500_000_000')
    with (HERE / name).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(source)
print('created four fresh helpers; no remote action or task launch')
