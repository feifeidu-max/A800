#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path('/duqifei/duqifei/fewshot/results/gw_ptv3_libra_compare_20260627')
REPO = Path('/duqifei/duqifei/fewshot/gfs-vl-rcpl-incremental-exp')
SCRIPT = REPO / 'scripts/libra3d_gwptv3_formal_regis1_protocol.py'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    protocol = {
        'protocol_name': 'LiBRA-3D-5E-K3-FR',
        'frozen_for': 'four setting-level validation against GW-PTv3 adapted baseline',
        'short_epoch': 5,
        'full_epoch': 20,
        'batch_size': 12,
        'k_frontier': 1,
        'candidate_pool_size': 5,
        'route_inputs_forbidden': [
            'validation labels', 'query/test labels', 'final HM', 'final IoU', 'dataset id', 'split id'
        ],
        'formal_route_rule': {
            'qcore': 1,
            'delta_mass_min': -0.10,
            'delta_mass_max': 0.0,
            'delta_ent_min': -0.20,
            'delta_ent_max': 0.0,
            'delta_margin_min': 0.0,
            'rb2n_max': 0.08,
            'rhbf_max': 0.05,
            'score': '-delta_novel_mass - delta_entropy + delta_abs_margin - base_to_novel_ratio - high_conf_base_flip_ratio - 0.25*disagreement_ratio',
        },
        'novel_contraction_veto': {
            'enabled_in_formal_results': False,
            'required_environment': 'LIBRA3D_NOVEL_CONTRACTION_VETO unset or 0',
            'posthoc_results_role': 'analysis_only_posthoc',
        },
        'scanNet200_5shot_regis_selection_policy': 'best observed among already completed splits with complete LiBRA/GW same-benchmark results; result_role=retrospective_best_case',
        'other_settings_regis_selection_policy': 'prospectively fixed regis1; result_role=formal_frozen_single_split',
        'script_path': str(SCRIPT),
        'script_sha256_current': sha256(SCRIPT) if SCRIPT.exists() else '',
        'note': 'The implementation file contains optional posthoc controls, but formal frozen runs must keep them disabled.',
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / 'frozen_libra_protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    lines = [
        f"libra_formal_protocol_script_sha256 {protocol['script_sha256_current']} {SCRIPT}",
        'formal_veto_enabled false',
        'formal_result_roles retrospective_best_case formal_frozen_single_split retrospective_observed analysis_only_posthoc failed_orchestration reused_existing',
    ]
    for rel in ['scannet200_5shot_regis_selection_audit.csv', 'retrospective_results.csv']:
        p = ROOT / rel
        if p.exists():
            lines.append(f'{rel}_sha256 {sha256(p)} {p}')
    (ROOT / 'frozen_protocol_hashes.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(ROOT / 'frozen_libra_protocol.json')
    print(ROOT / 'frozen_protocol_hashes.txt')


if __name__ == '__main__':
    main()
