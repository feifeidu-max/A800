"""Verify and join the in-scope HCIS transport and disconnected replay evidence."""
import argparse
import hashlib
import json
from pathlib import Path


SEALED = {
    'storage_and_query.json': '9b3e074ff91ee23e1bd1857629ffd9620068ad9dd17c6f69995f485fd7cb17de',
    'replay.json': '405d44f843ff5ba37a19c6839279ef215b1db71989851e88e5c4a78054010517',
    'archive_roundtrip.json': '74a52c4c23c27aa165b591f54170317e4f4fddd87f0f55a211f3b309ab96c9bd',
    'query_bundle_01/readout.npz': '5f47cc5134a332266529fa311ce70637168fd22ac6ff964b41ffcbd7300798e5',
    'query_bundle_01/config_inference.py': 'b13a3f4b4580af8d296c9a282b87ae241f605939ff7ee5bcb4e0382a6ace2b06',
}


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archived', type=Path, required=True)
    cli.add_argument('--cpu-probe', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    a = cli.parse_args()
    assets, data = {}, {}
    for name, expected in SEALED.items():
        b = (a.archived / name).read_bytes()
        require(hashlib.sha256(b).hexdigest() == expected, f'archived bytes changed: {name}')
        assets[name] = {'bytes': len(b), 'sha256': expected}
        if name.endswith('.json'):
            data[name] = json.loads(b)
    replay = data['replay.json']
    require(replay['net_namespace_changed'] and replay['ipv4_route_entries'] == 0 and
            set(replay['network_interfaces']) <= {'lo', 'tunl0'} and
            all(row['exact_probability_digest'] and row['different_labels'] == 0 and row['points'] == replay['points']
                for row in replay['comparisons'].values()), 'historical offline replay evidence does not match')
    c = a.cpu_probe.read_bytes()
    cpu = json.loads(c)
    require(cpu['input']['kind'] == 'real_authorized_support_only' and cpu['input']['registration'] == 1 and
            cpu['E2']['status'] == 'completed' and cpu['protocol']['query_data_accessed'] is False,
            'expected the audited room-site communication prototype')
    wire = cpu['E2']['wire']
    cold = {k: replay[k] for k in ('exported_student_only_bytes', 'inference_recipe_bytes',
                                   'incremental_decision_package_bytes', 'registration_list_bytes')}
    require(cold['incremental_decision_package_bytes'] == assets['query_bundle_01/readout.npz']['bytes'] and
            cold['inference_recipe_bytes'] == assets['query_bundle_01/config_inference.py']['bytes'],
            'cold start manifest and reloaded assets differ')
    archive = data['archive_roundtrip.json']
    sets = data['storage_and_query.json']
    rows = sets['query_examples']
    result = {'schema': 'hcis_fedfold_e7_payload_and_offline_v1', 'status': 'verified_existing_measurements',
              'scope': 'ScanNet200 5-shot register 1; application payload, not network throughput',
              'cold_start_assets': cold, 'cold_start_with_registration_bytes': sum(cold.values()),
              'decision_hot_update_bytes': cold['incremental_decision_package_bytes'],
              'centralized_query_examples': rows,
              'three_queries_geometry_ustar_bytes': sum(r['geometry_ustar_bytes'] for r in rows),
              'three_queries_label_return_bytes': sum(r['example_dense_uint8_labels_bytes'] for r in rows),
              'offline_replay': {'scene': replay['scene'], 'points': replay['points'], 'changes': 0,
                                 'scope': 'frozen SGCA replay with no route, no claim about a live deployment'},
              'training_side_storage': sets['storage'], 'training_anchor_archive_roundtrip': archive,
              'federation_room_site_bytes': {'single_round_stats_uplink': wire['single_round_per_class']['uplink']['bytes'],
                                            'two_round_shared_broadcast': wire['compact_two_round']['total_bytes_logical_shared_broadcast'],
                                            'two_round_unicast_broadcast': wire['compact_two_round']['total_bytes_if_broadcast_unicast_to_each_site'],
                                            'feature_array_comparator': cpu['E2']['feature_array_bytes_for_context'],
                                            'excludes_transport_headers_and_readout_downlink': True},
              'inputs': assets, 'cpu_probe_sha256': hashlib.sha256(c).hexdigest(),
              'int8': False, 'cross_sensor': False}
    with a.out.open('x', encoding='utf-8', newline='\n') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print('E7 exact byte ledger and sealed offline replay verified')


if __name__ == '__main__':
    main()
