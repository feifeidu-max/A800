"""N18 frozen support gates, evaluated independently for training seeds 42 and 43."""
import numpy as np

BRANCHES = ('source', 'relation_main', 'label_blind', 'relation_shuffle', 'pair_only',
            'N16_CE42', 'N16_CE43')
SEEDS = (42, 43)
MAIN, CONTROLS = 1, (2, 3, 4, 5, 6)


def need(ok, message):
    if not bool(ok):
        raise ValueError(message)


def metrics(labels, rooms, prediction):
    y, room, pred = np.asarray(labels), np.asarray(rooms), np.asarray(prediction)
    need(y.ndim == 1 and len(y) and y.dtype.kind in 'iu', 'evaluation label schema')
    need(room.shape == pred.shape == y.shape and room.dtype.kind in 'US', 'metric axes')
    need(pred.dtype.kind in 'iu' and np.all((pred >= 0) & (pred < 57)), 'prediction class range')
    need(np.all((y >= 0) & (y < 57)), 'evaluation label range')
    accuracy, counts = [], []
    for cls in range(57):
        selected = y == cls
        need(np.any(selected), 'evaluation missing class ' + str(cls))
        names = np.unique(room[selected])
        accuracy.append(float(np.mean([np.mean(pred[selected & (room == name)] == cls)
                                       for name in names])))
        counts.append(int(len(names)))
    base, novel = 100. * np.mean(accuracy[:12]), 100. * np.mean(accuracy[12:])
    harmonic = 2. * base * novel / (base + novel) if base + novel else 0.
    return dict(B_A=float(base), N_A=float(novel), H_A=float(harmonic),
                class_room_accuracy=accuracy, class_room_count=counts)


def comparison(labels, main, reference):
    correct_main, correct_reference = main == labels, reference == labels
    corrected = int(np.count_nonzero(correct_main & ~correct_reference))
    damaged = int(np.count_nonzero(~correct_main & correct_reference))
    return dict(corrected=corrected, damaged=damaged, net_corrected=corrected - damaged,
                prediction_difference_count=int(np.count_nonzero(main != reference)))


def evaluate(labels, rooms, predictions):
    """Require every seed to beat its own strongest of all five frozen controls."""
    y, room, pred = np.asarray(labels), np.asarray(rooms), np.asarray(predictions)
    need(y.ndim == 1 and len(y) and y.dtype.kind in 'iu', 'evaluation labels schema')
    need(room.shape == y.shape and room.dtype.kind in 'US', 'evaluation room schema')
    need(pred.shape == (2, 7, len(y)) and pred.dtype.kind in 'iu', 'all two-seed seven-branch predictions required')
    need(np.all((y >= 0) & (y < 57)) and np.all((pred >= 0) & (pred < 57)), 'evaluation class range')
    for index in (0, 5, 6):
        need(np.array_equal(pred[0, index], pred[1, index]), 'frozen source/control changed across training seeds')
    records = {}
    for seed, arms in zip(SEEDS, pred):
        results = [metrics(y, room, value) for value in arms]
        best = min(CONTROLS, key=lambda index: (-results[index]['H_A'], index))
        main, source, control = results[MAIN], results[0], results[best]
        versus_source, versus_best = comparison(y, arms[MAIN], arms[0]), comparison(y, arms[MAIN], arms[best])
        deltas = dict(B_A_vs_source_pp=main['B_A'] - source['B_A'],
                      N_A_vs_source_pp=main['N_A'] - source['N_A'],
                      H_A_vs_source_pp=main['H_A'] - source['H_A'],
                      H_A_vs_best_control_pp=main['H_A'] - control['H_A'])
        gates = dict(base_safe=deltas['B_A_vs_source_pp'] >= -.3,
                     novel_gain=deltas['N_A_vs_source_pp'] >= .3,
                     harmonic_gain=deltas['H_A_vs_source_pp'] >= .3,
                     versus_best_control=deltas['H_A_vs_best_control_pp'] >= .3,
                     net_source=versus_source['net_corrected'] > 0,
                     net_control=versus_best['net_corrected'] > 0,
                     differs_from_source=versus_source['prediction_difference_count'] > 0,
                     differs_from_best=versus_best['prediction_difference_count'] > 0)
        records[str(seed)] = dict(results=dict(zip(BRANCHES, results)), best_control=BRANCHES[best],
                                  best_control_index=best, versus_source=versus_source, versus_best=versus_best,
                                  deltas=deltas, gates=gates, passed=all(gates.values()))
    passed = all(value['passed'] for value in records.values())
    return dict(seeds=records, branches=list(BRANCHES), training_seeds=list(SEEDS), main_index=MAIN,
                main_branch=BRANCHES[MAIN], control_indices=list(CONTROLS), all_training_seeds_passed=passed,
                decision='support_probe_pass' if passed else 'stop', formal_eligible=False, method_success=False,
                automatic_next_stage=False, unlock_locked_validation=False, formal_source_seeds_verified=False,
                frozen_CE_controls_same_compute=False,
                metric_scope='class-within-room balanced support accuracy on source-seen support')
