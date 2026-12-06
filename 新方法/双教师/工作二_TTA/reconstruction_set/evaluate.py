"""N17 sealed support evaluation: class-within-room accuracy, never scene IoU/HM."""
import numpy as np

BRANCHES = ('source', 'class_mean', 'shared', 'pooled', 'raw_FRN', 'room_mean',
            'room_average', 'room_best', 'shuffled_room', 'room_worst',
            'N16_unconstrained_seed42', 'N16_unconstrained_seed43')
MAIN = 9
CONTROLS = tuple(range(1, 9)) + (10, 11)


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
    """Evaluate all 12 frozen branches, with room_worst fixed at index 9."""
    y, room, pred = np.asarray(labels), np.asarray(rooms), np.asarray(predictions)
    need(y.ndim == 1 and len(y) and y.dtype.kind in 'iu', 'evaluation labels schema')
    need(room.shape == y.shape and room.dtype.kind in 'US', 'evaluation room schema')
    need(pred.shape == (12, len(y)) and pred.dtype.kind in 'iu', 'all 12 evaluation branches required')
    need(np.all((y >= 0) & (y < 57)) and np.all((pred >= 0) & (pred < 57)), 'evaluation class range')
    results = [metrics(y, room, p) for p in pred]
    best = min(CONTROLS, key=lambda index: (-results[index]['H_A'], index))
    main, source, control = results[MAIN], results[0], results[best]
    against_source = comparison(y, pred[MAIN], pred[0])
    against_control = comparison(y, pred[MAIN], pred[best])
    deltas = dict(B_A_vs_source_pp=main['B_A'] - source['B_A'],
                  N_A_vs_source_pp=main['N_A'] - source['N_A'],
                  H_A_vs_source_pp=main['H_A'] - source['H_A'],
                  H_A_vs_best_control_pp=main['H_A'] - control['H_A'])
    gates = dict(base_safe=deltas['B_A_vs_source_pp'] >= -.3,
                 novel_gain=deltas['N_A_vs_source_pp'] >= .3,
                 harmonic_gain=deltas['H_A_vs_source_pp'] >= .3,
                 versus_best_control=deltas['H_A_vs_best_control_pp'] >= .3,
                 net_source=against_source['net_corrected'] > 0,
                 net_control=against_control['net_corrected'] > 0,
                 differs_from_source=against_source['prediction_difference_count'] > 0,
                 differs_from_best=against_control['prediction_difference_count'] > 0)
    passed = all(gates.values())
    return dict(results=dict(zip(BRANCHES, results)), branches=list(BRANCHES),
                main_branch=BRANCHES[MAIN], main_index=MAIN,
                control_indices=list(CONTROLS), best_control=BRANCHES[best], best_control_index=best,
                versus_source=against_source, versus_best=against_control, deltas=deltas,
                gates=gates, support_probe_passed=passed,
                decision='support_probe_pass' if passed else 'stop',
                metric_scope='class-within-room balanced support accuracy on source-seen support',
                deterministic_method=True, formal_source_seeds_verified=False, formal_eligible=False,
                method_success=False, automatic_next_stage=False, unlock_locked_validation=False,
                frozen_CE_controls_same_compute=False)
