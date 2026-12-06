"""N16 sealed-support metrics; room-balanced accuracy is not scene IoU/HM."""
import numpy as np

BRANCHES = ('source', 'unconstrained', 'random_null', 'base_KL', 'base_null')
SEEDS = (42, 43)


def need(ok, message):
    if not bool(ok):
        raise ValueError(message)


def metrics(labels, rooms, prediction):
    accuracy = []
    for cls in range(57):
        selected = labels == cls
        need(np.any(selected), 'evaluation missing class ' + str(cls))
        class_rooms = np.unique(rooms[selected])
        accuracy.append(float(np.mean([
            np.mean(prediction[selected & (rooms == room)] == cls)
            for room in class_rooms
        ])))
    base, novel = 100 * np.mean(accuracy[:12]), 100 * np.mean(accuracy[12:])
    harmonic = 2 * base * novel / (base + novel) if base + novel else 0.
    return dict(B_A=float(base), N_A=float(novel), H_A=float(harmonic),
                class_room_accuracy=accuracy)


def comparison(labels, main, reference):
    corrected = int(np.count_nonzero((main == labels) & (reference != labels)))
    damaged = int(np.count_nonzero((main != labels) & (reference == labels)))
    return dict(corrected=corrected, damaged=damaged, net_corrected=corrected - damaged)


def evaluate(labels, rooms, predictions):
    y, room, pred = np.asarray(labels), np.asarray(rooms), np.asarray(predictions)
    need(y.ndim == 1 and y.dtype.kind in 'iu' and len(y), 'evaluation labels schema')
    need(room.shape == y.shape and pred.shape == (2, 5, len(y)), 'evaluation axes')
    need(pred.dtype.kind in 'iu' and np.all((pred >= 0) & (pred < 57)), 'prediction class range')
    need(np.all((y >= 0) & (y < 57)), 'evaluation label range')
    need(np.array_equal(pred[0, 0], pred[1, 0]), 'shared source predictions changed across residual seeds')
    seeds = {}
    for seed, arms in zip(SEEDS, pred):
        results = [metrics(y, room, p) for p in arms]
        best = min(range(1, 4), key=lambda index: (-results[index]['H_A'], index))
        main, source, control = results[4], results[0], results[best]
        against_source = comparison(y, arms[4], arms[0])
        against_control = comparison(y, arms[4], arms[best])
        gates = dict(
            base_safe=main['B_A'] - source['B_A'] >= -.3,
            novel_gain=main['N_A'] - source['N_A'] >= .3,
            harmonic_gain=main['H_A'] - source['H_A'] >= .3,
            versus_best_control=main['H_A'] - control['H_A'] >= .3,
            net_source=against_source['net_corrected'] > 0,
            net_control=against_control['net_corrected'] > 0,
            differs_from_best=bool(np.any(arms[4] != arms[best])),
        )
        seeds[str(seed)] = dict(results=dict(zip(BRANCHES, results)), best_control=BRANCHES[best],
                                versus_source=against_source, versus_best=against_control,
                                gates=gates, passed=all(gates.values()))
    passed = all(record['passed'] for record in seeds.values())
    return dict(seeds=seeds, all_residual_seeds_passed=passed,
                decision='support_probe_pass' if passed else 'stop',
                formal_source_seeds_verified=False, formal_eligible=False, method_success=False,
                metric_scope='class-within-room balanced support accuracy on source-seen support',
                automatic_next_stage=False)
