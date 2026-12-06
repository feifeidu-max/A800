"""Small CPU checks of the head-only training contract, not target-domain results."""
import copy
import unittest

import torch
from torch import nn

from novel_head import CrossDomainHead
from head_train import (TrainingBoundaryError, protection_mask, tensor_state_hash,
                        train_on_entries, validate_entries, forward_base_mass_loss)


def fixture():
    # Isolate all synthetic initialization to CPU RNG only.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(121)
        proto = torch.randn(12, 256)
        classifier = nn.Sequential(nn.Linear(256, 256, bias=False), nn.ReLU(),
            nn.Linear(256, 256, bias=False), nn.ReLU(), nn.Linear(256, 1, bias=False))
        features = torch.randn(12, 256)
    head = CrossDomainHead(proto, classifier, seed=17)
    entry = dict(entry_id='train_grid1mm_chunk6x6_stride3x3/aaaaaaaaaa_0',
                 features=features, support_target=torch.tensor([12]*6+[-1]*6),
                 point_id=torch.arange(12), authorized_class_id=12,
                 protocol_sha256='p', source_checkpoint_sha256='s',
                 parent_scene='aaaaaaaaaa', split='train')
    registration = dict(protocol_sha256='p', shot=1, trial=1, entries=[
        dict(relative_path=entry['entry_id'], internal_class_id=12,
             parent_scene='aaaaaaaaaa', shot=1, trial=1)])
    return head, [entry], registration


def run(head, entries, registration, **options):
    return train_on_entries(head, entries, protocol_sha256='p', source_sha256='s',
        registration=registration, seed=31, steps_per_entry=2, positive_points=4,
        unlabelled_points=4, require_all_novel=False, **options)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_synthetic_training_changes_novel_only(self):
        head, entries, registration = fixture()
        before_base = tensor_state_hash(head, ('base_proto','classifier'))
        before_novel = tensor_state_hash(head, ('novel_proto','classifier_n'))
        result = run(head, entries, registration)
        self.assertEqual(before_base, tensor_state_hash(head, ('base_proto','classifier')))
        self.assertNotEqual(before_novel, tensor_state_hash(head, ('novel_proto','classifier_n')))
        self.assertTrue(result['cache_unchanged'])
        self.assertEqual(list(result['exposure'].values()), [2])
        self.assertEqual(len(result['records']), 2)

    def test_zero_anchor_is_exact_same_training_and_sampling(self):
        head, entries, registration = fixture()
        a = copy.deepcopy(head)
        b = copy.deepcopy(head)
        first = run(a, entries, registration)
        second = run(b, entries, registration, anchor_weight=0.0)
        self.assertEqual(first['final_head_sha256'], second['final_head_sha256'])
        self.assertEqual(first['records'], second['records'])
        c = copy.deepcopy(head)
        protected = run(c, entries, registration, anchor_weight=0.1)
        self.assertEqual(first['initial_head_sha256'], protected['initial_head_sha256'])
        self.assertEqual([r['sample_sha256'] for r in first['records']],
                         [r['sample_sha256'] for r in protected['records']])

    def test_base_labels_and_extra_audit_fields_rejected(self):
        head, entries, registration = fixture()
        entries[0]['support_target'][0] = 5
        with self.assertRaises(TrainingBoundaryError):
            run(head, entries, registration)
        head, entries, registration = fixture()
        entries[0]['gt'] = torch.zeros(12)
        with self.assertRaises(TrainingBoundaryError):
            run(head, entries, registration)

    def test_unregistered_cache_and_val_rejected(self):
        head, entries, registration = fixture()
        entries[0]['parent_scene'] = 'other'
        with self.assertRaises(TrainingBoundaryError):
            run(head, entries, registration)
        head, entries, registration = fixture()
        entries[0]['split'] = 'val'
        with self.assertRaises(TrainingBoundaryError):
            run(head, entries, registration)

    def test_missing_novel_classes_cannot_be_real_run(self):
        _, entries, registration = fixture()
        with self.assertRaises(TrainingBoundaryError):
            validate_entries(entries, 'p', 's', registration)

    def test_source_private_and_novel_support_never_protected(self):
        source = torch.zeros(4, 12)
        source[0, 5] = 12
        source[1, 0] = 12
        source[2, 7] = 12
        labels = torch.tensor([-1, -1, 12, -1])
        self.assertEqual(protection_mask(source, labels).tolist(), [True, False, False, False])

    def test_full_joint_anchor_has_novel_gradient(self):
        logits = torch.zeros(3, 30, requires_grad=True)
        source = torch.zeros(3, 12)
        mask = torch.tensor([True, False, False])
        loss = forward_base_mass_loss(logits, source, mask)
        loss.backward()
        self.assertTrue(torch.all(logits.grad[0, 12:] > 0))
        self.assertTrue(torch.all(logits.grad[1:] == 0))

    def test_empty_anchor_is_differentiable_zero(self):
        logits = torch.randn(2, 30, requires_grad=True)
        loss = forward_base_mass_loss(logits, torch.randn(2, 12), torch.zeros(2,dtype=torch.bool))
        loss.backward()
        self.assertEqual(float(loss.detach()), 0.0)
        self.assertTrue(torch.all(logits.grad == 0))


if __name__ == '__main__':
    unittest.main(verbosity=2)
