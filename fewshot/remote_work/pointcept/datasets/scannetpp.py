"""
ScanNet++ dataset Efficient Generalized Few-Shot Dataset

Author: Zhaochong An (anzhaochong@outlook.com)
Please cite our work if the code is helpful to you.
"""

import os
import json
import numpy as np
import glob

from pointcept.utils.cache import shared_dict

from .builder import DATASETS
from .defaults import DefaultDataset

from .preprocessing.scannetpp.metadata.semantic_benchmark.top100 import (
    CLASS_LABELS_BASE,
    CLASS_LABELS_BASE_NOVEL,
    CLASS_LABELS_100,
)
import pointcept.utils.comm as comm
import pickle
import random
from collections import defaultdict


@DATASETS.register_module()
class ScanNetPPDataset(DefaultDataset):
    VALID_ASSETS = [
        "coord",
        "color",
        "normal",
        "segment",
        "instance",
    ]

    def __init__(
        self,
        multilabel=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.multilabel = multilabel

    def get_data(self, idx):
        data_path = self.data_list[idx % len(self.data_list)]
        name = self.get_data_name(idx)
        if self.cache:
            cache_name = f"pointcept-{name}"
            return shared_dict(cache_name)

        data_dict = {}
        assets = os.listdir(data_path)
        for asset in assets:
            if not asset.endswith(".npy"):
                continue
            if asset[:-4] not in self.VALID_ASSETS:
                continue
            data_dict[asset[:-4]] = np.load(os.path.join(data_path, asset))
        data_dict["name"] = name

        if "coord" in data_dict.keys():
            data_dict["coord"] = data_dict["coord"].astype(np.float32)

        if "color" in data_dict.keys():
            data_dict["color"] = data_dict["color"].astype(np.float32)

        if "normal" in data_dict.keys():
            data_dict["normal"] = data_dict["normal"].astype(np.float32)

        if not self.multilabel:
            if "segment" in data_dict.keys():
                data_dict["segment"] = data_dict["segment"][:, 0].astype(
                    np.int32
                )
            else:
                data_dict["segment"] = (
                    np.ones(data_dict["coord"].shape[0], dtype=np.int32) * -1
                )

            if "instance" in data_dict.keys():
                data_dict["instance"] = data_dict["instance"][:, 0].astype(
                    np.int32
                )
            else:
                data_dict["instance"] = (
                    np.ones(data_dict["coord"].shape[0], dtype=np.int32) * -1
                )
        else:
            raise NotImplementedError
        return data_dict


@DATASETS.register_module()
class ScanNetPPDataset_GFS(ScanNetPPDataset):
    """
    ScanNet++ dataset prototype for generalized few-shot learning.
    Loads the 'segment' asset and converts labels using a lookup array.
    """

    VALID_ASSETS = ["coord", "color", "normal", "segment"]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Set background label
        self.bg_label = -1
        # Initialize lookup array based on CLASS_LABELS_100.
        self.lookup_array = np.full(
            len(CLASS_LABELS_100), self.bg_label, dtype=np.int32
        )

    def convert_index(self, seg_array):
        """
        Convert segmentation labels using the lookup array.
        """
        converted = np.full(seg_array.shape, self.bg_label)
        valid_mask = seg_array != -1
        converted[valid_mask] = self.lookup_array[seg_array[valid_mask]]
        return converted

    def get_data(self, idx):
        data_path = self.data_list[idx % len(self.data_list)]
        sample_name = self.get_data_name(idx)
        if self.cache:
            return shared_dict(f"pointcept-{sample_name}")

        sample = {}
        for file in os.listdir(data_path):
            if not file.endswith(".npy"):
                continue
            if file[:-4] not in self.VALID_ASSETS:
                continue
            sample[file[:-4]] = np.load(os.path.join(data_path, file))
        sample["name"] = sample_name
        sample["coord"] = sample["coord"].astype(np.float32)
        sample["color"] = sample["color"].astype(np.float32)
        sample["normal"] = sample["normal"].astype(np.float32)

        # Process segmentation: select the first channel then convert.
        seg = sample["segment"][:, 0]
        sample["segment"] = (
            self.convert_index(seg).reshape(-1).astype(np.int32)
        )
        return sample


@DATASETS.register_module()
class ScanNetPPDataset_BASETrain(ScanNetPPDataset_GFS):
    """
    ScanNet++ dataset class for training on base classes.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.base_index_mapping = {
            name: idx for idx, name in enumerate(CLASS_LABELS_BASE)
        }
        self.bg_label = -1
        # Create lookup array based on CLASS_LABELS_100.
        self.lookup_array = np.full(
            len(CLASS_LABELS_100), self.bg_label, dtype=np.int32
        )
        for idx, name in enumerate(CLASS_LABELS_100):
            if name in self.base_index_mapping:
                self.lookup_array[idx] = self.base_index_mapping[name]


@DATASETS.register_module()
class ScanNetPPDataset_REGISTrain(ScanNetPPDataset_BASETrain):
    """
    ScanNet++ dataset class for training on novel and base classes after registration.
    Novel instance patches are extracted from registration data and inserted along training scenes.
    """

    def __init__(
        self,
        nb_mix_blks=3,
        k_shot=5,
        seed=10,
        nb_mix_sampling="uniform",
        nb_mix_balance_power=0.5,
        nb_mix_max_weight_ratio=5.0,
        nb_mix_hardclass_weight_file=None,
        nb_mix_placement="edge",
        nb_mix_context_jitter=0.25,
        nb_mix_patch_mode="original",
        nb_mix_fg_expand_ratio=1.5,
        nb_mix_max_bg_ratio=2.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.nb_mix_blks = nb_mix_blks
        self.nb_mix_sampling = nb_mix_sampling
        self.nb_mix_balance_power = nb_mix_balance_power
        self.nb_mix_max_weight_ratio = nb_mix_max_weight_ratio
        self.nb_mix_hardclass_weight_file = nb_mix_hardclass_weight_file
        self.nb_mix_placement = nb_mix_placement
        self.nb_mix_context_jitter = nb_mix_context_jitter
        self.nb_mix_patch_mode = nb_mix_patch_mode
        self.nb_mix_fg_expand_ratio = nb_mix_fg_expand_ratio
        self.nb_mix_max_bg_ratio = nb_mix_max_bg_ratio

        # Load registration set from file.
        regis_file = os.path.join(
            self.data_root, f"scpp_regis_{k_shot}_{seed}.txt"
        )
        self.regis_cls2scans = defaultdict(list)
        with open(regis_file, "r") as f:
            for line in f.read().splitlines():
                class_id, rel_scan = line.split("\t")
                abs_scan = os.path.join(self.data_root, rel_scan)
                self.regis_cls2scans[class_id].append(abs_scan)

        # Define base and novel class names.
        self.base_class_names = list(CLASS_LABELS_BASE)
        self.novel_class_names = [
            item
            for item in CLASS_LABELS_BASE_NOVEL
            if item not in CLASS_LABELS_BASE
        ]

        # Create unified lookup mapping for base and novel classes.
        class_to_idx = {
            name: idx
            for idx, name in enumerate(
                self.base_class_names + self.novel_class_names
            )
        }
        self.regis_lookup_array = np.full(
            len(CLASS_LABELS_100), self.bg_label, dtype=np.int32
        )
        for idx, name in enumerate(CLASS_LABELS_100):
            if name in class_to_idx:
                self.regis_lookup_array[idx] = class_to_idx[name]

        # Novel classes are the keys in the registration set.
        self.novel_classes = list(self.regis_cls2scans.keys())
        self.nb_mix_class_weights = self._build_nb_mix_class_weights()
        self.context_floor_ids = self._base_label_ids_by_keywords(
            ("floor", "ground", "carpet")
        )
        self.context_wall_ids = self._base_label_ids_by_keywords(
            ("wall", "window", "door", "curtain")
        )
        self.context_surface_ids = self._base_label_ids_by_keywords(
            (
                "table",
                "desk",
                "counter",
                "shelf",
                "cabinet",
                "nightstand",
                "dresser",
                "chair",
                "stool",
                "couch",
                "sofa",
                "bed",
            )
        )

    def _base_label_ids_by_keywords(self, keywords):
        return [
            idx
            for idx, name in enumerate(self.base_class_names)
            if any(keyword in name.lower() for keyword in keywords)
        ]

    def _build_nb_mix_class_weights(self):
        if self.nb_mix_sampling == "hardclass":
            if not self.nb_mix_hardclass_weight_file:
                return None
            with open(self.nb_mix_hardclass_weight_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            class_name_weights = payload.get("class_name_weights", payload)
            class_id_weights = payload.get("class_id_weights", {})
            weights = {}
            for class_id in self.regis_cls2scans:
                class_int = int(class_id)
                class_name = CLASS_LABELS_100[class_int]
                unified_id = int(self.regis_lookup_array[class_int])
                weight = (
                    class_name_weights.get(class_name)
                    or class_id_weights.get(str(unified_id))
                    or class_id_weights.get(str(class_int))
                )
                if weight is None:
                    weight = 1.0
                weights[class_id] = max(float(weight), 1e-6)
            return weights or None

        if self.nb_mix_sampling not in ("support_balanced", "inverse_support"):
            return None

        counts = {}
        for class_id, paths in self.regis_cls2scans.items():
            class_int = int(class_id)
            total = 0
            for sample_path in paths:
                seg_path = os.path.join(sample_path, "segment.npy")
                if not os.path.isfile(seg_path):
                    continue
                seg = np.load(seg_path)
                total += int(np.sum(seg[:, 0].reshape(-1) == class_int))
            counts[class_id] = max(float(total), 1.0)

        weights = {
            class_id: count ** (-float(self.nb_mix_balance_power))
            for class_id, count in counts.items()
        }
        if weights and self.nb_mix_max_weight_ratio > 0:
            min_weight = min(weights.values())
            max_weight = min_weight * float(self.nb_mix_max_weight_ratio)
            weights = {
                class_id: min(weight, max_weight)
                for class_id, weight in weights.items()
            }
        return weights

    def _sample_novel_classes(self):
        if not self.nb_mix_class_weights:
            return random.sample(self.novel_classes, self.nb_mix_blks)

        weights = np.asarray(
            [self.nb_mix_class_weights.get(c, 1.0) for c in self.novel_classes],
            dtype=np.float64,
        )
        weights = weights / np.sum(weights)
        selected = np.random.choice(
            np.asarray(self.novel_classes),
            size=self.nb_mix_blks,
            replace=self.nb_mix_blks > len(self.novel_classes),
            p=weights,
        )
        return [str(class_id) for class_id in selected.tolist()]

    def _get_instances_from_class(self, class_id):
        """
        Retrieve novel instance samples for a given class.
        Returns a list of samples with binary masks.
        """
        instances = []
        for sample_path in self.regis_cls2scans[class_id]:
            class_int = int(class_id)
            sample_name = os.path.basename(sample_path)
            if self.cache:
                return shared_dict(f"pointcept-{sample_name}")
            sample = {}
            for file in os.listdir(sample_path):
                if not file.endswith(".npy"):
                    continue
                if file[:-4] not in self.VALID_ASSETS:
                    continue
                sample[file[:-4]] = np.load(os.path.join(sample_path, file))
            sample["name"] = sample_name
            sample["coord"] = sample["coord"].astype(np.float32)
            sample["color"] = sample["color"].astype(np.float32)
            sample["normal"] = sample["normal"].astype(np.float32)
            seg = sample.pop("segment")
            sample["segment"] = (
                (seg[:, 0] == class_int).reshape(-1).astype(np.int32)
            )
            sample["class_id"] = np.array(
                [self.regis_lookup_array[class_int]], dtype=np.int32
            )
            instances.append(sample)
        return instances

    def _sample_anchor(self, coords, labels, label_ids):
        if not label_ids:
            return None
        mask = np.isin(labels.reshape(-1), np.asarray(label_ids, dtype=np.int32))
        valid = np.where(mask)[0]
        if valid.size == 0:
            return None
        return coords[int(np.random.choice(valid))]

    def _context_translation(
        self, coords, labels, sample, patch_coords, patch_binary_labels
    ):
        if self.nb_mix_placement != "context_aware":
            return None
        patch_fg = patch_coords[patch_binary_labels == 1]
        if patch_fg.size == 0:
            patch_fg = patch_coords
        fg_min = np.min(patch_fg, axis=0)
        fg_max = np.max(patch_fg, axis=0)
        fg_center = (fg_min + fg_max) / 2.0
        extent = np.maximum(fg_max - fg_min, 1e-6)
        class_idx = int(np.asarray(sample["class_id"]).reshape(-1)[0])
        all_names = self.base_class_names + self.novel_class_names
        class_name = all_names[class_idx].lower() if 0 <= class_idx < len(all_names) else ""

        wall_like = (
            any(
                key in class_name
                for key in (
                    "picture",
                    "whiteboard",
                    "mirror",
                    "curtain",
                    "window",
                    "doorframe",
                    "blinds",
                )
            )
            or (
                extent[2] > 1.2 * max(extent[0], extent[1])
                and min(extent[0], extent[1]) < 0.45
            )
        )
        surface_like = (
            any(
                key in class_name
                for key in (
                    "book",
                    "keyboard",
                    "mouse",
                    "bottle",
                    "telephone",
                    "lamp",
                    "monitor",
                    "plant",
                    "paper",
                )
            )
            or (extent[0] * extent[1] < 0.35 and extent[2] < 0.9)
        )

        mode = "floor"
        anchor = None
        if wall_like:
            anchor = self._sample_anchor(coords, labels, self.context_wall_ids)
            mode = "wall"
        if anchor is None and surface_like:
            anchor = self._sample_anchor(coords, labels, self.context_surface_ids)
            mode = "surface"
        if anchor is None:
            anchor = self._sample_anchor(coords, labels, self.context_floor_ids)
            mode = "floor"
        if anchor is None:
            return None

        jitter = float(self.nb_mix_context_jitter)
        xy_jitter = (
            np.random.uniform(-jitter, jitter, size=2)
            if jitter > 0
            else np.zeros(2)
        )
        if mode == "wall":
            target_z = max(anchor[2], np.min(coords[:, 2]) + 0.5 * extent[2])
            translation = np.array(
                [
                    anchor[0] - fg_center[0] + xy_jitter[0],
                    anchor[1] - fg_center[1] + xy_jitter[1],
                    target_z - fg_center[2],
                ],
                dtype=np.float32,
            )
        elif mode == "surface":
            translation = np.array(
                [
                    anchor[0] - fg_center[0] + xy_jitter[0],
                    anchor[1] - fg_center[1] + xy_jitter[1],
                    anchor[2] - fg_min[2] + 0.02,
                ],
                dtype=np.float32,
            )
        else:
            translation = np.array(
                [
                    anchor[0] - fg_center[0] + xy_jitter[0],
                    anchor[1] - fg_center[1] + xy_jitter[1],
                    anchor[2] - fg_min[2],
                ],
                dtype=np.float32,
            )
        return translation

    def _foreground_tight_patch_mask(self, coords, binary_labels, fallback_mask):
        if self.nb_mix_patch_mode != "foreground_tight":
            return fallback_mask

        fg_mask = binary_labels == 1
        if int(np.sum(fg_mask)) == 0:
            return fallback_mask

        fg_coords = coords[fg_mask]
        fg_min = np.min(fg_coords, axis=0)
        fg_max = np.max(fg_coords, axis=0)
        fg_extent = np.maximum(fg_max - fg_min, 1e-6)
        pad = 0.5 * max(0.0, float(self.nb_mix_fg_expand_ratio) - 1.0) * fg_extent
        # Keep a small metric halo so very thin objects still retain local color/normal context.
        pad = np.maximum(pad, 0.03)
        tight_mask = np.all((coords >= (fg_min - pad)) & (coords <= (fg_max + pad)), axis=1)

        fg_idx = np.where(tight_mask & fg_mask)[0]
        if fg_idx.size == 0:
            return fallback_mask

        bg_idx = np.where(tight_mask & (~fg_mask))[0]
        max_bg = int(max(0.0, float(self.nb_mix_max_bg_ratio)) * fg_idx.size)
        final_mask = np.zeros(coords.shape[0], dtype=bool)
        final_mask[fg_idx] = True
        if max_bg > 0 and bg_idx.size > 0:
            if bg_idx.size > max_bg:
                bg_idx = np.random.choice(bg_idx, size=max_bg, replace=False)
            final_mask[bg_idx] = True
        return final_mask

    def _augment_with_novel_instances(
        self,
        train_coords,
        train_feats,
        train_normals,
        train_labels,
        novel_instances,
    ):
        """
        Augment the training point cloud by inserting novel instance patches.
        Returns augmented coordinates, features, normals, labels, and a mask indicating original (1) vs. novel (0) points.
        """
        # Determine scene floor level (minimum z)
        scene_min = np.min(train_coords, axis=0)
        scene_z_min = scene_min[2]

        aug_coords = train_coords
        aug_feats = train_feats
        aug_normals = train_normals
        aug_labels = train_labels
        orig_mask = np.ones(train_coords.shape[0], dtype=np.int32)

        # Define available edges for placement.
        available_edges = ["bottom", "right", "top", "left"]

        for novel in novel_instances:
            inst_coords = novel["coord"]
            inst_feats = novel["color"]
            inst_normals = novel["normal"]

            # Determine instance patch dimensions.
            x_size = np.max(inst_coords[:, 0]) - np.min(inst_coords[:, 0])
            y_size = np.max(inst_coords[:, 1]) - np.min(inst_coords[:, 1])
            half_x, half_y = x_size / 2, y_size / 2

            # Compute center from target points (where segment==1).
            target = inst_coords[novel["segment"] == 1]
            x_center = (np.max(target[:, 0]) + np.min(target[:, 0])) / 2
            y_center = (np.max(target[:, 1]) + np.min(target[:, 1])) / 2

            # Create square mask around the center.
            mask_x = np.abs(inst_coords[:, 0] - x_center) <= half_x / 2
            mask_y = np.abs(inst_coords[:, 1] - y_center) <= half_y / 2
            square_mask = mask_x & mask_y

            # If too few target points, choose a random target point as center.
            if np.sum(square_mask & (novel["segment"] == 1)) < 0.1 * np.sum(
                novel["segment"] == 1
            ):
                rand_idx = np.random.choice(np.where(novel["segment"] == 1)[0])
                x_center, y_center = (
                    inst_coords[rand_idx, 0],
                    inst_coords[rand_idx, 1],
                )
            mask_x = np.abs(inst_coords[:, 0] - x_center) <= half_x / 2
            mask_y = np.abs(inst_coords[:, 1] - y_center) <= half_y / 2
            square_mask = mask_x & mask_y
            square_mask = self._foreground_tight_patch_mask(
                inst_coords, novel["segment"], square_mask
            )

            patch_coords = inst_coords[square_mask]
            patch_feats = inst_feats[square_mask]
            patch_normals = inst_normals[square_mask]
            patch_labels = novel["segment"][square_mask]
            patch_binary_labels = patch_labels.copy()
            # Assign target novel label (class_id) where segment==1; else background.
            patch_labels = np.where(patch_labels == 1, novel["class_id"], -1)

            translation = self._context_translation(
                train_coords, train_labels, novel, patch_coords, patch_binary_labels
            )
            if translation is None:
                # Fallback preserves the original NB-Mix edge insertion path.
                sel_edge = random.choice(available_edges)
                available_edges.remove(sel_edge)
                if sel_edge == "bottom":
                    base_pt = train_coords[np.argmin(train_coords[:, 1])]
                    inst_pt = patch_coords[np.argmax(patch_coords[:, 1])]
                elif sel_edge == "right":
                    base_pt = train_coords[np.argmax(train_coords[:, 0])]
                    inst_pt = patch_coords[np.argmin(patch_coords[:, 0])]
                elif sel_edge == "top":
                    base_pt = train_coords[np.argmax(train_coords[:, 1])]
                    inst_pt = patch_coords[np.argmin(patch_coords[:, 1])]
                else:  # left
                    base_pt = train_coords[np.argmin(train_coords[:, 0])]
                    inst_pt = patch_coords[np.argmax(patch_coords[:, 0])]

                translation = [
                    base_pt[0] - inst_pt[0],
                    base_pt[1] - inst_pt[1],
                    0,
                ]
                translated_patch = patch_coords + translation
                translated_patch[:, 2] += scene_z_min - np.min(
                    translated_patch[:, 2]
                )
            else:
                translated_patch = patch_coords + translation

            aug_coords = np.vstack((aug_coords, translated_patch))
            aug_feats = np.vstack((aug_feats, patch_feats))
            aug_normals = np.vstack((aug_normals, patch_normals))
            aug_labels = np.concatenate((aug_labels, patch_labels))
            orig_mask = np.concatenate(
                (orig_mask, np.zeros(len(translated_patch), dtype=np.int32))
            )

        return aug_coords, aug_feats, aug_normals, aug_labels, orig_mask

    def get_data(self, idx):
        data_path = self.data_list[idx % len(self.data_list)]
        sample_name = self.get_data_name(idx)
        if self.cache:
            return shared_dict(f"pointcept-{sample_name}")

        sample = {}
        for file in os.listdir(data_path):
            if not file.endswith(".npy"):
                continue
            if file[:-4] not in self.VALID_ASSETS:
                continue
            sample[file[:-4]] = np.load(os.path.join(data_path, file))
        sample["name"] = sample_name
        sample["coord"] = sample["coord"].astype(np.float32)
        sample["color"] = sample["color"].astype(np.float32)
        sample["normal"] = sample["normal"].astype(np.float32)

        seg = sample.pop("segment")
        # Convert segmentation labels using the GFS conversion.
        sample["segment"] = (
            self.convert_index(seg[:, 0]).reshape(-1).astype(np.int32)
        )

        # Randomly sample novel classes and select one instance per class.
        selected_novels = self._sample_novel_classes()
        novel_instances = []
        for novel_cls in selected_novels:
            inst_samples = self._get_instances_from_class(novel_cls)
            assert len(inst_samples) > 0
            novel_instances.extend(random.sample(inst_samples, 1))

        # Augment training point cloud with the novel instance patches.
        (
            sample["coord"],
            sample["color"],
            sample["normal"],
            sample["segment"],
            sample["mask"],
        ) = self._augment_with_novel_instances(
            sample["coord"],
            sample["color"],
            sample["normal"],
            sample["segment"],
            novel_instances,
        )
        return sample


@DATASETS.register_module()
class ScanNetPPDataset_TEST(ScanNetPPDataset_GFS):
    """
    ScanNet++ dataset class for testing on base and novel classes.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.base_class_names = list(CLASS_LABELS_BASE)
        self.novel_class_names = [
            item
            for item in CLASS_LABELS_BASE_NOVEL
            if item not in CLASS_LABELS_BASE
        ]
        class_to_idx = {
            name: idx
            for idx, name in enumerate(
                self.base_class_names + self.novel_class_names
            )
        }
        self.lookup_array = np.full(
            len(CLASS_LABELS_100), self.bg_label, dtype=np.int32
        )
        for idx, name in enumerate(CLASS_LABELS_100):
            if name in class_to_idx:
                self.lookup_array[idx] = class_to_idx[name]


@DATASETS.register_module()
class ScanNetPPDataset_REGIS(ScanNetPPDataset_GFS):
    """
    ScanNet++ dataset class of registration set.
    Constructs a registration data list based on a registration file.
    If the registration file does not exist, it is generated automatically using a class-to-scans mapping.
    """

    def __init__(self, seed=None, k_shot=None, **kwargs):
        super().__init__(**kwargs)
        self.base_class_names = list(CLASS_LABELS_BASE)
        self.novel_class_names = [
            item
            for item in CLASS_LABELS_BASE_NOVEL
            if item not in CLASS_LABELS_BASE
        ]

        self.orgid2name = {
            i: name.strip() for i, name in enumerate(CLASS_LABELS_100)
        }
        self.name2orgid = {
            name.strip(): i for i, name in enumerate(CLASS_LABELS_100)
        }
        self.train_classes = [
            self.name2orgid[name] for name in self.base_class_names
        ]
        self.test_classes = [
            self.name2orgid[name] for name in self.novel_class_names
        ]
        self.all_classes_orgid = self.train_classes + self.test_classes

        cls_to_idx = {
            name: idx
            for idx, name in enumerate(
                self.base_class_names + self.novel_class_names
            )
        }
        self.lookup_array = np.full(
            len(CLASS_LABELS_100), self.bg_label, dtype=np.int32
        )
        for idx, name in enumerate(CLASS_LABELS_100):
            if name in cls_to_idx:
                self.lookup_array[idx] = cls_to_idx[name]

        self.k_shot = k_shot
        self._create_data_list(seed)

    def _create_data_list(self, seed):
        """
        Create the registration data list from a registration file.
        If the file does not exist, generate it using a class-to-scans mapping.
        The registration file stores scan paths as relative paths (relative to self.data_root).
        """
        regis_file = os.path.join(
            self.data_root, f"scpp_regis_{self.k_shot}_{seed}.txt"
        )
        if not os.path.exists(regis_file) and comm.is_main_process():
            class2scans_file = os.path.join(
                self.data_root, "scpp_class2trainscans.pkl"
            )
            if not os.path.exists(class2scans_file):
                self._create_class2scans(class2scans_file)
            with open(class2scans_file, "rb") as f:
                self.class2scans = pickle.load(f)
            np.random.seed(seed)
            random.seed(seed)
            open(regis_file, "w").close()

            used_scans = []
            for novel_cls in self.test_classes:
                available_scans = [
                    scan
                    for scan in self.class2scans[novel_cls]
                    if scan not in used_scans
                ]
                selected_scans = np.random.choice(
                    available_scans, self.k_shot, replace=False
                )
                used_scans.extend(selected_scans)
                with open(regis_file, "a") as f:
                    # Write the novel class and the relative scan path.
                    for rel_scan in selected_scans:
                        f.write(f"{novel_cls}\t{rel_scan}\n")
        comm.synchronize()
        self.data_list = []
        with open(regis_file, "r") as f:
            for line in f.read().splitlines():
                class_id, rel_scan = line.split("\t")
                abs_scan = os.path.join(self.data_root, rel_scan)
                self.data_list.append((class_id, abs_scan))

    def _create_class2scans(self, class2scans_file):
        """
        Build the mapping from class IDs to scan folders.
        Filters out scans with too few labeled points.
        The mapping is stored with folder paths relative to self.data_root.
        """
        min_pts = 100
        class2scans = {cls: [] for cls in self.all_classes_orgid}
        for folder in glob.glob(os.path.join(self.data_root, self.split, "*")):
            scan_name = os.path.basename(folder)
            labels = np.load(os.path.join(folder, "segment.npy"))[:, 0]
            classes = np.unique(labels)
            classes = classes[classes != -1]
            print(
                f"{scan_name} | shape: {labels.shape} | classes: {list(classes)}"
            )
            for cls in classes:
                if cls not in self.all_classes_orgid:
                    continue
                count = np.count_nonzero(labels == cls)
                if count > min_pts:
                    rel_folder = os.path.relpath(folder, self.data_root)
                    class2scans[cls].append(rel_folder)
        print("==== Class-to-scans mapping completed ====")
        for cls in self.all_classes_orgid:
            assert (
                len(class2scans[cls]) > 0
            ), f"Class {cls} ({self.orgid2name[cls]}) has no data."
            print(
                f"\t Class {cls} | min_pts: {min_pts} | Name: {self.orgid2name[cls]} | Scans: {len(class2scans[cls])}"
            )
        with open(class2scans_file, "wb") as f:
            pickle.dump(class2scans, f, pickle.HIGHEST_PROTOCOL)

    def get_data(self, idx):
        """
        Load and process a registration training sample.
        Converts segmentation labels into a binary mask for the specified class.
        """
        class_id, data_path = self.data_list[idx % len(self.data_list)]
        class_id = int(class_id)
        sample_name = os.path.basename(data_path)
        if self.cache:
            return shared_dict(f"pointcept-{sample_name}")

        sample = {}
        for file in os.listdir(data_path):
            if file.endswith(".npy") and file[:-4] in self.VALID_ASSETS:
                sample[file[:-4]] = np.load(os.path.join(data_path, file))
        sample["name"] = sample_name
        sample["coord"] = sample["coord"].astype(np.float32)
        sample["color"] = sample["color"].astype(np.float32)
        sample["normal"] = sample["normal"].astype(np.float32)

        seg = sample.pop("segment")
        seg = (seg[:, 0] == class_id).reshape(-1).astype(np.int32)
        seg[seg == 0] = self.bg_label
        seg[seg == 1] = self.lookup_array[class_id]
        sample["segment"] = seg
        return sample
