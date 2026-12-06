#!/usr/bin/env python3
"""Verify that the authorised GPU1 route exposes the expected physical CUDA UUID."""
import ctypes
import json
import os
import uuid

import torch

EXPECTED_UUID = 'GPU-432d3f3f-18ad-2345-f164-ef7b0bbac83d'


def main():
    if os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID' or os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
        raise ValueError('explicit GPU1 PCI order and visibility required')
    driver = ctypes.CDLL('libcuda.so.1')
    device = ctypes.c_int()
    raw_uuid = (ctypes.c_ubyte * 16)()
    if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0):
        raise RuntimeError('CUDA device enumeration failed')
    if driver.cuDeviceGetUuid(ctypes.byref(raw_uuid), device.value):
        raise RuntimeError('CUDA UUID read failed')
    actual = 'GPU-' + str(uuid.UUID(bytes=bytes(raw_uuid)))
    if actual != EXPECTED_UUID:
        raise ValueError('visible CUDA UUID does not match authorised physical GPU1: ' + actual)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('one visible GPU required')
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    value = torch.tensor([1., 2.], device='cuda:0')
    answer = float((value * value).sum().cpu())
    if answer != 5.:
        raise ValueError('CUDA arithmetic check failed')
    print(json.dumps(dict(status='passed', physical_gpu=1, process_device='cuda:0',
                          cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                          cuda_device_order=os.environ['CUDA_DEVICE_ORDER'], gpu_uuid=actual,
                          device_name=torch.cuda.get_device_name(0), arithmetic_result=answer,
                          model_forward_executed=False, query_labels_read=False)), flush=True)


if __name__ == '__main__':
    main()
