"""Runtime isolation for registered feature-preprocessing inference."""
from contextlib import ExitStack, contextmanager
import copy
import ctypes
import os
import random
import sys
import uuid

import numpy as np


def need(value, message):
    if not value:
        raise ValueError(message)


GPU_UUID = {1: 'GPU-432d3f3f-18ad-2345-f164-ef7b0bbac83d',
            7: 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f'}


def cuda_uuid():
    driver = ctypes.CDLL('libcuda.so.1')
    device = ctypes.c_int()
    raw = (ctypes.c_ubyte * 16)()
    need(driver.cuInit(0) == 0 and driver.cuDeviceGet(ctypes.byref(device), 0) == 0
         and driver.cuDeviceGetUuid(ctypes.byref(raw), device.value) == 0, 'CUDA UUID read failed')
    return 'GPU-' + str(uuid.UUID(bytes=bytes(raw)))


def check_device(torch, physical_gpu):
    """Verify the requested PCI-ordered single-GPU process before use."""
    need(type(physical_gpu) is int and physical_gpu in (1, 7), 'physical GPU must be 1 or 7')
    need(os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID', 'PCI bus device ordering required')
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == str(physical_gpu), 'visible physical GPU mismatch')
    actual_uuid = cuda_uuid()
    need(actual_uuid == GPU_UUID[physical_gpu], 'physical GPU UUID mismatch')
    need(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'one CUDA device required')
    torch.cuda.set_device(0)
    torch.cuda.init()
    need(torch.cuda.current_device() == 0, 'logical CUDA device mismatch')
    props = torch.cuda.get_device_properties(0)
    return dict(physical_gpu=physical_gpu, logical_device='cuda:0',
                device_name=str(props.name), device_uuid=actual_uuid,
                total_memory_bytes=int(props.total_memory),
                device_order='PCI_BUS_ID', cuda_visible_devices=str(physical_gpu))


@contextmanager
def runtime_scope(torch, terminal, physical_gpu=None):
    """Set CPU4, disable autocast/TF32 and restore RNG/backend even on failure."""
    need(all(os.environ.get(k) == '4' for k in
             ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')), 'CPU4 environment required')
    cuda = physical_gpu is not None
    if cuda:
        identity = check_device(torch, physical_gpu)
    else:
        need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU requires no visible CUDA devices')
        identity = dict(physical_gpu=None, logical_device='cpu')
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(0).clone() if cuda else None
    py_rng, np_rng = random.getstate(), copy.deepcopy(np.random.get_state())
    old = dict(threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
               dtype=torch.get_default_dtype(), precision=torch.get_float32_matmul_precision(),
               matmul=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
               cudnn_enabled=torch.backends.cudnn.enabled, cudnn_benchmark=torch.backends.cudnn.benchmark,
               cudnn_deterministic=torch.backends.cudnn.deterministic,
               deterministic=torch.are_deterministic_algorithms_enabled(),
               warn=torch.is_deterministic_algorithms_warn_only_enabled())
    try:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if cuda:
            torch.cuda.reset_peak_memory_stats(0)
        terminal.runtime.update(identity, python=sys.version, numpy=np.__version__, torch=str(torch.__version__),
                                cuda_version=torch.version.cuda, cpu_threads=4, amp=False, tf32=False)
        with ExitStack() as stack:
            stack.enter_context(torch.autocast(device_type='cpu', enabled=False))
            if cuda:
                stack.enter_context(torch.autocast(device_type='cuda', enabled=False))
            yield identity
    finally:
        errors = []
        if cuda:
            try:
                torch.cuda.synchronize(0)
                terminal.cost['peak_allocated_bytes'] = int(torch.cuda.max_memory_allocated(0))
                terminal.cost['peak_reserved_bytes'] = int(torch.cuda.max_memory_reserved(0))
            except BaseException as error:
                errors.append('peak memory: ' + repr(error))
        try:
            random.setstate(py_rng)
            np.random.set_state(np_rng)
            torch.set_rng_state(cpu_rng)
            if cuda:
                torch.cuda.set_rng_state(cuda_rng, 0)
        except BaseException as error:
            errors.append('RNG restoration: ' + repr(error))
        try:
            torch.set_num_threads(old['threads'])
            torch.set_float32_matmul_precision(old['precision'])
            torch.backends.cuda.matmul.allow_tf32 = old['matmul']
            torch.backends.cudnn.allow_tf32 = old['cudnn_tf32']
            torch.backends.cudnn.enabled = old['cudnn_enabled']
            torch.backends.cudnn.benchmark = old['cudnn_benchmark']
            torch.backends.cudnn.deterministic = old['cudnn_deterministic']
            torch.use_deterministic_algorithms(old['deterministic'], warn_only=old['warn'])
            if torch.get_default_dtype() != old['dtype']:
                torch.set_default_dtype(old['dtype'])
            need(torch.get_num_interop_threads() == old['interop'], 'interop thread count changed')
        except BaseException as error:
            errors.append('backend restoration: ' + repr(error))
        terminal.secondary.extend(errors)
        if errors and sys.exc_info()[0] is None:
            raise RuntimeError('; '.join(errors))
