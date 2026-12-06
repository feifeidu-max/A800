#!/usr/bin/env python3
"""Reconnect a read-only registered supervisor after transient SSH disconnects."""
import argparse
import shlex
import subprocess
import time

ROOT='/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_registered_20261108'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--regis',type=int,choices=(2,3,4,5),required=True)
parser.add_argument('--stage',choices=('select','smoke','full','evaluate'),required=True)
parser.add_argument('--seed',type=int,choices=(20261106,20261107))
parser.add_argument('--attempt',type=int,default=1)
args=parser.parse_args()
assert args.attempt>0
assert (args.seed is None) == (args.stage in ('select','evaluate'))
parts=['/usr/bin/python3.10','-I','-B',ROOT+'/supervision_v1/supervise.py','watch',
       '--regis',str(args.regis),'--stage',args.stage,'--attempt',str(args.attempt)]
if args.seed is not None:
    parts += ['--seed',str(args.seed)]
while True:
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','a800',shlex.join(parts)])
    if result.returncode != 255:
        raise SystemExit(result.returncode)
    print('[监督] SSH暂时断开，稍后接回原任务，不重启实验',flush=True)
    time.sleep(5)
