#!/usr/bin/env bash
cd /d/Ai/a800/scripts
unset PYTHONHOME
unset PYTHONPATH
/c/Python314/python -u gpu67_watchdog_daemon.py >> gpu67_watchdog.log 2>&1