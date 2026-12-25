# -*- coding: utf-8 -*-
"""Deprecated thin wrapper -- use make_ckpt_list_fixed.py.

The original date-grouping logic in this file selected one 3000-step checkpoint
among the 900-step models of the archived corr=3 campaign, because the two runs
share the calendar date 2026-10-11.  The corrected builder ties every checkpoint
to the archived run that produced it and verifies the file-size class.
"""
import runpy
import sys

sys.argv = [sys.argv[0]] + sys.argv[1:]
runpy.run_path('make_ckpt_list_fixed.py', run_name='__main__')
