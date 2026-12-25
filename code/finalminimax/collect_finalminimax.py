# -*- coding: utf-8 -*-
"""Deprecated thin wrapper -- the canonical collector is select_final_recipe.py.

collect_finalminimax.py and select_final_recipe.py both used to write
finalminimax_summary.json, with different phys9 baseline handling (this file
hard-coded the archived corr=4 / 3000-step baseline, so it would have paired
the ten-split physical-weight experiment against a stale recipe if the final
recipe had changed).  The logic now lives in exactly one place.
"""
import runpy
import sys

sys.argv = [sys.argv[0]] + sys.argv[1:]
runpy.run_path('select_final_recipe.py', run_name='__main__')
