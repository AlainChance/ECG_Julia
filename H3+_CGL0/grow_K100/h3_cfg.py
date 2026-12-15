#!/usr/bin/env python3
"""h3_cfg.py - configurations of the guarded growth of the H3+ CGL0 basis from K = 40 to 100 (run.sh of this folder).
The system and its settings come from ../grow_K40/ecg_config_K40.json; the growth settings are those of the guarded D3+ growth:
solver I, TargetEnergy -1.40 Ha (out of reach of this system), coeff_nlp 0.15, no nlp_threshold cap, each new function drawn
from the generator with 1500 energy evaluations, enl_draw_lambda_min_floor and opt_lambda_min_floor 1e-4, min_state_weight
1e-12. optim_time_limit 1e9 s: no BFGS search is cut short by the wall clock. The basis is read from inout.txt.

  h3_cfg.py check <K>             CHECK of the basis of K functions
  h3_cfg.py enl <K> <Kfrom> <Kto> BASIS_ENL of functions Kfrom..Kto from a basis of K functions: one action per function
                                  (Kstart = Kstop = k), seed 1414 + k
  h3_cfg.py opt <K>               one OPT_CYCLE over all K functions
"""
import copy, io, json, os, sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
t = json.load(open(os.path.join(HERE, "..", "grow_K40", "ecg_config_K40.json")), object_pairs_hook=OrderedDict)
enl_t = [a for a in t["actions"] if a["Type"] == "BASIS_ENL"][-1]
opt_t = [a for a in t["actions"] if a["Type"] == "OPT_CYCLE"][-1]
chk_t = [a for a in t["actions"] if a["Type"] == "CHECK"][-1]
mode, args = sys.argv[1], [int(x) for x in sys.argv[2:]]
c = OrderedDict(setup=t["setup"], ECG_Param=t["ECG_Param"])
c["setup"]["copy"] = []
c["ECG_Param"]["GSEPSolutionMethod"] = "I"
p = t["param0"]
p.update(cbs=args[0], TargetEnergy=-1.40, coeff_nlp=0.15, nlp_threshold=0.0, optim_time_limit=1.0e9, row_update=True,
         enl_draw_lambda_min_floor=1.0e-4, opt_lambda_min_floor=1.0e-4, min_state_weight=1.0e-12)
if mode == "check":
    acts = [copy.deepcopy(chk_t)]; p["name"] = "H3+ CGL0 K=%d: CHECK" % args[0]
elif mode == "enl":
    K, k0, k1 = args
    acts = []
    for k in range(k0, k1 + 1):
        a = copy.deepcopy(enl_t); a.update(Kstart=k, Kstep=1, Kstop=k, nfa=k, seed=1414 + k, MaxEnergyEval=1500)
        acts.append(a)
    p["name"] = "H3+ CGL0 BASIS_ENL %d->%d, one function per action (seed 1414+k)" % (k0 - 1, k1)
elif mode == "opt":
    a = copy.deepcopy(opt_t); a.update(Kstart=1, Kstep=1, Kstop=args[0], nfa=1, ntrials=1, seed=None)
    acts = [a]; p["name"] = "H3+ CGL0 K=%d: one OPT_CYCLE" % args[0]
else:
    sys.exit(__doc__)
for a in acts:
    a["coeff_nlp"] = 0.15; a["solver_type"] = "I"
c["param0"] = p; c["actions"] = acts
io.open("ecg_config.json", "w", newline="\n").write(json.dumps(c, indent=4) + "\n")
