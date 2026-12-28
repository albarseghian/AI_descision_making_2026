"""
Complete MILP Solver for the SPOT5 Optical Earth Observation Satellite
Acquisition Planning Problem under Uncertainty.

Uses SCIP via PySCIPOpt. Supports multiple decision rules:
  - 'deterministic': ignores cloud and failure probabilities
  - 'meu':           Maximin Expected Utility (Gamma-maximin, pessimistic: p = ProbaSup)
  - 'maximax':       Maximax Expected Utility (Gamma-maximax, optimistic: p = ProbaInf)
  - 'hurwicz':       Hurwicz / alpha-MEU criterion: p = alpha * ProbaSup + (1 - alpha) * ProbaInf
                     (alpha=1.0 -> MEU, alpha=0.5 -> midpoint/Laplace, alpha=0.0 -> Maximax)
"""

import importlib
import sys
from pyscipopt import Model, quicksum


def solve_spot(
    nbImages,
    nbInstruments,
    TY,
    PM,
    PA,
    DD,
    AN,
    DU,
    VI,
    PMmax,
    Failure,
    ProbaInf,
    ProbaSup,
    rule="meu",
    alpha=1.0,
    verbose=False,
    write_cip=None,
):
    """Build and solve the MILP for a SPOT5 dataset under the chosen decision rule."""
    model = Model("SPOT5_Acquisition")
    if not verbose:
        model.hideOutput()

    # Decision variables
    selection = {
        i: model.addVar(vtype="B", name=f"select_{i}")
        for i in range(nbImages)
    }
    assignedTo = {
        i: {
            j: model.addVar(vtype="B", name=f"assignto_{i}_{j}")
            for j in range(nbInstruments)
        }
        for i in range(nbImages)
    }

    # Effective cloud probability per image according to decision rule
    if rule == "deterministic":
        eff_cloud = [0.0] * nbImages
        eff_fail = [0.0] * nbInstruments
    elif rule == "meu":
        eff_cloud = [float(ProbaSup[i]) for i in range(nbImages)]
        eff_fail = [float(Failure[j]) for j in range(nbInstruments)]
    elif rule == "maximax":
        eff_cloud = [float(ProbaInf[i]) for i in range(nbImages)]
        eff_fail = [float(Failure[j]) for j in range(nbInstruments)]
    elif rule == "hurwicz":
        eff_cloud = [
            alpha * float(ProbaSup[i]) + (1.0 - alpha) * float(ProbaInf[i])
            for i in range(nbImages)
        ]
        eff_fail = [float(Failure[j]) for j in range(nbInstruments)]
    else:
        raise ValueError(f"Unknown decision rule: {rule}")

    # Instrument reliabilities
    rel = [1.0 - f for f in eff_fail]
    stereo_rel = rel[0] * rel[2]

    # Objective function
    obj_terms = []
    for i in range(nbImages):
        clear_prob = 1.0 - eff_cloud[i]
        if TY[i] == 1:  # Mono image
            for j in range(nbInstruments):
                coeff = PA[i] * clear_prob * rel[j]
                if coeff != 0.0:
                    obj_terms.append(coeff * assignedTo[i][j])
        elif TY[i] == 2:  # Stereo image (instruments 0 and 2)
            coeff = PA[i] * clear_prob * stereo_rel
            if coeff != 0.0:
                obj_terms.append(coeff * selection[i])
        else:
            raise ValueError(f"Unexpected image type TY[{i}] = {TY[i]}")

    model.setObjective(quicksum(obj_terms), sense="maximize")

    # 1. Image-type & assignment constraints
    for i in range(nbImages):
        if TY[i] == 1:
            model.addCons(
                quicksum(assignedTo[i][j] for j in range(nbInstruments)) == selection[i],
                name=f"mono_assign_{i}",
            )
        elif TY[i] == 2:
            model.addCons(assignedTo[i][0] == selection[i], name=f"stereo_front_{i}")
            model.addCons(assignedTo[i][1] == 0, name=f"stereo_mid_{i}")
            model.addCons(assignedTo[i][2] == selection[i], name=f"stereo_rear_{i}")

    # 2. Avoid zero-value assignments on completely failed instruments or 100% cloudy images
    for j in range(nbInstruments):
        if eff_fail[j] >= 1.0:
            for i in range(nbImages):
                model.addCons(assignedTo[i][j] == 0, name=f"dead_inst_{i}_{j}")
    for i in range(nbImages):
        if eff_cloud[i] >= 1.0:
            model.addCons(selection[i] == 0, name=f"certain_cloud_{i}")

    # 3. Memory capacity constraint
    model.addCons(
        quicksum(PM[i] * selection[i] for i in range(nbImages)) <= PMmax,
        name="memory_capacity",
    )

    # 4. Non-overlapping & mirror rotation transition time constraints
    n_conflicts = 0
    for i1 in range(nbImages):
        for i2 in range(i1 + 1, nbImages):
            for j in range(nbInstruments):
                if j == 1 and (TY[i1] == 2 or TY[i2] == 2):
                    continue
                if abs(DD[i1][j] - DD[i2][j]) * VI < DU * VI + abs(AN[i1][j] - AN[i2][j]):
                    model.addCons(
                        assignedTo[i1][j] + assignedTo[i2][j] <= 1,
                        name=f"conflict_{i1}_{i2}_inst{j}",
                    )
                    n_conflicts += 1

    if write_cip:
        model.writeProblem(write_cip)

    model.optimize()
    status = model.getStatus()
    if status != "optimal":
        return {"status": status}

    sol = model.getBestSol()
    obj_val = model.getObjVal()

    selected = []
    mem_used = 0
    det_gain = 0.0
    meu_gain = 0.0
    maximax_gain = 0.0
    mid_gain = 0.0

    rel_true = [1.0 - float(Failure[j]) for j in range(nbInstruments)]
    stereo_rel_true = rel_true[0] * rel_true[2]

    for i in range(nbImages):
        if model.getSolVal(sol, selection[i]) > 0.5:
            insts = [
                j for j in range(nbInstruments)
                if model.getSolVal(sol, assignedTo[i][j]) > 0.5
            ]
            mem_used += PM[i]
            det_gain += PA[i]
            if TY[i] == 1:
                r = rel_true[insts[0]]
            else:
                r = stereo_rel_true
            meu_gain += PA[i] * (1.0 - ProbaSup[i]) * r
            maximax_gain += PA[i] * (1.0 - ProbaInf[i]) * r
            mid_gain += PA[i] * (1.0 - 0.5 * (ProbaInf[i] + ProbaSup[i])) * r
            selected.append({
                "image": i,
                "type": "stereo" if TY[i] == 2 else "mono",
                "instruments": insts,
                "start_times": [DD[i][j] for j in insts],
                "angles": [AN[i][j] for j in insts],
                "PA": PA[i],
                "PM": PM[i],
                "ProbaInf": ProbaInf[i],
                "ProbaSup": ProbaSup[i],
                "meu_contrib": PA[i] * (1.0 - ProbaSup[i]) * r,
                "maximax_contrib": PA[i] * (1.0 - ProbaInf[i]) * r,
            })

    return {
        "status": status,
        "obj": obj_val,
        "selected": selected,
        "n_selected": len(selected),
        "n_mono": sum(1 for s in selected if s["type"] == "mono"),
        "n_stereo": sum(1 for s in selected if s["type"] == "stereo"),
        "mem_used": mem_used,
        "PMmax": PMmax,
        "det_gain": det_gain,
        "meu_gain": meu_gain,
        "maximax_gain": maximax_gain,
        "mid_gain": mid_gain,
        "n_conflicts": n_conflicts,
    }


def load_module(mod_name):
    return importlib.import_module(mod_name)


def run_all_benchmarks():
    print("=" * 72)
    print("BENCHMARK VERIFICATION (spotProba1..3 + spotProba1 variants)")
    print("=" * 72)

    m1 = load_module("spotProba1")
    m2 = load_module("spotProba2")
    m3 = load_module("spotProba3")

    tests = [
        ("spotProba1 (base, no uncertainty)", m1, None, None, None, "meu", 70.0),
        ("spotProba1 var1 (cloud=0.1, ok)", m1, [0.1]*3, [0.1]*3, [0, 0, 0], "meu", 63.0),
        ("spotProba1 var2 (cloud in [0.1,0.3], ok)", m1, [0.1]*3, [0.3]*3, [0, 0, 0], "meu", 49.0),
        ("spotProba1 var3 (no cloud, inst1 down)", m1, [0, 0, 0], [0, 0, 0], [0, 1, 0], "meu", 60.0),
        ("spotProba1 var4 (mixed clouds & failures)", m1, [0, 0, 0], [0.1, 0.5, 0.9], [0.01, 0.9, 0.01], "meu", 14.661),
        ("spotProba2 (reduced PMmax=35)", m2, None, None, None, "meu", 60.0),
        ("spotProba3 (increased DU=100)", m3, None, None, None, "meu", 60.0),
    ]

    all_passed = True
    for name, mod, pinf, psup, fail, rule, expected in tests:
        res = solve_spot(
            mod.nbImages, mod.nbInstruments, mod.TY, mod.PM, mod.PA,
            mod.DD, mod.AN, mod.DU, mod.VI, mod.PMmax,
            fail if fail is not None else mod.Failure,
            pinf if pinf is not None else mod.ProbaInf,
            psup if psup is not None else mod.ProbaSup,
            rule=rule,
        )
        ok = abs(res["obj"] - expected) < 1e-6
        all_passed = all_passed and ok
        tag = "PASS" if ok else "FAIL"
        assign_str = ", ".join(
            f"img{s['image']}({'S' if s['type']=='stereo' else 'M'}->{s['instruments']})"
            for s in res["selected"]
        )
        print(f"[{tag}] {name:42s} | obj={res['obj']:8.4f} (exp {expected:8.4f}) | {assign_str}")

    assert all_passed, "One or more benchmark tests failed!"
    print("\nAll 7 benchmark tests PASSED exactly!\n")

    # Solve spotProba4 and spotProba5 across decision rules
    for mod_name in ["spotProba4", "spotProba5"]:
        mod = load_module(mod_name)
        print("=" * 72)
        print(f"DATASET: {mod_name} (m={mod.nbImages}, n={mod.nbInstruments}, PMmax={mod.PMmax}, Failure={mod.Failure})")
        print("=" * 72)

        rules = [
            ("MEU (Gamma-Maximin, alpha=1.0)", "meu", 1.0),
            ("Hurwicz (alpha=0.75)", "hurwicz", 0.75),
            ("Hurwicz / Midpoint (alpha=0.5)", "hurwicz", 0.5),
            ("Hurwicz (alpha=0.25)", "hurwicz", 0.25),
            ("Maximax (Gamma-Maximax, alpha=0.0)", "maximax", 0.0),
            ("Deterministic (no uncertainty)", "deterministic", 1.0),
        ]

        print(f"{'Rule':36s} | {'Obj':8s} | {'Sel(M/S)':9s} | {'Mem':7s} | {'MEU_val':8s} | {'Mid_val':8s} | {'Max_val':8s}")
        print("-" * 98)
        for label, rule, alpha in rules:
            res = solve_spot(
                mod.nbImages, mod.nbInstruments, mod.TY, mod.PM, mod.PA,
                mod.DD, mod.AN, mod.DU, mod.VI, mod.PMmax,
                mod.Failure, mod.ProbaInf, mod.ProbaSup,
                rule=rule, alpha=alpha,
            )
            sel_str = f"{res['n_selected']:2d}({res['n_mono']:2d}/{res['n_stereo']:1d})"
            mem_str = f"{res['mem_used']:3d}/{res['PMmax']}"
            print(
                f"{label:36s} | {res['obj']:8.3f} | {sel_str:9s} | {mem_str:7s} | "
                f"{res['meu_gain']:8.3f} | {res['mid_gain']:8.3f} | {res['maximax_gain']:8.3f}"
            )

        # Print detailed MEU plan
        res_meu = solve_spot(
            mod.nbImages, mod.nbInstruments, mod.TY, mod.PM, mod.PA,
            mod.DD, mod.AN, mod.DU, mod.VI, mod.PMmax,
            mod.Failure, mod.ProbaInf, mod.ProbaSup,
            rule="meu",
        )
        print(f"\nDetailed MEU Optimal Plan for {mod_name} (obj = {res_meu['obj']:.4f}, conflicts = {res_meu['n_conflicts']}):")
        inst_counts = {0: 0, 1: 0, 2: 0}
        for s in res_meu["selected"]:
            for j in s["instruments"]:
                inst_counts[j] += 1
            print(
                f"  Image {s['image']:2d} [{s['type']:6s}] -> Inst {str(s['instruments']):6s} "
                f"| t={str(s['start_times']):10s} | ang={str(s['angles']):10s} "
                f"| PA={s['PA']:2d} | PM={s['PM']:2d} | cloud=[{s['ProbaInf']:.1f},{s['ProbaSup']:.1f}] "
                f"| MEU={s['meu_contrib']:6.3f}"
            )
        print(f"  Instrument load (number of acquisitions): Inst0={inst_counts[0]}, Inst1={inst_counts[1]}, Inst2={inst_counts[2]}\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        mod_name = sys.argv[1]
        rule = sys.argv[2] if len(sys.argv) > 2 else "meu"
        alpha = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
        mod = load_module(mod_name)
        res = solve_spot(
            mod.nbImages, mod.nbInstruments, mod.TY, mod.PM, mod.PA,
            mod.DD, mod.AN, mod.DU, mod.VI, mod.PMmax,
            mod.Failure, mod.ProbaInf, mod.ProbaSup,
            rule=rule, alpha=alpha, verbose=False,
        )
        print(f"{mod_name} [{rule}] optimal objective = {res['obj']:.4f} (mem {res['mem_used']}/{res['PMmax']})")
        for s in res["selected"]:
            print(f"  Image {s['image']:2d} ({s['type']:6s}) -> Inst {s['instruments']} at t={s['start_times']} (MEU={s['meu_contrib']:.3f})")
    else:
        run_all_benchmarks()
