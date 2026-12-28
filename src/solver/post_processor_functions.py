"""
Post processors methods dedicated for
reconstructing solution accuracy.
"""
import numpy as np
import sympy as sp
import os
import json
import time
from collections import defaultdict
from typing import TypeAlias
from datetime import datetime
try:
    from .elements import (El_2N4DOF_EBSym, El_2N4DOF_TrussSym, El_2N2DOF_BarSym, El_2N4DOF_T_EXSym,
                      El_2N4DOF_T_FISym, El_2N4DOF_T_RISym, El_2N6DOF_EB_QSym, El_Spring_2DSym,
                      El_SpringSym, El_2N6DOF_EBSym, El_2N6DOF_T_EXSym, El_2N6DOF_T_FISym,
                      El_2N6DOF_T_RISym, El_2N8DOF_EB_QSym)
except ImportError:
    from elements import (El_2N4DOF_EBSym, El_2N4DOF_TrussSym, El_2N2DOF_BarSym, El_2N4DOF_T_EXSym,
                      El_2N4DOF_T_FISym, El_2N4DOF_T_RISym, El_2N6DOF_EB_QSym, El_Spring_2DSym,
                      El_SpringSym, El_2N6DOF_EBSym, El_2N6DOF_T_EXSym, El_2N6DOF_T_FISym,
                      El_2N6DOF_T_RISym, El_2N8DOF_EB_QSym)


def _to_float_expr(obj, prec: int = 15):
    """Converts numeric/SymPy objects (including matrices) to sp.Float while preserving symbols."""
    if isinstance(obj, sp.SparseMatrix):
        dok = obj.todok()
        if not dok:
            return sp.SparseMatrix(obj.rows, obj.cols, {})
        return sp.SparseMatrix(
            obj.rows,
            obj.cols,
            {
                k: v.evalf(prec) if isinstance(v, sp.Basic) else sp.Float(v, prec)
                for k, v in dok.items()
            },
        )
    if isinstance(obj, sp.MatrixBase):
        return obj.evalf(prec)
    if isinstance(obj, sp.Basic):
        return obj.evalf(prec)
    if isinstance(obj, (int, float)):
        return sp.Float(obj, prec)
    return obj


def _floats_to_rational(obj):
    """Fastest conversion of all sp.Float atoms back to exact sp.Rational (no nsimplify)."""
    if isinstance(obj, sp.SparseMatrix):
        dok = obj.todok()
        if not dok:
            return sp.SparseMatrix(obj.rows, obj.cols, {})
        return sp.SparseMatrix(
            obj.rows,
            obj.cols,
            {k: _floats_to_rational(v) for k, v in dok.items()},
        )
    if isinstance(obj, sp.MatrixBase):
        return obj.applyfunc(_floats_to_rational)
    if isinstance(obj, sp.Basic):
        floats = obj.atoms(sp.Float)
        if not floats:
            return obj
        return obj.xreplace({f: sp.Rational(f) for f in floats})
    if isinstance(obj, float):
        return sp.Rational(obj)
    return obj


class _FloatElementProxy:
    """Transparent proxy around an element instance that converts attributes, rational args, and results to sp.Float."""

    def __init__(self, element, prec: int = 15):
        self._element = element
        self._prec = prec
        self._attr_cache = {}

    def __getattr__(self, name: str):
        if name in self._attr_cache:
            return self._attr_cache[name]

        attr = getattr(self._element, name)
        if callable(attr):
            prec = self._prec

            def _wrapped(*args, **kwargs):
                f_args = tuple(
                    a.evalf(prec) if (isinstance(a, sp.Rational) and not a.is_Integer) else a
                    for a in args
                )
                return _to_float_expr(attr(*f_args, **kwargs), prec)

            self._attr_cache[name] = _wrapped
            return _wrapped

        if isinstance(attr, (sp.Basic, sp.MatrixBase, float, int)):
            val = _to_float_expr(attr, self._prec)
            self._attr_cache[name] = val
            return val

        return attr


R_solver = None

POST_CONFIG = None


# klasa główna sterująca całym procesem:
class SolutionReconstruct:
    """
    Main class, initiated via dialog
    """
    def __init__(
        self,
        solution_mesh: dict,
        local_dict: dict,
        float_solving: bool = False,
        verbose_logs: bool = False,
    ):
        """
         - solution_mesh: Smsh_dict
         - local_dict: sympy_LOCAL
         - float_solving: If True, runs reconstruction calculations in sp.Float and converts
           final results back to sp.Rational before string serialization.
        """
        global R_solver, POST_CONFIG

        self.Smsh_dict = solution_mesh
        self.sympy_local = local_dict
        self.float_solving = float_solving
        self.verbose_logs = verbose_logs

        full_sym_dict = self.Smsh_dict["symbol_substitutes_segregated"]
        self.sym_dict = {}
        for sym_type, sym_dict in full_sym_dict.items():
            self.sym_dict[sym_type] = {}
            for sym, sym_val in sym_dict.items():
                self.sym_dict[sym_type][sym] = sp.sympify(sym_val, rational=True)

        R_solver = ReconstructionSolver(
            local_dict=self.sympy_local,
            float_solving=self.float_solving,
        )

        simplify_fn = (lambda x: x) if self.float_solving else sp.simplify

        # Pomocnicze bloki dla zachowania czytelności (zakładam istniejącą instancję R_solver)
        def _eb_post(e_type: str) -> dict:
            return {
                "post_calcs": [
                    "advanced_w_displacement_func",
                    "advanced_M_distribution",
                    "advanced_V_distribution",
                ],
                "advanced_w_displacement_func": lambda e_class, xi, q_e, S_e, q_dist_ends, calcs_dict: (
                    R_solver.compute_w_eb_dist(e_class, xi, q_e, S_e, q_dist_ends, e_type)
                ),
                "advanced_M_distribution": lambda e_class, xi, q_e, S_e, q_dist_ends, calcs_dict: (
                    R_solver.compute_M_eb_dist(e_class, xi, calcs_dict["advanced_w_displacement_func"])
                ),
                "advanced_V_distribution": lambda e_class, xi, q_e, S_e, q_dist_ends, calcs_dict: (
                    R_solver.compute_V_eb_dist(e_class, xi, calcs_dict["advanced_w_displacement_func"])
                ),
            }

        def _t_post(e_type: str) -> dict:
            return {
                # WAŻNE: phi musi być wyznaczone przed w, M i V
                "post_calcs": [
                    "advanced_phi_displacement_func",
                    "advanced_w_displacement_func",
                    "advanced_M_distribution",
                    "advanced_V_distribution",
                ],
                "advanced_phi_displacement_func": lambda e_class, xi, q_e, S_e, q_dist_ends, calcs_dict: (
                    R_solver.compute_phi_t_dist(e_class, xi, q_e, S_e, q_dist_ends, e_type)
                ),
                "advanced_w_displacement_func": lambda e_class, xi, q_e, S_e, q_dist_ends, calcs_dict: (
                    R_solver.compute_w_t_dist(e_class, xi, q_e, calcs_dict["advanced_phi_displacement_func"], e_type)
                ),
                "advanced_M_distribution": lambda e_class, xi, q_e, S_e, q_dist_ends, calcs_dict: (
                    R_solver.compute_M_t_dist(e_class, xi, calcs_dict["advanced_phi_displacement_func"])
                ),
                "advanced_V_distribution": lambda e_class, xi, q_e, S_e, q_dist_ends, calcs_dict: (
                    R_solver.compute_V_t_dist(e_class, xi, calcs_dict["advanced_phi_displacement_func"])
                ),
            }

        def _axial_post(e_group: str = "normal") -> dict:
            return {
                "advanced_N_distribution": lambda xi, S_e: R_solver.compute_N_dist(xi, S_e),
                "advanced_u_displacement_func": lambda e_class, xi, q_e, S_e: R_solver.compute_u_dist(
                    e_class, xi, q_e[0], S_e, e_group
                ),
            }

        _STRESS_FUNCS = {
            "advanced_max_normal_stress_distribution": lambda e_class, calcs_dict, _sf=simplify_fn: _sf(
                calcs_dict["advanced_N_distribution"] / e_class.A
            ),
            "advanced_max_bending_normal_stress_distribution": lambda e_class, calcs_dict, _sf=simplify_fn: _sf(
                sp.Abs(calcs_dict["advanced_M_distribution"] / e_class.I) * e_class.z_max
            ),
            "advanced_max_combined_normal_stress_distribution": lambda e_class, calcs_dict, _sf=simplify_fn: _sf(
                sp.Abs(calcs_dict["advanced_N_distribution"] / e_class.A)
                + sp.Abs(calcs_dict["advanced_M_distribution"] / e_class.I) * e_class.z_max
            ),
            "advanced_max_shear_stress_distribution": lambda e_class, calcs_dict, _sf=simplify_fn: _sf(
                (sp.Abs(calcs_dict["advanced_V_distribution"]) * e_class.S_0) / (e_class.I * e_class.b_c)
            ),
            "advanced_huber_stress_distribution": lambda e_class, calcs_dict, _sf=simplify_fn: _sf(
                sp.sqrt(
                    calcs_dict["advanced_max_normal_stress_distribution"] ** 2
                    + 3 * calcs_dict["advanced_max_shear_stress_distribution"] ** 2
                )
            ),
        }

        def _strains(keys: list[str]) -> dict:
            return {
                "post_strain_calcs": keys,
                **{k: _STRESS_FUNCS[k] for k in keys},
            }

        _STRAIN_BAR = _strains(["advanced_max_normal_stress_distribution"])
        _STRAIN_BEAM = _strains([
            "advanced_max_bending_normal_stress_distribution",
            "advanced_max_shear_stress_distribution",
        ])
        _STRAIN_FRAME = _strains([
            "advanced_max_normal_stress_distribution",
            "advanced_max_bending_normal_stress_distribution",
            "advanced_max_combined_normal_stress_distribution",
            "advanced_max_shear_stress_distribution",
            "advanced_huber_stress_distribution",
        ])

        POST_CONFIG = {
            # --- Elementy osiowe ---
            "Spring": {
                "class": El_SpringSym,
                "extra_args": {},
                "S_e": lambda K_e, F_e, q_e: R_solver.compute_S_e("ax", K_e, F_e, q_e),
                **_axial_post("spring"),
                "post_calcs": [],
                "post_strain_calcs": [],
            },
            "Spring_2D": {
                "class": El_Spring_2DSym,
                "extra_args": {"theta": 0},
                "S_e": lambda K_e, F_e, q_e: R_solver.compute_S_e("ax", K_e, F_e, q_e),
                **_axial_post("spring"),
                "post_calcs": [],
                "post_strain_calcs": [],
            },
            "2N2DOF_Bar": {
                "class": El_2N2DOF_BarSym,
                "extra_args": {},
                "S_e": lambda K_e, F_e, q_e: R_solver.compute_S_e("ax", K_e, F_e, q_e),
                **_axial_post("normal"),
                "post_calcs": [],
                **_STRAIN_BAR,
            },
            "2N4DOF_Truss": {
                "class": El_2N4DOF_TrussSym,
                "extra_args": {"theta": 0},
                "S_e": lambda K_e, F_e, q_e: R_solver.compute_S_e("ax", K_e, F_e, q_e),
                **_axial_post("normal"),
                "post_calcs": [],
                **_STRAIN_BAR,
            },

            # --- Belki Eulera-Bernoulliego ---
            "2N4DOF_EB": {
                "class": El_2N4DOF_EBSym,
                "extra_args": {},
                "S_e": lambda K_e, F_e, q_e: R_solver.compute_S_e("beam", K_e, F_e, q_e),
                **_eb_post("beam"),
                **_STRAIN_BEAM,
            },
            "2N6DOF_EB_Q": {
                "class": El_2N6DOF_EB_QSym,
                "extra_args": {},
                "S_e": lambda K_e, F_e, q_e: R_solver.compute_S_e("6ebQ", K_e, F_e, q_e),
                **_eb_post("6ebQ"),
                **_STRAIN_BEAM,
            },

            # --- Belki Timoshenki ---
            "2N4DOF_T_FI": {
                "class": El_2N4DOF_T_FISym,
                "extra_args": {"overwrite_kirchhoff": False},
                "S_e": lambda K_e, F_e, q_e: R_solver.compute_S_e("beam", K_e, F_e, q_e),
                **_t_post("beam"),
                **_STRAIN_BEAM,
            },
            "2N4DOF_T_RI": {
                "class": El_2N4DOF_T_RISym,
                "extra_args": {"overwrite_kirchhoff": False},
                "S_e": lambda K_e, F_e, q_e: R_solver.compute_S_e("beam", K_e, F_e, q_e),
                **_t_post("beam"),
                **_STRAIN_BEAM,
            },
            "2N4DOF_T_EX": {
                "class": El_2N4DOF_T_EXSym,
                "extra_args": {"overwrite_kirchhoff": False, "overwrite_shear_param": False},
                "S_e": lambda K_e, F_e, q_e: R_solver.compute_S_e("beam", K_e, F_e, q_e),
                **_t_post("beam"),
                **_STRAIN_BEAM,
            },

            # --- Ramy Eulera-Bernoulliego ---
            "2N6DOF_EB": {
                "class": El_2N6DOF_EBSym,
                "extra_args": {"theta": 0},
                "S_e": lambda K_e, F_e, q_e: R_solver.compute_S_e("frame", K_e, F_e, q_e),
                **_axial_post("normal"),
                **_eb_post("frame"),
                **_STRAIN_FRAME,
            },
            "2N8DOF_EB_Q": {
                "class": El_2N8DOF_EB_QSym,
                "extra_args": {"theta": 0},
                "S_e": lambda K_e, F_e, q_e: R_solver.compute_S_e("8ebQ", K_e, F_e, q_e),
                **_axial_post("normal"),
                **_eb_post("8ebQ"),
                **_STRAIN_FRAME,
            },

            # --- Ramy Timoshenki ---
            "2N6DOF_T_FI": {
                "class": El_2N6DOF_T_FISym,
                "extra_args": {"theta": 0, "overwrite_kirchhoff": False},
                "S_e": lambda K_e, F_e, q_e: R_solver.compute_S_e("frame", K_e, F_e, q_e),
                **_axial_post("normal"),
                **_t_post("frame"),
                **_STRAIN_FRAME,
            },
            "2N6DOF_T_RI": {
                "class": El_2N6DOF_T_RISym,
                "extra_args": {"theta": 0, "overwrite_kirchhoff": False},
                "S_e": lambda K_e, F_e, q_e: R_solver.compute_S_e("frame", K_e, F_e, q_e),
                **_axial_post("normal"),
                **_t_post("frame"),
                **_STRAIN_FRAME,
            },
            "2N6DOF_T_EX": {
                "class": El_2N6DOF_T_EXSym,
                "extra_args": {"theta": 0, "overwrite_kirchhoff": False, "overwrite_shear_param": False},
                "S_e": lambda K_e, F_e, q_e: R_solver.compute_S_e("frame", K_e, F_e, q_e),
                **_axial_post("normal"),
                **_t_post("frame"),
                **_STRAIN_FRAME,
            },
        }

    def solveReconstruction(self):
        t_total_start = time.perf_counter()

        print(
            "=================================================================\n"
            "==================  RECONSTRUCTION WORKFLOW RUN  ================\n"
            "=================================================================\n"
        )
        print(f"  - Float solving mode: {self.float_solving}\n")

        def _parse_expr(val: str) -> sp.Expr:
            expr = sp.sympify(val, locals=self.sympy_local, rational=True)
            return _to_float_expr(expr) if self.float_solving else expr

        def post_calcs(e_dict: dict, e_id: str) -> dict:
            e_type = e_dict["type"]
            if self.verbose_logs:
                print(f"    > Reconstructing element ID {e_id} ({e_type})")

            cfg = POST_CONFIG[e_type]
            calcs_dict = {}

            K_e = [[_parse_expr(val) for val in row] for row in e_dict["stiffness_matrix"]]
            q_e = [_parse_expr(row[0]) for row in e_dict["displacement"]]
            F_e = [_parse_expr(row[0]) for row in e_dict["force_vec"]]

            S_e = cfg["S_e"](K_e, F_e, q_e)
            if self.verbose_logs:
                print("      * Parsed K_e, F_e, q_e and computed nodal forces S_e")

            class_args = {
                "el_dict": e_dict["element_mesh_params"],
                "sym_dict": self.sym_dict,
                "el_length": e_dict["length"],
                "local_dict": self.sympy_local,
            }

            extra_args = cfg["extra_args"]
            class_args.update(extra_args)

            raw_e_class = cfg["class"](**class_args)
            e_class = _FloatElementProxy(raw_e_class) if self.float_solving else raw_e_class
            if self.verbose_logs:
                print(f"      * Instantiated {cfg['class'].__name__}")

            q_dist_ends = e_dict["distribution_ends_norm"]

            xi = sp.Symbol("xi", real=True)
            if "advanced_N_distribution" in cfg:
                calcs_dict["advanced_N_distribution"] = cfg["advanced_N_distribution"](xi, S_e)
                if self.verbose_logs:
                    print("      * Calculated advanced_N_distribution")
            if "advanced_u_displacement_func" in cfg:
                calcs_dict["advanced_u_displacement_func"] = cfg["advanced_u_displacement_func"](e_class, xi, q_e, S_e)
                if self.verbose_logs:
                    print("      * Calculated advanced_u_displacement_func")

            for key in cfg["post_calcs"]:
                calcs_dict[key] = cfg[key](e_class, xi, q_e, S_e, q_dist_ends, calcs_dict)
                if self.verbose_logs:
                    print(f"      * Calculated {key}")

            for key in cfg["post_strain_calcs"]:
                calcs_dict[key] = cfg[key](e_class, calcs_dict)
                if self.verbose_logs:
                    print(f"      * Calculated {key}")

            # konwersja z powrotem na sp.Rational (dla float_solving) i zamiana na stringi:
            for key, val in calcs_dict.items():
                if self.float_solving:
                    val = _floats_to_rational(val)
                calcs_dict[key] = str(val)

            return calcs_dict

        elements_post = self.Smsh_dict["elements_post"]
        advanced_post = {}
        print(f"[+] Running advanced elemental reconstruction ({len(elements_post)} elements):")
        for e_id, e_dict in elements_post.items():
            post_calcs_dict = post_calcs(e_dict, e_id)
            advanced_post[e_id] = post_calcs_dict

        for e_id, e_dict in elements_post.items():
            e_dict["advanced_post_calcs"] = advanced_post[e_id]
            if self.verbose_logs:
                print(f"    > Updated elements_post[{e_id}]['advanced_post_calcs']")

        print("  [OK] Elemental reconstruction complete. Solution dictionary updated.\n")

        total_time = time.perf_counter() - t_total_start
        print(f"[=] Total reconstruction time: {total_time:.4f} s.")
        print(
            "=================================================================\n"
            "===================  RECONSTRUCTION FINISHED  ===================\n"
            "================================================================="
        )


# klasa wyznaczająca wartości rekonstrukcyjne:
class ReconstructionSolver:
    """
    Contains methods for solution reconstruction
    """
    def __init__(self, local_dict: dict, float_solving: bool = False):
        self.sympy_local = local_dict
        self.float_solving = float_solving

        # Indeksy [w1, phi1, w2, phi2] w lokalnym wektorze q_e
        self.DOF_MAP = {
            "beam":  (0, 1, 2, 3),  # [w1, phi1, w2, phi2]
            "frame": (1, 2, 4, 5),  # [u1, w1, phi1, u2, w2, phi2]
            "6ebQ":  (0, 1, 3, 4),  # [w1, phi1, ..., w2, phi2, ...]
            "8ebQ":  (1, 2, 5, 6),  # [u1, w1, phi1, ..., u2, w2, phi2, ...]
        }

        # Macierze kierunkowe
        self.J_ax = sp.diag(-1, 1)
        self.J_beam = sp.diag(1, -1, -1, 1)
        self.J_frame = sp.diag(-1, 1, -1, 1, -1, 1)

        self.J_6ebQ = sp.Matrix([
            [1,  0, 0,  0, 0, 0],
            [0, -1, 0,  0, 0, 0],
            [0,  0, 0, -1, 0, 0],
            [0,  0, 0,  0, 1, 0],
        ])

        self.J_8ebQ = sp.Matrix([
            [-1, 0,  0, 0, 0,  0, 0, 0],
            [ 0, 1,  0, 0, 0,  0, 0, 0],
            [ 0, 0, -1, 0, 0,  0, 0, 0],
            [ 0, 0,  0, 0, 1,  0, 0, 0],
            [ 0, 0,  0, 0, 0, -1, 0, 0],
            [ 0, 0,  0, 0, 0,  0, 1, 0],
        ])

        # Stała macierz interpolacyjna C_w^[0,1] (10x10) dla teorii Eulera-Bernoulliego
        self.C_EB = sp.Matrix([
            [1, 0, 0, 0,  0,   0,   0,   0,    0,    0],
            [1, 1, 1, 1,  1,   1,   1,   1,    1,    1],
            [0, 1, 0, 0,  0,   0,   0,   0,    0,    0],
            [0, 1, 2, 3,  4,   5,   6,   7,    8,    9],
            [0, 0, 2, 0,  0,   0,   0,   0,    0,    0],
            [0, 0, 2, 6, 12,  20,  30,  42,   56,   72],
            [0, 0, 0, 6,  0,   0,   0,   0,    0,    0],
            [0, 0, 0, 6, 24,  60, 120, 210,  336,  504],
            [0, 0, 0, 0, 24,   0,   0,   0,    0,    0],
            [0, 0, 0, 0, 24, 120, 360, 840, 1680, 3024],
        ])

        # Stała macierz interpolacyjna C_phi^[0,1] (8x8) dla teorii Timoshenki
        self.C_T = sp.Matrix([
            [1, 0, 0, 0,  0,  0,   0,   0],
            [1, 1, 1, 1,  1,  1,   1,   1],
            [0, 1, 0, 0,  0,  0,   0,   0],
            [0, 1, 2, 3,  4,  5,   6,   7],
            [0, 0, 2, 0,  0,  0,   0,   0],
            [0, 0, 2, 6, 12, 20,  30,  42],
            [0, 0, 0, 6,  0,  0,   0,   0],
            [0, 0, 0, 6, 24, 60, 120, 210],
        ])

        # Dokładne odwrócenie małych stałych macierzy, a potem ewentualna konwersja na float
        self.C_EB_inv = self.C_EB.inv()
        self.C_T_inv = self.C_T.inv()

        if self.float_solving:
            self.J_ax = _to_float_expr(self.J_ax)
            self.J_beam = _to_float_expr(self.J_beam)
            self.J_frame = _to_float_expr(self.J_frame)
            self.J_6ebQ = _to_float_expr(self.J_6ebQ)
            self.J_8ebQ = _to_float_expr(self.J_8ebQ)
            self.C_EB_inv = _to_float_expr(self.C_EB_inv)
            self.C_T_inv = _to_float_expr(self.C_T_inv)

        self.LABELS = {
            "ax":    ["N_1", "N_2"],
            "beam":  ["V_1", "M_1", "V_2", "M_2"],
            "frame": ["N_1", "V_1", "M_1", "N_2", "V_2", "M_2"],
            "6ebQ":  ["V_1", "M_1", "V_2", "M_2"],
            "8ebQ":  ["N_1", "V_1", "M_1", "N_2", "V_2", "M_2"],
        }

    def _parse_q_ends(self, q_dist_ends: dict) -> tuple[sp.Expr, sp.Expr]:
        q0 = sp.sympify(q_dist_ends["q_0"], locals=self.sympy_local, rational=True)
        q1 = sp.sympify(q_dist_ends["q_1"], locals=self.sympy_local, rational=True)
        if self.float_solving:
            return _to_float_expr(q0), _to_float_expr(q1)
        return q0, q1

    def compute_S_e(self, e_type: str, K_e: list, F_e: list, q_e: list) -> dict:
        J = getattr(self, f"J_{e_type}")
        S_e = J * (sp.Matrix(K_e) * sp.Matrix(q_e) - sp.Matrix(F_e))
        return dict(zip(self.LABELS[e_type], S_e))

    def compute_N_dist(self, xi: sp.Symbol, S_e: dict) -> sp.Expr:
        return (S_e["N_2"] - S_e["N_1"]) * xi + S_e["N_1"]

    def compute_u_dist(
        self,
        e_class,
        xi: sp.Symbol,
        u_0: sp.Expr,
        S_e: dict,
        e_group: str = "normal",
    ) -> sp.Expr:
        s = e_class.k * e_class.l if e_group == "spring" else e_class.E * e_class.A
        l = e_class.l
        return (l / (2 * s)) * (S_e["N_2"] - S_e["N_1"]) * xi**2 + (l / s) * S_e["N_1"] * xi + u_0

    # --- Teoria Eulera-Bernoulliego ---

    def compute_w_eb_dist(
        self,
        e_class,
        xi: sp.Symbol,
        q_e: list,
        S_e: dict,
        q_dist_ends: dict,
        e_type: str,
    ) -> sp.Expr:
        i_w1, i_phi1, i_w2, i_phi2 = self.DOF_MAP[e_type]
        w1, phi1, w2, phi2 = q_e[i_w1], q_e[i_phi1], q_e[i_w2], q_e[i_phi2]
        q0, q1 = self._parse_q_ends(q_dist_ends)

        J = e_class.l
        EI = e_class.E * e_class.I

        U = sp.Matrix([
            w1,
            w2,
            J * phi1,
            J * phi2,
            (J**2 / EI) * S_e["M_1"],
            (J**2 / EI) * S_e["M_2"],
            (J**3 / EI) * S_e["V_1"],
            (J**3 / EI) * S_e["V_2"],
            (J**4 / EI) * q0,
            (J**4 / EI) * q1,
        ])

        A = self.C_EB_inv * U
        return sp.Add(*(a * xi**i for i, a in enumerate(A)))

    def compute_M_eb_dist(self, e_class, xi: sp.Symbol, w_dist: sp.Expr) -> sp.Expr:
        return (e_class.E * e_class.I / e_class.l**2) * sp.diff(w_dist, xi, 2)

    def compute_V_eb_dist(self, e_class, xi: sp.Symbol, w_dist: sp.Expr) -> sp.Expr:
        return (e_class.E * e_class.I / e_class.l**3) * sp.diff(w_dist, xi, 3)

    # --- Teoria Timoshenki ---

    def compute_phi_t_dist(
        self,
        e_class,
        xi: sp.Symbol,
        q_e: list,
        S_e: dict,
        q_dist_ends: dict,
        e_type: str,
    ) -> sp.Expr:
        _, i_phi1, _, i_phi2 = self.DOF_MAP[e_type]
        phi1, phi2 = q_e[i_phi1], q_e[i_phi2]
        q0, q1 = self._parse_q_ends(q_dist_ends)

        J = e_class.l
        EI = e_class.E * e_class.I

        U_phi = sp.Matrix([
            phi1,
            phi2,
            (J / EI) * S_e["M_1"],
            (J / EI) * S_e["M_2"],
            (J**2 / EI) * S_e["V_1"],
            (J**2 / EI) * S_e["V_2"],
            (J**3 / EI) * q0,
            (J**3 / EI) * q1,
        ])

        A_phi = self.C_T_inv * U_phi
        return sp.Add(*(a * xi**i for i, a in enumerate(A_phi)))

    def compute_w_t_dist(
        self,
        e_class,
        xi: sp.Symbol,
        q_e: list,
        phi_dist: sp.Expr,
        e_type: str,
    ) -> sp.Expr:
        i_w1, _, _, _ = self.DOF_MAP[e_type]
        w1 = q_e[i_w1]

        J = e_class.l
        EI = e_class.E * e_class.I
        GA_s = e_class.beta * e_class.G * e_class.A

        use_rr = (
            self.float_solving
            and not (phi_dist.free_symbols - {xi})
            and all(
                isinstance(v, (int, float)) or (isinstance(v, sp.Basic) and not v.free_symbols)
                for v in (J, EI, GA_s, w1)
            )
        )
        p_phi = sp.Poly(phi_dist, xi, domain="RR" if use_rr else "EX")
        p_V = p_phi.diff(2) * (EI / J**2)
        p_dw = (p_phi - p_V / GA_s) * J
        p_w = p_dw.integrate() + w1
        return p_w.as_expr()

    def compute_M_t_dist(self, e_class, xi: sp.Symbol, phi_dist: sp.Expr) -> sp.Expr:
        return (e_class.E * e_class.I / e_class.l) * sp.diff(phi_dist, xi)

    def compute_V_t_dist(self, e_class, xi: sp.Symbol, phi_dist: sp.Expr) -> sp.Expr:
        return (e_class.E * e_class.I / e_class.l**2) * sp.diff(phi_dist, xi, 2)