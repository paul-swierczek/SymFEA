"""
SYMBOLIC SOLVER LIB
classes:
 - InitiateSolver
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


# ============================== TEST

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


ELEMENT_CONFIG = {
    "Spring": {
        "class": El_SpringSym,
        "DOFpN": 1,
        "G_control": False,
        "Phi_control": False,
        "extra_args": [],
        "matrix_method": "stiffness_matrix",
        "post_calculations": ["basic_N_distribution", "basic_u_displacement_func"],
        "post_strain_calculations": [],
        "basic_u_displacement_func": lambda element, q_e, xi: (element.shape_matrix(xi) * q_e)[0],
        "basic_N_distribution": lambda element, q_e, xi: element.k * element.l * (element.inter_gradient_matrix(xi) * q_e)[0],
        "force_method": "distributed_load_vector",
    },
    "2N2DOF_Bar": {
        "class": El_2N2DOF_BarSym,
        "DOFpN": 1,
        "G_control": False,
        "Phi_control": False,
        "extra_args": [],
        "matrix_method": "stiffness_matrix",
        "post_calculations": ["basic_N_distribution", "basic_u_displacement_func"],
        "post_strain_calculations": ["basic_max_normal_stress_distribution"],
        "basic_u_displacement_func": lambda element, q_e, xi: (element.shape_matrix(xi) * q_e)[0],
        "basic_N_distribution": lambda element, q_e, xi: element.E * element.A * (element.inter_gradient_matrix(xi) * q_e)[0],
        "basic_max_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(calcs_dict["basic_N_distribution"] / element.A),
        "force_method": "distributed_load_vector",
    },
    "2N4DOF_Truss": {
        "class": El_2N4DOF_TrussSym,
        "DOFpN": 2,
        "G_control": False,
        "Phi_control": False,
        "extra_args": ["theta"],
        "matrix_method": "global_stiffness_matrix",
        "post_calculations": ["basic_N_distribution", "basic_u_displacement_func"],
        "post_strain_calculations": ["basic_max_normal_stress_distribution"],
        "basic_u_displacement_func": lambda element, q_e, xi: (element.shape_matrix(xi) * q_e)[0],
        "basic_N_distribution": lambda element, q_e, xi: element.E * element.A * (element.inter_gradient_matrix(xi) * q_e)[0],
        "basic_max_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(calcs_dict["basic_N_distribution"] / element.A),
        "force_method": "global_distributed_load_vector",
    },
    "Spring_2D": {
        "class": El_Spring_2DSym,
        "DOFpN": 2,
        "G_control": False,
        "Phi_control": False,
        "extra_args": ["theta"],
        "matrix_method": "global_stiffness_matrix",
        "post_calculations": ["basic_N_distribution", "basic_u_displacement_func"],
        "post_strain_calculations": [],
        "basic_u_displacement_func": lambda element, q_e, xi: (element.shape_matrix(xi) * q_e)[0],
        "basic_N_distribution": lambda element, q_e, xi: element.k * element.l * (element.inter_gradient_matrix(xi) * q_e)[0],
        "force_method": "global_distributed_load_vector",
    },
    "2N4DOF_EB": {
        "class": El_2N4DOF_EBSym,
        "DOFpN": 2,
        "G_control": False,
        "Phi_control": False,
        "extra_args": [],
        "matrix_method": "stiffness_matrix",
        "post_calculations": ["basic_w_displacement_func", "basic_M_distribution", "basic_V_distribution"],
        "post_strain_calculations": ["basic_max_bending_normal_stress_distribution", "basic_max_shear_stress_distribution"],
        "basic_w_displacement_func": lambda element, q_e, xi: (element.shape_matrix(xi) * q_e)[0],
        "basic_M_distribution": lambda element, q_e, xi: element.E * element.I * (element.inter_gradient_matrix(xi) * q_e)[0],
        "basic_V_distribution": lambda element, q_e, xi: (element.E * element.I / element.l) * (element.inter_gradient_matrix(xi).diff(xi) * q_e)[0],
        "basic_max_bending_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_shear_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_V_distribution"]) * element.S_0) / (element.I * element.b_c)),
        "force_method": "distributed_load_vector",
    },
    "2N6DOF_EB_Q": {
        "class": El_2N6DOF_EB_QSym,
        "DOFpN": 3,
        "G_control": False,
        "Phi_control": False,
        "extra_args": [],
        "matrix_method": "stiffness_matrix",
        "post_calculations": ["basic_w_displacement_func", "basic_M_distribution", "basic_V_distribution"],
        "post_strain_calculations": ["basic_max_bending_normal_stress_distribution", "basic_max_shear_stress_distribution"],
        "basic_w_displacement_func": lambda element, q_e, xi: (element.shape_matrix(xi) * q_e)[0],
        "basic_M_distribution": lambda element, q_e, xi: element.E * element.I * (element.inter_gradient_matrix(xi) * q_e)[0],
        "basic_V_distribution": lambda element, q_e, xi: (element.E * element.I / element.l) * (element.inter_gradient_matrix(xi).diff(xi) * q_e)[0],
        "basic_max_bending_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_shear_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_V_distribution"]) * element.S_0) / (element.I * element.b_c)),
        "force_method": "distributed_load_vector",
    },
    "2N4DOF_T_FI": {
        "class": El_2N4DOF_T_FISym,
        "DOFpN": 2,
        "G_control": True,
        "Phi_control": False,
        "extra_args": ["overwrite_kirchhoff"],
        "matrix_method": "stiffness_matrix",
        "post_calculations": ["basic_w_displacement_func", "basic_phi_displacement_func",
                              "basic_M_distribution", "basic_V_distribution"],
        "post_strain_calculations": ["basic_max_bending_normal_stress_distribution", "basic_max_shear_stress_distribution"],
        "basic_w_displacement_func": lambda element, q_e, xi: (element.shape_matrix_w(xi) * q_e)[0],
        "basic_phi_displacement_func": lambda element, q_e, xi: (element.shape_matrix_phi(xi) * q_e)[0],
        "basic_M_distribution": lambda element, q_e, xi: element.E * element.I * (element.inter_gradient_matrix_phi(xi) * q_e)[0],
        "basic_V_distribution": lambda element, q_e, xi: -element.beta * element.G * element.A * ((element.inter_gradient_matrix_w(xi) - element.shape_matrix_phi(xi)) * q_e)[0],
        "basic_max_bending_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_shear_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_V_distribution"]) * element.S_0) / (element.I * element.b_c)),
        "force_method": "distributed_load_vector",
    },
    "2N4DOF_T_RI": {
        "class": El_2N4DOF_T_RISym,
        "DOFpN": 2,
        "G_control": True,
        "Phi_control": False,
        "extra_args": ["overwrite_kirchhoff"],
        "matrix_method": "stiffness_matrix",
        "post_calculations": ["basic_w_displacement_func", "basic_phi_displacement_func",
                              "basic_M_distribution", "basic_V_distribution"],
        "post_strain_calculations": ["basic_max_bending_normal_stress_distribution", "basic_max_shear_stress_distribution"],
        "basic_w_displacement_func": lambda element, q_e, xi: (element.shape_matrix_w(xi) * q_e)[0],
        "basic_phi_displacement_func": lambda element, q_e, xi: (element.shape_matrix_phi(xi) * q_e)[0],
        "basic_M_distribution": lambda element, q_e, xi: element.E * element.I * (element.inter_gradient_matrix_phi(xi) * q_e)[0],
        "basic_V_distribution": lambda element, q_e, xi: -element.beta * element.G * element.A * ((element.inter_gradient_matrix_w(sp.Rational(1, 2)) - element.shape_matrix_phi(sp.Rational(1, 2))) * q_e)[0],
        "basic_max_bending_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_shear_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_V_distribution"]) * element.S_0) / (element.I * element.b_c)),
        "force_method": "distributed_load_vector",
    },
    "2N4DOF_T_EX": {
        "class": El_2N4DOF_T_EXSym,
        "DOFpN": 2,
        "G_control": True,
        "Phi_control": True,
        "extra_args": ["overwrite_kirchhoff", "overwrite_shear_param"],
        "matrix_method": "stiffness_matrix",
        "post_calculations": ["basic_w_displacement_func", "basic_phi_displacement_func",
                              "basic_M_distribution", "basic_V_distribution"],
        "post_strain_calculations": ["basic_max_bending_normal_stress_distribution", "basic_max_shear_stress_distribution"],
        "basic_w_displacement_func": lambda element, q_e, xi: (element.shape_matrix_w(xi) * q_e)[0],
        "basic_phi_displacement_func": lambda element, q_e, xi: (element.shape_matrix_phi(xi) * q_e)[0],
        "basic_M_distribution": lambda element, q_e, xi: element.E * element.I * (element.inter_gradient_matrix_b(xi) * q_e)[0],
        "basic_V_distribution": lambda element, q_e, xi: -element.beta * element.G * element.A * (element.inter_gradient_matrix_s(xi) * q_e)[0],
        "basic_max_bending_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_shear_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_V_distribution"]) * element.S_0) / (element.I * element.b_c)),
        "force_method": "distributed_load_vector",
    },
    "2N6DOF_EB": {
        "class": El_2N6DOF_EBSym,
        "DOFpN": 3,
        "G_control": False,
        "Phi_control": False,
        "extra_args": ["theta"],
        "matrix_method": "global_stiffness_matrix",
        "post_calculations": ["basic_u_displacement_func", "basic_w_displacement_func",
                              "basic_N_distribution", "basic_M_distribution", "basic_V_distribution"],
        "post_strain_calculations": ["basic_max_normal_stress_distribution",
                                     "basic_max_bending_normal_stress_distribution",
                                     "basic_max_combined_normal_stress_distribution",
                                     "basic_max_shear_stress_distribution",
                                     "basic_huber_stress_distribution"],
        "basic_u_displacement_func": lambda element, q_e, xi: (element.shape_matrix_u(xi) * q_e)[0],
        "basic_w_displacement_func": lambda element, q_e, xi: (element.shape_matrix_b(xi) * q_e)[0],
        "basic_N_distribution": lambda element, q_e, xi: element.E * element.A * (element.inter_gradient_matrix_u(xi) * q_e)[0],
        "basic_M_distribution": lambda element, q_e, xi: element.E * element.I * (element.inter_gradient_matrix_b(xi) * q_e)[0],
        "basic_V_distribution": lambda element, q_e, xi: (element.E * element.I / element.l) * (element.inter_gradient_matrix_b(xi).diff(xi) * q_e)[0],
        "basic_max_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(calcs_dict["basic_N_distribution"] / element.A),
        "basic_max_bending_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_combined_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(sp.Abs(calcs_dict["basic_N_distribution"] / element.A) + (sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_shear_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_V_distribution"]) * element.S_0) / (element.I * element.b_c)),
        "basic_huber_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(sp.sqrt(calcs_dict["basic_max_normal_stress_distribution"]**2 + 3 * calcs_dict["basic_max_shear_stress_distribution"]**2)),
        "force_method": "global_distributed_load_vector",
    },
    "2N8DOF_EB_Q": {
        "class": El_2N8DOF_EB_QSym,
        "DOFpN": 4,
        "G_control": False,
        "Phi_control": False,
        "extra_args": ["theta"],
        "matrix_method": "global_stiffness_matrix",
        "post_calculations": ["basic_u_displacement_func", "basic_w_displacement_func",
                              "basic_N_distribution", "basic_M_distribution", "basic_V_distribution"],
        "post_strain_calculations": ["basic_max_normal_stress_distribution",
                                     "basic_max_bending_normal_stress_distribution",
                                     "basic_max_combined_normal_stress_distribution",
                                     "basic_max_shear_stress_distribution",
                                     "basic_huber_stress_distribution"],
        "basic_u_displacement_func": lambda element, q_e, xi: (element.shape_matrix_u(xi) * q_e)[0],
        "basic_w_displacement_func": lambda element, q_e, xi: (element.shape_matrix_b(xi) * q_e)[0],
        "basic_N_distribution": lambda element, q_e, xi: element.E * element.A * (element.inter_gradient_matrix_u(xi) * q_e)[0],
        "basic_M_distribution": lambda element, q_e, xi: element.E * element.I * (element.inter_gradient_matrix_b(xi) * q_e)[0],
        "basic_V_distribution": lambda element, q_e, xi: (element.E * element.I / element.l) * (element.inter_gradient_matrix_b(xi).diff(xi) * q_e)[0],
        "basic_max_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(calcs_dict["basic_N_distribution"] / element.A),
        "basic_max_bending_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_combined_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(sp.Abs(calcs_dict["basic_N_distribution"] / element.A) + (sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_shear_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_V_distribution"]) * element.S_0) / (element.I * element.b_c)),
        "basic_huber_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(sp.sqrt(calcs_dict["basic_max_normal_stress_distribution"]**2 + 3 * calcs_dict["basic_max_shear_stress_distribution"]**2)),
        "force_method": "global_distributed_load_vector",
    },
    "2N6DOF_T_FI": {
        "class": El_2N6DOF_T_FISym,
        "DOFpN": 3,
        "G_control": True,
        "Phi_control": False,
        "extra_args": ["theta", "overwrite_kirchhoff"],
        "matrix_method": "global_stiffness_matrix",
        "post_calculations": ["basic_u_displacement_func", "basic_w_displacement_func",
                              "basic_phi_displacement_func", "basic_N_distribution",
                              "basic_M_distribution", "basic_V_distribution"],
        "post_strain_calculations": ["basic_max_normal_stress_distribution",
                                     "basic_max_bending_normal_stress_distribution",
                                     "basic_max_combined_normal_stress_distribution",
                                     "basic_max_shear_stress_distribution",
                                     "basic_huber_stress_distribution"],
        "basic_u_displacement_func": lambda element, q_e, xi: (element.shape_matrix_u(xi) * q_e)[0],
        "basic_w_displacement_func": lambda element, q_e, xi: (element.shape_matrix_w(xi) * q_e)[0],
        "basic_phi_displacement_func": lambda element, q_e, xi: (element.shape_matrix_phi(xi) * q_e)[0],
        "basic_N_distribution": lambda element, q_e, xi: element.E * element.A * (element.inter_gradient_matrix_u(xi) * q_e)[0],
        "basic_M_distribution": lambda element, q_e, xi: element.E * element.I * (element.inter_gradient_matrix_phi(xi) * q_e)[0],
        "basic_V_distribution": lambda element, q_e, xi: -element.beta * element.G * element.A * ((element.inter_gradient_matrix_w(xi) - element.shape_matrix_phi(xi)) * q_e)[0],
        "basic_max_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(calcs_dict["basic_N_distribution"] / element.A),
        "basic_max_bending_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_combined_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(sp.Abs(calcs_dict["basic_N_distribution"] / element.A) + (sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_shear_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_V_distribution"]) * element.S_0) / (element.I * element.b_c)),
        "basic_huber_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(sp.sqrt(calcs_dict["basic_max_normal_stress_distribution"]**2 + 3 * calcs_dict["basic_max_shear_stress_distribution"]**2)),
        "force_method": "global_distributed_load_vector",
    },
    "2N6DOF_T_RI": {
        "class": El_2N6DOF_T_RISym,
        "DOFpN": 3,
        "G_control": True,
        "Phi_control": False,
        "extra_args": ["theta", "overwrite_kirchhoff"],
        "matrix_method": "global_stiffness_matrix",
        "post_calculations": ["basic_u_displacement_func", "basic_w_displacement_func",
                              "basic_phi_displacement_func", "basic_N_distribution",
                              "basic_M_distribution", "basic_V_distribution"],
        "post_strain_calculations": ["basic_max_normal_stress_distribution",
                                     "basic_max_bending_normal_stress_distribution",
                                     "basic_max_combined_normal_stress_distribution",
                                     "basic_max_shear_stress_distribution",
                                     "basic_huber_stress_distribution"],
        "basic_u_displacement_func": lambda element, q_e, xi: (element.shape_matrix_u(xi) * q_e)[0],
        "basic_w_displacement_func": lambda element, q_e, xi: (element.shape_matrix_w(xi) * q_e)[0],
        "basic_phi_displacement_func": lambda element, q_e, xi: (element.shape_matrix_phi(xi) * q_e)[0],
        "basic_N_distribution": lambda element, q_e, xi: element.E * element.A * (element.inter_gradient_matrix_u(xi) * q_e)[0],
        "basic_M_distribution": lambda element, q_e, xi: element.E * element.I * (element.inter_gradient_matrix_phi(xi) * q_e)[0],
        "basic_V_distribution": lambda element, q_e, xi: -element.beta * element.G * element.A * ((element.inter_gradient_matrix_w(sp.Rational(1, 2)) - element.shape_matrix_phi(sp.Rational(1, 2))) * q_e)[0],
        "basic_max_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(calcs_dict["basic_N_distribution"] / element.A),
        "basic_max_bending_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_combined_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(sp.Abs(calcs_dict["basic_N_distribution"] / element.A) + (sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_shear_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_V_distribution"]) * element.S_0) / (element.I * element.b_c)),
        "basic_huber_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(sp.sqrt(calcs_dict["basic_max_normal_stress_distribution"]**2 + 3 * calcs_dict["basic_max_shear_stress_distribution"]**2)),
        "force_method": "global_distributed_load_vector",
    },
    "2N6DOF_T_EX": {
        "class": El_2N6DOF_T_EXSym,
        "DOFpN": 3,
        "G_control": True,
        "Phi_control": True,
        "extra_args": ["theta", "overwrite_kirchhoff", "overwrite_shear_param"],
        "matrix_method": "global_stiffness_matrix",
        "post_calculations": ["basic_u_displacement_func", "basic_w_displacement_func",
                              "basic_phi_displacement_func", "basic_N_distribution",
                              "basic_M_distribution", "basic_V_distribution"],
        "post_strain_calculations": ["basic_max_normal_stress_distribution",
                                     "basic_max_bending_normal_stress_distribution",
                                     "basic_max_combined_normal_stress_distribution",
                                     "basic_max_shear_stress_distribution",
                                     "basic_huber_stress_distribution"],
        "basic_u_displacement_func": lambda element, q_e, xi: (element.shape_matrix_u(xi) * q_e)[0],
        "basic_w_displacement_func": lambda element, q_e, xi: (element.shape_matrix_w(xi) * q_e)[0],
        "basic_phi_displacement_func": lambda element, q_e, xi: (element.shape_matrix_phi(xi) * q_e)[0],
        "basic_N_distribution": lambda element, q_e, xi: element.E * element.A * (element.inter_gradient_matrix_u(xi) * q_e)[0],
        "basic_M_distribution": lambda element, q_e, xi: element.E * element.I * (element.inter_gradient_matrix_b(xi) * q_e)[0],
        "basic_V_distribution": lambda element, q_e, xi: -element.beta * element.G * element.A * (element.inter_gradient_matrix_s(xi) * q_e)[0],
        "basic_max_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(calcs_dict["basic_N_distribution"] / element.A),
        "basic_max_bending_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_combined_normal_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(sp.Abs(calcs_dict["basic_N_distribution"] / element.A) + (sp.Abs(calcs_dict["basic_M_distribution"] / element.I)) * element.z_max),
        "basic_max_shear_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn((sp.Abs(calcs_dict["basic_V_distribution"]) * element.S_0) / (element.I * element.b_c)),
        "basic_huber_stress_distribution": lambda element, calcs_dict, simplify_fn=sp.simplify: simplify_fn(sp.sqrt(calcs_dict["basic_max_normal_stress_distribution"]**2 + 3 * calcs_dict["basic_max_shear_stress_distribution"]**2)),
        "force_method": "global_distributed_load_vector",
    },
}

# tylko dla symboliki:
SymbolicElement: TypeAlias = (
    El_2N4DOF_EBSym | El_2N4DOF_TrussSym | El_2N2DOF_BarSym | El_2N4DOF_T_EXSym |
    El_2N4DOF_T_FISym | El_2N4DOF_T_RISym | El_2N6DOF_EB_QSym | El_Spring_2DSym |
    El_SpringSym | El_2N6DOF_EBSym | El_2N6DOF_T_EXSym | El_2N6DOF_T_FISym |
    El_2N6DOF_T_RISym | El_2N8DOF_EB_QSym
)


# Klasa solvera symbolicznego:
class InitiateSolver:
    """Initializes and runs the symbolic FEA solver.

    Args:
        mesh_json_pth (str): Full file path to the geometry mesh JSON file.
        load_mesh_json_pth (str): Full file path to the load mesh JSON file.
        mesh_topology (str): Mesh topology regime:
            "Generalized_Coordinate_Framing" (GCF: [X, Z, RY, BY]) or
            "Parallel_Beam_Approach" (PBA: [Z, RY, BY]).
        agregation_symbol_dict (dict): Categorized dictionary of symbol substitutions
            applied during element stiffness matrix and load vector formulation.
        solution_symbol_dict (dict): Categorized dictionary of symbol substitutions
            applied to global/reduced matrices right before solving the SLE in DM mode.
        overwrite_element_length (bool | str): Controls symbolic representation of element lengths.
        overwrite_kirchhoff (bool): If True, replaces Kirchhoff shear modulus with "G_{e_id}".
        overwrite_shear_param (bool): If True, replaces Timoshenko shear parameter with "Phi_{e_id}".
        saving_directory (str): Target directory path for output files.
        local_dict (dict | None, optional): Custom symbol mapping passed to `sympy.sympify`.
        system_materials_dict (dict | None, optional): Additional system materials library.
        DM_fallback_limit (int, optional): Maximum count of independent algebraic/trigonometric
            generators allowed in DomainMatrix mode before falling back to rational approximations.
        SLE_solveSetting (str, optional): SLE solver backend: "DM" or "LU".
        float_solving (bool, optional): If True, keeps aggregation symbolic, evaluates `*_subs`,
            SLE solve, and post-processing using `sp.Float`, then converts final results back
            to `sp.Rational`. Defaults to False.
        basename (str, optional): Base filename prefix for all saved output files.
        saveLaTeX (bool, optional): If True, exports symbolic matrices and solution vectors as LaTeX.
        agregate_only (bool, optional): If True, stops after global/reduced matrix aggregation.
        generate_txt_raport (bool, optional): If True, saves a verification report.
        verbose_logs (bool, optional): If True, prints detailed per-element/per-loop logs.
    """

    def __init__(
        self,
        mesh_json_pth: str,
        load_mesh_json_pth: str,
        mesh_topology: str,
        agregation_symbol_dict: dict,
        solution_symbol_dict: dict,
        overwrite_element_length: bool | str,
        overwrite_kirchhoff: bool,
        overwrite_shear_param: bool,
        saving_directory: str,
        local_dict: dict | None = None,
        system_materials_dict: dict | None = None,
        DM_fallback_limit: int = 3,
        SLE_solveSetting: str = "DM",
        float_solving: bool = False,
        basename: str = "solution",
        saveLaTeX: bool = False,
        agregate_only: bool = False,
        generate_txt_raport: bool = True,
        verbose_logs: bool = True,
    ):
        def _merge_sym_dicts(dict_1: dict, dict_2: dict) -> dict:
            """Merges geometry and load symbol dictionaries without mutating inputs."""
            d1 = dict(dict_1)
            d2 = dict(dict_2)
            lengths = d1.pop("length", {}) | d2.pop("length", {})
            merged_dict = d1 | d2
            if lengths:
                merged_dict["length"] = lengths
            return merged_dict

        def _group_loads(main_dict: dict, load_target: str) -> dict:
            """Groups loads with 'X_x' IDs into {int(id): [load_data, ...]}."""
            grouped_dict = {}
            if load_target == "nodes":
                for load_id, load_dict in main_dict.items():
                    filtered_id = int(load_id.split("_")[0])
                    grouped_dict.setdefault(filtered_id, []).append(load_dict)
                print(f"  - Grouped nodal loads ({len(grouped_dict)} loaded nodes)")
            elif load_target == "elements":
                for load_id, load_dict in main_dict.items():
                    filtered_id = int(load_id.split("_")[0])
                    grouped_dict.setdefault(filtered_id, []).append(load_dict["load_data"])
                print(f"  - Grouped elemental loads ({len(grouped_dict)} loaded elements)")
            return grouped_dict

        def _simplify_cross_section(cross_section_dict: dict) -> dict:
            """Returns simplified cross-section dictionary {cross_ID: properties}."""
            return {
                cross_id: cross_dict["properties"]
                for cross_id, cross_dict in cross_section_dict.items()
            }

        def _get_DOF_order() -> tuple[str, list[str]]:
            """Returns topology shorthand and nodal DOF order."""
            if mesh_topology == "Generalized_Coordinate_Framing":
                print("  - Topology: GCF | DOF order per node: [X, Z, RY, BY]")
                return "GCF", ["X", "Z", "RY", "BY"]
            elif mesh_topology == "Parallel_Beam_Approach":
                print("  - Topology: PBA | DOF order per node: [Z, RY, BY]")
                return "PBA", ["Z", "RY", "BY"]
            raise ValueError(f"Unsupported mesh_topology: '{mesh_topology}'")

        def _convert_floatDict_to_Rational(s_dict: dict, dict_name: str = "Symbols") -> dict:
            """Converts all numerical values in a categorized symbol dictionary to sp.Rational."""
            new_dict = {
                s_type: {s: sp.Rational(str(s_val)) for s, s_val in type_dict.items()}
                for s_type, type_dict in s_dict.items()
            }
            print(f"  - Converted {dict_name} values to sp.Rational")
            return new_dict

        def _parse_symbols_dict(s_dict: dict) -> dict:
            """Flattens categorized symbol dictionary {category: {sym: val}} -> {sym: val}."""
            return {
                sym_name: sym_val
                for sub_dict in s_dict.values()
                for sym_name, sym_val in sub_dict.items()
            }

        def _readJSON(path: str) -> dict:
            """Reads and returns a JSON dictionary from disk."""
            with open(path, "r", encoding="utf-8") as file:
                return json.load(file)

        self._warnings: list[str] = []
        self._timings: dict[str, float] = {}
        self._saved_files: list[str] = []
        self._mesh_json_pth = mesh_json_pth
        self._load_mesh_json_pth = load_mesh_json_pth
        self.float_solving = float_solving

        t_init_start = time.perf_counter()

        print(
            "=================================================================\n"
            "======================  INITIATING SYMBOLIC SOLVER  ======================\n"
            "================================================================="
        )
        print("[+] Loading input files and configuration:")

        self.mesh_json = _readJSON(mesh_json_pth)
        self.load_mesh_json = _readJSON(load_mesh_json_pth)
        self.load_mesh_full_path = load_mesh_json_pth
        self.saving_directory = saving_directory
        self.mesh_topology, self.DOF_order = _get_DOF_order()
        self.DM_fallback_limit = DM_fallback_limit
        self.SLE_solveSetting = SLE_solveSetting
        self.saveLaTeX = saveLaTeX
        self.agregate_only = agregate_only
        self.generate_txt_raport = generate_txt_raport
        self.basename = basename
        self.verbose_logs = verbose_logs

        self.full_sym_dict = _convert_floatDict_to_Rational(
            _merge_sym_dicts(
                self.mesh_json["symbol_substitutes"],
                self.load_mesh_json["load_symbol_substitutes"],
            ),
            "merged symbol dictionary",
        )
        self.agregation_symbol_dict = _convert_floatDict_to_Rational(
            agregation_symbol_dict, "custom aggregation substitution dictionary"
        )
        self.solution_symbol_dict = _parse_symbols_dict(
            _convert_floatDict_to_Rational(
                solution_symbol_dict, "custom solution substitution dictionary"
            )
        )
        self.parsed_full_sym_dict = _parse_symbols_dict(self.full_sym_dict)
        self.element_loads = _group_loads(
            main_dict=self.load_mesh_json["element_loads"], load_target="elements"
        )
        self.node_loads = _group_loads(
            main_dict=self.load_mesh_json["node_loads"], load_target="nodes"
        )
        self.nodes = {node["id"]: node for node in self.mesh_json["nodes"]}
        self.elements = {element["id"]: element for element in self.mesh_json["elements"]}
        self.materials_library = (
            self.mesh_json["user_defined_materials"] | (system_materials_dict or {})
        )
        self.cross_sections_library = _simplify_cross_section(self.mesh_json["cross_sections"])
        self.overwrite_element_length = overwrite_element_length
        self.overwrite_kirchhoff = overwrite_kirchhoff
        self.overwrite_shear_param = overwrite_shear_param
        self.local_dict = local_dict

        self.initiation_print = (
            "Solver settings:\n"
            f"  - SLE backend              : {self.SLE_solveSetting} (DM fallback limit: {self.DM_fallback_limit})\n"
            f"  - Float solving mode       : {self.float_solving}\n"
            f"  - Element length overwrite : {self.overwrite_element_length}\n"
            f"  - Kirchhoff (G) overwrite  : {self.overwrite_kirchhoff}\n"
            f"  - Shear param (Phi) overwr.: {self.overwrite_shear_param}\n"
            f"  - Aggregate only           : {self.agregate_only}\n"
            f"  - Save LaTeX / TXT report  : {self.saveLaTeX} / {self.generate_txt_raport}\n"
            f"  - Verbose loop logs        : {self.verbose_logs}\n"
        )
        print(f"\n[+] {self.initiation_print}")

        # Inicjowanie struktur agregacyjnych i wynikowych
        self.elementsAgr = {}
        self.nodesAgr = {}
        self.N_DOF = 0
        self.Red_DOF = []
        self.K_global = None
        self.K_global_subs = None
        self.K_reduced = None
        self.K_reduced_subs = None
        self.F_global = None
        self.F_global_subs = None
        self.F_reduced = None
        self.F_reduced_subs = None
        self.F_e_global = None
        self.Q_global = None
        self.Q_global_rational = None
        self.Q_reduced = None
        self.Q_reduced_rational = None
        self.Free_DOF = None
        self.R_global = None
        self.R_global_rational = None
        self.ElementsPost = {}
        self.NodesPost = {}

        self._timings["initialization"] = time.perf_counter() - t_init_start

    def _warn(self, message: str) -> None:
        """Prints a formatted warning and records it for the TXT report."""
        self._warnings.append(message)
        print(f"  [!] WARNING: {message}")

    def _sp_parse_param(
        self,
        raw_value: str | float | int,
        sym_key: str | None = None,
    ) -> sp.Expr:
        """Parses a raw value into a rational SymPy expression and substitutes unit symbols."""
        expr = sp.sympify(str(raw_value), rational=True, locals=self.local_dict)
        if sym_key:
            return expr.subs(self.full_sym_dict.get(sym_key, {}))
        return expr

    def _get_element_local_dict(self, local_element_dict: dict) -> dict:
        """Builds the local element dictionary containing element, material, and cross-section data."""
        material_dict = self.materials_library[local_element_dict["material"]]
        section_dict = (
            self.cross_sections_library[sec_id]
            if (sec_id := local_element_dict.get("section_id")) is not None
            else {}
        )
        return {
            "element": local_element_dict,
            "material": material_dict,
            "cross_section": section_dict,
        }

    def _get_element_length_theta(self, n1_id: int, n2_id: int) -> tuple[str, sp.Expr]:
        """Returns element exact length (as str) and orientation angle theta (as sp.Expr)."""
        x_1 = self._sp_parse_param(self.nodes[n1_id]["coordinates"]["X"], "length")
        z_1 = self._sp_parse_param(self.nodes[n1_id]["coordinates"]["Z"], "length")
        x_2 = self._sp_parse_param(self.nodes[n2_id]["coordinates"]["X"], "length")
        z_2 = self._sp_parse_param(self.nodes[n2_id]["coordinates"]["Z"], "length")

        dx = x_2 - x_1
        dz = z_2 - z_1

        exact_length = sp.sqrt(dx**2 + dz**2)
        theta = sp.atan2(dz, dx)

        return str(exact_length), theta

    def _manage_additional_symbols(
        self,
        e_id: int,
        el_length: str,
        el_local_dict: dict,
        G_control: bool = False,
        Phi_control: bool = False,
    ) -> tuple[str, str | bool, str | bool]:
        """Manages symbolic overrides for length (l), Kirchhoff modulus (G), and shear parameter (Phi)."""
        l = self._sp_parse_param(el_length, "length")
        G_sym: str | bool = False
        Phi_sym: str | bool = False

        if (self.overwrite_kirchhoff and G_control) or (self.overwrite_shear_param and Phi_control):
            E = self._sp_parse_param(el_local_dict["material"]["youngs_modulus"], "pressure")
            v = self._sp_parse_param(el_local_dict["material"]["poissons_ratio"], "poissons_ratio")
            G = E / (2 * (1 + v))

            if self.overwrite_kirchhoff and G_control and not (self.overwrite_shear_param and Phi_control):
                G_sym = f"G_{e_id}"
                self.full_sym_dict.setdefault("kirchhoff_modulus", {})[G_sym] = sp.Rational(str(G.evalf()))
                if G_sym in self.solution_symbol_dict:
                    self._warn(f"Symbol '{G_sym}' in solution_symbol_dict was overwritten.")
                self.solution_symbol_dict[G_sym] = G
                if self.verbose_logs:
                    print(f"      * Created {G_sym} = {G}")

            if self.overwrite_shear_param and "cross_section" in el_local_dict and Phi_control:
                sec = el_local_dict["cross_section"]
                I = self._sp_parse_param(sec["inertia_y"], "inertia_y")
                A = self._sp_parse_param(sec["area"], "area")
                beta = self._sp_parse_param(sec["shear_correction_factor"], "shear_correction_factor")

                Phi = 6 * E * I / (beta * G * A * l**2)
                Phi_sym = f"Phi_{e_id}"
                self.full_sym_dict.setdefault("shear_param", {})[Phi_sym] = sp.Rational(str(Phi.evalf()))
                if Phi_sym in self.solution_symbol_dict:
                    self._warn(f"Symbol '{Phi_sym}' in solution_symbol_dict was overwritten.")
                self.solution_symbol_dict[Phi_sym] = Phi
                if self.verbose_logs:
                    print(f"      * Created {Phi_sym} = {Phi}")

        if self.overwrite_element_length is True:
            l_sym = f"l_{e_id}"
            self.full_sym_dict.setdefault("element_length", {})[l_sym] = l
            if l_sym in self.solution_symbol_dict:
                self._warn(f"Symbol '{l_sym}' in solution_symbol_dict was overwritten.")
            self.solution_symbol_dict[l_sym] = l
            if self.verbose_logs:
                print(f"      * Created {l_sym} = {l}")
        elif isinstance(self.overwrite_element_length, str):
            L_ref = sp.Rational(str(self.full_sym_dict["length"][self.overwrite_element_length]))
            factor = l / L_ref
            l_sym = f"({factor})*{self.overwrite_element_length}"
        else:
            l_sym = el_length

        return l_sym, G_sym, Phi_sym

    def _get_element_SLE_data(
        self,
        e_id: int,
        e_type: str,
        element_local_dict: dict,
        el_length: str,
        e_theta: sp.Expr,
    ) -> tuple[sp.Matrix, sp.MatrixBase]:
        """Instantiates the element class and returns its stiffness matrix and force vector."""
        config = ELEMENT_CONFIG.get(e_type)
        if not config:
            raise ValueError(f"Unknown element type: '{e_type}'")

        l, kirchhoff, shear = self._manage_additional_symbols(
            e_id=e_id,
            el_length=el_length,
            el_local_dict=element_local_dict,
            G_control=config["G_control"],
            Phi_control=config["Phi_control"],
        )
        arg_dict = {
            "el_dict": element_local_dict,
            "sym_dict": self.agregation_symbol_dict,
            "el_length": l,
            "local_dict": self.local_dict,
        }

        additional_params = {
            "theta": e_theta,
            "overwrite_kirchhoff": kirchhoff,
            "overwrite_shear_param": shear,
        }

        for arg in config["extra_args"]:
            arg_dict[arg] = additional_params[arg]

        e_class = config["class"](**arg_dict)

        stiffness_K = getattr(e_class, config["matrix_method"])
        K_matrix = stiffness_K()

        force_F = getattr(e_class, config["force_method"])
        e_loads = self.element_loads.get(e_id, [])
        F_vector = force_F(e_loads)

        return K_matrix, F_vector

    def _assign_node_DOFs(self, n_DOFs: int, n_id: int) -> None:
        """Assigns the maximum required number of DOFs to a node in `nodesAgr`."""
        if n_id in self.nodesAgr:
            current_DOFs = self.nodesAgr[n_id].get("DOFs", 0)
            if not current_DOFs:
                self.nodesAgr[n_id]["DOFs"] = 0
            if current_DOFs < n_DOFs:
                self.nodesAgr[n_id]["DOFs"] = n_DOFs
        else:
            self.nodesAgr[n_id] = {"DOFs": n_DOFs}

    def _generate_elemental_agregation_dict(self) -> None:
        """Populates `elementsAgr` and determines DOF counts per node in `nodesAgr`."""
        print(f"[+] Generating elemental aggregation dictionary ({len(self.elements)} elements):")
        for e_id, el_dict in self.elements.items():
            e_type = el_dict["type"]
            if self.verbose_logs:
                print(f"    > Parsing element ID {e_id} ({e_type})")

            el_local_dict = self._get_element_local_dict(local_element_dict=el_dict)
            n1_id = el_dict["node_1_id"]
            n2_id = el_dict["node_2_id"]
            el_length, e_theta = self._get_element_length_theta(n1_id=n1_id, n2_id=n2_id)
            DOFpN = ELEMENT_CONFIG[e_type]["DOFpN"]

            K_matrix, F_vector = self._get_element_SLE_data(
                e_id=e_id,
                e_type=e_type,
                element_local_dict=el_local_dict,
                el_length=el_length,
                e_theta=e_theta,
            )
            self._assign_node_DOFs(n_id=n1_id, n_DOFs=DOFpN)
            self._assign_node_DOFs(n_id=n2_id, n_DOFs=DOFpN)

            self.elementsAgr[e_id] = {
                "K_e": K_matrix,
                "F_e": F_vector,
                "length": el_length,
                "nodes": [n1_id, n2_id],
                "DOFpN": DOFpN,
                "theta": e_theta,
                "type": e_type,
                "el_dict": el_local_dict,
            }
        print("  [OK] Elemental aggregation dictionary populated.\n")

    def _assign_nodeDOF_list(self, cDOF_glob: int, n_DOF: int) -> list[int]:
        """Returns 1-based global DOF IDs assigned to a node."""
        return [cDOF_glob + i for i in range(1, n_DOF + 1)]

    def _assign_constrained_DOF_list(self, n_id: int, ndof_list: list[int]) -> list[int]:
        """Returns constrained DOF IDs for a given node ID and its DOF ID list."""
        node_constraints = self.nodes[n_id]["constraint"]

        if self.mesh_topology == "GCF":
            ordered_constraints = [
                node_constraints["UX"],
                node_constraints["UZ"],
                node_constraints["RY"],
            ]
        elif self.mesh_topology == "PBA":
            ordered_constraints = [
                node_constraints["UZ"],
                node_constraints["RY"],
            ]
        else:
            raise ValueError(f"Unsupported DOF_order: {self.mesh_topology}")

        return [
            dof_id
            for dof_id, is_constrained in zip(ndof_list, ordered_constraints)
            if is_constrained
        ]

    def _get_node_load(self, n_id: int, nDOF_list: list[int]) -> sp.Matrix:
        """Returns a column vector with nodal loads matching the node's DOFs."""
        force_dict = self.agregation_symbol_dict.get("force", {})
        moment_dict = self.agregation_symbol_dict.get("moment_of_force", {})

        F_x = sp.Integer(0)
        F_z = sp.Integer(0)
        Ry = sp.Integer(0)
        By = sp.Integer(0)

        for load_dict in self.node_loads.get(n_id, []):
            F_x += sp.sympify(str(load_dict.get("X", 0)), rational=True).subs(force_dict)
            F_z += sp.sympify(str(load_dict.get("Z", 0)), rational=True).subs(force_dict)
            Ry += sp.sympify(str(load_dict.get("RY", 0)), rational=True).subs(moment_dict)

        if self.mesh_topology == "GCF":
            load_list = [F_x, F_z, Ry, By]
        elif self.mesh_topology == "PBA":
            load_list = [F_z, Ry, By]
        else:
            raise ValueError(f"Unsupported mesh topology: {self.mesh_topology}")

        nodal_loads = [[F] for F, _ in zip(load_list, nDOF_list)]
        return sp.Matrix(nodal_loads)

    def _generate_nodal_agregation_dict(self) -> None:
        """Populates `nodesAgr`, calculates total `N_DOF`, and collects `Red_DOF`."""
        print(f"[+] Generating nodal aggregation dictionary ({len(self.nodesAgr)} nodes):")
        self.nodesAgr = dict(sorted(self.nodesAgr.items()))
        for n_id, Agr_dict in self.nodesAgr.items():
            ndof = Agr_dict["DOFs"]
            dof_lst = self._assign_nodeDOF_list(cDOF_glob=self.N_DOF, n_DOF=ndof)
            n_loads = self._get_node_load(n_id=n_id, nDOF_list=dof_lst)
            constrained_dofs = self._assign_constrained_DOF_list(n_id=n_id, ndof_list=dof_lst)

            self.N_DOF += ndof
            self.Red_DOF.extend(constrained_dofs)

            Agr_dict.update(
                {
                    "DOF_list": dof_lst,
                    "F_n": n_loads,
                    "constraints": constrained_dofs,
                }
            )
            if self.verbose_logs:
                print(f"    > Node ID {n_id}: DOFs={dof_lst}, constrained={constrained_dofs}")

        self.Red_DOF = sorted(self.Red_DOF)
        print(
            f"  [OK] Nodal aggregation complete "
            f"(Total DOFs: {self.N_DOF}, Constrained: {len(self.Red_DOF)}).\n"
        )

    def _get_normal_load_ends(self, load_data: list, rational_tol: float = 1e-12) -> tuple[sp.Rational, sp.Rational]:
        """Returns normal distributed load values at xi=0+ and xi=1- as sp.Rational."""

        def _parse_and_sub(raw_val: str | float | int) -> sp.Expr:
            expr = self._sp_parse_param(raw_val)
            if isinstance(expr, sp.Basic) and expr.free_symbols:
                sym_map = {
                    s: self.parsed_full_sym_dict[s.name]
                    for s in expr.free_symbols
                    if s.name in self.parsed_full_sym_dict
                }
                if sym_map:
                    expr = expr.xreplace(sym_map)
            return _to_float_expr(expr) if self.float_solving else expr

        def _to_rational(expr: sp.Expr) -> sp.Rational:
            if isinstance(expr, sp.Basic) and expr.free_symbols:
                missing = sorted(s.name for s in expr.free_symbols)
                raise ValueError(
                    f"Unresolved symbols in distributed load '{expr}': {missing}"
                )
            if expr.is_Rational:
                return expr
            if self.float_solving:
                return _floats_to_rational(_to_float_expr(expr))
            return sp.nsimplify(expr.evalf(15), tolerance=rational_tol, rational=True)

        q_0 = sp.Float(0.0) if self.float_solving else sp.Integer(0)
        q_1 = sp.Float(0.0) if self.float_solving else sp.Integer(0)

        for load_dict in load_data:
            norm_fac = _parse_and_sub(load_dict["normal_factor"])
            if norm_fac == 0:
                continue

            base_fac = _parse_and_sub(load_dict["base_intensity"])
            if base_fac == 0:
                continue

            scale = base_fac * norm_fac
            load_type = load_dict["type"]

            if load_type == "constant":
                q_0 += scale
                q_1 += scale

            elif load_type in ("polynomial_bezier", "piecewise_linear"):
                pts = load_dict.get("points", [])
                val_0 = sp.Float(0.0) if self.float_solving else sp.Integer(0)
                val_1 = sp.Float(0.0) if self.float_solving else sp.Integer(0)

                # Granica prawostronna q(0+): ostatni punkt, dla którego t == 0
                for pt in pts:
                    if _parse_and_sub(pt["t"]) == 0:
                        val_0 = _parse_and_sub(pt["val"])
                    else:
                        break

                # Granica lewostronna q(1-): pierwszy punkt od końca, dla którego t == 1
                for pt in reversed(pts):
                    if _parse_and_sub(pt["t"]) == 1:
                        val_1 = _parse_and_sub(pt["val"])
                    else:
                        break

                q_0 += scale * val_0
                q_1 += scale * val_1

            else:
                raise ValueError(f"Unknown load type: {load_type}")

        return _to_rational(q_0), _to_rational(q_1)

    @staticmethod
    def _substitute_sparse_matrix(
        matrix: sp.SparseMatrix,
        subs_dict: dict,
        max_passes: int = 5,
    ) -> sp.SparseMatrix:
        """Fast symbol substitution for SparseMatrix using todok(), caching, and xreplace()."""
        if not subs_dict:
            return matrix.copy()

        dok = matrix.todok()
        if not dok:
            return sp.SparseMatrix(matrix.rows, matrix.cols, {})

        unique_exprs = set(dok.values())
        all_free_syms = set()
        for expr in unique_exprs:
            if isinstance(expr, sp.Basic):
                all_free_syms.update(expr.free_symbols)

        sym_map = {
            sym: subs_dict[sym.name]
            for sym in all_free_syms
            if sym.name in subs_dict
        }

        if not sym_map:
            return matrix.copy()

        # Rozwikłanie ewentualnych łańcuchów podstawień w samym sym_map (np. G_1 -> f(E, v))
        for _ in range(max_passes):
            changed = False
            for key_sym, val in list(sym_map.items()):
                if isinstance(val, sp.Basic) and val.free_symbols:
                    nested_map = {
                        s: subs_dict[s.name]
                        for s in val.free_symbols
                        if s.name in subs_dict and s.name != key_sym.name
                    }
                    if nested_map:
                        new_val = val.xreplace(nested_map)
                        if new_val != val:
                            sym_map[key_sym] = new_val
                            changed = True
            if not changed:
                break

        # Jednokrotne podstawienie dla każdego unikalnego wyrażenia w macierzy
        expr_cache = {
            expr: (
                expr.xreplace(sym_map)
                if (isinstance(expr, sp.Basic) and expr.free_symbols)
                else expr
            )
            for expr in unique_exprs
        }

        new_dok = {
            coord: new_val
            for coord, expr in dok.items()
            if (new_val := expr_cache[expr]) != 0
        }
        return sp.SparseMatrix(matrix.rows, matrix.cols, new_dok)

    def _agregate_SLE(self) -> None:
        """Aggregates global/reduced stiffness matrices and load vectors, then substitutes symbols."""
        print("[+] Aggregating global SLE matrices:")
        K_agregat = defaultdict(int)
        F_agregat = defaultdict(int)

        for e_id, el_dict in self.elementsAgr.items():
            DOFpN = el_dict["DOFpN"]
            dofs = []
            for n_id in el_dict["nodes"]:
                dofs.extend(self.nodesAgr[n_id]["DOF_list"][:DOFpN])
            self.elementsAgr[e_id]["DOFs"] = dofs

            for (i_lok, j_lok), val in el_dict["K_e"].todok().items():
                K_agregat[(dofs[i_lok] - 1, dofs[j_lok] - 1)] += val
            for (i_lok, j_lok), val in el_dict["F_e"].todok().items():
                F_agregat[(dofs[i_lok] - 1, 0)] += val

        self.F_e_global = sp.SparseMatrix(self.N_DOF, 1, dict(F_agregat))
        print("  - Aggregated F_e_global")

        for n_dict in self.nodesAgr.values():
            dofs = n_dict["DOF_list"]
            for (i_lok, j_lok), val in n_dict["F_n"].todok().items():
                F_agregat[(dofs[i_lok] - 1, 0)] += val

        self.K_global = sp.SparseMatrix(self.N_DOF, self.N_DOF, dict(K_agregat))
        print(f"  - Aggregated K_global ({self.N_DOF}x{self.N_DOF}, nnz={self.K_global.nnz()})")
        self.F_global = sp.SparseMatrix(self.N_DOF, 1, dict(F_agregat))
        print(f"  - Aggregated F_global ({self.N_DOF}x1, nnz={self.F_global.nnz()})")

        self.Red_DOF = {dof - 1 for dof in self.Red_DOF}
        self.Free_DOF = sorted([i for i in range(self.N_DOF) if i not in self.Red_DOF])
        self.Red_DOF = list(self.Red_DOF)

        self.K_reduced = self.K_global.extract(self.Free_DOF, self.Free_DOF)
        print(f"  - Extracted K_reduced ({len(self.Free_DOF)}x{len(self.Free_DOF)})")
        self.F_reduced = self.F_global.extract(self.Free_DOF, [0])
        print(f"  - Extracted F_reduced ({len(self.Free_DOF)}x1)")

        if self.agregate_only:
            print("  [OK] Aggregation complete (agregate_only=True).\n")
            return

        def _convert_matrix(convertion_dict: dict) -> None:
            t_subs_start = time.perf_counter()
            if self.float_solving:
                active_dict = {k: _to_float_expr(v) for k, v in convertion_dict.items()}
                print("  - Substituting symbols into K_global (float mode)...")
                self.K_global_subs = _to_float_expr(
                    self._substitute_sparse_matrix(self.K_global, active_dict)
                )
            else:
                print("  - Substituting symbols into K_global...")
                self.K_global_subs = self._substitute_sparse_matrix(self.K_global, convertion_dict)
            self.K_reduced_subs = self.K_global_subs.extract(self.Free_DOF, self.Free_DOF)
            print("    > K_global_subs & K_reduced_subs ready")

            if self.float_solving:
                print("  - Substituting symbols into F_global (float mode)...")
                self.F_global_subs = _to_float_expr(
                    self._substitute_sparse_matrix(self.F_global, active_dict)
                )
            else:
                print("  - Substituting symbols into F_global...")
                self.F_global_subs = self._substitute_sparse_matrix(self.F_global, convertion_dict)
            self.F_reduced_subs = self.F_global_subs.extract(self.Free_DOF, [0])
            print("    > F_global_subs & F_reduced_subs ready")
            self._timings["matrix_substitution"] = time.perf_counter() - t_subs_start

        if self.SLE_solveSetting == "DM":
            _convert_matrix(self.solution_symbol_dict)
        elif self.SLE_solveSetting == "LU":
            _convert_matrix(self.parsed_full_sym_dict)
        else:
            self._warn(
                f"Unknown SLE_solveSetting '{self.SLE_solveSetting}', falling back to DM substitution."
            )
            _convert_matrix(self.solution_symbol_dict)

        print("  [OK] Global SLE aggregation and substitution complete.\n")

    def _solve_SLE_LU(self) -> None:
        """Solves the reduced SLE using standard SymPy LUsolve."""
        print(f"[+] Solving SLE (Backend: LU | float_solving={self.float_solving}):")

        if self.float_solving:
            K_mat = _to_float_expr(sp.Matrix(self.K_reduced_subs))
            F_mat = _to_float_expr(sp.Matrix(self.F_reduced_subs))

            print("  - Running LUsolve on reduced system (float mode)...")
            self.Q_reduced = K_mat.LUsolve(F_mat)

            print("  - Computing support reactions (float mode)...")
            K_Rs = _to_float_expr(sp.Matrix(self.K_global_subs.extract(self.Red_DOF, self.Free_DOF)))
            F_Rs = _to_float_expr(sp.Matrix(self.F_global_subs.extract(self.Red_DOF, [0])))
            R_fixed = K_Rs * self.Q_reduced - F_Rs
        else:
            def _to_rational_expr(expr, tol=1e-12):
                e = sp.sympify(expr)
                if e.is_number:
                    return e if e.is_Rational else sp.nsimplify(e, rational=True, tolerance=tol)
                if not e.free_symbols:
                    return sp.nsimplify(e, rational=True, tolerance=tol)

                subs_map = {
                    sub: sp.nsimplify(sub, rational=True, tolerance=tol)
                    for sub in sp.preorder_traversal(e)
                    if sub.is_number and not sub.is_Rational and not sub.free_symbols
                }
                return e.xreplace(subs_map) if subs_map else e

            K_mat = sp.Matrix(self.K_reduced_subs).applyfunc(_to_rational_expr)
            F_mat = sp.Matrix(self.F_reduced_subs).applyfunc(_to_rational_expr)

            print("  - Running LUsolve on reduced system...")
            self.Q_reduced = K_mat.LUsolve(F_mat).applyfunc(sp.cancel)

            print("  - Computing support reactions...")
            K_Rs = sp.Matrix(self.K_global_subs.extract(self.Red_DOF, self.Free_DOF)).applyfunc(_to_rational_expr)
            F_Rs = sp.Matrix(self.F_global_subs.extract(self.Red_DOF, [0])).applyfunc(_to_rational_expr)
            R_fixed = (K_Rs * self.Q_reduced - F_Rs).applyfunc(sp.cancel)

        self.Q_global = sp.zeros(self.N_DOF, 1)
        self.R_global = sp.zeros(self.N_DOF, 1)

        for idx, dof in enumerate(self.Free_DOF):
            self.Q_global[dof] = self.Q_reduced[idx]

        for idx, dof in enumerate(self.Red_DOF):
            self.R_global[dof] = R_fixed[idx]

        if self.float_solving:
            self.Q_global_rational = _floats_to_rational(self.Q_global)
            self.R_global_rational = _floats_to_rational(self.R_global)
        else:
            self.Q_global_rational = self.Q_global.subs(self.parsed_full_sym_dict)
            self.R_global_rational = self.R_global.subs(self.parsed_full_sym_dict)

        print("  [OK] SLE solved (LU).\n")

    def _solve_SLE_DM(self) -> None:
        """Solves the reduced SLE using SymPy DomainMatrix."""
        fallback_limit = self.DM_fallback_limit
        print(f"[+] Solving SLE (Backend: DomainMatrix | float_solving={self.float_solving}):")

        if self.float_solving:
            K_dense = _to_float_expr(sp.Matrix(self.K_reduced_subs))
            F_dense = _to_float_expr(sp.Matrix(self.F_reduced_subs))

            dM_K = K_dense.to_DM().to_field()
            dM_F = F_dense.to_DM().to_field()
            dM_K, dM_F = dM_K.unify(dM_F)

            print("  - Running DomainMatrix LU solve (float mode)...")
            self.Q_reduced = dM_K.lu_solve(dM_F).to_Matrix()

            print("  - Computing support reactions (float mode)...")
            K_Rs = _to_float_expr(sp.Matrix(self.K_global_subs.extract(self.Red_DOF, self.Free_DOF)))
            F_Rs = _to_float_expr(sp.Matrix(self.F_global_subs.extract(self.Red_DOF, [0])))
            R_fixed = K_Rs * self.Q_reduced - F_Rs

            self.Q_global = sp.zeros(self.N_DOF, 1)
            self.R_global = sp.zeros(self.N_DOF, 1)

            for idx, dof in enumerate(self.Free_DOF):
                self.Q_global[dof] = self.Q_reduced[idx]

            for idx, dof in enumerate(self.Red_DOF):
                self.R_global[dof] = R_fixed[idx]

            print("  - Converting float solutions back to sp.Rational...")
            self.Q_global_rational = _floats_to_rational(self.Q_global)
            self.R_global_rational = _floats_to_rational(self.R_global)
            print("  [OK] SLE solved (DomainMatrix, float mode).\n")
            return

        def _irrationals_to_rational(mat, tolerance=1e-10):
            return mat.applyfunc(
                lambda expr: sp.sympify(expr).replace(
                    lambda x: x.is_number and not x.is_Rational,
                    lambda x: sp.nsimplify(str(x.evalf()), tolerance=tolerance, rational=True),
                )
            )

        def _prepare_for_dm(mat):
            expr = mat
            back_subs = []

            # 1. Wykrycie unikalnych argumentów nieobliczonych funkcji trygonometrycznych
            trig_args = sorted(
                {f.args[0] for f in expr.atoms(sp.sin, sp.cos, sp.tan)},
                key=str,
            )

            if len(trig_args) >= fallback_limit:
                self._warn(
                    f"Numerical fallback activated: detected {len(trig_args)} "
                    f"incommensurable angles (limit: {fallback_limit}). "
                    f"Evaluating irrational constants to simple fractions."
                )
                return _irrationals_to_rational(mat), [], True

            if trig_args:
                trig_subs = {}
                for idx, arg in enumerate(trig_args):
                    t = sp.Dummy(f"tan_half_{idx}")
                    trig_subs[sp.sin(arg)] = 2 * t / (1 + t**2)
                    trig_subs[sp.cos(arg)] = (1 - t**2) / (1 + t**2)
                    trig_subs[sp.tan(arg)] = 2 * t / (1 - t**2)
                    back_subs.append((t, sp.tan(arg / 2)))
                expr = expr.subs(trig_subs)

            # 2. Rozkład pierwiastków z liczb złożonych na czynniki pierwsze
            radicals = {
                a
                for a in expr.atoms(sp.Pow)
                if a.base.is_Integer and a.base > 1 and a.exp.is_Rational and not a.exp.is_Integer
            }
            if radicals:
                prime_split_subs = {}
                for r in radicals:
                    factors = sp.factorint(int(r.base))
                    if len(factors) > 1 or next(iter(factors.values())) > 1:
                        prime_split_subs[r] = sp.Mul(
                            *[sp.Pow(sp.Integer(p), k * r.exp) for p, k in factors.items()]
                        )
                if prime_split_subs:
                    expr = expr.subs(prime_split_subs)

            # 3. Podmiana pozostałych pierwiastków (w tym zagnieżdżonych) od wewnątrz na zewnątrz
            idx = 0
            while True:
                nested = sorted(
                    {
                        a
                        for a in expr.atoms(sp.Pow)
                        if a.exp.is_Rational
                        and not a.exp.is_Integer
                        and not a.base.atoms(sp.Pow)
                    },
                    key=str,
                )
                if not nested:
                    break

                step_subs = {}
                for r in nested:
                    pos_rad = sp.Pow(r.base, -r.exp) if r.exp < 0 else r
                    if pos_rad not in step_subs:
                        d = sp.Dummy(f"rad_{idx}")
                        idx += 1
                        step_subs[pos_rad] = d
                        back_subs.append((d, pos_rad))
                    if r.exp < 0:
                        step_subs[r] = 1 / step_subs[pos_rad]

                if len(back_subs) >= fallback_limit:
                    self._warn(
                        f"Numerical fallback activated: detected {len(back_subs)} "
                        f"independent algebraic/trigonometric generators (limit: {fallback_limit}). "
                        f"Evaluating irrational constants to simple fractions."
                    )
                    return _irrationals_to_rational(mat), [], True

                expr = expr.subs(step_subs)

            back_subs.reverse()
            return expr, back_subs, False

        K_dense = sp.Matrix(self.K_reduced_subs)
        F_dense = sp.Matrix(self.F_reduced_subs)

        combined = sp.BlockMatrix([[K_dense, F_dense]]).as_explicit()
        combined_poly, back_subs, used_fallback = _prepare_for_dm(combined)

        n = K_dense.rows
        K_poly = combined_poly[:, :n]
        F_poly = combined_poly[:, n:]

        dM_K = K_poly.to_DM().to_field()
        dM_F = F_poly.to_DM().to_field()
        dM_K, dM_F = dM_K.unify(dM_F)

        print("  - Running DomainMatrix LU solve...")
        Q_red = dM_K.lu_solve(dM_F).to_Matrix()

        print("  - Refining displacements and computing reactions...")
        if not used_fallback and back_subs:
            Q_red = Q_red.subs(back_subs).applyfunc(lambda x: sp.radsimp(sp.trigsimp(x)))

        self.Q_reduced = Q_red

        K_Rs = sp.Matrix(self.K_global_subs.extract(self.Red_DOF, self.Free_DOF))
        F_Rs = sp.Matrix(self.F_global_subs.extract(self.Red_DOF, [0]))

        if used_fallback:
            R_fixed = _irrationals_to_rational(K_Rs * self.Q_reduced - F_Rs)
        else:
            R_fixed = (K_Rs * self.Q_reduced - F_Rs).applyfunc(sp.cancel)
            if back_subs:
                R_fixed = R_fixed.applyfunc(lambda x: sp.radsimp(sp.trigsimp(x)))

        self.Q_global = sp.zeros(self.N_DOF, 1)
        self.R_global = sp.zeros(self.N_DOF, 1)

        for idx, dof in enumerate(self.Free_DOF):
            self.Q_global[dof] = self.Q_reduced[idx]

        for idx, dof in enumerate(self.Red_DOF):
            self.R_global[dof] = R_fixed[idx]

        print("  - Substituting full symbols to obtain rational solutions...")
        self.Q_global_rational = self.Q_global.subs(self.parsed_full_sym_dict)
        self.R_global_rational = self.R_global.subs(self.parsed_full_sym_dict)
        print("  [OK] SLE solved (DomainMatrix).\n")

    @staticmethod
    def _convert_spMatrix_to_list(matrix: sp.MatrixBase) -> list[list[str]]:
        return [[str(el) for el in row] for row in matrix.tolist()]

    def _form_elemental_post(self) -> None:
        """Generates final post-processing data for all elements in `self.ElementsPost`."""
        print(f"[+] Generating elemental post-processing data ({len(self.elementsAgr)} elements):")

        def _get_elementExprs(
            e_type: str,
            e_theta: sp.Expr,
            el_length: str,
            load_data: list,
            el_dict: dict,
            q_eG: sp.MatrixBase,
            xi: sp.Symbol,
        ) -> tuple[sp.Matrix, sp.MatrixBase, sp.MatrixBase, dict]:
            config = ELEMENT_CONFIG[e_type]
            arg_dict = {
                "el_dict": el_dict,
                "sym_dict": self.full_sym_dict,
                "el_length": el_length,
                "local_dict": self.local_dict,
            }

            additional_params = {
                "theta": e_theta,
                "overwrite_kirchhoff": False,
                "overwrite_shear_param": False,
            }

            for arg in config["extra_args"]:
                arg_dict[arg] = additional_params[arg]

            raw_element = config["class"](**arg_dict)
            calc_element = _FloatElementProxy(raw_element) if self.float_solving else raw_element
            simplify_fn = (lambda x: x) if self.float_solving else sp.simplify

            K_e = calc_element.stiffness_matrix()

            if config["matrix_method"] == "stiffness_matrix":
                F_e_loc = calc_element.distributed_load_vector(load_data)
                q_e_loc = q_eG
            elif config["matrix_method"] == "global_stiffness_matrix":
                t_k = calc_element.transformation_matrix()
                F_e_loc = calc_element.distributed_load_vector(load_data)
                q_e_loc = t_k * q_eG
            else:
                self._warn(f"POSTPROCESSOR: Unknown local force vector method for '{e_type}'.")
                return K_e, None, None, {}

            if self.verbose_logs:
                print("      * Imported local K_e and transformed F_e, q_e")

            base_distributions = {}
            sym_distributions = {}

            for param_name in config["post_calculations"]:
                expr = sp.collect(sp.expand(config[param_name](calc_element, q_e_loc, xi)), xi)
                sym_distributions[param_name] = expr
                out_expr = _floats_to_rational(expr) if self.float_solving else expr
                base_distributions[param_name] = str(out_expr)
                if self.verbose_logs:
                    print(f"      * Calculated {param_name}")

            for param_name in config["post_strain_calculations"]:
                expr = sp.collect(
                    sp.expand(config[param_name](calc_element, sym_distributions, simplify_fn)), xi
                )
                sym_distributions[param_name] = expr
                out_expr = _floats_to_rational(expr) if self.float_solving else expr
                base_distributions[param_name] = str(out_expr)
                if self.verbose_logs:
                    print(f"      * Calculated {param_name}")

            if self.float_solving:
                K_e = _floats_to_rational(K_e)
                F_e_loc = _floats_to_rational(F_e_loc)
                q_e_loc = _floats_to_rational(q_e_loc)

            return K_e, F_e_loc, q_e_loc, base_distributions

        xi = sp.Symbol("xi", real=True)
        q_source = self.Q_global if self.float_solving else self.Q_global_rational

        for e_id, e_dict in self.elementsAgr.items():
            if self.verbose_logs:
                print(f"    > Post-processing element ID {e_id} ({e_dict['type']})")

            e_type = e_dict["type"]
            e_theta = e_dict["theta"]
            e_length = e_dict["length"]
            el_dict = e_dict["el_dict"]
            dofs = e_dict["DOFs"]

            q_0, q_1 = self._get_normal_load_ends(self.element_loads.get(e_id, []))

            q_eG = q_source.extract([dof - 1 for dof in dofs], [0])
            if self.float_solving:
                q_eG = _to_float_expr(q_eG)

            K_e, F_e, q_e, basic_post_calcs = _get_elementExprs(
                e_type=e_type,
                e_theta=e_theta,
                el_length=e_length,
                el_dict=el_dict,
                load_data=self.element_loads.get(e_id, []),
                q_eG=q_eG,
                xi=xi,
            )
            F_e_out = F_e if self.float_solving else sp.simplify(F_e)

            self.ElementsPost[e_id] = {
                "type": e_type,
                "stiffness_matrix": self._convert_spMatrix_to_list(K_e),
                "displacement": self._convert_spMatrix_to_list(q_e),
                "force_vec": self._convert_spMatrix_to_list(F_e_out),
                "nodes": e_dict["nodes"],
                "DOFs": dofs,
                "length": str(e_length),
                "length_float": float(sp.sympify(e_length).evalf()),
                "theta": str(e_theta),
                "theta_float": float(sp.sympify(e_theta).evalf()),
                "element_mesh_params": el_dict,
                "distribution_ends_norm": {"q_0": str(q_0), "q_1": str(q_1)},
                "basic_post_calcs": basic_post_calcs,
            }
        print("  [OK] Elemental post-processing complete.\n")

    def _form_nodal_post(self) -> None:
        """Generates final post-processing data for all nodes in `self.NodesPost`."""
        print(f"[+] Generating nodal post-processing data ({len(self.nodesAgr)} nodes):")
        for n_id, n_dict in self.nodesAgr.items():
            dofs = n_dict["DOF_list"]
            q_n = list((self.Q_global_rational.extract([dof - 1 for dof in dofs], [0])))
            F_n_raw = n_dict["F_n"].subs(self.parsed_full_sym_dict)
            if self.float_solving:
                F_n_raw = _floats_to_rational(_to_float_expr(F_n_raw))
            F_n = self._convert_spMatrix_to_list(F_n_raw)
            displacement_dict = {
                dof_name: str(q_val) for q_val, dof_name in zip(q_n, self.DOF_order)
            }

            self.NodesPost[n_id] = {
                "displacement": displacement_dict,
                "force_vec": F_n,
                "DOFs": dofs,
            }
            if self.verbose_logs:
                print(f"    > Post-processed node ID {n_id}")
        print("  [OK] Nodal post-processing complete.\n")

    @staticmethod
    def _writeJSON(file_pth: str, data_to_save: dict, indent: int = 4) -> None:
        with open(file_pth, "w", encoding="utf-8") as json_file:
            json.dump(data_to_save, json_file, indent=indent, ensure_ascii=False)

    @staticmethod
    def _adjust_filename(file_pth: str, suffix: str = "") -> str:
        if not os.path.exists(f"{file_pth}{suffix}"):
            return f"{file_pth}{suffix}"

        base, ext = os.path.splitext(file_pth)
        i = 1
        while True:
            new_pth = f"{base}_{i}{suffix}{ext}"
            if not os.path.exists(new_pth):
                print(f"  - Path exists, renamed to: {os.path.basename(new_pth)}")
                return new_pth
            i += 1

    def _write_LaTeX(self) -> None:
        """Exports symbolic matrices and solutions as LaTeX strings to JSON."""
        print("[+] Exporting LaTeX JSON:")
        LaTeX_pth = os.path.join(self.saving_directory, rf"{self.basename}_LaTeX.json")
        LaTeX_pth = self._adjust_filename(LaTeX_pth)

        print("  - Converting SymPy expressions to LaTeX...")
        if self.agregate_only:
            dump = {
                "K_global": sp.latex(self.K_global),
                "K_reduced": sp.latex(self.K_reduced),
                "F_global": sp.latex(self.F_global),
                "F_reduced": sp.latex(self.F_reduced),
            }
        else:
            dump = {
                "K_global": sp.latex(self.K_global),
                "K_reduced": sp.latex(self.K_reduced),
                "F_global": sp.latex(self.F_global),
                "F_reduced": sp.latex(self.F_reduced),
                "K_global_subs": sp.latex(self.K_global_subs),
                "F_global_subs": sp.latex(self.F_global_subs),
                "K_reduced_subs": sp.latex(self.K_reduced_subs),
                "F_reduced_subs": sp.latex(self.F_reduced_subs),
                "Q_global": sp.latex(self.Q_global),
                "Q_global_rational": sp.latex(self.Q_global_rational),
            }

        self._writeJSON(file_pth=LaTeX_pth, data_to_save=dump, indent=4)
        self._saved_files.append(LaTeX_pth)
        print(f"  [OK] Saved LaTeX JSON at:\n > {LaTeX_pth}\n")

    def _write_Solution(self) -> None:
        """Saves post-processed nodal and elemental results to `{basename}_Smsh.json`."""
        print("[+] Exporting Solution JSON:")
        solution_pth = os.path.join(self.saving_directory, rf"{self.basename}_Smsh.json")
        solution_pth = self._adjust_filename(solution_pth)

        # przygotowanie słownika symboli:
        full_sym_json = {}
        for sym, rat_val in self.parsed_full_sym_dict.items():
            full_sym_json[sym] = str(rat_val)

        full_sym_segregaged = {}
        for sym_type, sym_dict in self.full_sym_dict.items():
            full_sym_segregaged[sym_type] = {}
            for sym, sym_val in sym_dict.items():
                full_sym_segregaged[sym_type][sym] = str(sym_val)

        summary_dict = self.load_mesh_json["load_summary"]
        del summary_dict["load_name"]
        summary_dict["load_mesh"] = os.path.basename(self.load_mesh_full_path)

        dump = {
            "solution_summary": summary_dict,
            "symbol_substitutes": full_sym_json,
            "symbol_substitutes_segregated": full_sym_segregaged,
            "elements_post": self.ElementsPost,
            "nodes_post": self.NodesPost,
        }
        self._writeJSON(file_pth=solution_pth, data_to_save=dump, indent=4)
        self._saved_files.append(solution_pth)
        print(f"  [OK] Saved Solution JSON at:\n > {solution_pth}\n")

    def _write_raport(self) -> None:
        """Saves a detailed verification report to `{basename}_raport.txt`."""
        print("[+] Generating TXT verification report:")
        raport_pth = os.path.join(self.saving_directory, rf"{self.basename}_raport.txt")
        raport_pth = self._adjust_filename(raport_pth)

        def _fmt_nested_dict(d: dict) -> list[str]:
            if not d:
                return ["  (empty)"]
            lines = []
            for cat, entries in d.items():
                lines.append(f"  [{cat}]")
                if not entries:
                    lines.append("    (empty)")
                else:
                    for k, v in entries.items():
                        lines.append(f"    - {k} = {v}")
            return lines

        def _fmt_flat_dict(d: dict) -> list[str]:
            if not d:
                return ["  (empty)"]
            return [f"  - {k} = {v}" for k, v in d.items()]

        sep = "=" * 72
        subsep = "-" * 72
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        free_1b = [d + 1 for d in self.Free_DOF] if self.Free_DOF is not None else []
        red_1b = sorted([d + 1 for d in self.Red_DOF]) if self.Red_DOF else []

        lines = [
            sep,
            "SYMBOLIC FEA SOLVER - VERIFICATION REPORT",
            sep,
            f"Generated at         : {timestamp}",
            f"Basename             : {self.basename}",
            f"Mesh JSON            : {self._mesh_json_pth}",
            f"Load Mesh JSON       : {self._load_mesh_json_pth}",
            f"Saving directory     : {self.saving_directory}",
            "",
            subsep,
            "1. SOLVER SETTINGS",
            subsep,
            f"  - Mesh topology            : {self.mesh_topology} (DOF order: {self.DOF_order})",
            f"  - SLE solve setting        : {self.SLE_solveSetting}",
            f"  - Float solving mode       : {self.float_solving}",
            f"  - DM fallback limit        : {self.DM_fallback_limit}",
            f"  - Overwrite element length : {self.overwrite_element_length}",
            f"  - Overwrite Kirchhoff (G)  : {self.overwrite_kirchhoff}",
            f"  - Overwrite shear (Phi)    : {self.overwrite_shear_param}",
            f"  - Aggregate only           : {self.agregate_only}",
            f"  - Save LaTeX               : {self.saveLaTeX}",
            f"  - Verbose logs             : {self.verbose_logs}",
            "",
            subsep,
            "2. MODEL & SLE SUMMARY",
            subsep,
            f"  - Nodes count              : {len(self.nodes)} (aggregated: {len(self.nodesAgr)})",
            f"  - Elements count           : {len(self.elements)} (aggregated: {len(self.elementsAgr)})",
            f"  - Total DOFs (N_DOF)       : {self.N_DOF}",
            f"  - Free DOFs count          : {len(free_1b)}",
            f"  - Constrained DOFs count   : {len(red_1b)}",
            f"  - Free DOFs (1-based)      : {free_1b}",
            f"  - Red DOFs  (1-based)      : {red_1b}",
            f"  - K_global nnz             : {self.K_global.nnz() if self.K_global is not None else 'N/A'}",
            f"  - K_global_subs nnz        : {self.K_global_subs.nnz() if self.K_global_subs is not None else 'N/A'}",
            "",
            subsep,
            "3. EXECUTION TIMINGS",
            subsep,
        ]
        for stage, elapsed in self._timings.items():
            lines.append(f"  - {stage:<26}: {elapsed:.4f} s")

        lines += [
            "",
            subsep,
            "4. FULL SYMBOL DICTIONARY (full_sym_dict)",
            subsep,
            *_fmt_nested_dict(self.full_sym_dict),
            "",
            subsep,
            "5. AGGREGATION SYMBOL DICTIONARY (agregation_symbol_dict)",
            subsep,
            *_fmt_nested_dict(self.agregation_symbol_dict),
            "",
            subsep,
            "6. SOLUTION SYMBOL DICTIONARY (solution_symbol_dict)",
            subsep,
            *_fmt_flat_dict(self.solution_symbol_dict),
            "",
            subsep,
            "7. NODAL AGGREGATION SUMMARY (nodesAgr)",
            subsep,
            f"  {'Node ID':<10} {'DOFs':<6} {'Global DOF IDs':<22} {'Constrained DOFs'}",
        ]
        for n_id, n_data in self.nodesAgr.items():
            lines.append(
                f"  {str(n_id):<10} {str(n_data.get('DOFs')):<6} "
                f"{str(n_data.get('DOF_list')):<22} {str(n_data.get('constraints'))}"
            )

        lines += [
            "",
            subsep,
            "8. ELEMENTAL AGGREGATION SUMMARY (elementsAgr)",
            subsep,
            f"  {'Elem ID':<9} {'Type':<24} {'Nodes':<12} {'DOFpN':<7} {'Global DOFs':<24} {'Length':<14} {'Theta'}",
        ]
        for e_id, e_data in self.elementsAgr.items():
            lines.append(
                f"  {str(e_id):<9} {str(e_data.get('type')):<24} "
                f"{str(e_data.get('nodes')):<12} {str(e_data.get('DOFpN')):<7} "
                f"{str(e_data.get('DOFs')):<24} {str(e_data.get('length')):<14} {str(e_data.get('theta'))}"
            )

        lines += [
            "",
            subsep,
            "9. WARNINGS",
            subsep,
        ]
        if self._warnings:
            for idx, w in enumerate(self._warnings, 1):
                lines.append(f"  {idx}. {w}")
        else:
            lines.append("  None")

        lines += [
            "",
            subsep,
            "10. GENERATED OUTPUT FILES",
            subsep,
        ]
        for f_pth in self._saved_files:
            lines.append(f"  - {f_pth}")
        lines.append(f"  - {raport_pth}")
        lines.append(sep)

        with open(raport_pth, "w", encoding="utf-8") as report_file:
            report_file.write("\n".join(lines) + "\n")

        self._saved_files.append(raport_pth)
        print(f"  [OK] Saved TXT report at:\n > {raport_pth}\n")

    def _create_directory(self) -> None:
        print("[+] Creating solution directory:")
        base_dir = os.path.join(self.saving_directory, f"{self.basename}")
        self.saving_directory = self._adjust_filename(file_pth=base_dir, suffix="_res")
        os.makedirs(self.saving_directory)
        print(f"  [OK] Created directory: {os.path.basename(self.saving_directory)}\n")

    def solve(self) -> None:
        """Executes the full symbolic FEA workflow: aggregation, SLE solve, post-processing, and export."""
        t_total_start = time.perf_counter()

        print(
            "=================================================================\n"
            "========================  SOLVER WORKFLOW RUN  =======================\n"
            "=================================================================\n"
        )

        t0 = time.perf_counter()
        self._generate_elemental_agregation_dict()
        self._timings["elemental_aggregation"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        self._generate_nodal_agregation_dict()
        self._timings["nodal_aggregation"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        self._agregate_SLE()
        self._timings["sle_aggregation_total"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        self._create_directory()

        if self.agregate_only:
            self._write_LaTeX()
            self._timings["total_solve"] = time.perf_counter() - t_total_start
            if self.generate_txt_raport:
                self._write_raport()
            print("=================  WORKFLOW FINISHED (AGG ONLY)  ================")
            return

        t0 = time.perf_counter()
        try:
            if self.SLE_solveSetting == "DM":
                self._solve_SLE_DM()
            elif self.SLE_solveSetting == "LU":
                self._solve_SLE_LU()
            self._timings["sle_solve"] = time.perf_counter() - t0
        except Exception as ex:
                print("ERROR:\n"
                  "  [o] UNABLE TO SOLVE SLE \n")
                print(f"  > {ex}")
                print(
                    "=================================================================\n"
                    f"==========================   SOLVER FAILED!  ==========================\n"
                    "================================================================="
                        )
                return

        t0 = time.perf_counter()
        self._form_elemental_post()
        self._timings["elemental_post"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        self._form_nodal_post()
        self._timings["nodal_post"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        self._write_Solution()

        if self.saveLaTeX:
            self._write_LaTeX()
        self._timings["export_outputs"] = time.perf_counter() - t0

        total_solve_time = time.perf_counter() - t_total_start
        self._timings["total_solve"] = total_solve_time
        if self.generate_txt_raport:
            self._write_raport()
        print(f"[=] Total solve time: {total_solve_time} s.")

        print(
            "=================================================================\n"
            f"==========================  SOLVER FINISHED ==========================\n"
            "================================================================="
        )



if __name__ == "__main__":
    sympy_LOCAL = {
        "I": sp.Symbol("I"),          # moment bezwładności (zamiast jednostki urojonej i)
        "E": sp.Symbol("E"),          # moduł Younga (zamiast liczby Eulera e)
        "S": sp.Symbol("S"),          # pole przekroju (zamiast singletonów sympy.S)
        "Q": sp.Symbol("Q"),          # obciążenie ciągłe / siła (zamiast AssumptionKeys)
        "N": sp.Symbol("N"),          # siła normalna (zamiast funkcji ewaluacji N())
        "O": sp.Symbol("O"),          # notacja dużego O (zamiast sympy.O)
        "C": sp.Symbol("C"),          # stała / sztywność
        "Beta": sp.Symbol("Beta"),    # funkcja specjalna Beta Eulera
        "beta": sp.Symbol("beta"),    # kąt / współczynnik (zamiast funkcji Beta)
        "gamma": sp.Symbol("gamma"),  # ciężar właściwy / kąt (zamiast funkcji Gamma)
        "Gamma": sp.Symbol("Gamma"),  # funkcja specjalna Gamma Eulera
        "zeta": sp.Symbol("zeta"),    # współrzędna / tłumienie (zamiast funkcji dzeta Riemanna)
    }

        # Słowniki materiałów:
    system_materials = {
                    # --- STEELS ---
                    "steel_S235": {
                        "name": "Structural steel S235",
                        "youngs_modulus": 210e9,       # 210 GPa
                        "poissons_ratio": 0.30,
                        "density": 7850,                # kg/m³
                    },
                    "steel_S355": {
                        "name": "Structural steel S355",
                        "youngs_modulus": 210e9,       # 210 GPa
                        "poissons_ratio": 0.30,
                        "density": 7850,                # kg/m³
                    },
                    "steel_304": {
                        "name": "Stainless steel 304 (AISI 304)",
                        "youngs_modulus": 200e9,       # 200 GPa
                        "poissons_ratio": 0.29,
                        "density": 7910,                # kg/m³
                    },

                    # --- LIGHT METALS ---
                    "aluminium_6061": {
                        "name": "Aluminium 6061-T6",
                        "youngs_modulus": 69e9,        # 69 GPa
                        "poissons_ratio": 0.33,
                        "density": 2700,                # kg/m³
                    },
                    "duralumin": {
                        "name": "Duralumin (dural)",
                        "youngs_modulus": 62.43e9,     # 62.43 GPa
                        "poissons_ratio": 0.35,
                        "density": 2787,                # kg/m³
                    },

                    # --- WOOD ---
                    "spruce_wood": {
                        "name": "Spruce wood (along grain)",
                        "youngs_modulus": 11.5e9,      # 11.5 GPa
                        "poissons_ratio": 0.37,
                        "density": 450,                 # kg/m³
                    },

                    # --- CONCRETE ---
                    "concrete": {
                        "name": "Structural concrete",
                        "youngs_modulus": 30e9,        # 30 GPa
                        "poissons_ratio": 0.20,
                        "density": 2400,                # kg/m³
                    },

                    # --- POLYMERS / PLASTICS ---
                    "abs_plastic": {
                        "name": "ABS (Acrylonitrile Butadiene Styrene)",
                        "youngs_modulus": 2.3e9,       # 2.3 GPa
                        "poissons_ratio": 0.35,
                        "density": 1040,                # kg/m³
                    },
                    "polyamide_pa6": {
                        "name": "Polyamide PA6 (Nylon 6)",
                        "youngs_modulus": 2.8e9,       # 2.8 GPa
                        "poissons_ratio": 0.36,
                        "density": 1150,                # kg/m³
                    },
                    "pom": {
                        "name": "POM (Polyoxymethylene)",
                        "youngs_modulus": 2.9e9,       # 2.9 GPa
                        "poissons_ratio": 0.37,
                        "density": 1420,                # kg/m³
                    }
                }
        

    msh_subs = {
            "length": {
                "cm": 0.01,
                "m": 1,
            },
            "poissons_ratio": {
                "v": 0.3
            },
            "shear_correction_factor": {
                "beta": 0.4408
            },
            "area": {
                "A": 0.000375
            },
            "density": {
                "d": 7850.0
            },
            "force": {
                "F": 500.0
            },
            "moment_of_force": {
                "R": 500.0
            },
            "distributed_load": {
                "Q": 1000.0
            },
            "dimensionless": {
                "u": 0.5
            },
            "angle": {
                "angle": 30.0
            }
        }

    solution_subs = {
            "length": {
                "cm": 0.01,
                "m": 1,
                "l": 1
            },
            "zuravsky_static_y": {
                "S_y": 1.983403e-06
            },
            "pressure": {
                "E": 210000000000.0
            },
            "poissons_ratio": {
                "v": 0.3
            },
            "inertia_y": {
                "I_y": 5.561458333e-08
            },
            "shear_correction_factor": {
                "beta": 0.4408
            },
            "area": {
                "A": 0.000375
            },
            "density": {
                "d": 7850.0
            },
            "force": {
                "F": 500.0
            },
            "moment_of_force": {
                "R": 500.0
            },
            "distributed_load": {
                "Q": 1000.0
            },
            "dimensionless": {
                "u": 0.5
            },
            "angle": {
                "angle": 30.0
            }
        }



    # pobranie pliku:
    code_path = os.getcwd()
    code_dir_path = os.path.dirname(code_path)
    main_dir = os.path.dirname(code_path)
    prj_path = os.path.join(main_dir, r"Projects (not program files)/a_SymFEAprj")


    mesh_pth = os.path.join(prj_path, r"GCF/2N6DOF_T_EX_msh.json")
    load_pth = os.path.join(prj_path, r"Loads/GCF_Lmsh.json")
    result_pth = os.path.join(prj_path, r"logs/res")
    basename = os.path.basename(mesh_pth).removesuffix("_msh.json")

    sym_dict_2 = {
            "dimensionless": {
                "u": 0.5
            },
            "angle": {
                "angle": 30.0
            }}
    
    # Generalized_Coordinate_Framing / Parallel_Beam_Approach

    solver = InitiateSolver(mesh_json_pth = mesh_pth, 
                            load_mesh_json_pth = load_pth,
                            mesh_topology = "Generalized_Coordinate_Framing",
                            agregation_symbol_dict = solution_subs,
                            solution_symbol_dict = solution_subs,
                            overwrite_element_length = True,
                            overwrite_kirchhoff = True,
                            overwrite_shear_param = True,
                            saving_directory = result_pth,
                            local_dict = sympy_LOCAL,
                            system_materials_dict = system_materials,
                            DM_fallback_limit = 3,
                            SLE_solveSetting = "DM",
                            basename = basename,
                            saveLaTeX = True,
                            agregate_only = False,
                            generate_txt_raport = True,
                            verbose_logs = True
                    ).solve()

