import numpy as np
import math
import sympy as sp
from .function_builder import FormulateDistributionElSym


# ==================================================================================================
# SYMBOLICZNE
# ==================================================================================================

def sp_parse_param(raw_value: str | float | int,
                    local_dict: dict | None = None,) -> sp.Expr:
    """
    Parse a raw value into a rational SymPy expression.
    """
    return sp.sympify(str(raw_value), rational=True, locals=local_dict or {})


# Klasa elementu sprężynowego
class El_SpringSym:
    """Simple axial element with E*A/l stiffness replaced by "k".

    Args:
        el_dict: Dictionary containing data required for defining finite element e.g.:
        el_dict = {"element": elements[e_id],
                    "material": materials[mat_id],
                    "cross_section": cross_sections[sec_id]["properties"]).
        sym_dict: Dictionary mapping parameter types to SymPy rationals.
        el_length: Element length as a string or numeric value.
        local_dict: Optional dictionary of custom symbols for sympify parsing.
    """

    def __init__(self, el_dict: dict, sym_dict: dict,
                el_length: str | float | int, local_dict: dict | None = None,) -> None:
        
        self.local_dict = local_dict or {}
        self.el_dict = el_dict
        self.sym_dict = sym_dict

        self.l = sp_parse_param(el_length, self.local_dict).subs(self.sym_dict.get("length", {}))
        self.k = sp_parse_param(self.el_dict["element"]["stiffness"], self.local_dict).subs(self.sym_dict.get("stiffness", {}))

    def stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the local stiffness matrix.
        """
        return sp.Matrix([
            [self.k, -self.k],
            [-self.k, self.k],
        ])

    def latex_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the stiffness matrix.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        k = sp.Symbol("k", real=True)
        base_matrix = sp.Matrix([[1, -1],
                                 [-1, 1],])
        return sp.latex(sp.MatMul(k, base_matrix))

    def shape_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the shape function matrix in natural coordinates (xi in [0, 1]).
        """
        return sp.Matrix([[1 - xi, xi]])

    def inter_gradient_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the strain-displacement (B) matrix in natural coordinates (xi in [0, 1]).
        """
        shape_mat = self.shape_matrix(xi)
        jacobian_inv = sp.Integer(1) / self.l
        return jacobian_inv * shape_mat.diff(xi)

    def distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
            """
            Return element distributed load vector: integral(q(x) * N_i(x)) dx

            Args:
                load_data (list): [{load_data_1}, {load_data_2}, ...]
            Returns:
                sp.Matrix: 2x1 nodal load vector [[F_1], [F_2]]
            """
            xi_e = FormulateDistributionElSym.XI_E
            shape_vector = self.shape_matrix(xi_e)
            N_1 = shape_vector[0, 0]
            N_2 = shape_vector[0, 1]

            dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
            dist_subs = self.sym_dict.get("distributed_load", {}) if self.sym_dict else {}

            total_f1 = sp.Integer(0)
            total_f2 = sp.Integer(0)

            for load_dict in load_data:
                ax_fac = sp_parse_param(load_dict["axial_factor"])
                if dim_subs:
                    ax_fac = ax_fac.subs(dim_subs)
                if ax_fac == 0:
                    continue

                base_fac = sp_parse_param(load_dict["base_intensity"])
                if dist_subs:
                    base_fac = base_fac.subs(dist_subs)
                if base_fac == 0:
                    continue

                scale = base_fac * ax_fac * self.l
                load_type = load_dict["type"]

                if load_type == "constant":
                    half_load = scale * sp.Rational(1, 2)
                    total_f1 += half_load
                    total_f2 += half_load

                elif load_type in ("polynomial_bezier", "piecewise_linear"):
                    segments = FormulateDistributionElSym(
                        load_data=load_dict,
                        sympy_local=self.local_dict,
                        sym_dict=self.sym_dict,
                        xi_e=xi_e,
                    ).SymPy_segments()

                    int_1 = sp.Integer(0)
                    int_2 = sp.Integer(0)
                    for expr, a, b in segments:
                        F1 = sp.Poly(expr * N_1, xi_e).integrate()
                        F2 = sp.Poly(expr * N_2, xi_e).integrate()
                        int_1 += F1.eval(b) - F1.eval(a)
                        int_2 += F2.eval(b) - F2.eval(a)

                    total_f1 += scale * int_1
                    total_f2 += scale * int_2

                else:
                    raise ValueError(f"Unknown load type: {load_type}")

            return sp.Matrix([[total_f1], [total_f2]])


# Klasa elementu prętowego
class El_2N2DOF_BarSym:
    """Simple axial element with E*A/l stiffness.

    Args:
        el_dict: Dictionary containing data required for defining finite element e.g.:
        el_dict = {"element": elements[e_id],
                    "material": materials[mat_id],
                    "cross_section": cross_sections[sec_id]["properties"]).
        sym_dict: Dictionary mapping parameter types to SymPy rationals.
        el_length: Element length as a string or numeric value.
        local_dict: Optional dictionary of custom symbols for sympify parsing.
    """

    def __init__(self, el_dict: dict, sym_dict: dict,
                el_length: str | float | int, local_dict: dict | None = None,) -> None:
        
        self.local_dict = local_dict or {}
        self.el_dict = el_dict
        self.sym_dict = sym_dict

        self.l = sp_parse_param(el_length, self.local_dict).subs(self.sym_dict.get("length", {}))
        self.E = sp_parse_param(self.el_dict["material"]["youngs_modulus"], self.local_dict).subs(self.sym_dict.get("pressure", {}))
        self.A = sp_parse_param(self.el_dict["cross_section"]["area"], self.local_dict).subs(self.sym_dict.get("area", {}))


    def stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the local stiffness matrix.
        """
        k = self.E * self.A / self.l
        return sp.Matrix([
            [k, -k],
            [-k, k],
        ])

    def latex_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the stiffness matrix.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        E, A, l = sp.symbols("E, A, l", real = True)
        # Zachowuje kolejność E przed A w liczniku
        coeff = sp.Mul(E, A, sp.Pow(l, -1, evaluate = False), evaluate = False)
        base_matrix = sp.Matrix([[1, -1],
                                 [-1, 1],])
        return sp.latex(sp.MatMul(coeff, base_matrix, evaluate = False), order = "none")

    def shape_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the shape function matrix in natural coordinates (xi in [0, 1]).
        """
        return sp.Matrix([[1 - xi, xi]])

    def inter_gradient_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the strain-displacement (B) matrix in natural coordinates (xi in [0, 1]).
        """
        shape_mat = self.shape_matrix(xi)
        jacobian_inv = sp.Integer(1) / self.l
        return jacobian_inv * shape_mat.diff(xi)

    def distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
            """
            Return element distributed load vector: integral(q(x) * N_i(x)) dx

            Args:
                load_data (list): [{load_data_1}, {load_data_2}, ...]
            Returns:
                sp.Matrix: 2x1 nodal load vector [[F_1], [F_2]]
            """
            xi_e = FormulateDistributionElSym.XI_E
            shape_vector = self.shape_matrix(xi_e)
            N_1 = shape_vector[0, 0]
            N_2 = shape_vector[0, 1]

            dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
            dist_subs = self.sym_dict.get("distributed_load", {}) if self.sym_dict else {}

            total_f1 = sp.Integer(0)
            total_f2 = sp.Integer(0)

            for load_dict in load_data:
                ax_fac = sp_parse_param(load_dict["axial_factor"])
                if dim_subs:
                    ax_fac = ax_fac.subs(dim_subs)
                if ax_fac == 0:
                    continue

                base_fac = sp_parse_param(load_dict["base_intensity"])
                if dist_subs:
                    base_fac = base_fac.subs(dist_subs)
                if base_fac == 0:
                    continue

                scale = base_fac * ax_fac * self.l
                load_type = load_dict["type"]

                if load_type == "constant":
                    half_load = scale * sp.Rational(1, 2)
                    total_f1 += half_load
                    total_f2 += half_load

                elif load_type in ("polynomial_bezier", "piecewise_linear"):
                    segments = FormulateDistributionElSym(
                        load_data=load_dict,
                        sympy_local=self.local_dict,
                        sym_dict=self.sym_dict,
                        xi_e=xi_e,
                    ).SymPy_segments()

                    int_1 = sp.Integer(0)
                    int_2 = sp.Integer(0)
                    for expr, a, b in segments:
                        F1 = sp.Poly(expr * N_1, xi_e).integrate()
                        F2 = sp.Poly(expr * N_2, xi_e).integrate()
                        int_1 += F1.eval(b) - F1.eval(a)
                        int_2 += F2.eval(b) - F2.eval(a)

                    total_f1 += scale * int_1
                    total_f2 += scale * int_2

                else:
                    raise ValueError(f"Unknown load type: {load_type}")

            return sp.Matrix([[total_f1], [total_f2]])


# Klasa elementu sprężynowego 2D:
class El_Spring_2DSym:
    """Simple, globalised axial spring element with stiffness "k".

    Args:
        el_dict: Dictionary containing data required for defining finite element e.g.:
            el_dict = {"element": elements[e_id],
                       "material": materials[mat_id],
                       "cross_section": cross_sections[sec_id]["properties"]}.
        sym_dict: Dictionary mapping parameter types to SymPy rationals.
        el_length: Element length as a string or numeric value.
        theta: Element orientation (rotation angle in radians).
        local_dict: Optional dictionary of custom symbols for sympify parsing.
    """

    def __init__(self, el_dict: dict, sym_dict: dict,
                el_length: str | float | int, theta: sp.Expr, local_dict: dict | None = None,) -> None:
        self.local_dict = local_dict or {}
        self.el_dict = el_dict
        self.sym_dict = sym_dict

        # Rozpoznaje wielokrotność pi z tolerancją numeryczną i zwraca dokładne np. pi/4
        self.theta = theta
        self.l = sp_parse_param(el_length, self.local_dict).subs(self.sym_dict.get("length", {}))
        self.k = sp_parse_param(self.el_dict["element"]["stiffness"], self.local_dict).subs(
            self.sym_dict.get("stiffness", {})
        )

    def transformation_matrix(self) -> sp.MatrixBase:
        """
        Return the 2x4 transformation matrix T mapping global to local DOFs.
        """
        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        return sp.Matrix([
            [c, s, 0, 0],
            [0, 0, c, s],
        ])
    
    def stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the local 2x2 stiffness matrix.
        """
        return sp.Matrix([
            [self.k, -self.k],
            [-self.k, self.k],
        ])

    def global_stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the evaluated 4x4 global stiffness matrix.
        """
        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        c2 = self.k * c**2
        s2 = self.k * s**2
        cs = self.k * c * s

        return sp.Matrix([
            [c2,   cs, -c2,  -cs],
            [cs,   s2, -cs,  -s2],
            [-c2, -cs,  c2,   cs],
            [-cs, -s2,  cs,   s2],
        ])

    def latex_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the local stiffness matrix.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        k = sp.Symbol("k", real=True)
        base_matrix = sp.Matrix([
            [1, -1],
            [-1, 1],
        ])
        return sp.latex(sp.MatMul(k, base_matrix, evaluate=False), order="none")

    def latex_global_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the global stiffness matrix.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        k, s, c = sp.symbols("k s, c", real=True)

        c2 = c**2
        s2 = s**2
        cs = c * s

        base_matrix = sp.Matrix([
            [c2,   cs, -c2,  -cs],
            [cs,   s2, -cs,  -s2],
            [-c2, -cs,  c2,   cs],
            [-cs, -s2,  cs,   s2],
        ])

        return sp.latex(sp.MatMul(k, base_matrix, evaluate=False), order="none")

    def shape_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the shape function matrix in natural coordinates (xi in [0, 1]).
        """
        return sp.Matrix([[1 - xi, xi]])

    def inter_gradient_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the strain-displacement (B) matrix in natural coordinates (xi in [0, 1]).
        """
        shape_mat = self.shape_matrix(xi)
        jacobian_inv = sp.Integer(1) / self.l
        return jacobian_inv * shape_mat.diff(xi)

    def distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return local element distributed load vector: integral(q_x(x) * N_i(x)) dx

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 2x1 local nodal load vector [[F_1], [F_2]]
        """
        xi_e = FormulateDistributionElSym.XI_E
        shape_vector = self.shape_matrix(xi_e)
        N_1 = shape_vector[0, 0]
        N_2 = shape_vector[0, 1]

        dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
        dist_subs = self.sym_dict.get("distributed_load", {}) if self.sym_dict else {}

        total_f1 = sp.Integer(0)
        total_f2 = sp.Integer(0)

        for load_dict in load_data:
            ax_fac = sp_parse_param(load_dict["axial_factor"], self.local_dict)
            if dim_subs:
                ax_fac = ax_fac.subs(dim_subs)
            if ax_fac == 0:
                continue

            base_fac = sp_parse_param(load_dict["base_intensity"], self.local_dict)
            if dist_subs:
                base_fac = base_fac.subs(dist_subs)
            if base_fac == 0:
                continue

            scale = base_fac * ax_fac * self.l
            load_type = load_dict["type"]

            if load_type == "constant":
                half_load = scale * sp.Rational(1, 2)
                total_f1 += half_load
                total_f2 += half_load

            elif load_type in ("polynomial_bezier", "piecewise_linear"):
                segments = FormulateDistributionElSym(
                    load_data=load_dict,
                    sympy_local=self.local_dict,
                    sym_dict=self.sym_dict,
                    xi_e=xi_e,
                ).SymPy_segments()

                int_1 = sp.Integer(0)
                int_2 = sp.Integer(0)
                for expr, a, b in segments:
                    F1 = sp.Poly(expr * N_1, xi_e).integrate()
                    F2 = sp.Poly(expr * N_2, xi_e).integrate()
                    int_1 += F1.eval(b) - F1.eval(a)
                    int_2 += F2.eval(b) - F2.eval(a)

                total_f1 += scale * int_1
                total_f2 += scale * int_2

            else:
                raise ValueError(f"Unknown load type: {load_type}")

        return sp.Matrix([[total_f1], [total_f2]])

    def global_distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return global element distributed load vector: T^T * F_local.

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 4x1 global nodal load vector [[F_x1], [F_y1], [F_x2], [F_y2]]
        """
        f_loc = self.distributed_load_vector(load_data)
        f1 = f_loc[0, 0]
        f2 = f_loc[1, 0]

        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        return sp.Matrix([
            [c * f1],
            [s * f1],
            [c * f2],
            [s * f2],
        ])


# Klasa elementu kratownicowego:
class El_2N4DOF_TrussSym:
    """Simple, globalised axial element with E*A/l stiffness.

    Args:
        el_dict: Dictionary containing data required for defining finite element e.g.:
        el_dict = {"element": elements[e_id],
                    "material": materials[mat_id],
                    "cross_section": cross_sections[sec_id]["properties"]).
        sym_dict: Dictionary mapping parameter types to SymPy rationals.
        el_length: Element length as a string or numeric value.
        theta: element orientation (rotation angle in radians)
        local_dict: Optional dictionary of custom symbols for sympify parsing.
    """

    def __init__(self, el_dict: dict, sym_dict: dict,
                el_length: str | float | int, theta: sp.Expr, local_dict: dict | None = None,) -> None:
        
        self.local_dict = local_dict or {}
        self.el_dict = el_dict
        self.sym_dict = sym_dict

        # Rozpoznaje wielokrotność pi z tolerancją numeryczną i zwraca dokładne np. pi/4
        self.theta = theta
        self.l = sp_parse_param(el_length, self.local_dict).subs(self.sym_dict.get("length", {}))
        self.E = sp_parse_param(self.el_dict["material"]["youngs_modulus"], self.local_dict).subs(self.sym_dict.get("pressure", {}))
        self.A = sp_parse_param(self.el_dict["cross_section"]["area"], self.local_dict).subs(self.sym_dict.get("area", {}))

    def transformation_matrix(self) -> sp.MatrixBase:
        """
        Return the 2x4 transformation matrix T mapping global to local DOFs.
        """
        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        return sp.Matrix([
            [c, s, 0, 0],
            [0, 0, c, s],
        ])

    def stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the local stiffness matrix.
        """
        k = self.E * self.A / self.l
        return sp.Matrix([
            [k, -k],
            [-k, k],
        ])
    
    def global_stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the evaluated 4x4 global stiffness matrix.
        """
        k = self.E * self.A / self.l
        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        c2 = k * c**2
        s2 = k * s**2
        cs = k * c * s

        return sp.Matrix([
            [c2,   cs, -c2,  -cs],
            [cs,   s2, -cs,  -s2],
            [-c2, -cs,  c2,   cs],
            [-cs, -s2,  cs,   s2],
        ])

    def latex_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the stiffness matrix.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        E, A, l = sp.symbols("E, A, l", real = True)
        # Zachowuje kolejność E przed A w liczniku
        coeff = sp.Mul(E, A, sp.Pow(l, -1, evaluate = False), evaluate = False)
        base_matrix = sp.Matrix([[1, -1],
                                 [-1, 1],])
        return sp.latex(sp.MatMul(coeff, base_matrix, evaluate = False), order = "none")

    def latex_global_stiffness_matrix(self) -> str:
        """Return a clean, symbolic LaTeX string of the global stiffness matrix.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        E, A, l, s, c = sp.symbols("E A l s c", real=True)

        # Ułamek EA/l z zachowaniem kolejności E przed A
        coeff = sp.Mul(E, A, sp.Pow(l, -1, evaluate=False), evaluate=False)

        c2 = c**2
        s2 = s**2
        cs = c * s

        base_matrix = sp.Matrix([
            [c2,   cs, -c2,  -cs],
            [cs,   s2, -cs,  -s2],
            [-c2, -cs,  c2,   cs],
            [-cs, -s2,  cs,   s2],
        ])

        return sp.latex(sp.MatMul(coeff, base_matrix, evaluate=False), order="none")

    def shape_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the shape function matrix in natural coordinates (xi in [0, 1]).
        """
        return sp.Matrix([[1 - xi, xi]])

    def inter_gradient_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the strain-displacement (B) matrix in natural coordinates (xi in [0, 1]).
        """
        shape_mat = self.shape_matrix(xi)
        jacobian_inv = sp.Integer(1) / self.l
        return jacobian_inv * shape_mat.diff(xi)

    def distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return local element distributed load vector: integral(q_x(x) * N_i(x)) dx

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 2x1 local nodal load vector [[F_1], [F_2]]
        """
        xi_e = FormulateDistributionElSym.XI_E
        shape_vector = self.shape_matrix(xi_e)
        N_1 = shape_vector[0, 0]
        N_2 = shape_vector[0, 1]

        dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
        dist_subs = self.sym_dict.get("distributed_load", {}) if self.sym_dict else {}

        total_f1 = sp.Integer(0)
        total_f2 = sp.Integer(0)

        for load_dict in load_data:
            ax_fac = sp_parse_param(load_dict["axial_factor"], self.local_dict)
            if dim_subs:
                ax_fac = ax_fac.subs(dim_subs)
            if ax_fac == 0:
                continue

            base_fac = sp_parse_param(load_dict["base_intensity"], self.local_dict)
            if dist_subs:
                base_fac = base_fac.subs(dist_subs)
            if base_fac == 0:
                continue

            scale = base_fac * ax_fac * self.l
            load_type = load_dict["type"]

            if load_type == "constant":
                half_load = scale * sp.Rational(1, 2)
                total_f1 += half_load
                total_f2 += half_load

            elif load_type in ("polynomial_bezier", "piecewise_linear"):
                segments = FormulateDistributionElSym(
                    load_data=load_dict,
                    sympy_local=self.local_dict,
                    sym_dict=self.sym_dict,
                    xi_e=xi_e,
                ).SymPy_segments()

                int_1 = sp.Integer(0)
                int_2 = sp.Integer(0)
                for expr, a, b in segments:
                    F1 = sp.Poly(expr * N_1, xi_e).integrate()
                    F2 = sp.Poly(expr * N_2, xi_e).integrate()
                    int_1 += F1.eval(b) - F1.eval(a)
                    int_2 += F2.eval(b) - F2.eval(a)

                total_f1 += scale * int_1
                total_f2 += scale * int_2

            else:
                raise ValueError(f"Unknown load type: {load_type}")

        return sp.Matrix([[total_f1], [total_f2]])

    def global_distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return global element distributed load vector: T^T * F_local.

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 4x1 global nodal load vector [[F_x1], [F_y1], [F_x2], [F_y2]]
        """
        f_loc = self.distributed_load_vector(load_data)
        f1 = f_loc[0, 0]
        f2 = f_loc[1, 0]

        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        return sp.Matrix([
            [c * f1],
            [s * f1],
            [c * f2],
            [s * f2],
        ])


# Klasa elementu belkowego Eulera-Bernoulliego
class El_2N4DOF_EBSym:
    """Classical Euler-Bernoulli beam element (2 nodes, 4 DOFs: w1, phi1, w2, phi2).

    Args:
        el_dict: Dictionary containing data required for defining finite element e.g.:
        el_dict = {"element": elements[e_id],
                    "material": materials[mat_id],
                    "cross_section": cross_sections[sec_id]["properties"]).
        sym_dict: Dictionary mapping parameter types to SymPy rationals.
        el_length: Element length as a string or numeric value.
        local_dict: Optional dictionary of custom symbols for sympify parsing.
    """

    def __init__(self, el_dict: dict, sym_dict: dict,
                el_length: str | float | int, local_dict: dict | None = None,) -> None:
        
        self.local_dict = local_dict or {}
        self.el_dict = el_dict
        self.sym_dict = sym_dict

        self.l = sp_parse_param(el_length, self.local_dict).subs(self.sym_dict.get("length", {}))
        self.E = sp_parse_param(self.el_dict["material"]["youngs_modulus"], self.local_dict).subs(self.sym_dict.get("pressure", {}))
        self.I = sp_parse_param(self.el_dict["cross_section"]["inertia_y"], self.local_dict).subs(self.sym_dict.get("inertia_y", {}))
        self.b_c = sp_parse_param(self.el_dict["cross_section"]["shear_width"], self.local_dict).subs(self.sym_dict.get("length", {}))
        self.S_0 = sp_parse_param(self.el_dict["cross_section"]["zuravsky_static_y"], self.local_dict).subs(self.sym_dict.get("zuravsky_static_y", {}))
        self.z_max = sp_parse_param(self.el_dict["cross_section"]["max_z"], self.local_dict).subs(self.sym_dict.get("length", {}))


    def stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the local stiffness matrix.
        """
        k = 2 * self.E * self.I / self.l**3
        l = self.l
        return k * sp.Matrix([
            [6, 3 * l, -6, 3 * l],
            [3 * l, 2 * l**2, -3 * l, l**2],
            [-6, -3 * l, 6, -3 * l],
            [3 * l, l**2, -3 * l, 2 * l**2],
        ])

    def latex_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the stiffness matrix.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        E, I, l = sp.symbols("E, I, l", real = True)
        # Zachowuje kolejność 2*E*I w liczniku
        coeff = sp.Mul(2, E, I, sp.Pow(l, -3, evaluate = False), evaluate = False)
        base_matrix = sp.Matrix([[6, 3 * l, -6, 3 * l],
                                 [3 * l, 2 * l**2, -3 * l, l**2],
                                 [-6, -3 * l, 6, -3 * l],
                                 [3 * l, l**2, -3 * l, 2 * l**2],])
        return sp.latex(sp.MatMul(coeff, base_matrix, evaluate = False), order = "none")

    def shape_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the shape function matrix in natural coordinates (xi in [0, 1]).
        """
        l = self.l
        return sp.Matrix([[
            1 - 3 * xi**2 + 2 * xi**3,
            l * (xi - 2 * xi**2 + xi**3),
            3 * xi**2 - 2 * xi**3,
            l * (-xi**2 + xi**3),
        ]])

    def inter_gradient_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the curvature-displacement (B) matrix in natural coordinates (xi in [0, 1]).
        """
        l = self.l
        return sp.Matrix([[
            (-6 + 12 * xi) / l**2,
            (-4 + 6 * xi) / l,
            (6 - 12 * xi) / l**2,
            (-2 + 6 * xi) / l,
        ]])

    def distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return element distributed load vector: integral(q(x) * N_i(x)) dx

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 4x1 nodal load vector [[F_w1], [M_1], [F_w2], [M_2]]
        """
        xi_e = FormulateDistributionElSym.XI_E
        shape_vector = self.shape_matrix(xi_e)
        N_1 = shape_vector[0, 0]
        N_2 = shape_vector[0, 1]
        N_3 = shape_vector[0, 2]
        N_4 = shape_vector[0, 3]

        dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
        dist_subs = self.sym_dict.get("distributed_load", {}) if self.sym_dict else {}

        total_f1 = sp.Integer(0)
        total_f2 = sp.Integer(0)
        total_f3 = sp.Integer(0)
        total_f4 = sp.Integer(0)

        for load_dict in load_data:
            norm_fac = sp_parse_param(load_dict["normal_factor"], self.local_dict)
            if dim_subs:
                norm_fac = norm_fac.subs(dim_subs)
            if norm_fac == 0:
                continue

            base_fac = sp_parse_param(load_dict["base_intensity"], self.local_dict)
            if dist_subs:
                base_fac = base_fac.subs(dist_subs)
            if base_fac == 0:
                continue

            scale = base_fac * norm_fac * self.l
            load_type = load_dict["type"]

            if load_type == "constant":
                half_load = scale * sp.Rational(1, 2)
                moment_load = scale * self.l * sp.Rational(1, 12)
                total_f1 += half_load
                total_f2 += moment_load
                total_f3 += half_load
                total_f4 -= moment_load

            elif load_type in ("polynomial_bezier", "piecewise_linear"):
                segments = FormulateDistributionElSym(
                    load_data=load_dict,
                    sympy_local=self.local_dict,
                    sym_dict=self.sym_dict,
                    xi_e=xi_e,
                ).SymPy_segments()

                int_1 = sp.Integer(0)
                int_2 = sp.Integer(0)
                int_3 = sp.Integer(0)
                int_4 = sp.Integer(0)
                for expr, a, b in segments:
                    F1 = sp.Poly(expr * N_1, xi_e).integrate()
                    F2 = sp.Poly(expr * N_2, xi_e).integrate()
                    F3 = sp.Poly(expr * N_3, xi_e).integrate()
                    F4 = sp.Poly(expr * N_4, xi_e).integrate()
                    int_1 += F1.eval(b) - F1.eval(a)
                    int_2 += F2.eval(b) - F2.eval(a)
                    int_3 += F3.eval(b) - F3.eval(a)
                    int_4 += F4.eval(b) - F4.eval(a)

                total_f1 += scale * int_1
                total_f2 += scale * int_2
                total_f3 += scale * int_3
                total_f4 += scale * int_4

            else:
                raise ValueError(f"Unknown load type: {load_type}")

        return sp.Matrix([[total_f1], [total_f2], [total_f3], [total_f4]])


# Klasa elementu belkowego Eulera-Bernoulliego wyższego rzędu
class El_2N6DOF_EB_QSym:
    """Higher-order (quintic) Euler-Bernoulli beam element (2 nodes, 6 DOFs: w1, phi1, kappa1, w2, phi2, kappa2).

    Args:
        el_dict: Dictionary containing data required for defining finite element e.g.:
        el_dict = {"element": elements[e_id],
                    "material": materials[mat_id],
                    "cross_section": cross_sections[sec_id]["properties"]).
        sym_dict: Dictionary mapping parameter types to SymPy rationals.
        el_length: Element length as a string or numeric value.
        local_dict: Optional dictionary of custom symbols for sympify parsing.
    """

    def __init__(self, el_dict: dict, sym_dict: dict,
                el_length: str | float | int, local_dict: dict | None = None,) -> None:
        
        self.local_dict = local_dict or {}
        self.el_dict = el_dict
        self.sym_dict = sym_dict

        self.l = sp_parse_param(el_length, self.local_dict).subs(self.sym_dict.get("length", {}))
        self.E = sp_parse_param(self.el_dict["material"]["youngs_modulus"], self.local_dict).subs(self.sym_dict.get("pressure", {}))
        self.I = sp_parse_param(self.el_dict["cross_section"]["inertia_y"], self.local_dict).subs(self.sym_dict.get("inertia_y", {}))
        self.b_c = sp_parse_param(self.el_dict["cross_section"]["shear_width"], self.local_dict).subs(self.sym_dict.get("length", {}))
        self.S_0 = sp_parse_param(self.el_dict["cross_section"]["zuravsky_static_y"], self.local_dict).subs(self.sym_dict.get("zuravsky_static_y", {}))
        self.z_max = sp_parse_param(self.el_dict["cross_section"]["max_z"], self.local_dict).subs(self.sym_dict.get("length", {}))

    def stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the local stiffness matrix.
        """
        k = self.E * self.I / (70 * self.l**3)
        l = self.l
        return k * sp.Matrix([
            [1200, 600 * l, 30 * l**2, -1200, 600 * l, -30 * l**2],
            [600 * l, 384 * l**2, 22 * l**3, -600 * l, 216 * l**2, -8 * l**3],
            [30 * l**2, 22 * l**3, 6 * l**4, -30 * l**2, 8 * l**3, l**4],
            [-1200, -600 * l, -30 * l**2, 1200, -600 * l, 30 * l**2],
            [600 * l, 216 * l**2, 8 * l**3, -600 * l, 384 * l**2, -22 * l**3],
            [-30 * l**2, -8 * l**3, l**4, 30 * l**2, -22 * l**3, 6 * l**4],
        ])

    def latex_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the stiffness matrix.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        E, I, l = sp.symbols("E, I, l", real = True)
        # Zachowuje kolejność E przed I w liczniku
        coeff = sp.Mul(E, I, sp.Pow(70 * l**3, -1, evaluate = False), evaluate = False)
        base_matrix = sp.Matrix([[1200, 600 * l, 30 * l**2, -1200, 600 * l, -30 * l**2],
                                 [600 * l, 384 * l**2, 22 * l**3, -600 * l, 216 * l**2, -8 * l**3],
                                 [30 * l**2, 22 * l**3, 6 * l**4, -30 * l**2, 8 * l**3, l**4],
                                 [-1200, -600 * l, -30 * l**2, 1200, -600 * l, 30 * l**2],
                                 [600 * l, 216 * l**2, 8 * l**3, -600 * l, 384 * l**2, -22 * l**3],
                                 [-30 * l**2, -8 * l**3, l**4, 30 * l**2, -22 * l**3, 6 * l**4],])
        return sp.latex(sp.MatMul(coeff, base_matrix, evaluate = False), order = "none")

    def shape_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the shape function matrix in natural coordinates (xi in [0, 1]).
        """
        l = self.l
        return sp.Matrix([[
            1 - 10 * xi**3 + 15 * xi**4 - 6 * xi**5,
            l * (xi - 6 * xi**3 + 8 * xi**4 - 3 * xi**5),
            sp.Rational(1, 2) * l**2 * (xi**2 - 3 * xi**3 + 3 * xi**4 - xi**5),
            10 * xi**3 - 15 * xi**4 + 6 * xi**5,
            l * (-4 * xi**3 + 7 * xi**4 - 3 * xi**5),
            sp.Rational(1, 2) * l**2 * (xi**3 - 2 * xi**4 + xi**5),
        ]])

    def inter_gradient_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the curvature-displacement (B) matrix in natural coordinates (xi in [0, 1]).
        """
        l = self.l
        return sp.Matrix([[
            (-60 * xi + 180 * xi**2 - 120 * xi**3) / l**2,
            (-36 * xi + 96 * xi**2 - 60 * xi**3) / l,
            1 - 9 * xi + 18 * xi**2 - 10 * xi**3,
            (60 * xi - 180 * xi**2 + 120 * xi**3) / l**2,
            (-24 * xi + 84 * xi**2 - 60 * xi**3) / l,
            3 * xi - 12 * xi**2 + 10 * xi**3,
        ]])

    def distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return element distributed load vector: integral(q(x) * N_i(x)) dx

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 6x1 nodal load vector [[F_w1], [M_1], [F_kappa1], [F_w2], [M_2], [F_kappa2]]
        """
        xi_e = FormulateDistributionElSym.XI_E
        shape_vector = self.shape_matrix(xi_e)
        N_1 = shape_vector[0, 0]
        N_2 = shape_vector[0, 1]
        N_3 = shape_vector[0, 2]
        N_4 = shape_vector[0, 3]
        N_5 = shape_vector[0, 4]
        N_6 = shape_vector[0, 5]

        dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
        dist_subs = self.sym_dict.get("distributed_load", {}) if self.sym_dict else {}

        total_f1 = sp.Integer(0)
        total_f2 = sp.Integer(0)
        total_f3 = sp.Integer(0)
        total_f4 = sp.Integer(0)
        total_f5 = sp.Integer(0)
        total_f6 = sp.Integer(0)

        for load_dict in load_data:
            norm_fac = sp_parse_param(load_dict["normal_factor"], self.local_dict)
            if dim_subs:
                norm_fac = norm_fac.subs(dim_subs)
            if norm_fac == 0:
                continue

            base_fac = sp_parse_param(load_dict["base_intensity"], self.local_dict)
            if dist_subs:
                base_fac = base_fac.subs(dist_subs)
            if base_fac == 0:
                continue

            scale = base_fac * norm_fac * self.l
            load_type = load_dict["type"]

            if load_type == "constant":
                half_load = scale * sp.Rational(1, 2)
                moment_load = scale * self.l * sp.Rational(1, 10)
                curv_load = scale * self.l**2 * sp.Rational(1, 120)
                total_f1 += half_load
                total_f2 += moment_load
                total_f3 += curv_load
                total_f4 += half_load
                total_f5 -= moment_load
                total_f6 += curv_load

            elif load_type in ("polynomial_bezier", "piecewise_linear"):
                segments = FormulateDistributionElSym(
                    load_data=load_dict,
                    sympy_local=self.local_dict,
                    sym_dict=self.sym_dict,
                    xi_e=xi_e,
                ).SymPy_segments()

                int_1 = sp.Integer(0)
                int_2 = sp.Integer(0)
                int_3 = sp.Integer(0)
                int_4 = sp.Integer(0)
                int_5 = sp.Integer(0)
                int_6 = sp.Integer(0)
                for expr, a, b in segments:
                    F1 = sp.Poly(expr * N_1, xi_e).integrate()
                    F2 = sp.Poly(expr * N_2, xi_e).integrate()
                    F3 = sp.Poly(expr * N_3, xi_e).integrate()
                    F4 = sp.Poly(expr * N_4, xi_e).integrate()
                    F5 = sp.Poly(expr * N_5, xi_e).integrate()
                    F6 = sp.Poly(expr * N_6, xi_e).integrate()
                    int_1 += F1.eval(b) - F1.eval(a)
                    int_2 += F2.eval(b) - F2.eval(a)
                    int_3 += F3.eval(b) - F3.eval(a)
                    int_4 += F4.eval(b) - F4.eval(a)
                    int_5 += F5.eval(b) - F5.eval(a)
                    int_6 += F6.eval(b) - F6.eval(a)

                total_f1 += scale * int_1
                total_f2 += scale * int_2
                total_f3 += scale * int_3
                total_f4 += scale * int_4
                total_f5 += scale * int_5
                total_f6 += scale * int_6

            else:
                raise ValueError(f"Unknown load type: {load_type}")

        return sp.Matrix([[total_f1], [total_f2], [total_f3], [total_f4], [total_f5], [total_f6]])


# Klasa elementu belkowego Timoshenki z pełnym całkowaniem
class El_2N4DOF_T_FISym:
    """Timoshenko beam element with full integration (2 nodes, 4 DOFs: w1, phi1, w2, phi2).

    Args:
        el_dict: Dictionary containing data required for defining finite element e.g.:
        el_dict = {"element": elements[e_id],
                    "material": materials[mat_id],
                    "cross_section": cross_sections[sec_id]["properties"]).
        sym_dict: Dictionary mapping parameter types to SymPy rationals.
        el_length: Element length as a string or numeric value.
        local_dict: Optional dictionary of custom symbols for sympify parsing.
        overwrite_kirchhoff: Optional symbolic expression (string) to override the shear modulus G.
    """

    def __init__(self, el_dict: dict, sym_dict: dict,
                el_length: str | float | int, local_dict: dict | None = None,
                overwrite_kirchhoff: str | bool = False) -> None:
        
        self.local_dict = local_dict or {}
        self.el_dict = el_dict
        self.sym_dict = sym_dict

        self.l = sp_parse_param(el_length, self.local_dict).subs(self.sym_dict.get("length", {}))
        self.E = sp_parse_param(self.el_dict["material"]["youngs_modulus"], self.local_dict).subs(self.sym_dict.get("pressure", {}))
        self.I = sp_parse_param(self.el_dict["cross_section"]["inertia_y"], self.local_dict).subs(self.sym_dict.get("inertia_y", {}))
        self.A = sp_parse_param(self.el_dict["cross_section"]["area"], self.local_dict).subs(self.sym_dict.get("area", {}))
        self.beta = sp_parse_param(self.el_dict["cross_section"]["shear_correction_factor"], self.local_dict).subs(self.sym_dict.get("shear_correction_factor", {}))
        v = sp_parse_param(self.el_dict["material"]["poissons_ratio"], self.local_dict).subs(self.sym_dict.get("poissons_ratio", {}))
        self.b_c = sp_parse_param(self.el_dict["cross_section"]["shear_width"], self.local_dict).subs(self.sym_dict.get("length", {}))
        self.S_0 = sp_parse_param(self.el_dict["cross_section"]["zuravsky_static_y"], self.local_dict).subs(self.sym_dict.get("zuravsky_static_y", {}))
        self.z_max = sp_parse_param(self.el_dict["cross_section"]["max_z"], self.local_dict).subs(self.sym_dict.get("length", {}))

        # Domyślnie słownik nie ma modułu Kirchhoffa; jeśli solver przekazuje symbol w overwrite_kirchhoff, używany jest ten symbol
        if overwrite_kirchhoff:
            self.G = sp_parse_param(overwrite_kirchhoff, self.local_dict)
        else:
            self.G = self.E / (sp.Integer(2) * (sp.Integer(1) + v))


    def stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the local 4x4 stiffness matrix for nodal DOFs (w1, phi1, w2, phi2).
        """
        l = self.l
        psi_m = self.E * self.I / l
        psi_v = self.beta * self.G * self.A / (sp.Integer(6) * l)
        return sp.Matrix([
            [6 * psi_v, 3 * psi_v * l, -6 * psi_v, 3 * psi_v * l],
            [3 * psi_v * l, psi_m + 2 * psi_v * l**2, -3 * psi_v * l, -psi_m + psi_v * l**2],
            [-6 * psi_v, -3 * psi_v * l, 6 * psi_v, -3 * psi_v * l],
            [3 * psi_v * l, -psi_m + psi_v * l**2, -3 * psi_v * l, psi_m + 2 * psi_v * l**2],
        ])

    def latex_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the stiffness matrix using Psi_M and Psi_V.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        Psi_M, Psi_V, l = sp.symbols("Psi_M, Psi_V, l", real = True)
        base_matrix = sp.Matrix([[6 * Psi_V, 3 * Psi_V * l, -6 * Psi_V, 3 * Psi_V * l],
                                 [3 * Psi_V * l, Psi_M + 2 * Psi_V * l**2, -3 * Psi_V * l, -Psi_M + Psi_V * l**2],
                                 [-6 * Psi_V, -3 * Psi_V * l, 6 * Psi_V, -3 * Psi_V * l],
                                 [3 * Psi_V * l, -Psi_M + Psi_V * l**2, -3 * Psi_V * l, Psi_M + 2 * Psi_V * l**2],])
        return sp.latex(base_matrix, order = "none")

    def shape_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 2x4 shape function matrix for [w(xi), phi(xi)]^T in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        return sp.Matrix([
            [1 - xi, 0, xi, 0],
            [0, 1 - xi, 0, xi],
        ])

    def shape_matrix_w(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x4 shape function row vector for transverse deflection w(xi) in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        return sp.Matrix([[1 - xi, 0, xi, 0]])

    def shape_matrix_phi(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x4 shape function row vector for cross-section rotation phi(xi) in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        return sp.Matrix([[0, 1 - xi, 0, xi]])

    def inter_gradient_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 2x4 gradient-interpolation matrix for [dw/dx, dphi/dx]^T in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([
            [-sp.Integer(1) / l, 0, sp.Integer(1) / l, 0],
            [0, -sp.Integer(1) / l, 0, sp.Integer(1) / l],
        ])

    def inter_gradient_matrix_w(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x4 gradient-interpolation row vector (B_w) for dw/dx in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[-sp.Integer(1) / l, 0, sp.Integer(1) / l, 0]])

    def inter_gradient_matrix_phi(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x4 gradient-interpolation row vector (B_phi) for dphi/dx in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[0, -sp.Integer(1) / l, 0, sp.Integer(1) / l]])

    def distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return element distributed load vector: integral(q(x) * N_wi(x)) dx

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 4x1 nodal load vector [[F_w1], [0], [F_w2], [0]]
        """
        xi_e = FormulateDistributionElSym.XI_E
        shape_vector = self.shape_matrix_w(xi_e)
        N_1 = shape_vector[0, 0]
        N_3 = shape_vector[0, 2]

        dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
        dist_subs = self.sym_dict.get("distributed_load", {}) if self.sym_dict else {}

        total_f1 = sp.Integer(0)
        total_f3 = sp.Integer(0)

        for load_dict in load_data:
            norm_fac = sp_parse_param(load_dict["normal_factor"], self.local_dict)
            if dim_subs:
                norm_fac = norm_fac.subs(dim_subs)
            if norm_fac == 0:
                continue

            base_fac = sp_parse_param(load_dict["base_intensity"], self.local_dict)
            if dist_subs:
                base_fac = base_fac.subs(dist_subs)
            if base_fac == 0:
                continue

            scale = base_fac * norm_fac * self.l
            load_type = load_dict["type"]

            if load_type == "constant":
                half_load = scale * sp.Rational(1, 2)
                total_f1 += half_load
                total_f3 += half_load

            elif load_type in ("polynomial_bezier", "piecewise_linear"):
                segments = FormulateDistributionElSym(
                    load_data=load_dict,
                    sympy_local=self.local_dict,
                    sym_dict=self.sym_dict,
                    xi_e=xi_e,
                ).SymPy_segments()

                int_1 = sp.Integer(0)
                int_3 = sp.Integer(0)
                for expr, a, b in segments:
                    F1 = sp.Poly(expr * N_1, xi_e).integrate()
                    F3 = sp.Poly(expr * N_3, xi_e).integrate()
                    int_1 += F1.eval(b) - F1.eval(a)
                    int_3 += F3.eval(b) - F3.eval(a)

                total_f1 += scale * int_1
                total_f3 += scale * int_3

            else:
                raise ValueError(f"Unknown load type: {load_type}")

        return sp.Matrix([[total_f1], [sp.Integer(0)], [total_f3], [sp.Integer(0)]])


# Klasa elementu belkowego Timoshenki ze zredukowanym całkowaniem
class El_2N4DOF_T_RISym:
    """Timoshenko beam element with reduced integration (2 nodes, 4 DOFs: w1, phi1, w2, phi2).

    Args:
        el_dict: Dictionary containing data required for defining finite element e.g.:
        el_dict = {"element": elements[e_id],
                    "material": materials[mat_id],
                    "cross_section": cross_sections[sec_id]["properties"]).
        sym_dict: Dictionary mapping parameter types to SymPy rationals.
        el_length: Element length as a string or numeric value.
        local_dict: Optional dictionary of custom symbols for sympify parsing.
        overwrite_kirchhoff: Optional symbolic expression (string) to override the shear modulus G.
    """

    def __init__(self, el_dict: dict, sym_dict: dict,
                el_length: str | float | int, local_dict: dict | None = None,
                overwrite_kirchhoff: str | bool = False) -> None:
        
        self.local_dict = local_dict or {}
        self.el_dict = el_dict
        self.sym_dict = sym_dict

        self.l = sp_parse_param(el_length, self.local_dict).subs(self.sym_dict.get("length", {}))
        self.E = sp_parse_param(self.el_dict["material"]["youngs_modulus"], self.local_dict).subs(self.sym_dict.get("pressure", {}))
        self.I = sp_parse_param(self.el_dict["cross_section"]["inertia_y"], self.local_dict).subs(self.sym_dict.get("inertia_y", {}))
        self.A = sp_parse_param(self.el_dict["cross_section"]["area"], self.local_dict).subs(self.sym_dict.get("area", {}))
        self.beta = sp_parse_param(self.el_dict["cross_section"]["shear_correction_factor"], self.local_dict).subs(self.sym_dict.get("shear_correction_factor", {}))
        v = sp_parse_param(self.el_dict["material"]["poissons_ratio"], self.local_dict).subs(self.sym_dict.get("poissons_ratio", {}))
        self.b_c = sp_parse_param(self.el_dict["cross_section"]["shear_width"], self.local_dict).subs(self.sym_dict.get("length", {}))
        self.S_0 = sp_parse_param(self.el_dict["cross_section"]["zuravsky_static_y"], self.local_dict).subs(self.sym_dict.get("zuravsky_static_y", {}))
        self.z_max = sp_parse_param(self.el_dict["cross_section"]["max_z"], self.local_dict).subs(self.sym_dict.get("length", {}))

        # Domyślnie słownik nie ma modułu Kirchhoffa; jeśli solver przekazuje symbol w overwrite_kirchhoff, używany jest ten symbol
        if overwrite_kirchhoff:
            self.G = sp_parse_param(overwrite_kirchhoff, self.local_dict)
        else:
            self.G = self.E / (sp.Integer(2) * (sp.Integer(1) + v))


    def stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the local 4x4 stiffness matrix for nodal DOFs (w1, phi1, w2, phi2).
        """
        l = self.l
        psi_m = self.E * self.I / l
        psi_v = self.beta * self.G * self.A / (sp.Integer(12) * l)
        return sp.Matrix([
            [12 * psi_v, 6 * psi_v * l, -12 * psi_v, 6 * psi_v * l],
            [6 * psi_v * l, psi_m + 3 * psi_v * l**2, -6 * psi_v * l, -psi_m + 3 * psi_v * l**2],
            [-12 * psi_v, -6 * psi_v * l, 12 * psi_v, -6 * psi_v * l],
            [6 * psi_v * l, -psi_m + 3 * psi_v * l**2, -6 * psi_v * l, psi_m + 3 * psi_v * l**2],
        ])

    def latex_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the stiffness matrix using Psi_M and Psi_V.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        Psi_M, Psi_V, l = sp.symbols("Psi_M, Psi_V, l", real = True)
        base_matrix = sp.Matrix([[12 * Psi_V, 6 * Psi_V * l, -12 * Psi_V, 6 * Psi_V * l],
                                 [6 * Psi_V * l, Psi_M + 3 * Psi_V * l**2, -6 * Psi_V * l, -Psi_M + 3 * Psi_V * l**2],
                                 [-12 * Psi_V, -6 * Psi_V * l, 12 * Psi_V, -6 * Psi_V * l],
                                 [6 * Psi_V * l, -Psi_M + 3 * Psi_V * l**2, -6 * Psi_V * l, Psi_M + 3 * Psi_V * l**2],])
        return sp.latex(base_matrix, order = "none")

    def shape_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 2x4 shape function matrix for [w(xi), phi(xi)]^T in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        return sp.Matrix([
            [1 - xi, 0, xi, 0],
            [0, 1 - xi, 0, xi],
        ])

    def shape_matrix_w(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x4 shape function row vector for transverse deflection w(xi) in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        return sp.Matrix([[1 - xi, 0, xi, 0]])

    def shape_matrix_phi(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x4 shape function row vector for cross-section rotation phi(xi) in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        return sp.Matrix([[0, 1 - xi, 0, xi]])

    def inter_gradient_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 2x4 gradient-interpolation matrix for [dw/dx, dphi/dx]^T in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([
            [-sp.Integer(1) / l, 0, sp.Integer(1) / l, 0],
            [0, -sp.Integer(1) / l, 0, sp.Integer(1) / l],
        ])

    def inter_gradient_matrix_w(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x4 gradient-interpolation row vector (B_w) for dw/dx in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[-sp.Integer(1) / l, 0, sp.Integer(1) / l, 0]])

    def inter_gradient_matrix_phi(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x4 gradient-interpolation row vector (B_phi) for dphi/dx in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[0, -sp.Integer(1) / l, 0, sp.Integer(1) / l]])

    def distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return element distributed load vector: integral(q(x) * N_wi(x)) dx

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 4x1 nodal load vector [[F_w1], [0], [F_w2], [0]]
        """
        xi_e = FormulateDistributionElSym.XI_E
        shape_vector = self.shape_matrix_w(xi_e)
        N_1 = shape_vector[0, 0]
        N_3 = shape_vector[0, 2]

        dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
        dist_subs = self.sym_dict.get("distributed_load", {}) if self.sym_dict else {}

        total_f1 = sp.Integer(0)
        total_f3 = sp.Integer(0)

        for load_dict in load_data:
            norm_fac = sp_parse_param(load_dict["normal_factor"], self.local_dict)
            if dim_subs:
                norm_fac = norm_fac.subs(dim_subs)
            if norm_fac == 0:
                continue

            base_fac = sp_parse_param(load_dict["base_intensity"], self.local_dict)
            if dist_subs:
                base_fac = base_fac.subs(dist_subs)
            if base_fac == 0:
                continue

            scale = base_fac * norm_fac * self.l
            load_type = load_dict["type"]

            if load_type == "constant":
                half_load = scale * sp.Rational(1, 2)
                total_f1 += half_load
                total_f3 += half_load

            elif load_type in ("polynomial_bezier", "piecewise_linear"):
                segments = FormulateDistributionElSym(
                    load_data=load_dict,
                    sympy_local=self.local_dict,
                    sym_dict=self.sym_dict,
                    xi_e=xi_e,
                ).SymPy_segments()

                int_1 = sp.Integer(0)
                int_3 = sp.Integer(0)
                for expr, a, b in segments:
                    F1 = sp.Poly(expr * N_1, xi_e).integrate()
                    F3 = sp.Poly(expr * N_3, xi_e).integrate()
                    int_1 += F1.eval(b) - F1.eval(a)
                    int_3 += F3.eval(b) - F3.eval(a)

                total_f1 += scale * int_1
                total_f3 += scale * int_3

            else:
                raise ValueError(f"Unknown load type: {load_type}")

        return sp.Matrix([[total_f1], [sp.Integer(0)], [total_f3], [sp.Integer(0)]])


# Klasa ścisłego elementu belkowego Timoshenki
class El_2N4DOF_T_EXSym:
    """Exact Timoshenko beam element (2 nodes, 4 DOFs: w1, phi1, w2, phi2).

    Args:
        el_dict: Dictionary containing data required for defining finite element e.g.:
        el_dict = {"element": elements[e_id],
                    "material": materials[mat_id],
                    "cross_section": cross_sections[sec_id]["properties"]).
        sym_dict: Dictionary mapping parameter types to SymPy rationals.
        el_length: Element length as a string or numeric value.
        local_dict: Optional dictionary of custom symbols for sympify parsing.
        overwrite_kirchhoff: Optional symbolic expression (string) to override the shear modulus G.
        overwrite_shear_param: Optional symbolic expression (string) to override the dimensionless shear parameter Phi.
    """

    def __init__(self, el_dict: dict, sym_dict: dict,
                el_length: str | float | int, local_dict: dict | None = None,
                overwrite_kirchhoff: str | bool = False,
                overwrite_shear_param: str | bool = False) -> None:
        
        self.local_dict = local_dict or {}
        self.el_dict = el_dict
        self.sym_dict = sym_dict

        self.l = sp_parse_param(el_length, self.local_dict).subs(self.sym_dict.get("length", {}))
        self.E = sp_parse_param(self.el_dict["material"]["youngs_modulus"], self.local_dict).subs(self.sym_dict.get("pressure", {}))
        self.I = sp_parse_param(self.el_dict["cross_section"]["inertia_y"], self.local_dict).subs(self.sym_dict.get("inertia_y", {}))
        self.A = sp_parse_param(self.el_dict["cross_section"]["area"], self.local_dict).subs(self.sym_dict.get("area", {}))
        self.beta = sp_parse_param(self.el_dict["cross_section"]["shear_correction_factor"], self.local_dict).subs(self.sym_dict.get("shear_correction_factor", {}))
        v = sp_parse_param(self.el_dict["material"]["poissons_ratio"], self.local_dict).subs(self.sym_dict.get("poissons_ratio", {}))
        self.b_c = sp_parse_param(self.el_dict["cross_section"]["shear_width"], self.local_dict).subs(self.sym_dict.get("length", {}))
        self.S_0 = sp_parse_param(self.el_dict["cross_section"]["zuravsky_static_y"], self.local_dict).subs(self.sym_dict.get("zuravsky_static_y", {}))
        self.z_max = sp_parse_param(self.el_dict["cross_section"]["max_z"], self.local_dict).subs(self.sym_dict.get("length", {}))

        # Domyślnie słownik nie ma modułu Kirchhoffa; jeśli solver przekazuje symbol w overwrite_kirchhoff, używany jest ten symbol
        if overwrite_kirchhoff:
            self.G = sp_parse_param(overwrite_kirchhoff, self.local_dict)
        else:
            self.G = self.E / (sp.Integer(2) * (sp.Integer(1) + v))

        # Jeśli solver przekazuje symbol w overwrite_shear_param, nadpisuje bezwymiarowy parametr ścinania Phi
        if overwrite_shear_param:
            self.Phi = sp_parse_param(overwrite_shear_param, self.local_dict)
        else:
            self.Phi = sp.Integer(6) * self.E * self.I / (self.beta * self.G * self.A * self.l**2)

    def stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the local 4x4 stiffness matrix for nodal DOFs (w1, phi1, w2, phi2).
        """
        l = self.l
        Phi = self.Phi
        k = self.E * self.I / (l**3 * (2 * Phi + 1))
        return k * sp.Matrix([
            [12, 6 * l, -12, 6 * l],
            [6 * l, 2 * l**2 * (Phi + 2), -6 * l, -2 * l**2 * (Phi - 1)],
            [-12, -6 * l, 12, -6 * l],
            [6 * l, -2 * l**2 * (Phi - 1), -6 * l, 2 * l**2 * (Phi + 2)],
        ])

    def latex_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the stiffness matrix using Phi.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        E, I, l, Phi = sp.symbols("E, I, l, Phi", real = True)
        # Zachowuje kolejność E przed I w liczniku
        coeff = sp.Mul(E, I, sp.Pow(l**3 * (2 * Phi + 1), -1, evaluate = False), evaluate = False)
        base_matrix = sp.Matrix([[12, 6 * l, -12, 6 * l],
                                 [6 * l, 2 * l**2 * (Phi + 2), -6 * l, -2 * l**2 * (Phi - 1)],
                                 [-12, -6 * l, 12, -6 * l],
                                 [6 * l, -2 * l**2 * (Phi - 1), -6 * l, 2 * l**2 * (Phi + 2)],])
        return sp.latex(sp.MatMul(coeff, base_matrix, evaluate = False), order = "none")

    def shape_matrix_w(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x4 shape function row vector (N_w) for transverse deflection w(xi) in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        l = self.l
        Phi = self.Phi
        return (sp.Integer(1) / (2 * Phi + 1)) * sp.Matrix([[
            Phi * (2 - 2 * xi) + 2 * xi**3 - 3 * xi**2 + 1,
            Phi * (-l * xi**2 + l * xi) + l * xi**3 - 2 * l * xi**2 + l * xi,
            2 * Phi * xi - 2 * xi**3 + 3 * xi**2,
            Phi * (l * xi**2 - l * xi) + l * xi**3 - l * xi**2,
        ]])

    def shape_matrix_phi(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x4 shape function row vector (N_phi) for cross-section rotation phi(xi) in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        l = self.l
        Phi = self.Phi
        return (sp.Integer(1) / (l * (2 * Phi + 1))) * sp.Matrix([[
            6 * xi**2 - 6 * xi,
            Phi * (-2 * l * xi + 2 * l) + 3 * l * xi**2 - 4 * l * xi + l,
            -6 * xi**2 + 6 * xi,
            2 * Phi * l * xi + 3 * l * xi**2 - 2 * l * xi,
        ]])

    def inter_gradient_matrix_b(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x4 bending gradient-interpolation row vector (B_b) for curvature dphi/dx in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        l = self.l
        Phi = self.Phi
        return (sp.Integer(1) / (l**2 * (2 * Phi + 1))) * sp.Matrix([[
            12 * xi - 6,
            -2 * Phi * l + 6 * l * xi - 4 * l,
            6 - 12 * xi,
            2 * Phi * l + 6 * l * xi - 2 * l,
        ]])

    def inter_gradient_matrix_s(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x4 shear gradient-interpolation row vector (B_s) for shear strain gamma_xz in DOF order (w1, phi1, w2, phi2) for xi in [0, 1].
        """
        l = self.l
        Phi = self.Phi
        return (sp.Integer(1) / (l * (2 * Phi + 1))) * sp.Matrix([[
            -2 * Phi,
            -Phi * l,
            2 * Phi,
            -Phi * l,
        ]])

    def distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return element distributed load vector: integral(q(x) * N_wi(x)) dx

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 4x1 nodal load vector [[F_w1], [M_1], [F_w2], [M_2]]
        """
        xi_e = FormulateDistributionElSym.XI_E
        shape_vector = self.shape_matrix_w(xi_e)
        N_1 = shape_vector[0, 0]
        N_2 = shape_vector[0, 1]
        N_3 = shape_vector[0, 2]
        N_4 = shape_vector[0, 3]

        dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
        dist_subs = self.sym_dict.get("distributed_load", {}) if self.sym_dict else {}

        total_f1 = sp.Integer(0)
        total_f2 = sp.Integer(0)
        total_f3 = sp.Integer(0)
        total_f4 = sp.Integer(0)

        for load_dict in load_data:
            norm_fac = sp_parse_param(load_dict["normal_factor"], self.local_dict)
            if dim_subs:
                norm_fac = norm_fac.subs(dim_subs)
            if norm_fac == 0:
                continue

            base_fac = sp_parse_param(load_dict["base_intensity"], self.local_dict)
            if dist_subs:
                base_fac = base_fac.subs(dist_subs)
            if base_fac == 0:
                continue

            scale = base_fac * norm_fac * self.l
            load_type = load_dict["type"]

            if load_type == "constant":
                half_load = scale * sp.Rational(1, 2)
                moment_load = scale * self.l * sp.Rational(1, 12)
                total_f1 += half_load
                total_f2 += moment_load
                total_f3 += half_load
                total_f4 -= moment_load

            elif load_type in ("polynomial_bezier", "piecewise_linear"):
                segments = FormulateDistributionElSym(
                    load_data=load_dict,
                    sympy_local=self.local_dict,
                    sym_dict=self.sym_dict,
                    xi_e=xi_e,
                ).SymPy_segments()

                int_1 = sp.Integer(0)
                int_2 = sp.Integer(0)
                int_3 = sp.Integer(0)
                int_4 = sp.Integer(0)
                for expr, a, b in segments:
                    F1 = sp.Poly(expr * N_1, xi_e).integrate()
                    F2 = sp.Poly(expr * N_2, xi_e).integrate()
                    F3 = sp.Poly(expr * N_3, xi_e).integrate()
                    F4 = sp.Poly(expr * N_4, xi_e).integrate()
                    int_1 += F1.eval(b) - F1.eval(a)
                    int_2 += F2.eval(b) - F2.eval(a)
                    int_3 += F3.eval(b) - F3.eval(a)
                    int_4 += F4.eval(b) - F4.eval(a)

                total_f1 += scale * int_1
                total_f2 += scale * int_2
                total_f3 += scale * int_3
                total_f4 += scale * int_4

            else:
                raise ValueError(f"Unknown load type: {load_type}")

        return sp.Matrix([[total_f1], [total_f2], [total_f3], [total_f4]])


# Klasa elementu ramowego Eulera-Bernoulliego
class El_2N6DOF_EBSym:
    """Classical Euler-Bernoulli frame element (2 nodes, 6 DOFs: u1, v1, phi1, u2, v2, phi2).

    Args:
        el_dict: Dictionary containing data required for defining finite element e.g.:
        el_dict = {"element": elements[e_id],
                    "material": materials[mat_id],
                    "cross_section": cross_sections[sec_id]["properties"]).
        sym_dict: Dictionary mapping parameter types to SymPy rationals.
        el_length: Element length as a string or numeric value.
        theta: Element orientation (rotation angle in radians).
        local_dict: Optional dictionary of custom symbols for sympify parsing.
    """

    def __init__(self, el_dict: dict, sym_dict: dict,
                el_length: str | float | int, theta: sp.Expr, local_dict: dict | None = None,) -> None:
        
        self.local_dict = local_dict or {}
        self.el_dict = el_dict
        self.sym_dict = sym_dict

        # Rozpoznaje wielokrotność pi z tolerancją numeryczną i zwraca dokładne np. pi/4
        self.theta = theta
        self.l = sp_parse_param(el_length, self.local_dict).subs(self.sym_dict.get("length", {}))
        self.E = sp_parse_param(self.el_dict["material"]["youngs_modulus"], self.local_dict).subs(self.sym_dict.get("pressure", {}))
        self.A = sp_parse_param(self.el_dict["cross_section"]["area"], self.local_dict).subs(self.sym_dict.get("area", {}))
        self.I = sp_parse_param(self.el_dict["cross_section"]["inertia_y"], self.local_dict).subs(self.sym_dict.get("inertia_y", {}))
        self.b_c = sp_parse_param(self.el_dict["cross_section"]["shear_width"], self.local_dict).subs(self.sym_dict.get("length", {}))
        self.S_0 = sp_parse_param(self.el_dict["cross_section"]["zuravsky_static_y"], self.local_dict).subs(self.sym_dict.get("zuravsky_static_y", {}))
        self.z_max = sp_parse_param(self.el_dict["cross_section"]["max_z"], self.local_dict).subs(self.sym_dict.get("length", {}))

    def transformation_matrix(self) -> sp.MatrixBase:
        """
        Return the 6x6 transformation matrix T_k mapping global to local DOFs.
        """
        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        return sp.Matrix([
            [ c, s, 0,  0, 0, 0],
            [-s, c, 0,  0, 0, 0],
            [ 0, 0, 1,  0, 0, 0],
            [ 0, 0, 0,  c, s, 0],
            [ 0, 0, 0, -s, c, 0],
            [ 0, 0, 0,  0, 0, 1],
        ])

    def stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the local 6x6 stiffness matrix for local DOFs (u1*, w1*, phi1*, u2*, w2*, phi2*).
        """
        k_a = self.E * self.A / self.l
        k_b = sp.Integer(12) * self.E * self.I / self.l**3
        k_b1 = sp.Integer(6) * self.E * self.I / self.l**2
        k_b2 = sp.Integer(4) * self.E * self.I / self.l
        k_b3 = sp.Integer(2) * self.E * self.I / self.l

        return sp.Matrix([
            [ k_a,    0,    0, -k_a,     0,    0],
            [   0,  k_b, k_b1,    0,  -k_b, k_b1],
            [   0, k_b1, k_b2,    0, -k_b1, k_b3],
            [-k_a,    0,    0,  k_a,     0,    0],
            [   0, -k_b,-k_b1,    0,   k_b,-k_b1],
            [   0, k_b1, k_b3,    0, -k_b1, k_b2],
        ])

    def global_stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the evaluated 6x6 global stiffness matrix for global DOFs (u1, v1, phi1, u2, v2, phi2).
        """
        k_a = self.E * self.A / self.l
        k_b = sp.Integer(12) * self.E * self.I / self.l**3
        k_b1 = sp.Integer(6) * self.E * self.I / self.l**2
        k_b2 = sp.Integer(4) * self.E * self.I / self.l
        k_b3 = sp.Integer(2) * self.E * self.I / self.l

        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        c2 = c**2
        s2 = s**2
        cs = c * s

        k_11 = k_a * c2 + k_b * s2
        k_22 = k_a * s2 + k_b * c2
        k_12 = (k_a - k_b) * cs

        return sp.Matrix([
            [   k_11,     k_12, -k_b1 * s,   -k_11,    -k_12, -k_b1 * s],
            [   k_12,     k_22,  k_b1 * c,   -k_12,    -k_22,  k_b1 * c],
            [-k_b1 * s, k_b1 * c,    k_b2, k_b1 * s, -k_b1 * c,    k_b3],
            [  -k_11,    -k_12,  k_b1 * s,    k_11,     k_12,  k_b1 * s],
            [  -k_12,    -k_22, -k_b1 * c,    k_12,     k_22, -k_b1 * c],
            [-k_b1 * s, k_b1 * c,    k_b3, k_b1 * s, -k_b1 * c,    k_b2],
        ])

    def latex_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the local stiffness matrix using k_a, k_b, k_b1, k_b2, k_b3.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        k_a, k_b, k_b1, k_b2, k_b3 = sp.symbols("k_a, k_b, k_{b1}, k_{b2}, k_{b3}", real = True)
        base_matrix = sp.Matrix([[ k_a,    0,    0, -k_a,     0,    0],
                                 [   0,  k_b, k_b1,    0,  -k_b, k_b1],
                                 [   0, k_b1, k_b2,    0, -k_b1, k_b3],
                                 [-k_a,    0,    0,  k_a,     0,    0],
                                 [   0, -k_b,-k_b1,    0,   k_b,-k_b1],
                                 [   0, k_b1, k_b3,    0, -k_b1, k_b2],])
        return sp.latex(base_matrix, order = "none")

    def latex_global_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the global stiffness matrix using k_a, k_b, k_b1, k_b2, k_b3, s, c.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        k_a, k_b, k_b1, k_b2, k_b3, s, c = sp.symbols("k_a, k_b, k_{b1}, k_{b2}, k_{b3}, s, c", real = True)

        k_11 = k_a * c**2 + k_b * s**2
        k_22 = k_a * s**2 + k_b * c**2
        k_12 = (k_a - k_b) * c * s

        base_matrix = sp.Matrix([
            [   k_11,     k_12, -k_b1 * s,   -k_11,    -k_12, -k_b1 * s],
            [   k_12,     k_22,  k_b1 * c,   -k_12,    -k_22,  k_b1 * c],
            [-k_b1 * s, k_b1 * c,    k_b2, k_b1 * s, -k_b1 * c,    k_b3],
            [  -k_11,    -k_12,  k_b1 * s,    k_11,     k_12,  k_b1 * s],
            [  -k_12,    -k_22, -k_b1 * c,    k_12,     k_22, -k_b1 * c],
            [-k_b1 * s, k_b1 * c,    k_b3, k_b1 * s, -k_b1 * c,    k_b2],
        ])

        return sp.latex(base_matrix, order = "none")

    def shape_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 2x6 combined shape function matrix for [u*(xi), w*(xi)]^T in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([
            [1 - xi, 0, 0, xi, 0, 0],
            [
                0,
                1 - 3 * xi**2 + 2 * xi**3,
                l * (xi - 2 * xi**2 + xi**3),
                0,
                3 * xi**2 - 2 * xi**3,
                l * (-xi**2 + xi**3),
            ],
        ])

    def shape_matrix_u(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 axial shape function row vector (N_u) for u*(xi) in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        return sp.Matrix([[1 - xi, 0, 0, xi, 0, 0]])

    def shape_matrix_b(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 bending shape function row vector (N_b) for w*(xi) in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[
            0,
            1 - 3 * xi**2 + 2 * xi**3,
            l * (xi - 2 * xi**2 + xi**3),
            0,
            3 * xi**2 - 2 * xi**3,
            l * (-xi**2 + xi**3),
        ]])

    def inter_gradient_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 2x6 combined gradient-interpolation matrix for [du*/dx, d^2w*/dx^2]^T in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([
            [-sp.Integer(1) / l, 0, 0, sp.Integer(1) / l, 0, 0],
            [
                0,
                (-6 + 12 * xi) / l**2,
                (-4 + 6 * xi) / l,
                0,
                (6 - 12 * xi) / l**2,
                (-2 + 6 * xi) / l,
            ],
        ])

    def inter_gradient_matrix_u(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 axial gradient-interpolation row vector (B_u) for du*/dx in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[-sp.Integer(1) / l, 0, 0, sp.Integer(1) / l, 0, 0]])

    def inter_gradient_matrix_b(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 bending gradient-interpolation row vector (B_b) for d^2w*/dx^2 in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[
            0,
            (-6 + 12 * xi) / l**2,
            (-4 + 6 * xi) / l,
            0,
            (6 - 12 * xi) / l**2,
            (-2 + 6 * xi) / l,
        ]])

    def distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return local element distributed load vector combining axial and transverse loads.

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 6x1 local nodal load vector [[F_u1*], [F_w1*], [M_1*], [F_u2*], [F_w2*], [M_2*]]
        """
        xi_e = FormulateDistributionElSym.XI_E
        shape_u = self.shape_matrix_u(xi_e)
        shape_b = self.shape_matrix_b(xi_e)

        N_u1 = shape_u[0, 0]
        N_u2 = shape_u[0, 3]
        N_b1 = shape_b[0, 1]
        N_b2 = shape_b[0, 2]
        N_b3 = shape_b[0, 4]
        N_b4 = shape_b[0, 5]

        dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
        dist_subs = self.sym_dict.get("distributed_load", {}) if self.sym_dict else {}

        total_fu1 = sp.Integer(0)
        total_fw1 = sp.Integer(0)
        total_m1 = sp.Integer(0)
        total_fu2 = sp.Integer(0)
        total_fw2 = sp.Integer(0)
        total_m2 = sp.Integer(0)

        for load_dict in load_data:
            base_fac = sp_parse_param(load_dict["base_intensity"], self.local_dict)
            if dist_subs:
                base_fac = base_fac.subs(dist_subs)
            if base_fac == 0:
                continue

            ax_fac = sp_parse_param(load_dict["axial_factor"], self.local_dict)
            norm_fac = sp_parse_param(load_dict["normal_factor"], self.local_dict)
            if dim_subs:
                ax_fac = ax_fac.subs(dim_subs)
                norm_fac = norm_fac.subs(dim_subs)

            if ax_fac == 0 and norm_fac == 0:
                continue

            load_type = load_dict["type"]

            if load_type == "constant":
                if ax_fac != 0:
                    half_ax = base_fac * ax_fac * self.l * sp.Rational(1, 2)
                    total_fu1 += half_ax
                    total_fu2 += half_ax

                if norm_fac != 0:
                    scale_n = base_fac * norm_fac * self.l
                    half_norm = scale_n * sp.Rational(1, 2)
                    moment_load = scale_n * self.l * sp.Rational(1, 12)
                    total_fw1 += half_norm
                    total_m1 += moment_load
                    total_fw2 += half_norm
                    total_m2 -= moment_load

            elif load_type in ("polynomial_bezier", "piecewise_linear"):
                segments = FormulateDistributionElSym(
                    load_data=load_dict,
                    sympy_local=self.local_dict,
                    sym_dict=self.sym_dict,
                    xi_e=xi_e,
                ).SymPy_segments()

                if ax_fac != 0:
                    scale_ax = base_fac * ax_fac * self.l
                    int_u1 = sp.Integer(0)
                    int_u2 = sp.Integer(0)
                    for expr, a, b in segments:
                        Fu1 = sp.Poly(expr * N_u1, xi_e).integrate()
                        Fu2 = sp.Poly(expr * N_u2, xi_e).integrate()
                        int_u1 += Fu1.eval(b) - Fu1.eval(a)
                        int_u2 += Fu2.eval(b) - Fu2.eval(a)

                    total_fu1 += scale_ax * int_u1
                    total_fu2 += scale_ax * int_u2

                if norm_fac != 0:
                    scale_n = base_fac * norm_fac * self.l
                    int_b1 = sp.Integer(0)
                    int_b2 = sp.Integer(0)
                    int_b3 = sp.Integer(0)
                    int_b4 = sp.Integer(0)
                    for expr, a, b in segments:
                        Fb1 = sp.Poly(expr * N_b1, xi_e).integrate()
                        Fb2 = sp.Poly(expr * N_b2, xi_e).integrate()
                        Fb3 = sp.Poly(expr * N_b3, xi_e).integrate()
                        Fb4 = sp.Poly(expr * N_b4, xi_e).integrate()
                        int_b1 += Fb1.eval(b) - Fb1.eval(a)
                        int_b2 += Fb2.eval(b) - Fb2.eval(a)
                        int_b3 += Fb3.eval(b) - Fb3.eval(a)
                        int_b4 += Fb4.eval(b) - Fb4.eval(a)

                    total_fw1 += scale_n * int_b1
                    total_m1 += scale_n * int_b2
                    total_fw2 += scale_n * int_b3
                    total_m2 += scale_n * int_b4

            else:
                raise ValueError(f"Unknown load type: {load_type}")

        return sp.Matrix([[total_fu1], [total_fw1], [total_m1], [total_fu2], [total_fw2], [total_m2]])

    def global_distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return global element distributed load vector: T_k^T * F_local.

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 6x1 global nodal load vector [[F_x1], [F_y1], [M_1], [F_x2], [F_y2], [M_2]]
        """
        f_loc = self.distributed_load_vector(load_data)
        fu1 = f_loc[0, 0]
        fw1 = f_loc[1, 0]
        m1 = f_loc[2, 0]
        fu2 = f_loc[3, 0]
        fw2 = f_loc[4, 0]
        m2 = f_loc[5, 0]

        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        return sp.Matrix([
            [c * fu1 - s * fw1],
            [s * fu1 + c * fw1],
            [m1],
            [c * fu2 - s * fw2],
            [s * fu2 + c * fw2],
            [m2],
        ])


# Klasa elementu ramowego Eulera-Bernoulliego wyższego rzędu
class El_2N8DOF_EB_QSym:
    """Higher-order (quintic) Euler-Bernoulli frame element (2 nodes, 8 DOFs: u1, v1, phi1, kappa1, u2, v2, phi2, kappa2).

    Args:
        el_dict: Dictionary containing data required for defining finite element e.g.:
        el_dict = {"element": elements[e_id],
                    "material": materials[mat_id],
                    "cross_section": cross_sections[sec_id]["properties"]).
        sym_dict: Dictionary mapping parameter types to SymPy rationals.
        el_length: Element length as a string or numeric value.
        theta: Element orientation (rotation angle in radians).
        local_dict: Optional dictionary of custom symbols for sympify parsing.
    """

    def __init__(self, el_dict: dict, sym_dict: dict,
                el_length: str | float | int, theta: sp.Expr, local_dict: dict | None = None,) -> None:
        
        self.local_dict = local_dict or {}
        self.el_dict = el_dict
        self.sym_dict = sym_dict

        # Rozpoznaje wielokrotność pi z tolerancją numeryczną i zwraca dokładne np. pi/4
        self.theta = theta
        self.l = sp_parse_param(el_length, self.local_dict).subs(self.sym_dict.get("length", {}))
        self.E = sp_parse_param(self.el_dict["material"]["youngs_modulus"], self.local_dict).subs(self.sym_dict.get("pressure", {}))
        self.A = sp_parse_param(self.el_dict["cross_section"]["area"], self.local_dict).subs(self.sym_dict.get("area", {}))
        self.I = sp_parse_param(self.el_dict["cross_section"]["inertia_y"], self.local_dict).subs(self.sym_dict.get("inertia_y", {}))
        self.b_c = sp_parse_param(self.el_dict["cross_section"]["shear_width"], self.local_dict).subs(self.sym_dict.get("length", {}))
        self.S_0 = sp_parse_param(self.el_dict["cross_section"]["zuravsky_static_y"], self.local_dict).subs(self.sym_dict.get("zuravsky_static_y", {}))
        self.z_max = sp_parse_param(self.el_dict["cross_section"]["max_z"], self.local_dict).subs(self.sym_dict.get("length", {}))

    def transformation_matrix(self) -> sp.MatrixBase:
        """
        Return the 8x8 transformation matrix T_k mapping global to local DOFs.
        """
        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        return sp.Matrix([
            [ c, s, 0, 0,  0, 0, 0, 0],
            [-s, c, 0, 0,  0, 0, 0, 0],
            [ 0, 0, 1, 0,  0, 0, 0, 0],
            [ 0, 0, 0, 1,  0, 0, 0, 0],
            [ 0, 0, 0, 0,  c, s, 0, 0],
            [ 0, 0, 0, 0, -s, c, 0, 0],
            [ 0, 0, 0, 0,  0, 0, 1, 0],
            [ 0, 0, 0, 0,  0, 0, 0, 1],
        ])

    def stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the local 8x8 stiffness matrix for local DOFs (u1*, w1*, phi1*, kappa1*, u2*, w2*, phi2*, kappa2*).
        """
        l = self.l
        k_a = self.E * self.A / l
        psi_q = self.E * self.I / (sp.Integer(70) * l**3)

        return sp.Matrix([
            [ k_a,               0,                0,              0, -k_a,                0,                0,               0],
            [   0,    1200 * psi_q,  600 * psi_q * l, 30 * psi_q * l**2,    0,    -1200 * psi_q,  600 * psi_q * l, -30 * psi_q * l**2],
            [   0, 600 * psi_q * l, 384 * psi_q * l**2, 22 * psi_q * l**3,    0, -600 * psi_q * l, 216 * psi_q * l**2,  -8 * psi_q * l**3],
            [   0, 30 * psi_q * l**2, 22 * psi_q * l**3,  6 * psi_q * l**4,    0, -30 * psi_q * l**2,   8 * psi_q * l**3,      psi_q * l**4],
            [-k_a,               0,                0,              0,  k_a,                0,                0,               0],
            [   0,   -1200 * psi_q, -600 * psi_q * l, -30 * psi_q * l**2,    0,     1200 * psi_q, -600 * psi_q * l,  30 * psi_q * l**2],
            [   0, 600 * psi_q * l, 216 * psi_q * l**2,  8 * psi_q * l**3,    0, -600 * psi_q * l, 384 * psi_q * l**2, -22 * psi_q * l**3],
            [   0, -30 * psi_q * l**2,  -8 * psi_q * l**3,     psi_q * l**4,    0,  30 * psi_q * l**2, -22 * psi_q * l**3,   6 * psi_q * l**4],
        ])

    def global_stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the evaluated 8x8 global stiffness matrix for global DOFs (u1, v1, phi1, kappa1, u2, v2, phi2, kappa2).
        """
        l = self.l
        k_a = self.E * self.A / l
        psi_q = self.E * self.I / (sp.Integer(70) * l**3)

        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        A_x = k_a * c**2 + 1200 * psi_q * s**2
        A_z = k_a * s**2 + 1200 * psi_q * c**2
        A_xz = (k_a - 1200 * psi_q) * c * s

        return sp.Matrix([
            [               A_x,               A_xz, -600 * psi_q * l * s, -30 * psi_q * l**2 * s,              -A_x,              -A_xz, -600 * psi_q * l * s,  30 * psi_q * l**2 * s],
            [              A_xz,                A_z,  600 * psi_q * l * c,  30 * psi_q * l**2 * c,             -A_xz,               -A_z,  600 * psi_q * l * c, -30 * psi_q * l**2 * c],
            [-600 * psi_q * l * s,  600 * psi_q * l * c,   384 * psi_q * l**2,    22 * psi_q * l**3,  600 * psi_q * l * s, -600 * psi_q * l * c,   216 * psi_q * l**2,    -8 * psi_q * l**3],
            [-30 * psi_q * l**2 * s, 30 * psi_q * l**2 * c,    22 * psi_q * l**3,     6 * psi_q * l**4,  30 * psi_q * l**2 * s, -30 * psi_q * l**2 * c,     8 * psi_q * l**3,        psi_q * l**4],
            [              -A_x,              -A_xz,  600 * psi_q * l * s,  30 * psi_q * l**2 * s,               A_x,               A_xz,  600 * psi_q * l * s, -30 * psi_q * l**2 * s],
            [             -A_xz,               -A_z, -600 * psi_q * l * c, -30 * psi_q * l**2 * c,              A_xz,                A_z, -600 * psi_q * l * c,  30 * psi_q * l**2 * c],
            [-600 * psi_q * l * s,  600 * psi_q * l * c,   216 * psi_q * l**2,     8 * psi_q * l**3,  600 * psi_q * l * s, -600 * psi_q * l * c,   384 * psi_q * l**2,   -22 * psi_q * l**3],
            [ 30 * psi_q * l**2 * s, -30 * psi_q * l**2 * c,    -8 * psi_q * l**3,        psi_q * l**4, -30 * psi_q * l**2 * s,  30 * psi_q * l**2 * c,   -22 * psi_q * l**3,     6 * psi_q * l**4],
        ])

    def latex_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the local stiffness matrix using k_a, Psi_Q, l.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        k_a, Psi_Q, l = sp.symbols("k_a, Psi_Q, l", real = True)
        base_matrix = sp.Matrix([
            [ k_a,               0,                0,              0, -k_a,                0,                0,               0],
            [   0,    1200 * Psi_Q,  600 * Psi_Q * l, 30 * Psi_Q * l**2,    0,    -1200 * Psi_Q,  600 * Psi_Q * l, -30 * Psi_Q * l**2],
            [   0, 600 * Psi_Q * l, 384 * Psi_Q * l**2, 22 * Psi_Q * l**3,    0, -600 * Psi_Q * l, 216 * Psi_Q * l**2,  -8 * Psi_Q * l**3],
            [   0, 30 * Psi_Q * l**2, 22 * Psi_Q * l**3,  6 * Psi_Q * l**4,    0, -30 * Psi_Q * l**2,   8 * Psi_Q * l**3,      Psi_Q * l**4],
            [-k_a,               0,                0,              0,  k_a,                0,                0,               0],
            [   0,   -1200 * Psi_Q, -600 * Psi_Q * l, -30 * Psi_Q * l**2,    0,     1200 * Psi_Q, -600 * Psi_Q * l,  30 * Psi_Q * l**2],
            [   0, 600 * Psi_Q * l, 216 * Psi_Q * l**2,  8 * Psi_Q * l**3,    0, -600 * Psi_Q * l, 384 * Psi_Q * l**2, -22 * Psi_Q * l**3],
            [   0, -30 * Psi_Q * l**2,  -8 * Psi_Q * l**3,     Psi_Q * l**4,    0,  30 * Psi_Q * l**2, -22 * Psi_Q * l**3,   6 * Psi_Q * l**4],
        ])
        return sp.latex(base_matrix, order = "none")

    def latex_global_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the global stiffness matrix using A_x, A_z, A_xz, Psi_Q, l, s, c.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        A_x, A_z, A_xz, Psi_Q, l, s, c = sp.symbols("A_x, A_z, A_{xz}, Psi_Q, l, s, c", real = True)
        base_matrix = sp.Matrix([
            [               A_x,               A_xz, -600 * Psi_Q * l * s, -30 * Psi_Q * l**2 * s,              -A_x,              -A_xz, -600 * Psi_Q * l * s,  30 * Psi_Q * l**2 * s],
            [              A_xz,                A_z,  600 * Psi_Q * l * c,  30 * Psi_Q * l**2 * c,             -A_xz,               -A_z,  600 * Psi_Q * l * c, -30 * Psi_Q * l**2 * c],
            [-600 * Psi_Q * l * s,  600 * Psi_Q * l * c,   384 * Psi_Q * l**2,    22 * Psi_Q * l**3,  600 * Psi_Q * l * s, -600 * Psi_Q * l * c,   216 * Psi_Q * l**2,    -8 * Psi_Q * l**3],
            [-30 * Psi_Q * l**2 * s, 30 * Psi_Q * l**2 * c,    22 * Psi_Q * l**3,     6 * Psi_Q * l**4,  30 * Psi_Q * l**2 * s, -30 * Psi_Q * l**2 * c,     8 * Psi_Q * l**3,        Psi_Q * l**4],
            [              -A_x,              -A_xz,  600 * Psi_Q * l * s,  30 * Psi_Q * l**2 * s,               A_x,               A_xz,  600 * Psi_Q * l * s, -30 * Psi_Q * l**2 * s],
            [             -A_xz,               -A_z, -600 * Psi_Q * l * c, -30 * Psi_Q * l**2 * c,              A_xz,                A_z, -600 * Psi_Q * l * c,  30 * Psi_Q * l**2 * c],
            [-600 * Psi_Q * l * s,  600 * Psi_Q * l * c,   216 * Psi_Q * l**2,     8 * Psi_Q * l**3,  600 * Psi_Q * l * s, -600 * Psi_Q * l * c,   384 * Psi_Q * l**2,   -22 * Psi_Q * l**3],
            [ 30 * Psi_Q * l**2 * s, -30 * Psi_Q * l**2 * c,    -8 * Psi_Q * l**3,        Psi_Q * l**4, -30 * Psi_Q * l**2 * s,  30 * Psi_Q * l**2 * c,   -22 * Psi_Q * l**3,     6 * Psi_Q * l**4],
        ])
        return sp.latex(base_matrix, order = "none")

    def shape_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 2x8 combined shape function matrix for [u*(xi), w*(xi)]^T in local DOF order (u1*, w1*, phi1*, kappa1*, u2*, w2*, phi2*, kappa2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([
            [1 - xi, 0, 0, 0, xi, 0, 0, 0],
            [
                0,
                1 - 10 * xi**3 + 15 * xi**4 - 6 * xi**5,
                l * (xi - 6 * xi**3 + 8 * xi**4 - 3 * xi**5),
                sp.Rational(1, 2) * l**2 * (xi**2 - 3 * xi**3 + 3 * xi**4 - xi**5),
                0,
                10 * xi**3 - 15 * xi**4 + 6 * xi**5,
                l * (-4 * xi**3 + 7 * xi**4 - 3 * xi**5),
                sp.Rational(1, 2) * l**2 * (xi**3 - 2 * xi**4 + xi**5),
            ],
        ])

    def shape_matrix_u(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x8 axial shape function row vector (N_u) for u*(xi) in local DOF order (u1*, w1*, phi1*, kappa1*, u2*, w2*, phi2*, kappa2*) for xi in [0, 1].
        """
        return sp.Matrix([[1 - xi, 0, 0, 0, xi, 0, 0, 0]])

    def shape_matrix_b(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x8 bending shape function row vector (N_b) for w*(xi) in local DOF order (u1*, w1*, phi1*, kappa1*, u2*, w2*, phi2*, kappa2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[
            0,
            1 - 10 * xi**3 + 15 * xi**4 - 6 * xi**5,
            l * (xi - 6 * xi**3 + 8 * xi**4 - 3 * xi**5),
            sp.Rational(1, 2) * l**2 * (xi**2 - 3 * xi**3 + 3 * xi**4 - xi**5),
            0,
            10 * xi**3 - 15 * xi**4 + 6 * xi**5,
            l * (-4 * xi**3 + 7 * xi**4 - 3 * xi**5),
            sp.Rational(1, 2) * l**2 * (xi**3 - 2 * xi**4 + xi**5),
        ]])

    def inter_gradient_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 2x8 combined gradient-interpolation matrix for [du*/dx, d^2w*/dx^2]^T in local DOF order (u1*, w1*, phi1*, kappa1*, u2*, w2*, phi2*, kappa2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([
            [-sp.Integer(1) / l, 0, 0, 0, sp.Integer(1) / l, 0, 0, 0],
            [
                0,
                (-60 * xi + 180 * xi**2 - 120 * xi**3) / l**2,
                (-36 * xi + 96 * xi**2 - 60 * xi**3) / l,
                1 - 9 * xi + 18 * xi**2 - 10 * xi**3,
                0,
                (60 * xi - 180 * xi**2 + 120 * xi**3) / l**2,
                (-24 * xi + 84 * xi**2 - 60 * xi**3) / l,
                3 * xi - 12 * xi**2 + 10 * xi**3,
            ],
        ])

    def inter_gradient_matrix_u(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x8 axial gradient-interpolation row vector (B_u) for du*/dx in local DOF order (u1*, w1*, phi1*, kappa1*, u2*, w2*, phi2*, kappa2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[-sp.Integer(1) / l, 0, 0, 0, sp.Integer(1) / l, 0, 0, 0]])

    def inter_gradient_matrix_b(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x8 bending gradient-interpolation row vector (B_b) for d^2w*/dx^2 in local DOF order (u1*, w1*, phi1*, kappa1*, u2*, w2*, phi2*, kappa2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[
            0,
            (-60 * xi + 180 * xi**2 - 120 * xi**3) / l**2,
            (-36 * xi + 96 * xi**2 - 60 * xi**3) / l,
            1 - 9 * xi + 18 * xi**2 - 10 * xi**3,
            0,
            (60 * xi - 180 * xi**2 + 120 * xi**3) / l**2,
            (-24 * xi + 84 * xi**2 - 60 * xi**3) / l,
            3 * xi - 12 * xi**2 + 10 * xi**3,
        ]])

    def distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return local element distributed load vector combining axial and transverse loads.

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 8x1 local nodal load vector [[F_u1*], [F_w1*], [M_1*], [F_kappa1*], [F_u2*], [F_w2*], [M_2*], [F_kappa2*]]
        """
        xi_e = FormulateDistributionElSym.XI_E
        shape_u = self.shape_matrix_u(xi_e)
        shape_b = self.shape_matrix_b(xi_e)

        N_u1 = shape_u[0, 0]
        N_u2 = shape_u[0, 4]
        N_b1 = shape_b[0, 1]
        N_b2 = shape_b[0, 2]
        N_b3 = shape_b[0, 3]
        N_b4 = shape_b[0, 5]
        N_b5 = shape_b[0, 6]
        N_b6 = shape_b[0, 7]

        dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
        dist_subs = self.sym_dict.get("distributed_load", {}) if self.sym_dict else {}

        total_fu1 = sp.Integer(0)
        total_fw1 = sp.Integer(0)
        total_m1 = sp.Integer(0)
        total_fk1 = sp.Integer(0)
        total_fu2 = sp.Integer(0)
        total_fw2 = sp.Integer(0)
        total_m2 = sp.Integer(0)
        total_fk2 = sp.Integer(0)

        for load_dict in load_data:
            base_fac = sp_parse_param(load_dict["base_intensity"], self.local_dict)
            if dist_subs:
                base_fac = base_fac.subs(dist_subs)
            if base_fac == 0:
                continue

            ax_fac = sp_parse_param(load_dict["axial_factor"], self.local_dict)
            norm_fac = sp_parse_param(load_dict["normal_factor"], self.local_dict)
            if dim_subs:
                ax_fac = ax_fac.subs(dim_subs)
                norm_fac = norm_fac.subs(dim_subs)

            if ax_fac == 0 and norm_fac == 0:
                continue

            load_type = load_dict["type"]

            if load_type == "constant":
                if ax_fac != 0:
                    half_ax = base_fac * ax_fac * self.l * sp.Rational(1, 2)
                    total_fu1 += half_ax
                    total_fu2 += half_ax

                if norm_fac != 0:
                    scale_n = base_fac * norm_fac * self.l
                    half_norm = scale_n * sp.Rational(1, 2)
                    moment_load = scale_n * self.l * sp.Rational(1, 10)
                    curv_load = scale_n * self.l**2 * sp.Rational(1, 120)
                    total_fw1 += half_norm
                    total_m1 += moment_load
                    total_fk1 += curv_load
                    total_fw2 += half_norm
                    total_m2 -= moment_load
                    total_fk2 += curv_load

            elif load_type in ("polynomial_bezier", "piecewise_linear"):
                segments = FormulateDistributionElSym(
                    load_data=load_dict,
                    sympy_local=self.local_dict,
                    sym_dict=self.sym_dict,
                    xi_e=xi_e,
                ).SymPy_segments()

                if ax_fac != 0:
                    scale_ax = base_fac * ax_fac * self.l
                    int_u1 = sp.Integer(0)
                    int_u2 = sp.Integer(0)
                    for expr, a, b in segments:
                        Fu1 = sp.Poly(expr * N_u1, xi_e).integrate()
                        Fu2 = sp.Poly(expr * N_u2, xi_e).integrate()
                        int_u1 += Fu1.eval(b) - Fu1.eval(a)
                        int_u2 += Fu2.eval(b) - Fu2.eval(a)

                    total_fu1 += scale_ax * int_u1
                    total_fu2 += scale_ax * int_u2

                if norm_fac != 0:
                    scale_n = base_fac * norm_fac * self.l
                    int_b1 = sp.Integer(0)
                    int_b2 = sp.Integer(0)
                    int_b3 = sp.Integer(0)
                    int_b4 = sp.Integer(0)
                    int_b5 = sp.Integer(0)
                    int_b6 = sp.Integer(0)
                    for expr, a, b in segments:
                        Fb1 = sp.Poly(expr * N_b1, xi_e).integrate()
                        Fb2 = sp.Poly(expr * N_b2, xi_e).integrate()
                        Fb3 = sp.Poly(expr * N_b3, xi_e).integrate()
                        Fb4 = sp.Poly(expr * N_b4, xi_e).integrate()
                        Fb5 = sp.Poly(expr * N_b5, xi_e).integrate()
                        Fb6 = sp.Poly(expr * N_b6, xi_e).integrate()
                        int_b1 += Fb1.eval(b) - Fb1.eval(a)
                        int_b2 += Fb2.eval(b) - Fb2.eval(a)
                        int_b3 += Fb3.eval(b) - Fb3.eval(a)
                        int_b4 += Fb4.eval(b) - Fb4.eval(a)
                        int_b5 += Fb5.eval(b) - Fb5.eval(a)
                        int_b6 += Fb6.eval(b) - Fb6.eval(a)

                    total_fw1 += scale_n * int_b1
                    total_m1 += scale_n * int_b2
                    total_fk1 += scale_n * int_b3
                    total_fw2 += scale_n * int_b4
                    total_m2 += scale_n * int_b5
                    total_fk2 += scale_n * int_b6

            else:
                raise ValueError(f"Unknown load type: {load_type}")

        return sp.Matrix([[total_fu1], [total_fw1], [total_m1], [total_fk1], [total_fu2], [total_fw2], [total_m2], [total_fk2]])

    def global_distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return global element distributed load vector: T_k^T * F_local.

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 8x1 global nodal load vector [[F_x1], [F_y1], [M_1], [F_kappa1], [F_x2], [F_y2], [M_2], [F_kappa2]]
        """
        f_loc = self.distributed_load_vector(load_data)
        fu1 = f_loc[0, 0]
        fw1 = f_loc[1, 0]
        m1 = f_loc[2, 0]
        fk1 = f_loc[3, 0]
        fu2 = f_loc[4, 0]
        fw2 = f_loc[5, 0]
        m2 = f_loc[6, 0]
        fk2 = f_loc[7, 0]

        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        return sp.Matrix([
            [c * fu1 - s * fw1],
            [s * fu1 + c * fw1],
            [m1],
            [fk1],
            [c * fu2 - s * fw2],
            [s * fu2 + c * fw2],
            [m2],
            [fk2],
        ])


# Klasa elementu ramowego Timoshenki z pełnym całkowaniem
class El_2N6DOF_T_FISym:
    """Timoshenko frame element with full integration (2 nodes, 6 DOFs: u1, v1, phi1, u2, v2, phi2).

    Args:
        el_dict: Dictionary containing data required for defining finite element e.g.:
        el_dict = {"element": elements[e_id],
                    "material": materials[mat_id],
                    "cross_section": cross_sections[sec_id]["properties"]).
        sym_dict: Dictionary mapping parameter types to SymPy rationals.
        el_length: Element length as a string or numeric value.
        theta: Element orientation (rotation angle in radians).
        local_dict: Optional dictionary of custom symbols for sympify parsing.
        overwrite_kirchhoff: Optional symbolic expression (string) to override the shear modulus G.
    """

    def __init__(self, el_dict: dict, sym_dict: dict,
                el_length: str | float | int, theta: sp.Expr, local_dict: dict | None = None,
                overwrite_kirchhoff: str | bool = False) -> None:
        
        self.local_dict = local_dict or {}
        self.el_dict = el_dict
        self.sym_dict = sym_dict

        # Rozpoznaje wielokrotność pi z tolerancją numeryczną i zwraca dokładne np. pi/4
        self.theta = theta
        self.l = sp_parse_param(el_length, self.local_dict).subs(self.sym_dict.get("length", {}))
        self.E = sp_parse_param(self.el_dict["material"]["youngs_modulus"], self.local_dict).subs(self.sym_dict.get("pressure", {}))
        self.A = sp_parse_param(self.el_dict["cross_section"]["area"], self.local_dict).subs(self.sym_dict.get("area", {}))
        self.I = sp_parse_param(self.el_dict["cross_section"]["inertia_y"], self.local_dict).subs(self.sym_dict.get("inertia_y", {}))
        self.beta = sp_parse_param(self.el_dict["cross_section"]["shear_correction_factor"], self.local_dict).subs(self.sym_dict.get("shear_correction_factor", {}))
        v = sp_parse_param(self.el_dict["material"]["poissons_ratio"], self.local_dict).subs(self.sym_dict.get("poissons_ratio", {}))
        self.b_c = sp_parse_param(self.el_dict["cross_section"]["shear_width"], self.local_dict).subs(self.sym_dict.get("length", {}))
        self.S_0 = sp_parse_param(self.el_dict["cross_section"]["zuravsky_static_y"], self.local_dict).subs(self.sym_dict.get("zuravsky_static_y", {}))
        self.z_max = sp_parse_param(self.el_dict["cross_section"]["max_z"], self.local_dict).subs(self.sym_dict.get("length", {}))

        # Domyślnie słownik nie ma modułu Kirchhoffa; jeśli solver przekazuje symbol w overwrite_kirchhoff, używany jest ten symbol
        if overwrite_kirchhoff:
            self.G = sp_parse_param(overwrite_kirchhoff, self.local_dict)
        else:
            self.G = self.E / (sp.Integer(2) * (sp.Integer(1) + v))

    def transformation_matrix(self) -> sp.MatrixBase:
        """
        Return the 6x6 transformation matrix T_k mapping global to local DOFs.
        """
        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        return sp.Matrix([
            [ c, s, 0,  0, 0, 0],
            [-s, c, 0,  0, 0, 0],
            [ 0, 0, 1,  0, 0, 0],
            [ 0, 0, 0,  c, s, 0],
            [ 0, 0, 0, -s, c, 0],
            [ 0, 0, 0,  0, 0, 1],
        ])

    def stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the local 6x6 stiffness matrix for local DOFs (u1*, w1*, phi1*, u2*, w2*, phi2*).
        """
        l = self.l
        k_a = self.E * self.A / l
        psi_m = self.E * self.I / l
        psi_v = self.beta * self.G * self.A / (sp.Integer(6) * l)

        return sp.Matrix([
            [ k_a,            0,                      0, -k_a,             0,                     0],
            [   0,    6 * psi_v,          3 * psi_v * l,    0,    -6 * psi_v,         3 * psi_v * l],
            [   0, 3 * psi_v * l, psi_m + 2 * psi_v * l**2,    0, -3 * psi_v * l, -psi_m + psi_v * l**2],
            [-k_a,            0,                      0,  k_a,             0,                     0],
            [   0,   -6 * psi_v,         -3 * psi_v * l,    0,     6 * psi_v,        -3 * psi_v * l],
            [   0, 3 * psi_v * l, -psi_m + psi_v * l**2,    0, -3 * psi_v * l, psi_m + 2 * psi_v * l**2],
        ])

    def global_stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the evaluated 6x6 global stiffness matrix for global DOFs (u1, v1, phi1, u2, v2, phi2).
        """
        l = self.l
        k_a = self.E * self.A / l
        psi_m = self.E * self.I / l
        psi_v = self.beta * self.G * self.A / (sp.Integer(6) * l)

        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        k_11 = k_a * c**2 + 6 * psi_v * s**2
        k_22 = k_a * s**2 + 6 * psi_v * c**2
        k_12 = (k_a - 6 * psi_v) * c * s

        return sp.Matrix([
            [          k_11,          k_12,         -3 * psi_v * l * s,          -k_11,          -k_12,         -3 * psi_v * l * s],
            [          k_12,          k_22,          3 * psi_v * l * c,          -k_12,          -k_22,          3 * psi_v * l * c],
            [-3 * psi_v * l * s,  3 * psi_v * l * c, psi_m + 2 * psi_v * l**2,  3 * psi_v * l * s, -3 * psi_v * l * c, -psi_m + psi_v * l**2],
            [         -k_11,         -k_12,          3 * psi_v * l * s,           k_11,           k_12,          3 * psi_v * l * s],
            [         -k_12,         -k_22,         -3 * psi_v * l * c,           k_12,           k_22,         -3 * psi_v * l * c],
            [-3 * psi_v * l * s,  3 * psi_v * l * c, -psi_m + psi_v * l**2,  3 * psi_v * l * s, -3 * psi_v * l * c, psi_m + 2 * psi_v * l**2],
        ])

    def latex_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the local stiffness matrix using k_a, Psi_M, Psi_V, l.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        k_a, Psi_M, Psi_V, l = sp.symbols("k_a, Psi_M, Psi_V, l", real = True)
        base_matrix = sp.Matrix([
            [ k_a,            0,                      0, -k_a,             0,                     0],
            [   0,    6 * Psi_V,          3 * Psi_V * l,    0,    -6 * Psi_V,         3 * Psi_V * l],
            [   0, 3 * Psi_V * l, Psi_M + 2 * Psi_V * l**2,    0, -3 * Psi_V * l, -Psi_M + Psi_V * l**2],
            [-k_a,            0,                      0,  k_a,             0,                     0],
            [   0,   -6 * Psi_V,         -3 * Psi_V * l,    0,     6 * Psi_V,        -3 * Psi_V * l],
            [   0, 3 * Psi_V * l, -Psi_M + Psi_V * l**2,    0, -3 * Psi_V * l, Psi_M + 2 * Psi_V * l**2],
        ])
        return sp.latex(base_matrix, order = "none")

    def latex_global_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the global stiffness matrix using k_a, Psi_M, Psi_V, l, s, c.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        k_a, Psi_M, Psi_V, l, s, c = sp.symbols("k_a, Psi_M, Psi_V, l, s, c", real = True)

        k_11 = k_a * c**2 + 6 * Psi_V * s**2
        k_22 = k_a * s**2 + 6 * Psi_V * c**2
        k_12 = (k_a - 6 * Psi_V) * c * s

        base_matrix = sp.Matrix([
            [          k_11,          k_12,         -3 * Psi_V * l * s,          -k_11,          -k_12,         -3 * Psi_V * l * s],
            [          k_12,          k_22,          3 * Psi_V * l * c,          -k_12,          -k_22,          3 * Psi_V * l * c],
            [-3 * Psi_V * l * s,  3 * Psi_V * l * c, Psi_M + 2 * Psi_V * l**2,  3 * Psi_V * l * s, -3 * Psi_V * l * c, -Psi_M + Psi_V * l**2],
            [         -k_11,         -k_12,          3 * Psi_V * l * s,           k_11,           k_12,          3 * Psi_V * l * s],
            [         -k_12,         -k_22,         -3 * Psi_V * l * c,           k_12,           k_22,         -3 * Psi_V * l * c],
            [-3 * Psi_V * l * s,  3 * Psi_V * l * c, -Psi_M + Psi_V * l**2,  3 * Psi_V * l * s, -3 * Psi_V * l * c, Psi_M + 2 * Psi_V * l**2],
        ])
        return sp.latex(base_matrix, order = "none")

    def shape_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 3x6 combined shape function matrix for [u*(xi), w*(xi), phi*(xi)]^T in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        return sp.Matrix([
            [1 - xi,      0,      0, xi,  0,  0],
            [     0, 1 - xi,      0,  0, xi,  0],
            [     0,      0, 1 - xi,  0,  0, xi],
        ])

    def shape_matrix_u(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 axial shape function row vector (N_u) for u*(xi) in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        return sp.Matrix([[1 - xi, 0, 0, xi, 0, 0]])

    def shape_matrix_w(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 transverse deflection shape function row vector (N_w) for w*(xi) in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        return sp.Matrix([[0, 1 - xi, 0, 0, xi, 0]])

    def shape_matrix_phi(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 rotation shape function row vector (N_phi) for phi*(xi) in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        return sp.Matrix([[0, 0, 1 - xi, 0, 0, xi]])

    def inter_gradient_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 3x6 combined gradient-interpolation matrix for [du*/dx, dw*/dx, dphi*/dx]^T in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([
            [-sp.Integer(1) / l,                  0,                  0, sp.Integer(1) / l,                 0,                 0],
            [                 0, -sp.Integer(1) / l,                  0,                 0, sp.Integer(1) / l,                 0],
            [                 0,                  0, -sp.Integer(1) / l,                 0,                 0, sp.Integer(1) / l],
        ])

    def inter_gradient_matrix_u(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 axial gradient-interpolation row vector (B_u) for du*/dx in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[-sp.Integer(1) / l, 0, 0, sp.Integer(1) / l, 0, 0]])

    def inter_gradient_matrix_w(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 transverse deflection gradient-interpolation row vector (B_w) for dw*/dx in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[0, -sp.Integer(1) / l, 0, 0, sp.Integer(1) / l, 0]])

    def inter_gradient_matrix_phi(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 rotation gradient-interpolation row vector (B_phi) for dphi*/dx in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[0, 0, -sp.Integer(1) / l, 0, 0, sp.Integer(1) / l]])

    def distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return local element distributed load vector combining axial and transverse loads.

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 6x1 local nodal load vector [[F_u1*], [F_w1*], [0], [F_u2*], [F_w2*], [0]]
        """
        xi_e = FormulateDistributionElSym.XI_E
        shape_u = self.shape_matrix_u(xi_e)
        shape_w = self.shape_matrix_w(xi_e)

        N_u1 = shape_u[0, 0]
        N_u2 = shape_u[0, 3]
        N_w1 = shape_w[0, 1]
        N_w2 = shape_w[0, 4]

        dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
        dist_subs = self.sym_dict.get("distributed_load", {}) if self.sym_dict else {}

        total_fu1 = sp.Integer(0)
        total_fw1 = sp.Integer(0)
        total_fu2 = sp.Integer(0)
        total_fw2 = sp.Integer(0)

        for load_dict in load_data:
            base_fac = sp_parse_param(load_dict["base_intensity"], self.local_dict)
            if dist_subs:
                base_fac = base_fac.subs(dist_subs)
            if base_fac == 0:
                continue

            ax_fac = sp_parse_param(load_dict["axial_factor"], self.local_dict)
            norm_fac = sp_parse_param(load_dict["normal_factor"], self.local_dict)
            if dim_subs:
                ax_fac = ax_fac.subs(dim_subs)
                norm_fac = norm_fac.subs(dim_subs)

            if ax_fac == 0 and norm_fac == 0:
                continue

            load_type = load_dict["type"]

            if load_type == "constant":
                if ax_fac != 0:
                    half_ax = base_fac * ax_fac * self.l * sp.Rational(1, 2)
                    total_fu1 += half_ax
                    total_fu2 += half_ax

                if norm_fac != 0:
                    half_norm = base_fac * norm_fac * self.l * sp.Rational(1, 2)
                    total_fw1 += half_norm
                    total_fw2 += half_norm

            elif load_type in ("polynomial_bezier", "piecewise_linear"):
                segments = FormulateDistributionElSym(
                    load_data=load_dict,
                    sympy_local=self.local_dict,
                    sym_dict=self.sym_dict,
                    xi_e=xi_e,
                ).SymPy_segments()

                if ax_fac != 0:
                    scale_ax = base_fac * ax_fac * self.l
                    int_u1 = sp.Integer(0)
                    int_u2 = sp.Integer(0)
                    for expr, a, b in segments:
                        Fu1 = sp.Poly(expr * N_u1, xi_e).integrate()
                        Fu2 = sp.Poly(expr * N_u2, xi_e).integrate()
                        int_u1 += Fu1.eval(b) - Fu1.eval(a)
                        int_u2 += Fu2.eval(b) - Fu2.eval(a)

                    total_fu1 += scale_ax * int_u1
                    total_fu2 += scale_ax * int_u2

                if norm_fac != 0:
                    scale_n = base_fac * norm_fac * self.l
                    int_w1 = sp.Integer(0)
                    int_w2 = sp.Integer(0)
                    for expr, a, b in segments:
                        Fw1 = sp.Poly(expr * N_w1, xi_e).integrate()
                        Fw2 = sp.Poly(expr * N_w2, xi_e).integrate()
                        int_w1 += Fw1.eval(b) - Fw1.eval(a)
                        int_w2 += Fw2.eval(b) - Fw2.eval(a)

                    total_fw1 += scale_n * int_w1
                    total_fw2 += scale_n * int_w2

            else:
                raise ValueError(f"Unknown load type: {load_type}")

        return sp.Matrix([[total_fu1], [total_fw1], [sp.Integer(0)], [total_fu2], [total_fw2], [sp.Integer(0)]])

    def global_distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return global element distributed load vector: T_k^T * F_local.

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 6x1 global nodal load vector [[F_x1], [F_y1], [0], [F_x2], [F_y2], [0]]
        """
        f_loc = self.distributed_load_vector(load_data)
        fu1 = f_loc[0, 0]
        fw1 = f_loc[1, 0]
        m1 = f_loc[2, 0]
        fu2 = f_loc[3, 0]
        fw2 = f_loc[4, 0]
        m2 = f_loc[5, 0]

        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        return sp.Matrix([
            [c * fu1 - s * fw1],
            [s * fu1 + c * fw1],
            [m1],
            [c * fu2 - s * fw2],
            [s * fu2 + c * fw2],
            [m2],
        ])


# Klasa elementu ramowego Timoshenki ze zredukowanym całkowaniem
class El_2N6DOF_T_RISym:
    """Timoshenko frame element with reduced integration (2 nodes, 6 DOFs: u1, v1, phi1, u2, v2, phi2).

    Args:
        el_dict: Dictionary containing data required for defining finite element e.g.:
        el_dict = {"element": elements[e_id],
                    "material": materials[mat_id],
                    "cross_section": cross_sections[sec_id]["properties"]).
        sym_dict: Dictionary mapping parameter types to SymPy rationals.
        el_length: Element length as a string or numeric value.
        theta: Element orientation (rotation angle in radians).
        local_dict: Optional dictionary of custom symbols for sympify parsing.
        overwrite_kirchhoff: Optional symbolic expression (string) to override the shear modulus G.
    """

    def __init__(self, el_dict: dict, sym_dict: dict,
                el_length: str | float | int, theta: sp.Expr, local_dict: dict | None = None,
                overwrite_kirchhoff: str | bool = False) -> None:
        
        self.local_dict = local_dict or {}
        self.el_dict = el_dict
        self.sym_dict = sym_dict

        # Rozpoznaje wielokrotność pi z tolerancją numeryczną i zwraca dokładne np. pi/4
        self.theta = theta
        self.l = sp_parse_param(el_length, self.local_dict).subs(self.sym_dict.get("length", {}))
        self.E = sp_parse_param(self.el_dict["material"]["youngs_modulus"], self.local_dict).subs(self.sym_dict.get("pressure", {}))
        self.A = sp_parse_param(self.el_dict["cross_section"]["area"], self.local_dict).subs(self.sym_dict.get("area", {}))
        self.I = sp_parse_param(self.el_dict["cross_section"]["inertia_y"], self.local_dict).subs(self.sym_dict.get("inertia_y", {}))
        self.beta = sp_parse_param(self.el_dict["cross_section"]["shear_correction_factor"], self.local_dict).subs(self.sym_dict.get("shear_correction_factor", {}))
        v = sp_parse_param(self.el_dict["material"]["poissons_ratio"], self.local_dict).subs(self.sym_dict.get("poissons_ratio", {}))
        self.b_c = sp_parse_param(self.el_dict["cross_section"]["shear_width"], self.local_dict).subs(self.sym_dict.get("length", {}))
        self.S_0 = sp_parse_param(self.el_dict["cross_section"]["zuravsky_static_y"], self.local_dict).subs(self.sym_dict.get("zuravsky_static_y", {}))
        self.z_max = sp_parse_param(self.el_dict["cross_section"]["max_z"], self.local_dict).subs(self.sym_dict.get("length", {}))

        # Domyślnie słownik nie ma modułu Kirchhoffa; jeśli solver przekazuje symbol w overwrite_kirchhoff, używany jest ten symbol
        if overwrite_kirchhoff:
            self.G = sp_parse_param(overwrite_kirchhoff, self.local_dict)
        else:
            self.G = self.E / (sp.Integer(2) * (sp.Integer(1) + v))

    def transformation_matrix(self) -> sp.MatrixBase:
        """
        Return the 6x6 transformation matrix T_k mapping global to local DOFs.
        """
        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        return sp.Matrix([
            [ c, s, 0,  0, 0, 0],
            [-s, c, 0,  0, 0, 0],
            [ 0, 0, 1,  0, 0, 0],
            [ 0, 0, 0,  c, s, 0],
            [ 0, 0, 0, -s, c, 0],
            [ 0, 0, 0,  0, 0, 1],
        ])

    def stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the local 6x6 stiffness matrix for local DOFs (u1*, w1*, phi1*, u2*, w2*, phi2*).
        """
        l = self.l
        k_a = self.E * self.A / l
        psi_m = self.E * self.I / l
        psi_v = self.beta * self.G * self.A / (sp.Integer(12) * l)

        return sp.Matrix([
            [ k_a,             0,                       0, -k_a,              0,                       0],
            [   0,    12 * psi_v,           6 * psi_v * l,    0,    -12 * psi_v,           6 * psi_v * l],
            [   0, 6 * psi_v * l, psi_m + 3 * psi_v * l**2,    0, -6 * psi_v * l, -psi_m + 3 * psi_v * l**2],
            [-k_a,             0,                       0,  k_a,              0,                       0],
            [   0,   -12 * psi_v,          -6 * psi_v * l,    0,     12 * psi_v,          -6 * psi_v * l],
            [   0, 6 * psi_v * l, -psi_m + 3 * psi_v * l**2,    0, -6 * psi_v * l,  psi_m + 3 * psi_v * l**2],
        ])

    def global_stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the evaluated 6x6 global stiffness matrix for global DOFs (u1, v1, phi1, u2, v2, phi2).
        """
        l = self.l
        k_a = self.E * self.A / l
        psi_m = self.E * self.I / l
        psi_v = self.beta * self.G * self.A / (sp.Integer(12) * l)

        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        k_11 = k_a * c**2 + 12 * psi_v * s**2
        k_22 = k_a * s**2 + 12 * psi_v * c**2
        k_12 = (k_a - 12 * psi_v) * c * s

        return sp.Matrix([
            [          k_11,          k_12,         -6 * psi_v * l * s,          -k_11,          -k_12,         -6 * psi_v * l * s],
            [          k_12,          k_22,          6 * psi_v * l * c,          -k_12,          -k_22,          6 * psi_v * l * c],
            [-6 * psi_v * l * s,  6 * psi_v * l * c, psi_m + 3 * psi_v * l**2,  6 * psi_v * l * s, -6 * psi_v * l * c, -psi_m + 3 * psi_v * l**2],
            [         -k_11,         -k_12,          6 * psi_v * l * s,           k_11,           k_12,          6 * psi_v * l * s],
            [         -k_12,         -k_22,         -6 * psi_v * l * c,           k_12,           k_22,         -6 * psi_v * l * c],
            [-6 * psi_v * l * s,  6 * psi_v * l * c, -psi_m + 3 * psi_v * l**2,  6 * psi_v * l * s, -6 * psi_v * l * c,  psi_m + 3 * psi_v * l**2],
        ])

    def latex_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the local stiffness matrix using k_a, Psi_M, Psi_V, l.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        k_a, Psi_M, Psi_V, l = sp.symbols("k_a, Psi_M, Psi_V, l", real = True)
        base_matrix = sp.Matrix([
            [ k_a,             0,                       0, -k_a,              0,                       0],
            [   0,    12 * Psi_V,           6 * Psi_V * l,    0,    -12 * Psi_V,           6 * Psi_V * l],
            [   0, 6 * Psi_V * l, Psi_M + 3 * Psi_V * l**2,    0, -6 * Psi_V * l, -Psi_M + 3 * Psi_V * l**2],
            [-k_a,             0,                       0,  k_a,              0,                       0],
            [   0,   -12 * Psi_V,          -6 * Psi_V * l,    0,     12 * Psi_V,          -6 * Psi_V * l],
            [   0, 6 * Psi_V * l, -Psi_M + 3 * Psi_V * l**2,    0, -6 * Psi_V * l,  Psi_M + 3 * Psi_V * l**2],
        ])
        return sp.latex(base_matrix, order = "none")

    def latex_global_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the global stiffness matrix using k_a, Psi_M, Psi_V, l, s, c.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        k_a, Psi_M, Psi_V, l, s, c = sp.symbols("k_a, Psi_M, Psi_V, l, s, c", real = True)

        k_11 = k_a * c**2 + 12 * Psi_V * s**2
        k_22 = k_a * s**2 + 12 * Psi_V * c**2
        k_12 = (k_a - 12 * Psi_V) * c * s

        base_matrix = sp.Matrix([
            [          k_11,          k_12,         -6 * Psi_V * l * s,          -k_11,          -k_12,         -6 * Psi_V * l * s],
            [          k_12,          k_22,          6 * Psi_V * l * c,          -k_12,          -k_22,          6 * Psi_V * l * c],
            [-6 * Psi_V * l * s,  6 * Psi_V * l * c, Psi_M + 3 * Psi_V * l**2,  6 * Psi_V * l * s, -6 * Psi_V * l * c, -Psi_M + 3 * Psi_V * l**2],
            [         -k_11,         -k_12,          6 * Psi_V * l * s,           k_11,           k_12,          6 * Psi_V * l * s],
            [         -k_12,         -k_22,         -6 * Psi_V * l * c,           k_12,           k_22,         -6 * Psi_V * l * c],
            [-6 * Psi_V * l * s,  6 * Psi_V * l * c, -Psi_M + 3 * Psi_V * l**2,  6 * Psi_V * l * s, -6 * Psi_V * l * c,  Psi_M + 3 * Psi_V * l**2],
        ])
        return sp.latex(base_matrix, order = "none")

    def shape_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 3x6 combined shape function matrix for [u*(xi), w*(xi), phi*(xi)]^T in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        return sp.Matrix([
            [1 - xi,      0,      0, xi,  0,  0],
            [     0, 1 - xi,      0,  0, xi,  0],
            [     0,      0, 1 - xi,  0,  0, xi],
        ])

    def shape_matrix_u(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 axial shape function row vector (N_u) for u*(xi) in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        return sp.Matrix([[1 - xi, 0, 0, xi, 0, 0]])

    def shape_matrix_w(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 transverse deflection shape function row vector (N_w) for w*(xi) in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        return sp.Matrix([[0, 1 - xi, 0, 0, xi, 0]])

    def shape_matrix_phi(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 rotation shape function row vector (N_phi) for phi*(xi) in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        return sp.Matrix([[0, 0, 1 - xi, 0, 0, xi]])

    def inter_gradient_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 3x6 combined gradient-interpolation matrix for [du*/dx, dw*/dx, dphi*/dx]^T in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([
            [-sp.Integer(1) / l,                  0,                  0, sp.Integer(1) / l,                 0,                 0],
            [                 0, -sp.Integer(1) / l,                  0,                 0, sp.Integer(1) / l,                 0],
            [                 0,                  0, -sp.Integer(1) / l,                 0,                 0, sp.Integer(1) / l],
        ])

    def inter_gradient_matrix_u(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 axial gradient-interpolation row vector (B_u) for du*/dx in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[-sp.Integer(1) / l, 0, 0, sp.Integer(1) / l, 0, 0]])

    def inter_gradient_matrix_w(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 transverse deflection gradient-interpolation row vector (B_w) for dw*/dx in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[0, -sp.Integer(1) / l, 0, 0, sp.Integer(1) / l, 0]])

    def inter_gradient_matrix_phi(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 rotation gradient-interpolation row vector (B_phi) for dphi*/dx in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[0, 0, -sp.Integer(1) / l, 0, 0, sp.Integer(1) / l]])

    def distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return local element distributed load vector combining axial and transverse loads.

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 6x1 local nodal load vector [[F_u1*], [F_w1*], [0], [F_u2*], [F_w2*], [0]]
        """
        xi_e = FormulateDistributionElSym.XI_E
        shape_u = self.shape_matrix_u(xi_e)
        shape_w = self.shape_matrix_w(xi_e)

        N_u1 = shape_u[0, 0]
        N_u2 = shape_u[0, 3]
        N_w1 = shape_w[0, 1]
        N_w2 = shape_w[0, 4]

        dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
        dist_subs = self.sym_dict.get("distributed_load", {}) if self.sym_dict else {}

        total_fu1 = sp.Integer(0)
        total_fw1 = sp.Integer(0)
        total_fu2 = sp.Integer(0)
        total_fw2 = sp.Integer(0)

        for load_dict in load_data:
            base_fac = sp_parse_param(load_dict["base_intensity"], self.local_dict)
            if dist_subs:
                base_fac = base_fac.subs(dist_subs)
            if base_fac == 0:
                continue

            ax_fac = sp_parse_param(load_dict["axial_factor"], self.local_dict)
            norm_fac = sp_parse_param(load_dict["normal_factor"], self.local_dict)
            if dim_subs:
                ax_fac = ax_fac.subs(dim_subs)
                norm_fac = norm_fac.subs(dim_subs)

            if ax_fac == 0 and norm_fac == 0:
                continue

            load_type = load_dict["type"]

            if load_type == "constant":
                if ax_fac != 0:
                    half_ax = base_fac * ax_fac * self.l * sp.Rational(1, 2)
                    total_fu1 += half_ax
                    total_fu2 += half_ax

                if norm_fac != 0:
                    half_norm = base_fac * norm_fac * self.l * sp.Rational(1, 2)
                    total_fw1 += half_norm
                    total_fw2 += half_norm

            elif load_type in ("polynomial_bezier", "piecewise_linear"):
                segments = FormulateDistributionElSym(
                    load_data=load_dict,
                    sympy_local=self.local_dict,
                    sym_dict=self.sym_dict,
                    xi_e=xi_e,
                ).SymPy_segments()

                if ax_fac != 0:
                    scale_ax = base_fac * ax_fac * self.l
                    int_u1 = sp.Integer(0)
                    int_u2 = sp.Integer(0)
                    for expr, a, b in segments:
                        Fu1 = sp.Poly(expr * N_u1, xi_e).integrate()
                        Fu2 = sp.Poly(expr * N_u2, xi_e).integrate()
                        int_u1 += Fu1.eval(b) - Fu1.eval(a)
                        int_u2 += Fu2.eval(b) - Fu2.eval(a)

                    total_fu1 += scale_ax * int_u1
                    total_fu2 += scale_ax * int_u2

                if norm_fac != 0:
                    scale_n = base_fac * norm_fac * self.l
                    int_w1 = sp.Integer(0)
                    int_w2 = sp.Integer(0)
                    for expr, a, b in segments:
                        Fw1 = sp.Poly(expr * N_w1, xi_e).integrate()
                        Fw2 = sp.Poly(expr * N_w2, xi_e).integrate()
                        int_w1 += Fw1.eval(b) - Fw1.eval(a)
                        int_w2 += Fw2.eval(b) - Fw2.eval(a)

                    total_fw1 += scale_n * int_w1
                    total_fw2 += scale_n * int_w2

            else:
                raise ValueError(f"Unknown load type: {load_type}")

        return sp.Matrix([[total_fu1], [total_fw1], [sp.Integer(0)], [total_fu2], [total_fw2], [sp.Integer(0)]])

    def global_distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return global element distributed load vector: T_k^T * F_local.

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 6x1 global nodal load vector [[F_x1], [F_y1], [0], [F_x2], [F_y2], [0]]
        """
        f_loc = self.distributed_load_vector(load_data)
        fu1 = f_loc[0, 0]
        fw1 = f_loc[1, 0]
        m1 = f_loc[2, 0]
        fu2 = f_loc[3, 0]
        fw2 = f_loc[4, 0]
        m2 = f_loc[5, 0]

        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        return sp.Matrix([
            [c * fu1 - s * fw1],
            [s * fu1 + c * fw1],
            [m1],
            [c * fu2 - s * fw2],
            [s * fu2 + c * fw2],
            [m2],
        ])


# Klasa ścisłego elementu ramowego Timoshenki
class El_2N6DOF_T_EXSym:
    """Exact Timoshenko frame element (2 nodes, 6 DOFs: u1, v1, phi1, u2, v2, phi2).

    Args:
        el_dict: Dictionary containing data required for defining finite element e.g.:
        el_dict = {"element": elements[e_id],
                    "material": materials[mat_id],
                    "cross_section": cross_sections[sec_id]["properties"]).
        sym_dict: Dictionary mapping parameter types to SymPy rationals.
        el_length: Element length as a string or numeric value.
        theta: Element orientation (rotation angle in radians).
        local_dict: Optional dictionary of custom symbols for sympify parsing.
        overwrite_kirchhoff: Optional symbolic expression (string) to override the shear modulus G.
        overwrite_shear_param: Optional symbolic expression (string) to override the dimensionless shear parameter Phi.
    """

    def __init__(self, el_dict: dict, sym_dict: dict,
                el_length: str | float | int, theta: sp.Expr, local_dict: dict | None = None,
                overwrite_kirchhoff: str | bool = False,
                overwrite_shear_param: str | bool = False) -> None:
        
        self.local_dict = local_dict or {}
        self.el_dict = el_dict
        self.sym_dict = sym_dict

        # Rozpoznaje wielokrotność pi z tolerancją numeryczną i zwraca dokładne np. pi/4
        self.theta = theta
        self.l = sp_parse_param(el_length, self.local_dict).subs(self.sym_dict.get("length", {}))
        self.E = sp_parse_param(self.el_dict["material"]["youngs_modulus"], self.local_dict).subs(self.sym_dict.get("pressure", {}))
        self.A = sp_parse_param(self.el_dict["cross_section"]["area"], self.local_dict).subs(self.sym_dict.get("area", {}))
        self.I = sp_parse_param(self.el_dict["cross_section"]["inertia_y"], self.local_dict).subs(self.sym_dict.get("inertia_y", {}))
        self.beta = sp_parse_param(self.el_dict["cross_section"]["shear_correction_factor"], self.local_dict).subs(self.sym_dict.get("shear_correction_factor", {}))
        v = sp_parse_param(self.el_dict["material"]["poissons_ratio"], self.local_dict).subs(self.sym_dict.get("poissons_ratio", {}))
        self.b_c = sp_parse_param(self.el_dict["cross_section"]["shear_width"], self.local_dict).subs(self.sym_dict.get("length", {}))
        self.S_0 = sp_parse_param(self.el_dict["cross_section"]["zuravsky_static_y"], self.local_dict).subs(self.sym_dict.get("zuravsky_static_y", {}))
        self.z_max = sp_parse_param(self.el_dict["cross_section"]["max_z"], self.local_dict).subs(self.sym_dict.get("length", {}))

        # Domyślnie słownik nie ma modułu Kirchhoffa; jeśli solver przekazuje symbol w overwrite_kirchhoff, używany jest ten symbol
        if overwrite_kirchhoff:
            self.G = sp_parse_param(overwrite_kirchhoff, self.local_dict)
        else:
            self.G = self.E / (sp.Integer(2) * (sp.Integer(1) + v))

        # Jeśli solver przekazuje symbol w overwrite_shear_param, nadpisuje bezwymiarowy parametr ścinania Phi
        if overwrite_shear_param:
            self.Phi = sp_parse_param(overwrite_shear_param, self.local_dict)
        else:
            self.Phi = sp.Integer(6) * self.E * self.I / (self.beta * self.G * self.A * self.l**2)

    def transformation_matrix(self) -> sp.MatrixBase:
        """
        Return the 6x6 transformation matrix T_k mapping global to local DOFs.
        """
        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        return sp.Matrix([
            [ c, s, 0,  0, 0, 0],
            [-s, c, 0,  0, 0, 0],
            [ 0, 0, 1,  0, 0, 0],
            [ 0, 0, 0,  c, s, 0],
            [ 0, 0, 0, -s, c, 0],
            [ 0, 0, 0,  0, 0, 1],
        ])

    def stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the local 6x6 stiffness matrix for local DOFs (u1*, w1*, phi1*, u2*, w2*, phi2*).
        """
        l = self.l
        Phi = self.Phi
        k_a = self.E * self.A / l
        psi_e = self.E * self.I / (l**3 * (2 * Phi + 1))

        return sp.Matrix([
            [ k_a,             0,                         0, -k_a,              0,                          0],
            [   0,    12 * psi_e,             6 * psi_e * l,    0,    -12 * psi_e,              6 * psi_e * l],
            [   0, 6 * psi_e * l, 2 * psi_e * l**2 * (Phi + 2),    0, -6 * psi_e * l, -2 * psi_e * l**2 * (Phi - 1)],
            [-k_a,             0,                         0,  k_a,              0,                          0],
            [   0,   -12 * psi_e,            -6 * psi_e * l,    0,     12 * psi_e,             -6 * psi_e * l],
            [   0, 6 * psi_e * l, -2 * psi_e * l**2 * (Phi - 1),    0, -6 * psi_e * l,  2 * psi_e * l**2 * (Phi + 2)],
        ])

    def global_stiffness_matrix(self) -> sp.MatrixBase:
        """
        Return the evaluated 6x6 global stiffness matrix for global DOFs (u1, v1, phi1, u2, v2, phi2).
        """
        l = self.l
        Phi = self.Phi
        k_a = self.E * self.A / l
        psi_e = self.E * self.I / (l**3 * (2 * Phi + 1))

        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        k_11 = k_a * c**2 + 12 * psi_e * s**2
        k_22 = k_a * s**2 + 12 * psi_e * c**2
        k_12 = (k_a - 12 * psi_e) * c * s

        return sp.Matrix([
            [          k_11,          k_12,         -6 * psi_e * l * s,          -k_11,          -k_12,         -6 * psi_e * l * s],
            [          k_12,          k_22,          6 * psi_e * l * c,          -k_12,          -k_22,          6 * psi_e * l * c],
            [-6 * psi_e * l * s,  6 * psi_e * l * c, 2 * psi_e * l**2 * (Phi + 2),  6 * psi_e * l * s, -6 * psi_e * l * c, -2 * psi_e * l**2 * (Phi - 1)],
            [         -k_11,         -k_12,          6 * psi_e * l * s,           k_11,           k_12,          6 * psi_e * l * s],
            [         -k_12,         -k_22,         -6 * psi_e * l * c,           k_12,           k_22,         -6 * psi_e * l * c],
            [-6 * psi_e * l * s,  6 * psi_e * l * c, -2 * psi_e * l**2 * (Phi - 1),  6 * psi_e * l * s, -6 * psi_e * l * c,  2 * psi_e * l**2 * (Phi + 2)],
        ])

    def latex_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the local stiffness matrix using k_a, Psi_E, Phi, l.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        k_a, Psi_E, Phi, l = sp.symbols("k_a, Psi_E, Phi, l", real = True)
        base_matrix = sp.Matrix([
            [ k_a,             0,                         0, -k_a,              0,                          0],
            [   0,    12 * Psi_E,             6 * Psi_E * l,    0,    -12 * Psi_E,              6 * Psi_E * l],
            [   0, 6 * Psi_E * l, 2 * Psi_E * l**2 * (Phi + 2),    0, -6 * Psi_E * l, -2 * Psi_E * l**2 * (Phi - 1)],
            [-k_a,             0,                         0,  k_a,              0,                          0],
            [   0,   -12 * Psi_E,            -6 * Psi_E * l,    0,     12 * Psi_E,             -6 * Psi_E * l],
            [   0, 6 * Psi_E * l, -2 * Psi_E * l**2 * (Phi - 1),    0, -6 * Psi_E * l,  2 * Psi_E * l**2 * (Phi + 2)],
        ])
        return sp.latex(base_matrix, order = "none")

    def latex_global_stiffness_matrix(self) -> str:
        """
        Return a clean, symbolic LaTeX string of the global stiffness matrix using k_a, Psi_E, Phi, l, s, c.

        Note:
            Instance attributes do not alter the returned symbolic formula.
        """
        k_a, Psi_E, Phi, l, s, c = sp.symbols("k_a, Psi_E, Phi, l, s, c", real = True)

        k_11 = k_a * c**2 + 12 * Psi_E * s**2
        k_22 = k_a * s**2 + 12 * Psi_E * c**2
        k_12 = (k_a - 12 * Psi_E) * c * s

        base_matrix = sp.Matrix([
            [          k_11,          k_12,         -6 * Psi_E * l * s,          -k_11,          -k_12,         -6 * Psi_E * l * s],
            [          k_12,          k_22,          6 * Psi_E * l * c,          -k_12,          -k_22,          6 * Psi_E * l * c],
            [-6 * Psi_E * l * s,  6 * Psi_E * l * c, 2 * Psi_E * l**2 * (Phi + 2),  6 * Psi_E * l * s, -6 * Psi_E * l * c, -2 * Psi_E * l**2 * (Phi - 1)],
            [         -k_11,         -k_12,          6 * Psi_E * l * s,           k_11,           k_12,          6 * Psi_E * l * s],
            [         -k_12,         -k_22,         -6 * Psi_E * l * c,           k_12,           k_22,         -6 * Psi_E * l * c],
            [-6 * Psi_E * l * s,  6 * Psi_E * l * c, -2 * Psi_E * l**2 * (Phi - 1),  6 * Psi_E * l * s, -6 * Psi_E * l * c,  2 * Psi_E * l**2 * (Phi + 2)],
        ])
        return sp.latex(base_matrix, order = "none")

    def shape_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 3x6 combined shape function matrix for [u*(xi), w*(xi), phi*(xi)]^T in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        Phi = self.Phi
        denom = 1 + 2 * Phi

        return sp.Matrix([
            [1 - xi, 0, 0, xi, 0, 0],
            [
                0,
                (1 - 3 * xi**2 + 2 * xi**3 + 2 * Phi * (1 - xi)) / denom,
                l * (xi - 2 * xi**2 + xi**3 + Phi * (xi - xi**2)) / denom,
                0,
                (3 * xi**2 - 2 * xi**3 + 2 * Phi * xi) / denom,
                l * (-xi**2 + xi**3 + Phi * (xi**2 - xi)) / denom,
            ],
            [
                0,
                6 * (xi**2 - xi) / (l * denom),
                (1 - 4 * xi + 3 * xi**2 + 2 * Phi * (1 - xi)) / denom,
                0,
                6 * (xi - xi**2) / (l * denom),
                (-2 * xi + 3 * xi**2 + 2 * Phi * xi) / denom,
            ],
        ])

    def shape_matrix_u(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 axial shape function row vector (N_u) for u*(xi) in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        return sp.Matrix([[1 - xi, 0, 0, xi, 0, 0]])

    def shape_matrix_w(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 transverse deflection shape function row vector (N_w) for w*(xi) in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        Phi = self.Phi
        return (sp.Integer(1) / (1 + 2 * Phi)) * sp.Matrix([[
            0,
            1 - 3 * xi**2 + 2 * xi**3 + 2 * Phi * (1 - xi),
            l * (xi - 2 * xi**2 + xi**3 + Phi * (xi - xi**2)),
            0,
            3 * xi**2 - 2 * xi**3 + 2 * Phi * xi,
            l * (-xi**2 + xi**3 + Phi * (xi**2 - xi)),
        ]])

    def shape_matrix_phi(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 rotation shape function row vector (N_phi) for phi*(xi) in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        Phi = self.Phi
        return (sp.Integer(1) / (l * (1 + 2 * Phi))) * sp.Matrix([[
            0,
            6 * (xi**2 - xi),
            l * (1 - 4 * xi + 3 * xi**2 + 2 * Phi * (1 - xi)),
            0,
            6 * (xi - xi**2),
            l * (-2 * xi + 3 * xi**2 + 2 * Phi * xi),
        ]])

    def inter_gradient_matrix(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 3x6 combined gradient-interpolation matrix for [du*/dx, dphi*/dx, gamma_xz]^T in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        Phi = self.Phi
        denom = 1 + 2 * Phi

        return sp.Matrix([
            [-sp.Integer(1) / l, 0, 0, sp.Integer(1) / l, 0, 0],
            [
                0,
                (12 * xi - 6) / (l**2 * denom),
                (-2 * Phi * l + 6 * l * xi - 4 * l) / (l**2 * denom),
                0,
                (6 - 12 * xi) / (l**2 * denom),
                (2 * Phi * l + 6 * l * xi - 2 * l) / (l**2 * denom),
            ],
            [
                0,
                -2 * Phi / (l * denom),
                -Phi / denom,
                0,
                2 * Phi / (l * denom),
                -Phi / denom,
            ],
        ])

    def inter_gradient_matrix_u(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 axial gradient-interpolation row vector (B_u) for du*/dx in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        return sp.Matrix([[-sp.Integer(1) / l, 0, 0, sp.Integer(1) / l, 0, 0]])

    def inter_gradient_matrix_b(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 bending gradient-interpolation row vector (B_b) for curvature dphi*/dx in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        Phi = self.Phi
        return (sp.Integer(1) / (l**2 * (2 * Phi + 1))) * sp.Matrix([[
            0,
            12 * xi - 6,
            -2 * Phi * l + 6 * l * xi - 4 * l,
            0,
            6 - 12 * xi,
            2 * Phi * l + 6 * l * xi - 2 * l,
        ]])

    def inter_gradient_matrix_s(self, xi: sp.Symbol) -> sp.MatrixBase:
        """
        Return the 1x6 shear gradient-interpolation row vector (B_s) for shear strain gamma_xz in local DOF order (u1*, w1*, phi1*, u2*, w2*, phi2*) for xi in [0, 1].
        """
        l = self.l
        Phi = self.Phi
        return (sp.Integer(1) / (l * (2 * Phi + 1))) * sp.Matrix([[
            0,
            -2 * Phi,
            -Phi * l,
            0,
            2 * Phi,
            -Phi * l,
        ]])

    def distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return local element distributed load vector combining axial and transverse loads.

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 6x1 local nodal load vector [[F_u1*], [F_w1*], [M_1*], [F_u2*], [F_w2*], [M_2*]]
        """
        xi_e = FormulateDistributionElSym.XI_E
        shape_u = self.shape_matrix_u(xi_e)
        shape_w = self.shape_matrix_w(xi_e)

        N_u1 = shape_u[0, 0]
        N_u2 = shape_u[0, 3]
        N_w1 = shape_w[0, 1]
        N_w2 = shape_w[0, 2]
        N_w3 = shape_w[0, 4]
        N_w4 = shape_w[0, 5]

        dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
        dist_subs = self.sym_dict.get("distributed_load", {}) if self.sym_dict else {}

        total_fu1 = sp.Integer(0)
        total_fw1 = sp.Integer(0)
        total_m1 = sp.Integer(0)
        total_fu2 = sp.Integer(0)
        total_fw2 = sp.Integer(0)
        total_m2 = sp.Integer(0)

        for load_dict in load_data:
            base_fac = sp_parse_param(load_dict["base_intensity"], self.local_dict)
            if dist_subs:
                base_fac = base_fac.subs(dist_subs)
            if base_fac == 0:
                continue

            ax_fac = sp_parse_param(load_dict["axial_factor"], self.local_dict)
            norm_fac = sp_parse_param(load_dict["normal_factor"], self.local_dict)
            if dim_subs:
                ax_fac = ax_fac.subs(dim_subs)
                norm_fac = norm_fac.subs(dim_subs)

            if ax_fac == 0 and norm_fac == 0:
                continue

            load_type = load_dict["type"]

            if load_type == "constant":
                if ax_fac != 0:
                    half_ax = base_fac * ax_fac * self.l * sp.Rational(1, 2)
                    total_fu1 += half_ax
                    total_fu2 += half_ax

                if norm_fac != 0:
                    scale_n = base_fac * norm_fac * self.l
                    half_norm = scale_n * sp.Rational(1, 2)
                    moment_load = scale_n * self.l * sp.Rational(1, 12)
                    total_fw1 += half_norm
                    total_m1 += moment_load
                    total_fw2 += half_norm
                    total_m2 -= moment_load

            elif load_type in ("polynomial_bezier", "piecewise_linear"):
                segments = FormulateDistributionElSym(
                    load_data=load_dict,
                    sympy_local=self.local_dict,
                    sym_dict=self.sym_dict,
                    xi_e=xi_e,
                ).SymPy_segments()

                if ax_fac != 0:
                    scale_ax = base_fac * ax_fac * self.l
                    int_u1 = sp.Integer(0)
                    int_u2 = sp.Integer(0)
                    for expr, a, b in segments:
                        Fu1 = sp.Poly(expr * N_u1, xi_e).integrate()
                        Fu2 = sp.Poly(expr * N_u2, xi_e).integrate()
                        int_u1 += Fu1.eval(b) - Fu1.eval(a)
                        int_u2 += Fu2.eval(b) - Fu2.eval(a)

                    total_fu1 += scale_ax * int_u1
                    total_fu2 += scale_ax * int_u2

                if norm_fac != 0:
                    scale_n = base_fac * norm_fac * self.l
                    int_w1 = sp.Integer(0)
                    int_w2 = sp.Integer(0)
                    int_w3 = sp.Integer(0)
                    int_w4 = sp.Integer(0)
                    for expr, a, b in segments:
                        Fw1 = sp.Poly(expr * N_w1, xi_e).integrate()
                        Fw2 = sp.Poly(expr * N_w2, xi_e).integrate()
                        Fw3 = sp.Poly(expr * N_w3, xi_e).integrate()
                        Fw4 = sp.Poly(expr * N_w4, xi_e).integrate()
                        int_w1 += Fw1.eval(b) - Fw1.eval(a)
                        int_w2 += Fw2.eval(b) - Fw2.eval(a)
                        int_w3 += Fw3.eval(b) - Fw3.eval(a)
                        int_w4 += Fw4.eval(b) - Fw4.eval(a)

                    total_fw1 += scale_n * int_w1
                    total_m1 += scale_n * int_w2
                    total_fw2 += scale_n * int_w3
                    total_m2 += scale_n * int_w4

            else:
                raise ValueError(f"Unknown load type: {load_type}")

        return sp.Matrix([[total_fu1], [total_fw1], [total_m1], [total_fu2], [total_fw2], [total_m2]])

    def global_distributed_load_vector(self, load_data: list) -> sp.MatrixBase:
        """
        Return global element distributed load vector: T_k^T * F_local.

        Args:
            load_data (list): [{load_data_1}, {load_data_2}, ...]
        Returns:
            sp.Matrix: 6x1 global nodal load vector [[F_x1], [F_y1], [M_1], [F_x2], [F_y2], [M_2]]
        """
        f_loc = self.distributed_load_vector(load_data)
        fu1 = f_loc[0, 0]
        fw1 = f_loc[1, 0]
        m1 = f_loc[2, 0]
        fu2 = f_loc[3, 0]
        fw2 = f_loc[4, 0]
        m2 = f_loc[5, 0]

        s = sp.sin(self.theta)
        c = sp.cos(self.theta)

        return sp.Matrix([
            [c * fu1 - s * fw1],
            [s * fu1 + c * fw1],
            [m1],
            [c * fu2 - s * fw2],
            [s * fu2 + c * fw2],
            [m2],
        ])




