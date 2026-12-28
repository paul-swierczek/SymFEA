import numpy as np
import math
import sympy as sp

# ======================================== 
# Klasa konwersji dystrybucji obciążenia
# ======================================== EDYTOR OBCIĄŻEŃ
import math
import sympy as sp


class FormulateDistribution:
    """
    Klasa tworząca wielomiany beziera lub piecewise w sympy / numpy
    """
    _xi_e = sp.Symbol("xi_e", real=True)
    _FAIL = object()

    def __init__(self, load_data: dict = None, sym_dict: dict = None, sympy_local: dict = None):
        self.load_data = load_data
        self.type = self.load_data["type"]
        self.Ax_factor = self.load_data["axial_factor"]
        self.Norm_factor = self.load_data["normal_factor"]
        self.Base_intensity = self.load_data["base_intensity"]
        self.points = self.load_data["points"]
        self.num_of_points = self.load_data["n_points"]
        self.sym_dict = sym_dict
        self.sympyLOCAL = sympy_local

        # Cache wewnętrzny (eliminuje powtórne parsowanie i łączenie słowników):
        self._dim_subs = self.sym_dict.get("dimensionless", {}) if self.sym_dict else {}
        self._subs_cache = {}
        self._sympify_cache = {}
        self._exact_cache = {}
        self._val_cache = {}

    def _get_merged_subs(self, sym_key: str) -> dict:
        merged = self._subs_cache.get(sym_key)
        if merged is None:
            if sym_key == "dimensionless":
                merged = self._dim_subs
            else:
                merged = self.sym_dict.get(sym_key, {}) | self._dim_subs
            self._subs_cache[sym_key] = merged
        return merged

    def _fast_sympify(self, val):
        if isinstance(val, sp.Basic):
            return val
        if isinstance(val, int) and not isinstance(val, bool):
            return sp.Integer(val)
        if isinstance(val, float):
            return sp.Float(val)
        cached = self._sympify_cache.get(val)
        if cached is not None:
            return cached
        res = sp.sympify(val, locals = self.sympyLOCAL)
        self._sympify_cache[val] = res
        return res

    def _parse_exact(self, val):
        if isinstance(val, sp.Basic):
            return val
        if isinstance(val, int) and not isinstance(val, bool):
            return sp.Integer(val)
        # Dla floatów sp.Rational(str(val)) omija parser AST z sympify i działa znacznie szybciej:
        if isinstance(val, float):
            return sp.Rational(str(val))
        cached = self._exact_cache.get(val)
        if cached is not None:
            return cached
        res = sp.sympify(val, locals = self.sympyLOCAL, rational = True)
        self._exact_cache[val] = res
        return res

    @staticmethod
    def _is_close_9(v1, v2) -> bool:
        if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            return math.isclose(v1, v2, rel_tol=1e-9, abs_tol=1e-12)
        return sp.N(v1, 9) == sp.N(v2, 9)

    @staticmethod
    def _fast_simplify_scalar(expr):
        if isinstance(expr, (int, float)) or expr.is_Number:
            return expr
        return sp.simplify(expr)

    @staticmethod
    def _same_expr(e1, e2) -> bool:
        if e1 == e2:
            return True
        if (isinstance(e1, (int, float)) or e1.is_Number) and (isinstance(e2, (int, float)) or e2.is_Number):
            return False
        diff = sp.expand(e1 - e2)
        if diff == 0:
            return True
        if diff.is_Number:
            return False
        return sp.simplify(diff) == 0

    @staticmethod
    def _scale_expr(factor, expr):
        if factor == 0:
            return sp.S.Zero
        if isinstance(expr, sp.Piecewise):
            is_num_factor = isinstance(factor, (int, float)) or (isinstance(factor, sp.Basic) and factor.is_Number)
            new_args = []
            for e, cond in expr.args:
                if e == 0:
                    new_args.append((sp.S.Zero, cond))
                elif is_num_factor and not (e.free_symbols - {FormulateDistribution._xi_e}):
                    new_args.append((factor * e, cond))
                else:
                    new_args.append((sp.simplify(factor * e), cond))
            return sp.Piecewise(*new_args)

        is_num_factor = isinstance(factor, (int, float)) or (isinstance(factor, sp.Basic) and factor.is_Number)
        if is_num_factor and not (expr.free_symbols - {FormulateDistribution._xi_e}):
            return factor * expr
        return sp.simplify(factor * expr)

    # konwerotwanie wartości:
    def validate_val(self, val, sym_key: str, flag: bool = False, return_raw: bool = False):
        # Szybka ścieżka dla typów liczbowych:
        if isinstance(val, float):
            return (val, True) if flag else val
        if isinstance(val, int) and not isinstance(val, bool):
            abs_val = float(val)
            return (abs_val, True) if flag else abs_val

        # Próba zamiana na float:
        try:
            abs_val = float(val)
            return (abs_val, True) if flag else abs_val
        except Exception:
            if not self.sym_dict:
                return (val, False) if flag else val

            cache_key = (val, sym_key) if isinstance(val, (str, sp.Basic)) else None
            if cache_key is not None:
                cached = self._val_cache.get(cache_key)
                if cached is not None:
                    if cached is self._FAIL:
                        return (val, False) if flag else val
                    if flag and return_raw:
                        return val, True
                    elif flag:
                        return cached, True
                    elif return_raw:
                        return val
                    return cached

            try:
                sym_val = self._fast_sympify(val)
                abs_val = sym_val.subs(self._get_merged_subs(sym_key))
                abs_val = float(abs_val)
                if cache_key is not None:
                    self._val_cache[cache_key] = abs_val
                if flag and return_raw:
                    return val, True
                elif flag:
                    return abs_val, True
                elif return_raw:
                    return val
                else:
                    return abs_val
            except Exception:
                if cache_key is not None:
                    self._val_cache[cache_key] = self._FAIL
                return (val, False) if flag else val

    # pomocnicz funkcja do generowania równania liniowego:
    def get_sp_linear_func(self, pt_1: list, pt_2: list):
        x_1, f_1 = pt_1[0], pt_1[1]
        x_2, f_2 = pt_2[0], pt_2[1]
        v_1 = self.validate_val(val = x_1, sym_key = "dimensionless")
        v_2 = self.validate_val(val = x_2, sym_key = "dimensionless")
        if self._is_close_9(v_1, v_2):
            return False
        else:
            A = self._fast_simplify_scalar((f_2 - f_1) / (x_2 - x_1))
            B = self._fast_simplify_scalar(f_1 - A * x_1)
            return [A, B]

    # tworzenie bezwymiarowych funkcji:
    def SymPy_dimensionless(self, numerical: bool = False):
        """
        Tworzy bezwymiarową (współrzędne naturalne) funkcję Sympy rozkładu obciążeń
        """
        # tworzenie wyrażeń:
        xi_e = self._xi_e
        dim_subs = self._dim_subs

        if self.type == "piecewise_linear":
            # Sortujemy punkty rosnąco po t, zapamiętując obliczoną wartość liczbową t_num:
            indexed_points = sorted(
                ((float(self.validate_val(p["t"], sym_key="dimensionless")), p) for p in self.points),
                key=lambda item: item[0]
            )

            # Parsujemy każdy punkt dokładnie raz (zamiast dwa razy w pętli po odcinkach):
            parsed_points = [
                (t_num, self._parse_exact(p["t"]), self._parse_exact(p["val"]))
                for t_num, p in indexed_points
            ]

            segments = []  # lista robocza elementów: [expr, t_start, t_end, A, B]

            for i in range(len(parsed_points) - 1):
                t_num_1, t_1, val_1 = parsed_points[i]
                t_num_2, t_2, val_2 = parsed_points[i + 1]

                if self._is_close_9(t_num_1, t_num_2):
                    continue

                A = self._fast_simplify_scalar((val_2 - val_1) / (t_2 - t_1))
                B = self._fast_simplify_scalar(val_1 - A * t_1)

                # Porównujemy bezpośrednio współczynniki A i B z poprzednim odcinkiem:
                if segments and self._same_expr(A, segments[-1][3]) and self._same_expr(B, segments[-1][4]):
                    segments[-1][2] = t_2
                else:
                    expr = A * xi_e + B
                    if not (A.is_Number and B.is_Number):
                        expr = sp.simplify(expr)
                    segments.append([expr, t_1, t_2, A, B])

            last_idx = len(segments) - 1
            pieceWise_list = []
            for idx, (expr, t_start, t_end, _, _) in enumerate(segments):
                if idx == last_idx:
                    cond = (t_start <= xi_e) & (xi_e <= t_end)
                else:
                    cond = (t_start <= xi_e) & (xi_e < t_end)
                pieceWise_list.append((expr, cond))

            pieceWise_list.append((0, True))
            pieceWise_func = sp.Piecewise(*pieceWise_list)

            if numerical and dim_subs:
                pieceWise_func = pieceWise_func.subs(dim_subs)
            return pieceWise_func

        elif self.type == "polynomial_bezier":
            # tworzenie listy:
            ctrl_vals = [self._fast_sympify(p_dict["val"]) for p_dict in self.points]

            # Podstawienie dim_subs przed budową wielomianu jest dużo szybsze niż po rozwinięciu:
            if numerical and dim_subs:
                ctrl_vals = [v.subs(dim_subs) if isinstance(v, sp.Basic) else v for v in ctrl_vals]

            # Bezpośrednia zamiana wielomianu Bernsteina na bazę potęgową xi_e**k:
            n = self.num_of_points - 1
            terms = []
            has_symbolic = False
            for k in range(n + 1):
                coeff = sp.S.Zero
                for i in range(k + 1):
                    val_i = ctrl_vals[i]
                    if not (isinstance(val_i, (int, float)) or val_i.is_Number):
                        has_symbolic = True
                    term = val_i * math.comb(k, i)
                    coeff = coeff - term if (k - i) & 1 else coeff + term
                coeff *= math.comb(n, k)
                if coeff != 0:
                    terms.append(coeff if k == 0 else coeff * xi_e**k)

            polynomial_bezier_func = sp.Add(*terms) if terms else sp.S.Zero
            if has_symbolic:
                polynomial_bezier_func = sp.expand(polynomial_bezier_func)
            return polynomial_bezier_func

    # tworzenie razem z wymiarami:
    def SymPy_full(self, numerical: bool = False):
        """
        tworzy funkcję pomnożoną o wpływ wektora kierunku działania obciążenia
        """
        ax_sym = self._fast_sympify(self.Ax_factor)
        norm_sym = self._fast_sympify(self.Norm_factor)
        base_sym = self._fast_sympify(self.Base_intensity)

        self.B_Ax = ax_sym * base_sym
        self.B_Norm = norm_sym * base_sym

        Base_distribution = self.SymPy_dimensionless(numerical = numerical)
        if numerical:
            self.B_AxNUM = self.validate_val(val = self.B_Ax, sym_key = "distributed_load")
            self.B_NormNUM = self.validate_val(val = self.B_Norm, sym_key = "distributed_load")
            base_ax = self._scale_expr(self.B_AxNUM, Base_distribution)
            base_norm = self._scale_expr(self.B_NormNUM, Base_distribution)
            return base_ax, base_norm

        base_ax = self._scale_expr(self.B_Ax, Base_distribution)
        base_norm = self._scale_expr(self.B_Norm, Base_distribution)
        return base_ax, base_norm



# ======================================== 
# Klasa konwersji dystrybucji obciążenia
# ======================================== SOLVERY
class FormulateDistributionElSym:
    """
    Zoptymalizowana klasa dla solvera symbolicznego zwracająca bezwymiarowe
    wyrażenie SymPy lub listę odcinków (expr, t_start, t_end) w funkcji xi_e.
    """

    __slots__ = (
        "type",
        "points",
        "num_of_points",
        "sympy_local",
        "_dim_subs",
        "xi_e",
    )

    XI_E = sp.Symbol("xi_e", real=True)

    def __init__(
        self,
        load_data: dict,
        sym_dict: dict | None = None,
        sympy_local: dict | None = None,
        xi_e: sp.Symbol | None = None,
    ):
        self.type: str = load_data["type"]
        self.points: list[dict] = load_data["points"]
        self.num_of_points: int = load_data.get("n_points", len(self.points))
        self.sympy_local: dict | None = sympy_local
        self.xi_e: sp.Symbol = self.XI_E if xi_e is None else xi_e
        self._dim_subs: dict = sym_dict.get("dimensionless", {}) if sym_dict else {}

    def _parse(self, val) -> sp.Expr:
        """Szybka konwersja na dokładne wyrażenie SymPy z podstawieniem .subs()."""
        if isinstance(val, sp.Basic):
            expr = val
        elif isinstance(val, int):
            return sp.Integer(val)
        elif isinstance(val, float):
            return sp.Rational(str(val))
        else:
            expr = sp.sympify(val, locals=self.sympy_local, rational=True)

        return expr.subs(self._dim_subs) if self._dim_subs else expr

    @staticmethod
    def _is_zero(expr: sp.Expr) -> bool:
        if expr == 0:
            return True
        if isinstance(expr, (sp.Integer, sp.Rational)):
            return False
        return sp.cancel(expr) == 0

    @classmethod
    def _expr_equal(cls, a: sp.Expr, b: sp.Expr) -> bool:
        if a == b:
            return True
        if isinstance(a, (sp.Integer, sp.Rational)) and isinstance(
            b, (sp.Integer, sp.Rational)
        ):
            return False
        return cls._is_zero(a - b)

    def _build_piecewise_segments(self) -> list[tuple[sp.Expr, sp.Expr, sp.Expr]]:
        xi_e = self.xi_e
        parsed = [
            (self._parse(p["t"]), self._parse(p["val"]))
            for p in self.points
        ]

        if all(not t.free_symbols for t, _ in parsed):
            parsed.sort(key=lambda item: float(item[0]))

        raw_segments: list[list[sp.Expr]] = []  # [A, B, t_start, t_end]

        for i in range(len(parsed) - 1):
            t_1, f_1 = parsed[i]
            t_2, f_2 = parsed[i + 1]
            dt = t_2 - t_1

            if self._is_zero(dt):
                continue

            A = (f_2 - f_1) / dt
            B = f_1 - A * t_1

            if not isinstance(A, (sp.Integer, sp.Rational)):
                A = sp.cancel(A)
            if not isinstance(B, (sp.Integer, sp.Rational)):
                B = sp.cancel(B)

            if (
                raw_segments
                and self._expr_equal(A, raw_segments[-1][0])
                and self._expr_equal(B, raw_segments[-1][1])
            ):
                raw_segments[-1][3] = t_2
            else:
                raw_segments.append([A, B, t_1, t_2])

        return [
            (A * xi_e + B, t_start, t_end)
            for A, B, t_start, t_end in raw_segments
        ]

    def _build_bezier_expr(self) -> sp.Expr:
        xi_e = self.xi_e
        n = self.num_of_points - 1
        ctrl_vals = [
            self._parse(p["val"]) for p in self.points[: self.num_of_points]
        ]

        terms = []
        for k in range(n + 1):
            coeff = sp.Integer(0)
            for i in range(k + 1):
                sign = -1 if (k - i) & 1 else 1
                coeff += (sign * math.comb(k, i)) * ctrl_vals[i]
            coeff *= math.comb(n, k)

            if not self._is_zero(coeff):
                terms.append(coeff if k == 0 else coeff * xi_e**k)

        return sp.Add(*terms) if terms else sp.Integer(0)

    def SymPy_segments(self, skip_zero: bool = True) -> list[tuple[sp.Expr, sp.Expr, sp.Expr]]:
        """
        Zwraca listę krotek (expr, t_start, t_end) do bezpośredniego całkowania
        odcinkowego bez narzutu sp.Piecewise.
        """
        if self.type == "piecewise_linear":
            segments = self._build_piecewise_segments()
            if skip_zero:
                return [
                    seg for seg in segments if not self._is_zero(seg[0])
                ]
            return segments

        if self.type == "polynomial_bezier":
            expr = self._build_bezier_expr()
            if skip_zero and self._is_zero(expr):
                return []
            return [(expr, sp.Integer(0), sp.Integer(1))]

        raise ValueError(f"Nieobsługiwany typ rozkładu: {self.type}")

    def SymPy_dimensionless(self) -> sp.Expr:
        """
        Zwraca bezwymiarowe wyrażenie SymPy rozkładu w funkcji xi_e.
        """
        xi_e = self.xi_e

        if self.type == "piecewise_linear":
            segments = self._build_piecewise_segments()
            if not segments:
                return sp.Integer(0)

            last_idx = len(segments) - 1
            pw_args = []
            for idx, (expr, t_start, t_end) in enumerate(segments):
                cond = (
                    (t_start <= xi_e) & (xi_e <= t_end)
                    if idx == last_idx
                    else (t_start <= xi_e) & (xi_e < t_end)
                )
                pw_args.append((expr, cond))

            pw_args.append((sp.Integer(0), True))
            return sp.Piecewise(*pw_args)

        if self.type == "polynomial_bezier":
            return self._build_bezier_expr()

        raise ValueError(f"Nieobsługiwany typ rozkładu: {self.type}")




# ======================================== 
# Klasa dla wielokąta obciążeń regionalnych
# ======================================== EDYTOR OBCIĄŻEŃ
class PolygonContainmentChecker:
    """
    Klasa geometryczna operująca wyłącznie na listach wartości float.
    Obsługuje walidację wielokąta (brak samoprzecięć) - [is_valid_polygon] oraz ścisłą przynależność
    punktów i odcinków 1D  - [is_strictly_inside] (z wykluczeniem krawędzi i problemu wklęsłości).
    """
    def __init__(self, vertices: list[list[float]], eps: float = 1e-9):
        self.vertices = vertices
        self.num_vertices = len(vertices)
        self.eps = eps

    def _orientation(self, ax: float, az: float, bx: float, bz: float, cx: float, cz: float) -> int:
        # Iloczyn wektorowy (B - A) x (C - A)
        # 0 -> współliniowe, 1 -> przeciwnie do wskazówek zegara, 2 -> zgodnie ze wskazówkami
        val = (bx - ax) * (cz - az) - (bz - az) * (cx - ax)
        if abs(val) <= self.eps:
            return 0
        return 1 if val > 0.0 else 2

    def _on_bounding_box(self, px: float, pz: float, ax: float, az: float, bx: float, bz: float) -> bool:
        return (min(ax, bx) - self.eps <= px <= max(ax, bx) + self.eps and
                min(az, bz) - self.eps <= pz <= max(az, bz) + self.eps)

    def _is_point_on_segment(self, px: float, pz: float, ax: float, az: float, bx: float, bz: float) -> bool:
        return (self._orientation(ax, az, bx, bz, px, pz) == 0 and
                self._on_bounding_box(px, pz, ax, az, bx, bz))

    def _segments_intersect(
        self,
        ax: float, az: float, bx: float, bz: float,
        cx: float, cz: float, dx: float, dz: float
    ) -> bool:
        o1 = self._orientation(ax, az, bx, bz, cx, cz)
        o2 = self._orientation(ax, az, bx, bz, dx, dz)
        o3 = self._orientation(cx, cz, dx, dz, ax, az)
        o4 = self._orientation(cx, cz, dx, dz, bx, bz)

        # Przypadek ogólny: końce leżą po przeciwnych stronach drugiego odcinka
        if o1 != o2 and o3 != o4:
            return True

        # Przypadki szczególne: punkty współliniowe leżące na drugim odcinku
        if o1 == 0 and self._on_bounding_box(cx, cz, ax, az, bx, bz):
            return True
        if o2 == 0 and self._on_bounding_box(dx, dz, ax, az, bx, bz):
            return True
        if o3 == 0 and self._on_bounding_box(ax, az, cx, cz, dx, dz):
            return True
        if o4 == 0 and self._on_bounding_box(bx, bz, cx, cz, dx, dz):
            return True

        return False

    def is_valid_polygon(self):
        """
        Zwraca: True/False, txt. Txt przechowuje informację o tym jaki jest problem w wielokącie
        """
        n = self.num_vertices
        if n < 3:
            return False, (
                "A polygon must consist of at least 3 vertices."
            )

        double_area = 0.0
        for i in range(n):
            ax, az = self.vertices[i]
            bx, bz = self.vertices[(i + 1) % n]

            if abs(bx - ax) <= self.eps and abs(bz - az) <= self.eps:
                return False, (
                    f"Duplicate consecutive vertices detected (vertex {i + 1} and {(i + 1) % n + 1} "
                    f"have identical coordinates). Remove the repeated point."
                )

            double_area += (ax * bz - bx * az)

        if abs(double_area) * 0.5 <= self.eps:
            return False, (
                "The specified points are collinear (the polygon area is 0). "
                "Vertices cannot lie on a single straight line."
            )

        for i in range(n):
            ax, az = self.vertices[i]
            bx, bz = self.vertices[(i + 1) % n]

            for j in range(i + 1, n):
                cx, cz = self.vertices[j]
                dx, dz = self.vertices[(j + 1) % n]

                # Adjacent edges
                if j == i + 1:
                    if (self._is_point_on_segment(ax, az, cx, cz, dx, dz) or
                            self._is_point_on_segment(dx, dz, ax, az, bx, bz)):
                        return False, (
                            f"Edges {i + 1}-{i + 2} and {j + 1}-{(j + 1) % n + 1} overlap "
                            f"(0° or 180° angle between adjacent sides). Correct the order or position of the points."
                        )
                elif i == 0 and j == n - 1:
                    if (self._is_point_on_segment(bx, bz, cx, cz, dx, dz) or
                            self._is_point_on_segment(cx, cz, ax, az, bx, bz)):
                        return False, (
                            f"Closing edge {n}–1 overlaps with the first edge 1–2. "
                            f"Correct the order or position of the vertices."
                        )
                else:
                    # Non-adjacent edges (e.g. bow-tie / figure-eight shape or vertex touching another edge)
                    if self._segments_intersect(ax, az, bx, bz, cx, cz, dx, dz):
                        return False, (
                            f"Polygon edges intersect or touch each other (edges {i + 1}-{i + 2} "
                            f"and {j + 1}-{(j + 1) % n + 1}). The polygon must be a simple region without self-intersections."
                        )

        return True, ""

    def is_strictly_inside(self, px: float, pz: float) -> bool:
        if self.num_vertices < 3:
            return False

        inside = False
        j = self.num_vertices - 1

        for i in range(self.num_vertices):
            ax, az = self.vertices[i]
            bx, bz = self.vertices[j]

            if self._is_point_on_segment(px, pz, ax, az, bx, bz):
                return False

            if (az > pz) != (bz > pz):
                intersect_x = ax + (pz - az) * (bx - ax) / (bz - az)
                if px < intersect_x:
                    inside = not inside

            j = i

        return inside

    def is_segment_strictly_inside(self, x1: float, z1: float, x2: float, z2: float) -> bool: 
        """
        Zwraca True tylko wtedy, gdy oba węzły leżą ściśle wewnątrz wielokąta,
        a cały odcinek nie przecina ani nie dotyka żadnej krawędzi wielokąta (problem 'litery U').
        """
        if not (self.is_strictly_inside(x1, z1) and self.is_strictly_inside(x2, z2)):
            return False

        for i in range(self.num_vertices):
            ax, az = self.vertices[i]
            bx, bz = self.vertices[(i + 1) % self.num_vertices]

            if self._segments_intersect(x1, z1, x2, z2, ax, az, bx, bz):
                return False

        return True


# ======================================== 
# Funkcje pomocnicze, zrobione by nie zaśmiecać kodu
# ========================================
class LinearDistribution:
    """
    funkcja rozkładu liniowego
    """
    def __init__(self, pt_1:list, pt_2: list):
        self.pt_1 = pt_1
        self.pt_2 = pt_2

    def solve(self, x:float) -> float:
        x_1 = self.pt_1[0]
        f_1 = self.pt_1[1]
        x_2 = self.pt_2[0]
        f_2 = self.pt_2[1]
        A = (f_2 - f_1)/(x_2 - x_1)
        B = (f_1 - A*x_1)
        return A * x + B

class CosinusoidalDistribution:
    """
    funkcja rozkładu cosinusa
    """
    def __init__(self, pt_1:list, pt_2: list):
        self.pt_1 = pt_1
        self.pt_2 = pt_2

    def solve(self, x:float) -> float:
        """
        działa tylko kiedy: x_2 > x_1, z_1 > z_2 oraz x_1 < x < x_2
        """
        x_1 = self.pt_1[0]
        z_1 = self.pt_1[1]
        x_2 = self.pt_2[0]
        z_2 = self.pt_2[1]
        gap = z_1 - z_2
        span = x_2 - x_1
        t = (x - x_1) / span
        x_rad = t * (np.pi / 2)
        return z_2 + np.cos(x_rad) * gap

class HyperbolicDistribution:
    """
    Funkcja rozkładu hiperbolicznego (znormalizowana do przedziału [pt_1, pt_2]).
    Parametr `steepness` (k > 0) kontroluje stromość spadku (domyślnie 5.0).
    """
    def __init__(self, pt_1: list, pt_2: list, steepness: float = 5.0):
        self.pt_1 = pt_1
        self.pt_2 = pt_2
        self.steepness = steepness

    def solve(self, x: float) -> float:
        """
        Działa poprawnie dla x_2 != x_1 oraz x_1 <= x <= x_2.
        """
        x_1 = self.pt_1[0]
        z_1 = self.pt_1[1]
        x_2 = self.pt_2[0]
        z_2 = self.pt_2[1]

        gap = z_1 - z_2
        span = x_2 - x_1
        t = (x - x_1) / span  # normalizacja do [0, 1]

        # Znormalizowany spadek hiperboliczny z 1 (dla t=0) do 0 (dla t=1)
        k = self.steepness
        factor = (1.0 / (1.0 + k * t) - 1.0 / (1.0 + k)) / (1.0 - 1.0 / (1.0 + k))

        return z_2 + factor * gap

class ElementLoadFactorCalculator:
    """
    Niezależna klasa obliczająca lokalne współczynniki obciążenia (ax_factor, norm_factor)
    z uwzględnieniem rozkładu projection_factor dla trybu numerycznego i symbolicznego.
    Nie przyjmuje self.canvas.
    """
    def __init__(
        self,
        projection_func: str,
        projection_factor: float,
        is_symbolic: bool,
        eps: float = 1e-9,
        sympy_local: dict = {},
    ):
        self.projection_factor = float(projection_factor)
        self.is_symbolic = is_symbolic
        self.eps = eps
        self.distribution = self._create_distribution(projection_func)
        self.locals = sympy_local

    def _create_distribution(self, projection_func: str):
        p_start = [0.0, 1.0]
        p_end = [np.pi / 2.0, self.projection_factor]

        if projection_func == "linear":
            return LinearDistribution(p_start, p_end)
        elif projection_func == "cosinusoidal":
            return CosinusoidalDistribution(p_start, p_end)
        elif projection_func == "hyperbolic":
            return HyperbolicDistribution(p_start, p_end)
        else:
            raise ValueError(f"Unsupported projection_func: {projection_func}")

    def _compute_normal_deviations(self, theta: float) -> tuple[float, float]:
        """
        Zwraca kąty odchylenia osi globalnych X i Z od osi normalnej elementu
        w przedziale [0, pi/2].
        Układ: X - oś pozioma (0), Z - oś pionowa (pi/2).
        """
        sin_val = float(np.clip(abs(np.sin(theta)), 0.0, 1.0))
        cos_val = float(np.clip(abs(np.cos(theta)), 0.0, 1.0))

        x_rad = float(np.arccos(sin_val))
        z_rad = float(np.arccos(cos_val))
        return x_rad, z_rad

    def _to_clean_sympy_angle(self, global_angle: float):
        """
        Konwertuje float theta (rad) do dokładnego wyrażenia sympy z kontrolą
        zachowania kierunku (znaku) względem wejściowego floata.
        """
        global_angle_deg = np.degrees(global_angle)
        angle_round = round(global_angle_deg, 6)

        if (global_angle > 0.0 and angle_round < 0.0) or (global_angle < 0.0 and angle_round > 0.0):
            angle_round = -angle_round

        if abs(abs(angle_round) - 180.0) <= self.eps:
            angle_round = -180.0 if global_angle < 0.0 else 180.0

        angle_sym = sp.Rational(str(angle_round))
        return angle_sym / 180 * sp.pi

    def _to_clean_sympy_factor(self, value: float):
        """Zamienia wynik float z .solve() na czystą liczbę wymierną lub całkowitą dla sympy."""
        if abs(value) <= self.eps:
            return sp.Integer(0)
        if abs(value - 1.0) <= self.eps:
            return sp.Integer(1)
        return sp.Rational(str(round(value, 6)))

    def compute_for_element(
        self,
        theta: float,
        x_factor_float: float,
        z_factor_float: float,
        x_fac_line,
        z_fac_line,
        dx=None,
        dz=None
    ) -> tuple:
        """
        Zwraca (ax_factor, norm_factor) jako:
        - (float, float) w trybie numerycznym,
        - (str, str) w trybie symbolicznym.
        Zakłada, że x_fac_line oraz z_fac_line zawierają już właściwy znak.
        """
        # 1. Kąty odchylenia od osi normalnej (zawsze w [0, pi/2])
        x_rad, z_rad = self._compute_normal_deviations(theta)

        # 2. Współczynniki redukcji (projekcji) z rozkładu
        proj_x = float(self.distribution.solve(x_rad))
        proj_z = float(self.distribution.solve(z_rad))

        if not self.is_symbolic:
            # --- TRYB NUMERYCZNY ---
            qx_eff = float(x_fac_line) * proj_x
            qz_eff = float(z_fac_line) * proj_z

            cos_t = float(np.cos(theta))
            sin_t = float(np.sin(theta))

            ax_factor = qx_eff * cos_t + qz_eff * sin_t
            norm_factor = -qx_eff * sin_t + qz_eff * cos_t

            if abs(ax_factor) <= self.eps:
                ax_factor = 0.0
            if abs(norm_factor) <= self.eps:
                norm_factor = 0.0

            return ax_factor, norm_factor

        # --- TRYB SYMBOLICZNY ---
        cos_sym, sin_sym = self._to_clean_sympy_trig(theta, dx=dx, dz=dz)

        proj_x_sym = self._to_clean_sympy_factor(proj_x)
        proj_z_sym = self._to_clean_sympy_factor(proj_z)


        # x_fac_line i z_fac_line mają już własny znak (np. "-1/2"), więc nie negujemy ich ponownie
        qx_sym = sp.Integer(0) if abs(x_factor_float) <= self.eps else sp.sympify(x_fac_line, locals = self.locals)
        qz_sym = sp.Integer(0) if abs(z_factor_float) <= self.eps else sp.sympify(z_fac_line, locals = self.locals)

        qx_eff_sym = qx_sym * proj_x_sym
        qz_eff_sym = qz_sym * proj_z_sym

        ax_expr = sp.simplify(qx_eff_sym * cos_sym + qz_eff_sym * sin_sym)
        norm_expr = sp.simplify(-qx_eff_sym * sin_sym + qz_eff_sym * cos_sym)

        return str(ax_expr), str(norm_expr)

    def _to_clean_sympy_trig(self, theta: float, dx=None, dz=None):
        """
        Wyznacza dokładne (cos, sin) z wektora (dx, dz).
        Jeśli dx lub dz nie zostały podane, wraca do starej konwersji kąta.
        """
        if dx is not None and dz is not None:
            dx_sym = sp.Rational(str(round(dx, 9))) if isinstance(dx, float) else sp.sympify(dx)
            dz_sym = sp.Rational(str(round(dz, 9))) if isinstance(dz, float) else sp.sympify(dz)
            L_sym = sp.sqrt(dx_sym**2 + dz_sym**2)
            if L_sym != 0:
                return sp.simplify(dx_sym / L_sym), sp.simplify(dz_sym / L_sym)

        angle_rad = self._to_clean_sympy_angle(theta)
        return sp.cos(angle_rad), sp.sin(angle_rad)


class PolygonArrowHatcher:
    def __init__(self, polygon_points: dict[str, list[float]]):
        # Sortowanie po kluczu numerycznym gwarantuje poprawną kolejność wierzchołków
        sorted_keys = sorted(polygon_points.keys(), key=lambda k: int(k))
        self.vertices = [polygon_points[k] for k in sorted_keys]

    def get_arrows(self, theta: float, num_lines: int = 20) -> list[tuple[list[float], list[float]]]:
        """
        Zwraca listę par punktów [(pt_1, pt_2), ...] dla strzałek kreskujących wielokąt
        pod kątem theta (w radianach).
        """
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        # 1. Obrót wierzchołków do lokalnego układu (u, v), gdzie oś u to kierunek strzałki
        rotated = [
            (x * cos_t + z * sin_t, -x * sin_t + z * cos_t)
            for x, z in self.vertices
        ]

        v_coords = [v for _, v in rotated]
        v_min, v_max = min(v_coords), max(v_coords)

        if v_max == v_min:
            return []

        # 2. Wyznaczenie poziomów linii skanujących z zachowaniem marginesu na brzegach
        step = (v_max - v_min) / num_lines
        scanlines = [v_min + (i + 0.5) * step for i in range(num_lines)]

        n = len(rotated)
        arrows = []

        # 3. Szukanie przecięć każdej linii skanującej z krawędziami wielokąta
        for v_k in scanlines:
            intersections_u = []

            for i in range(n):
                u1, v1 = rotated[i]
                u2, v2 = rotated[(i + 1) % n]

                # Reguła przedziału półotwartego poprawnie obsługuje wierzchołki leżące na linii
                # oraz automatycznie pomija krawędzie poziome (v1 == v2)
                if (v1 <= v_k < v2) or (v2 <= v_k < v1):
                    t = (v_k - v1) / (v2 - v1)
                    u_inter = u1 + t * (u2 - u1)
                    intersections_u.append(u_inter)

            intersections_u.sort()

            # 4. Łączenie przecięć w pary (dla kształtu U jedna linia da 2 oddzielne strzałki)
            for j in range(0, len(intersections_u) - 1, 2):
                u_start = intersections_u[j]
                u_end = intersections_u[j + 1]

                if u_end - u_start < 1e-9:
                    continue

                # 5. Obrót powrotny do oryginalnego układu (x, z)
                pt_1 = [
                    u_start * cos_t - v_k * sin_t,
                    u_start * sin_t + v_k * cos_t,
                ]
                pt_2 = [
                    u_end * cos_t - v_k * sin_t,
                    u_end * sin_t + v_k * cos_t,
                ]
                arrows.append((pt_1, pt_2))

        return arrows
