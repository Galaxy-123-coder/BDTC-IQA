from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit


MIN_FIT_OBSERVATIONS = 8
MIN_DISTINCT_PREDICTIONS = 6
MAX_NFEV = 800
AMPLITUDE_BOUNDS = (1e-8, 20.0)
SLOPE_BOUNDS = (0.0, 2.0)
RATE_BOUNDS = (0.05, 50.0)
_FORMULA = "beta1*(expit(beta2*(x-beta3))-0.5)+beta4*x+beta5"


def _vector(values, name, *, allow_empty=False):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("%s must be a one-dimensional array" % name)
    if not allow_empty and not len(array):
        raise ValueError("%s is empty" % name)
    if not np.isfinite(array).all():
        raise ValueError("%s contains non-finite values" % name)
    return array


def logistic5(prediction, beta1, beta2, beta3, beta4, beta5):
    """Evaluate the conventional formula directly in original coordinates.

    This function accepts any finite beta parameters, including an externally
    supplied unconstrained fit. The fitting/apply APIs below enforce direction.
    For very large offsets use apply_logistic5() to avoid linear cancellation.
    """
    x = _vector(prediction, "prediction", allow_empty=True)
    beta = tuple(map(float, (beta1, beta2, beta3, beta4, beta5)))
    if not all(math.isfinite(v) for v in beta):
        raise ValueError("Logistic5 parameters must be finite")
    b1, b2, b3, b4, b5 = beta
    with np.errstate(over="ignore", invalid="ignore"):
        result = b1 * (expit(b2 * (x - b3)) - 0.5) + b4*x + b5
    if not np.isfinite(result).all():
        raise ValueError("Non-finite logistic5 predictions")
    return result


def _model(parameters, z):
    amplitude, log_rate, midpoint, slope, intercept = parameters
    return amplitude * (expit(np.exp(log_rate) * (z - midpoint)) - 0.5) + slope*z + intercept


def _jacobian(parameters, z):
    amplitude, log_rate, midpoint, _, _ = parameters
    rate = np.exp(log_rate)
    offset = rate * (z - midpoint)
    sigmoid = expit(offset)
    derivative = sigmoid * (1.0 - sigmoid)
    return np.column_stack((sigmoid - 0.5,
                            amplitude * derivative * offset,
                            -amplitude * derivative * rate,
                            z, np.ones_like(z)))


def _projected_parameters(nonlinear, z, target):
    """Solve the three conditionally linear coefficients exactly.

    Centering eliminates the free intercept. The remaining two coefficients
    have box constraints; their optimum is either the unconstrained solution
    or lies on one of the four box edges. Evaluating all those candidates avoids
    a second iterative optimizer and handles a zero linear slope exactly.
    """
    log_rate, midpoint = nonlinear
    sigmoid = expit(np.exp(log_rate) * (z - midpoint)) - 0.5
    sm, zm, tm = float(np.mean(sigmoid)), float(np.mean(z)), float(np.mean(target))
    sc, zc, tc = sigmoid - sm, z - zm, target - tm
    ss, zz, sz = float(sc @ sc), float(zc @ zc), float(sc @ zc)
    st, zt = float(sc @ tc), float(zc @ tc)
    amin, amax = AMPLITUDE_BOUNDS
    lmin, lmax = SLOPE_BOUNDS
    candidates = []
    determinant = ss * zz - sz * sz
    # Near a linear/saturated sigmoid these columns are almost dependent.
    # Box-edge solutions remain well-defined even when an interior solution
    # cannot be stably calculated.
    if determinant > 64*np.finfo(float).eps*max(ss*zz, np.finfo(float).tiny):
        a, slope = (st*zz - zt*sz)/determinant, (zt*ss - st*sz)/determinant
        if amin <= a <= amax and lmin <= slope <= lmax:
            candidates.append((a, slope))
    for a in (amin, amax):
        slope = float(np.clip((zt - a*sz)/zz, lmin, lmax))
        candidates.append((a, slope))
    for slope in (lmin, lmax):
        a = float(np.clip((st - slope*sz)/ss, amin, amax)) if ss > 0 else amin
        candidates.append((a, slope))
    evaluated = []
    for a, slope in candidates:
        residual = a*sc + slope*zc - tc
        evaluated.append((float(residual @ residual), a, slope))
    _, a, slope = min(evaluated)
    intercept = tm - a*sm - slope*zm
    return np.array((a, log_rate, midpoint, slope, intercept))


def _projected_jacobian(nonlinear, z, target, parameters=None):
    """Jacobian of the variable-projection residual on its current active set."""
    if parameters is None:
        parameters = _projected_parameters(nonlinear, z, target)
    amplitude, log_rate, midpoint, slope, _ = parameters
    rate = np.exp(log_rate)
    offset = rate * (z - midpoint)
    sigmoid = expit(offset)
    derivative = sigmoid * (1 - sigmoid)
    derivatives = (derivative*offset, -derivative*rate)
    # Intercept is always free; coefficients exactly on their box bounds are
    # held fixed when differentiating the local active set.
    columns, amplitude_column = [np.ones_like(z)], None
    if AMPLITUDE_BOUNDS[0] < amplitude < AMPLITUDE_BOUNDS[1]:
        amplitude_column = len(columns)
        columns.append(sigmoid - 0.5)
    if SLOPE_BOUNDS[0] < slope < SLOPE_BOUNDS[1]:
        columns.append(z)
    design = np.column_stack(columns)
    residual = _model(parameters, z) - target
    jac = []
    for ds in derivatives:
        g = amplitude * ds
        projected = g - design @ np.linalg.lstsq(design, g, rcond=None)[0]
        if amplitude_column is not None:
            derivative_normal = np.zeros(len(columns))
            derivative_normal[amplitude_column] = float(ds @ residual)
            projected -= np.linalg.lstsq(design.T, derivative_normal, rcond=None)[0]
        jac.append(projected)
    return np.column_stack(jac)


def _original_parameters(center_x, scale_x, center_y, scale_y, sign, amplitude,
                         rate, midpoint, slope, intercept):
    beta4 = sign * scale_y * slope / scale_x
    return {"beta1": scale_y * amplitude,
            "beta2": sign * rate / scale_x,
            "beta3": center_x + sign * scale_x * midpoint,
            "beta4": beta4,
            "beta5": center_y + scale_y * intercept - beta4 * center_x}


def _validate_calibration(calibration):
    if not isinstance(calibration, dict) or calibration.get("method") != "logistic5":
        raise ValueError("Expected a logistic5 calibration dictionary")
    if calibration.get("version") != 1 or calibration.get("direction") not in ("increasing", "decreasing"):
        raise ValueError("Unsupported calibration version or direction")
    sign = 1 if calibration["direction"] == "increasing" else -1
    try:
        center_x, scale_x, center_y, scale_y = (float(calibration[k]) for k in
                                               ("x_center", "x_scale", "y_center", "y_scale"))
        saved_sign = float(calibration["input_sign"])
        params = calibration["standardized_parameters"]
        amplitude, rate, midpoint, slope, intercept = (float(params[k]) for k in
            ("amplitude", "sigmoid_rate", "midpoint", "linear_slope", "intercept"))
        actual = {key: float(calibration["parameters"][key]) for key in
                  ("beta1", "beta2", "beta3", "beta4", "beta5")}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Malformed logistic5 calibration") from exc
    values = (center_x, scale_x, center_y, scale_y, saved_sign, amplitude, rate,
              midpoint, slope, intercept, *actual.values())
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Calibration values must be finite")
    if saved_sign != sign or min(scale_x, scale_y, amplitude, rate) <= 0 or slope < 0:
        raise ValueError("Invalid logistic5 scales or monotonic parameters")
    expected = _original_parameters(center_x, scale_x, center_y, scale_y, sign,
                                    amplitude, rate, midpoint, slope, intercept)
    if not all(math.isclose(actual[k], expected[k], rel_tol=1e-10, abs_tol=1e-12)
               for k in expected):
        raise ValueError("Original and standardized calibration parameters disagree")
    if actual["beta1"] <= 0 or sign*actual["beta2"] <= 0 or sign*actual["beta4"] < 0:
        raise ValueError("Original logistic5 parameters violate direction")
    return center_x, scale_x, center_y, scale_y, sign, amplitude, rate, midpoint, slope, intercept


def apply_logistic5(prediction, calibration):
    """Apply one fitted mapping without labels, refitting, clipping, or rescaling.

    Output units are exactly the units of the target supplied to fit_logistic5.
    With the positive linear component, sufficiently distant extrapolation may
    leave a nominal MOS/DMOS range. No clipping is applied.
    """
    x = _vector(prediction, "prediction", allow_empty=True)
    cx, sx, cy, sy, sign, amplitude, rate, midpoint, slope, intercept = _validate_calibration(calibration)
    with np.errstate(over="ignore", invalid="ignore"):
        z = sign * ((x - cx) / sx)
        # Evaluate about the data center to avoid beta4*x + beta5 cancellation.
        result = cy + sy * (amplitude * (expit(rate * (z - midpoint)) - 0.5) + slope*z + intercept)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite logistic5 predictions")
    return result


def fit_logistic5(prediction, target, *, fit_split="test", direction="increasing", max_nfev=None):
    """Fit a monotone five-parameter IQA logistic model to supplied pairs only.

    At least eight observations and six distinct input values are required.
    Nine deterministic starts fit only sigmoid rate and midpoint; the amplitude,
    linear slope and intercept are solved exactly at each step. This variable
    projection avoids flat five-dimensional amplitude/width drift. All FIVE
    original model parameters are fitted, including a possibly zero slope.
    Standardized amplitude/rate/slope bounds are explicit numerical guards.
    Fitting raises on failure; there is no identity/linear/constant replacement.
    """
    max_nfev = MAX_NFEV if max_nfev is None else max_nfev
    if isinstance(max_nfev, bool) or not isinstance(max_nfev, int) or max_nfev <= 0:
        raise ValueError("max_nfev must be a positive integer")
    if fit_split not in ("val", "test"):
        raise ValueError("fit_split must explicitly be 'val' or 'test'")
    if direction not in ("increasing", "decreasing"):
        raise ValueError("direction must be 'increasing' or 'decreasing'")
    x, y = _vector(prediction, "prediction"), _vector(target, "target")
    if len(x) != len(y):
        raise ValueError("prediction and target lengths differ")
    unique = len(np.unique(x))
    if len(x) < MIN_FIT_OBSERVATIONS or unique < MIN_DISTINCT_PREDICTIONS:
        raise ValueError("Logistic5 requires at least eight observations and six distinct predictions; "
                         "got %d observations and %d distinct predictions" % (len(x), unique))
    with np.errstate(over="ignore", invalid="ignore"):
        span_y = float(np.ptp(y))
        center_x, scale_x = float(np.mean(x)), float(np.std(x, ddof=0))
        center_y, scale_y = float(np.mean(y)), float(np.std(y, ddof=0))
    if not math.isfinite(span_y) or not all(math.isfinite(v) for v in
                                             (center_x, scale_x, center_y, scale_y)):
        raise ValueError("Logistic5 data cannot be stably standardized")
    if span_y <= np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(y)))) * 8:
        raise ValueError("Logistic5 targets are constant or numerically indistinguishable")
    if min(scale_x, scale_y) <= 0:
        raise ValueError("Logistic5 data cannot be stably standardized")
    sign = 1 if direction == "increasing" else -1
    z, t = sign * ((x - center_x) / scale_x), (y - center_y) / scale_y
    if not np.isfinite(z).all() or not np.isfinite(t).all():
        raise ValueError("Logistic5 data cannot be stably standardized")
    order = np.argsort(z, kind="mergesort")
    zs, ts = z[order], t[order]
    span_z = float(np.ptp(zs))
    bounds_lo = np.array((math.log(RATE_BOUNDS[0]), float(zs[0]) - span_z))
    bounds_hi = np.array((math.log(RATE_BOUNDS[1]), float(zs[-1]) + span_z))
    starts = [(float(midpoint), rate)
              for midpoint in np.quantile(zs, (0.25, 0.5, 0.75))
              for rate in (0.5, 2.0, 8.0)]
    candidates, failures = [], []
    for start_index, (midpoint, rate) in enumerate(starts):
        initial = np.array((math.log(rate), midpoint))
        cached = [None, None]

        def projected_parameters(nonlinear):
            if cached[0] is None or not np.array_equal(cached[0], nonlinear):
                cached[:] = [nonlinear.copy(), _projected_parameters(nonlinear, zs, ts)]
            return cached[1]

        try:
            fitted = least_squares(
                lambda nonlinear: _model(projected_parameters(nonlinear), zs) - ts, initial,
                jac=lambda nonlinear: _projected_jacobian(nonlinear, zs, ts, projected_parameters(nonlinear)),
                bounds=(bounds_lo, bounds_hi), method="trf", x_scale="jac",
                ftol=1e-8, xtol=1e-8, gtol=1e-8,
                max_nfev=max_nfev,
            )
        except (ValueError, FloatingPointError, OverflowError) as exc:
            failures.append({"start": start_index, "reason": str(exc)})
            continue
        if not fitted.success or not np.isfinite(fitted.x).all() or not math.isfinite(float(fitted.cost)):
            failures.append({"start": start_index, "reason": str(fitted.message)})
            continue
        candidates.append((float(2*fitted.cost), start_index, fitted))
    if not candidates:
        raise RuntimeError("All nine logistic5 optimization starts failed; no fallback: %s" % failures)
    residual_ss, start_index, best = min(candidates, key=lambda item: (item[0], item[1]))
    best_parameters = _projected_parameters(best.x, zs, ts)
    amplitude, log_rate, midpoint, slope, intercept = map(float, best_parameters)
    rate = math.exp(log_rate)
    if float(np.ptp(_model(best_parameters, z))) <= 1e-10:
        raise RuntimeError("Logistic5 fit collapsed to a constant curve; no fallback was applied")
    parameters = _original_parameters(center_x, scale_x, center_y, scale_y, sign,
                                      amplitude, rate, midpoint, slope, intercept)
    if not all(math.isfinite(value) for value in parameters.values()):
        raise RuntimeError("Cannot export finite original-coordinate logistic5 parameters")
    digest = hashlib.sha256()
    digest.update(np.asarray(x, dtype="<f8").tobytes())
    digest.update(np.asarray(y, dtype="<f8").tobytes())
    calibration = {
        "method": "logistic5", "version": 1, "formula": _FORMULA,
        "direction": direction, "monotonicity": direction, "input_sign": sign,
        "fit_split": fit_split, "n_fit": len(x), "n_unique_x": unique,
        "fit_data_sha256": digest.hexdigest(),
        "x_center": center_x, "x_scale": scale_x, "y_center": center_y, "y_scale": scale_y,
        "standardization_role": "numerical conditioning only; output retains supplied target units",
        "parameters": parameters,
        "standardized_parameters": {"amplitude": amplitude, "sigmoid_rate": rate,
            "midpoint": midpoint, "linear_slope": slope, "intercept": intercept},
        "constraints": "positive sigmoid amplitude/rate and nonnegative linear slope in signed-x coordinates",
        "standardized_bounds": {"amplitude": list(AMPLITUDE_BOUNDS), "sigmoid_rate": list(RATE_BOUNDS),
            "linear_slope": list(SLOPE_BOUNDS), "midpoint": [float(bounds_lo[1]), float(bounds_hi[1])]},
        "fit_rmse": math.sqrt(residual_ss / len(x)) * scale_y,
        "fit_x_range": [float(np.min(x)), float(np.max(x))],
        "fit_y_range": [float(np.min(y)), float(np.max(y))],
        "optimizer": {"method": "scipy.optimize.least_squares/trf", "loss": "linear",
            "parameterization": "variable_projection: 2 nonlinear + 3 conditionally linear coefficients",
            "fitted_model_parameter_count": 5,
            "starts": len(starts), "converged_starts": len(candidates), "chosen_start": start_index,
            "max_nfev_per_start": max_nfev, "nfev": int(best.nfev), "status": int(best.status),
            "message": str(best.message), "standardized_residual_ss": residual_ss,
            "active_nonlinear_bounds": best.active_mask.astype(int).tolist(),
            "amplitude_at_bound": amplitude in AMPLITUDE_BOUNDS,
            "linear_slope_at_bound": slope in SLOPE_BOUNDS,
            "tolerances": {"ftol": 1e-8, "xtol": 1e-8, "gtol": 1e-8}, "failures": failures,
            "fallback_used": False},
    }
    _validate_calibration(calibration)
    return calibration
