"""Shared compiler and coefficient settings for native FR/LDG SGS kernels."""

from ..les import Smagorinsky, Vreman, WALE

_MODELS = {
    Vreman: ('VREMAN', 'cv'),
    Smagorinsky: ('SMAGORINSKY', 'cs'),
    WALE: ('WALE', 'cw'),
}


def _model(sgs):
    try:
        return _MODELS[type(sgs)]
    except KeyError:
        raise ValueError('native-p3 SGS requires Vreman, Smagorinsky or WALE') from None


def compiler_flags(sgs):
    if sgs is None:
        return []
    model, _ = _model(sgs)
    return ['-DFR_NS_'+model+'=1']


def coefficients(sgs, filter_scale=1.):
    if sgs is None:
        return 0., .9, filter_scale
    _, coefficient = _model(sgs)
    return getattr(sgs, coefficient), sgs.turbulent_prandtl, filter_scale
