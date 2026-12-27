"""Complex-valued neural network utilities for antiglitch."""

from .catalogue import GlitchDataset, get_data, seed_worker_rng
from .cvnn_models import (
    ComplexSE,
    GlitchNetCV,
    GlitchNetMSRes,
    GlitchNetRes,
    GlitchRegressor,
    MultiScaleCResBlock,
    RealValuedNN,
    RealValuedNNtd,
    SafeModReLU,
    SimpleComplexBN1d,
)
from .es_cvnn_models import GlitchNetMSResSmall, GlitchParamUNet, GlitchParamEncoder, PhaseBenchmarkCNN, WaveformCNN
from .loggers import DualLogger
from .schema import IDX_PRED_LOGS, IDX_PRED_MU, IDX_TGT_MU, predFields, targetFields

__all__ = [
    "ComplexSE",
    "GlitchDataset",
    "GlitchNetCV",
    "GlitchNetMSRes",
    "GlitchNetMSResSmall",
    "GlitchParamUNet",
    "GlitchParamEncoder",
    "PhaseBenchmarkCNN",
    "WaveformCNN",
    "GlitchNetRes",
    "GlitchRegressor",
    "MultiScaleCResBlock",
    "RealValuedNN",
    "RealValuedNNtd",
    "SafeModReLU",
    "SimpleComplexBN1d",
    "DualLogger",
    "get_data",
    "seed_worker_rng",
    "predFields",
    "targetFields",
    "IDX_PRED_MU",
    "IDX_PRED_LOGS",
    "IDX_TGT_MU",
]
