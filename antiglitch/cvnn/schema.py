# ─── schema.py ──────────────────────────────────────────────────────────────
from enum import IntEnum, auto

class predFields(IntEnum):
    MODA      = 0  # |A| μ
    LOGSIG_A  = auto()
    DT        = auto()
    LOGSIG_DT = auto()
    F0        = auto()
    LOGSIG_F0 = auto()
    GBW       = auto()
    LOGSIG_GBW= auto()
    SNR       = auto()
    LOGSIG_SNR= auto()
    RESIDUAL  = auto()
    LOGSIG_RES= auto()
    PHI = auto()

class targetFields(IntEnum):
    MODA = 0  # |A| μ
    PHI = auto()
    DT = auto()
    F0 = auto()
    GBW = auto()
    SNR = auto()
    RESIDUAL = auto()


# “core” targets expected by the loss / metrics
CORE = [targetFields.MODA, targetFields.PHI, targetFields.DT,
        targetFields.F0, targetFields.GBW, targetFields.SNR, targetFields.RESIDUAL]

# automatically derive the μ-positions (first, third, … in the 13-vector)
MU_IDX = [f.value for f in CORE]
# --- μ columns in PRED (13-vector) -----------------------------------------
IDX_PRED_MU = [predFields.MODA, predFields.DT, predFields.F0,
                predFields.GBW, predFields.SNR, predFields.RESIDUAL]       # 6 dims

# --- log-σ columns in PRED --------------------------------------------------
IDX_PRED_LOGS = [predFields.LOGSIG_A, predFields.LOGSIG_DT, predFields.LOGSIG_F0,
                 predFields.LOGSIG_GBW, predFields.LOGSIG_SNR, predFields.LOGSIG_RES]

# --- corresponding columns in TARGET (7-vector) ----------------------------
IDX_TGT_MU = [targetFields.MODA, targetFields.DT, targetFields.F0,
                targetFields.GBW, targetFields.SNR, targetFields.RESIDUAL]  # 6 dims
