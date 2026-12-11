"""Re-export of existing fusion modules (unchanged; see models/fusion.py).

The research phase does not modify fusion architectures: the verified
reliability gate failed its pre-registered criteria (MRRS analysis), and
repeating it unchanged is explicitly prohibited by the development prompt.
Concat/attention/reliability builders are reused for checkpoint-compatible
evaluation of existing trained arms.
"""
from models.fusion import AttentionFusion, ConcatFusion, ReliabilityFusion, build_fusion

__all__ = ["build_fusion", "ConcatFusion", "AttentionFusion", "ReliabilityFusion"]
