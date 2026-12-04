# Summary: Live CD entrypoint — asymmetric spatial S2a + object/action baselines.

"""Active contrastive-decoding implementation for the evidence_prefix eval.

Spatial questions use expert-conditioned asymmetric V- (scheme s2_asymm):
  CONFLICT → axis flip / box swap; SUPPORT → skip CD (z+ only).
Object/action paths and scoring helpers live in contrastive_decode_s2_asymm.
Frozen dual-box-only snapshot: contrastive_decode_dualbox_s1l4.py.
"""

from __future__ import annotations

from evidence_pipeline.contrastive_decode_s2_asymm import (  # noqa: F401
    DEFAULT_CD_ALPHA,
    DEFAULT_CD_BETA,
    SCHEME_NAME,
    build_counterfactual_frames,
    classify_cd_mode,
    extract_yes_no_logit_cache,
    score_cached_yes_no,
    score_yes_no_contrastive,
)

__all__ = [
    "DEFAULT_CD_ALPHA",
    "DEFAULT_CD_BETA",
    "SCHEME_NAME",
    "build_counterfactual_frames",
    "classify_cd_mode",
    "extract_yes_no_logit_cache",
    "score_cached_yes_no",
    "score_yes_no_contrastive",
]
