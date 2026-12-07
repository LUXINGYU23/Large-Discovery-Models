"""Standalone, zero-dependency WP03 three-fidelity feedback and CRO 96-well handoff module."""

from .client import LabClient, LabClientError, resolve_lab_url
from .contracts import (
    AFFINITY,
    AMINO_ACIDS,
    ASSAYS,
    BACKENDS,
    DEFAULT_ASSAYS,
    FAST,
    KIND,
    MOLAR,
    OUTCOMES,
    SLOTS,
    TOKEN_VAR,
    VERSION,
    CampaignTarget,
    FastResult,
    FileLock,
    OracleConfig,
    affinity_measurement,
    canonical_json,
    canonical_sequence,
    finite_value,
    kd_value,
    load_factory,
    nonblank,
    validate_receipt,
    validate_round,
)
from .cro import (
    CRO_DETAILS_SCHEMA,
    CRO_DETAIL_FIELDS,
    MANIFEST_SCHEMA,
    PLATE_CSV_FIELDS,
    WELLS_96,
    export_cro_plate,
    import_cro_results,
    publish_reconciled_panels,
    reconcile_round_panels,
)
from .fast_cache import PUBLIC_ERROR_CODE, SimulationTools
from .oracle import OraclePermanentError, OracleWorker

__all__ = [
    "AFFINITY", "AMINO_ACIDS", "ASSAYS", "BACKENDS", "CRO_DETAILS_SCHEMA", "CRO_DETAIL_FIELDS",
    "CampaignTarget", "DEFAULT_ASSAYS", "FAST", "FastResult", "FileLock", "KIND",
    "LabClient", "LabClientError", "MANIFEST_SCHEMA", "MOLAR", "OUTCOMES", "OracleConfig",
    "OraclePermanentError", "OracleWorker", "PLATE_CSV_FIELDS", "PUBLIC_ERROR_CODE", "SLOTS",
    "SimulationTools", "TOKEN_VAR", "VERSION", "WELLS_96", "affinity_measurement", "canonical_json",
    "canonical_sequence", "export_cro_plate", "finite_value", "import_cro_results", "kd_value",
    "load_factory", "nonblank", "publish_reconciled_panels", "reconcile_round_panels", "resolve_lab_url",
    "validate_receipt", "validate_round",
]
