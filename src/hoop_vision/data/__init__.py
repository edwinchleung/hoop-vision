"""Shot schema, SQLite catalog, and record loaders."""

from hoop_vision.data.records import list_shots, load_shot, save_shot
from hoop_vision.data.schema import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_JOINT_COUNT,
    DEFAULT_PROCESSED_ROOT,
    CatalogRow,
    ShotFeatures,
    ShotMeta,
    ShotRecord,
    UnsupportedSchemaError,
)

__all__ = [
    "DEFAULT_CATALOG_PATH",
    "DEFAULT_JOINT_COUNT",
    "DEFAULT_PROCESSED_ROOT",
    "CatalogRow",
    "ShotFeatures",
    "ShotMeta",
    "ShotRecord",
    "UnsupportedSchemaError",
    "list_shots",
    "load_shot",
    "save_shot",
]
