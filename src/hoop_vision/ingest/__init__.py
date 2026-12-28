"""Ingest: phone and broadcast shooter lock, plus padded crop."""

from hoop_vision.ingest.broadcast import (
    BroadcastTrack,
    TrackedPerson,
    load_broadcast_track,
    lock_broadcast_shooter,
    save_broadcast_track,
    track_people,
)
from hoop_vision.ingest.crop import (
    CropSidecar,
    crop_shooter_boxes,
    load_crop_sidecar,
    save_crop_sidecar,
)
from hoop_vision.ingest.detect import BallBox, BasketballDetector, load_basketball_detector
from hoop_vision.ingest.identity import IdentityConflictError, JerseyVote, lock_shooter_identity
from hoop_vision.ingest.phone import (
    PersonBox,
    PhoneTrack,
    load_phone_track,
    lock_phone_shooter,
    save_phone_track,
)

__all__ = [
    "BallBox",
    "BasketballDetector",
    "BroadcastTrack",
    "CropSidecar",
    "IdentityConflictError",
    "JerseyVote",
    "PersonBox",
    "PhoneTrack",
    "TrackedPerson",
    "crop_shooter_boxes",
    "load_basketball_detector",
    "load_broadcast_track",
    "load_crop_sidecar",
    "load_phone_track",
    "lock_broadcast_shooter",
    "lock_shooter_identity",
    "lock_phone_shooter",
    "save_broadcast_track",
    "save_crop_sidecar",
    "save_phone_track",
    "track_people",
]
