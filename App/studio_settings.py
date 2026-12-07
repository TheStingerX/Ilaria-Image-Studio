"""Persist and restore user settings cleanly to App/settings.json."""
from dataclasses import asdict, fields
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from studio_options import ExportOptions, ModelOptions, PostOptions, TargetSize

SETTINGS_PATH = Path(__file__).resolve().parent / "settings.json"


def _from_dict(cls, raw):
    if not isinstance(raw, dict):
        return cls()
    allowed = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in raw.items() if k in allowed}
    try:
        return cls(**filtered)
    except (TypeError, ValueError):
        return cls()


def decode_model_options(raw):
    return _from_dict(ModelOptions, raw)


def decode_post_options(raw):
    return _from_dict(PostOptions, raw)


def decode_target_size(raw):
    return _from_dict(TargetSize, raw)


def decode_export_options(raw):
    return _from_dict(ExportOptions, raw)


def encode_dataclass(instance):
    return asdict(instance)


def load_settings(path=SETTINGS_PATH):
    try:
        if not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def save_settings(data, path=SETTINGS_PATH):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2, ensure_ascii=False)
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp") as tmp:
            tmp.write(payload)
            stage = Path(tmp.name)
        try:
            os.replace(stage, path)
        finally:
            stage.unlink(missing_ok=True)
    except OSError:
        pass
