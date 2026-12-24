from phone_assistant.shared.database import connect
from phone_assistant.shared.logging import setup_logging
from phone_assistant.shared.paths import (
    database_path,
    default_config_path,
    logs_dir,
    models_dir,
    project_root,
    recordings_dir,
    user_config_path,
    user_data_dir,
)

__all__ = [
    "connect",
    "database_path",
    "default_config_path",
    "logs_dir",
    "models_dir",
    "project_root",
    "recordings_dir",
    "setup_logging",
    "user_config_path",
    "user_data_dir",
]