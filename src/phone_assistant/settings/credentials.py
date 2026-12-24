from __future__ import annotations

import keyring

SERVICE_NAME = "phone_assistant"


def get_secret(name: str) -> str | None:
    return keyring.get_password(SERVICE_NAME, name)


def set_secret(name: str, value: str) -> None:
    keyring.set_password(SERVICE_NAME, name, value)


def delete_secret(name: str) -> None:
    try:
        keyring.delete_password(SERVICE_NAME, name)
    except keyring.errors.PasswordDeleteError:
        return