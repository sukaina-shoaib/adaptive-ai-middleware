"""Generate test identities. Run once, save secrets privately, never commit them."""
import json
import os
import secrets
from prompt_service.config import Settings
from prompt_service.api.security import digest


def main():
    key_path = Settings.from_env().key_path
    key_path.parent.mkdir(parents=True, exist_ok=True)
    if key_path.exists():
        print('Keys already exist. Stop the service before rotating only api_keys.json.')
        return
    keys = {user: secrets.token_urlsafe(32) for user in ('alice', 'bob')}
    # Exclusive creation prevents accidental overwrite; restrict POSIX file permissions.
    try:
        file_descriptor = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        print('Keys already exist. No changes made.')
        return
    with os.fdopen(file_descriptor, 'w', encoding='utf-8') as key_file:
        json.dump({user: digest(key) for user, key in keys.items()}, key_file, indent=2)
    for user, key in keys.items():
        print(f'{user} X-API-Key: {key}')
    print('Save keys privately. Only hashes are stored.')


if __name__ == '__main__':
    main()
