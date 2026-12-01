"""Create a consistent private SQLite backup without overwriting existing files."""
import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from prompt_service.config import Settings


def backup_database(source, destination):
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if not source.is_file():
        raise FileNotFoundError('Database does not exist')
    destination.parent.mkdir(parents=True, exist_ok=True)
    # O_EXCL prevents accidental overwriting of an existing backup/database.
    fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)) as original:
            with closing(sqlite3.connect(destination)) as copy:
                original.backup(copy)
                if copy.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                    raise RuntimeError('Backup integrity check failed')
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--source', type=Path, default=Settings.from_env().db_path)
    args = parser.parse_args()
    backup_database(args.source, args.destination)
    print('Backup created. Store it privately; it contains conversation data.')
