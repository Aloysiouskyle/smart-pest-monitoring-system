"""Store manual field observations in a device-local SQLite database."""

import csv
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path


EAT = timezone(timedelta(hours=3))
CODE_LENGTH = 40
RECENT_LIMIT = 20
COLUMNS = ("observed_at_eat", "field_code", "section_code", "plants_checked", "plants_with_possible_signs")
_CODE = re.compile(rf"[A-Za-z0-9][A-Za-z0-9 _-]{{0,{CODE_LENGTH - 1}}}")
_SELECT = """
    SELECT observed_at_eat, field_code, section_code, plants_checked, plants_with_possible_signs
    FROM scouting_observations
"""


def save_observation(
    path: Path, *, observed_at: datetime, field_code: str, section_code: str,
    plants_checked: int, plants_with_possible_signs: int,
) -> bool:
    """Save a new observation and return False for a duplicate field, section and minute."""
    field_code, section_code = field_code.strip(), section_code.strip()
    for label, code in (("Field code", field_code), ("Section code", section_code)):
        if not _CODE.fullmatch(code):
            raise ValueError(f"{label} must start with a letter or digit and use only letters, digits, spaces, hyphens or underscores")
    if type(plants_checked) is not int or not 1 <= plants_checked <= (2**63 - 1):
        raise ValueError("Enter a positive whole number of plants checked")
    if type(plants_with_possible_signs) is not int or not 0 <= plants_with_possible_signs <= plants_checked:
        raise ValueError("Plants with possible signs must be a whole number between zero and plants checked")
    if observed_at.utcoffset() is None or observed_at > datetime.now(EAT):
        raise ValueError("Enter an observation date and time at or before now in East Africa Time")
    stamp = observed_at.astimezone(EAT).isoformat(timespec="minutes")

    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=2)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS scouting_observations (
                id INTEGER PRIMARY KEY,
                observed_at_eat TEXT NOT NULL,
                field_code TEXT NOT NULL COLLATE NOCASE,
                section_code TEXT NOT NULL COLLATE NOCASE,
                plants_checked INTEGER NOT NULL CHECK (plants_checked > 0),
                plants_with_possible_signs INTEGER NOT NULL
                    CHECK (plants_with_possible_signs BETWEEN 0 AND plants_checked),
                UNIQUE (field_code, section_code, observed_at_eat)
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS scouting_observation_time
            ON scouting_observations (observed_at_eat, id)
        """)
        inserted = db.execute("""
            INSERT INTO scouting_observations
                (observed_at_eat, field_code, section_code, plants_checked, plants_with_possible_signs)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (field_code, section_code, observed_at_eat) DO NOTHING
        """, (stamp, field_code, section_code, plants_checked, plants_with_possible_signs))
        return inserted.rowcount == 1


def recent_observations(path: Path) -> list[dict[str, str | int]]:
    """Read a bounded preview, ordered by observation time."""
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(_SELECT + "ORDER BY observed_at_eat DESC, id DESC LIMIT ?", (RECENT_LIMIT,))
        return [dict(row) for row in rows]


def export_observations(path: Path) -> str:
    """Return all observations in chronological order as a CSV."""
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(COLUMNS)
    if path.exists():
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
            writer.writerows(db.execute(_SELECT + "ORDER BY observed_at_eat, id"))
    return output.getvalue()
