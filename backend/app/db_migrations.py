from sqlalchemy import inspect, text

from app.database import engine


def _column_exists(table: str, column: str) -> bool:
    inspector = inspect(engine)
    columns = [item["name"] for item in inspector.get_columns(table)]
    return column in columns


def ensure_sqlite_schema_compatibility() -> None:
    # Lightweight migration helper for local SQLite usage.
    # For production, use Alembic.
    with engine.begin() as connection:
        if engine.dialect.name != "sqlite":
            return

        if _column_exists("characters", "best_image_paths") is False:
            connection.execute(text("ALTER TABLE characters ADD COLUMN best_image_paths JSON"))
            connection.execute(text("UPDATE characters SET best_image_paths = '[]' WHERE best_image_paths IS NULL"))

        if _column_exists("characters", "aliases") is False:
            connection.execute(text("ALTER TABLE characters ADD COLUMN aliases JSON"))
            connection.execute(text("UPDATE characters SET aliases = '[]' WHERE aliases IS NULL"))
