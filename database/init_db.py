"""Initialize the MIMIC SQLite database."""

try:
    from database.database_manager import DATABASE_PATH, initialize_database
except ModuleNotFoundError:
    from database_manager import DATABASE_PATH, initialize_database


def main() -> int:
    database_path = initialize_database()
    print(f"Database initialized: {database_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
