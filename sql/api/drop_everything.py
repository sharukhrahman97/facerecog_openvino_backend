from sqlalchemy import Engine
from sql.database import Base


async def drop_everything(engine: Engine):
    """(On a live db) drops all foreign key constraints before dropping all tables.
    Workaround for SQLAlchemy not doing DROP ## CASCADE for drop_all()
    (https://github.com/pallets/flask-sqlalchemy/issues/722)
    """
    try:
        from sqlalchemy.engine.reflection import Inspector
        from sqlalchemy.schema import (
            DropConstraint,
            DropTable,
            MetaData,
            Table,
            ForeignKeyConstraint,
        )

        con = engine.connect()
        trans = con.begin()
        inspector = Inspector.from_engine(engine)

        # We need to re-create a minimal metadata with only the required things to
        # successfully emit drop constraints and tables commands for postgres (based
        # on the actual schema of the running instance)
        meta = MetaData()
        tables = []
        all_fkeys = []

        for table_name in inspector.get_table_names():
            fkeys = []

            for fkey in inspector.get_foreign_keys(table_name):
                if not fkey["name"]:
                    continue

                fkeys.append(ForeignKeyConstraint((), (), name=fkey["name"]))

            tables.append(Table(table_name, meta, *fkeys))
            all_fkeys.extend(fkeys)

        for fkey in all_fkeys:
            con.execute(DropConstraint(fkey))

        for table in tables:
            con.execute(DropTable(table))

        trans.commit()
        Base.metadata.create_all(bind=engine)
    except Exception as e:
        print(f"error {e}")
