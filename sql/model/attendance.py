from sqlalchemy import Boolean, Column, Integer, String
from sqlalchemy.dialects.postgresql import UUID
from sql.database import Base
import uuid


class Student(Base):
    __tablename__ = "students"

    id = Column(Integer, primary_key=True, autoincrement=True)
    roll_no = Column(String, unique=True, index=True)
    attendance = Column(Boolean, default=False)

    def __repr__(self):
        return f"<Student(id='{self.id}',roll_no='{self.roll_no}', attendance={self.attendance})>"
