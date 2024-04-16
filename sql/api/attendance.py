from sqlalchemy.orm import Session
from sql.model.attendance import Student


def mark_attendance(db: Session, roll_no: str):
    try:
        result = db.query(Student).filter(Student.roll_no == roll_no).first()
        print(f"hiyaa {roll_no}{result}")
        if result is None:
            student = Student(roll_no=roll_no, attendance=True)
            db.add(student)
            db.commit()
            db.refresh(student)
            return student
    except Exception as e:
        print(f"error{e}")
