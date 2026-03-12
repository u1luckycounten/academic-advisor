import pandas as pd
from typing import List, Dict, Any
from .models import Student

class Analyzer:
    """
    Student Performance Analyzer
    Parses and analyzes student data.
    """
    def __init__(self, students_csv_path: str):
        self.students_df = pd.read_csv(students_csv_path)
        # Handle NaN values
        self.students_df.fillna("", inplace=True)

    def get_student(self, student_id: str) -> Student:
        student_row = self.students_df[self.students_df['student_id'] == student_id]
        if student_row.empty:
            raise ValueError(f"Student with ID {student_id} not found.")
        
        row = student_row.iloc[0]
        
        completed = [c.strip() for c in row['completed_courses'].split(',')] if row['completed_courses'] else []
        failed = [c.strip() for c in row['failed_courses'].split(',')] if row['failed_courses'] else []
        interests = [i.strip() for i in row['interests'].split(',')] if row['interests'] else []

        return Student(
            student_id=row['student_id'],
            name=row['name'],
            cgpa=float(row['cgpa']),
            credits_earned=int(row['credits_earned']),
            completed_courses=completed,
            failed_courses=failed,
            interests=interests
        )

    def analyze_performance(self, student: Student) -> Dict[str, Any]:
        """Analyzes academic standing."""
        status = "Good Standing"
        if student.cgpa < 7.0:
            status = "Needs Improvement"
        if len(student.failed_courses) > 0:
            status = "At Risk - Has Backlogs"

        return {
            "status": status,
            "total_completed": len(student.completed_courses),
            "backlogs": len(student.failed_courses),
            "primary_interests": student.interests
        }
