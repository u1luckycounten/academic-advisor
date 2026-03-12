import pandas as pd
from typing import List, Dict
from .models import Course, Student

class RuleEngine:
    """
    Curriculum Rule Engine
    Validates academic constraints.
    """
    def __init__(self, curriculum_csv_path: str):
        self.curriculum_df = pd.read_csv(curriculum_csv_path)
        self.curriculum_df.fillna("", inplace=True)
        self.courses: Dict[str, Course] = self._load_courses()

    def _load_courses(self) -> Dict[str, Course]:
        courses = {}
        for _, row in self.curriculum_df.iterrows():
            prereqs = [p.strip() for p in row['prerequisites'].split(',')] if row['prerequisites'] else []
            tags = [t.strip() for t in row['tags'].split(';')] if row['tags'] else []
            courses[row['course_id']] = Course(
                course_id=row['course_id'],
                course_name=row['course_name'],
                credits=int(row['credits']),
                prerequisites=prereqs,
                min_cgpa=float(row['min_cgpa']),
                difficulty_score=int(row['difficulty_score']),
                category=row['category'],
                tags=tags
            )
        return courses

    def get_eligible_courses(self, student: Student) -> List[Course]:
        """Returns a list of courses the student is eligible to take."""
        eligible = []
        for course in self.courses.values():
            # Already completed
            if course.course_id in student.completed_courses:
                continue
                
            # Check CGPA constraint
            if student.cgpa < course.min_cgpa:
                continue
                
            # Check prerequisites
            prereqs_met = True
            for prereq in course.prerequisites:
                if prereq not in student.completed_courses:
                    prereqs_met = False
                    break
            
            if prereqs_met:
                eligible.append(course)
                
        return eligible
    
    def get_core_requirements_pending(self, student: Student) -> List[Course]:
        """Identifies core courses that the student needs to take."""
        eligible = self.get_eligible_courses(student)
        return [c for c in eligible if c.category == 'Core']
