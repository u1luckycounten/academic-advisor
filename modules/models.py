from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class Course:
    course_id: str
    course_name: str
    credits: int
    prerequisites: List[str]
    min_cgpa: float
    difficulty_score: int
    category: str
    tags: List[str]

@dataclass
class Student:
    student_id: str
    name: str
    cgpa: float
    credits_earned: int
    completed_courses: List[str]
    failed_courses: List[str]
    interests: List[str]
