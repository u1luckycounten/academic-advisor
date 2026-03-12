from typing import List, Dict, Any
from .models import Student, Course

class Recommender:
    """
    Recommendation Engine
    Suggests courses based on rules, interests, and workload balancing.
    """
    MAX_CREDITS_PER_SEMESTER = 18
    MAX_DIFFICULTY_PER_SEMESTER = 15

    def __init__(self):
        pass

    def score_course(self, course: Course, student: Student, predicted_category: str = "") -> float:
        """Scores a course based on relevance to student interests, ML prediction, and urgency."""
        score = 0.0
        
        # Prioritize core courses
        if course.category == 'Core':
            score += 50.0
            
        # Match tags with student interests
        for tag in course.tags:
            for interest in student.interests:
                if interest.lower() in tag.lower():
                    score += 20.0
                    break
                    
        # ML Boost: If the course's tags match the ML predicted category, give it a boost
        if predicted_category and predicted_category != "General":
             for tag in course.tags:
                 if predicted_category.lower() in tag.lower():
                     score += 15.0 # Boost from external Decision Tree prediction
                     break
                    
        # Prefer courses with more credits if they need credits? Or penalize difficulty slightly
        score -= (course.difficulty_score * 0.5)
        
        return score

    def generate_recommendations(self, student: Student, eligible_courses: List[Course], ml_predicted_category: str = "") -> Dict[str, Any]:
        """Selects a balanced set of courses using the external ML category prediction."""
        
        # 1. Score courses
        for course in eligible_courses:
            if course.course_id in student.failed_courses:
                course._temp_score = 1000.0 # Hacky runtime tagging
            else:
                course._temp_score = self.score_course(course, student, ml_predicted_category)
                
        # 2. Sort by score descending
        sorted_courses = sorted(eligible_courses, key=lambda c: getattr(c, '_temp_score', 0), reverse=True)
        
        recommended = []
        total_credits = 0
        total_difficulty = 0
        
        for course in sorted_courses:
            if total_credits + course.credits <= self.MAX_CREDITS_PER_SEMESTER and \
               total_difficulty + course.difficulty_score <= self.MAX_DIFFICULTY_PER_SEMESTER:
                
                recommended.append(course)
                total_credits += course.credits
                total_difficulty += course.difficulty_score
                
        # Predict GPA impact (Dummy simple logic)
        predicted_gpa = student.cgpa
        if total_difficulty < 12:
            predicted_gpa = min(10.0, student.cgpa + 0.1)
        elif total_difficulty > 14:
            predicted_gpa = max(0.0, student.cgpa - 0.1)

        return {
            "recommended_courses": recommended,
            "total_credits": total_credits,
            "total_difficulty": total_difficulty,
            "predicted_gpa_trend": round(predicted_gpa, 2),
            "ml_predicted_category": ml_predicted_category
        }
