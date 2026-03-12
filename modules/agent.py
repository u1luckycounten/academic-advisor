from typing import Dict, Any, Optional

from .models import Student
from .analyzer import Analyzer
from .rule_engine import RuleEngine
from .recommender import Recommender

class AcademicAdvisorAgent:
    """
    Autonomous Academic Advisor Agent
    Simulates the reasoning loop: Observe -> Analyze -> Plan -> Recommend -> Explain
    """
    def __init__(self, students_csv: str, curriculum_csv: str):
        self.analyzer = Analyzer(students_csv)
        self.rule_engine = RuleEngine(curriculum_csv)
        self.recommender = Recommender()

    def determine_student_plan(self, student_id: str = None, custom_student: Optional[Student] = None, ml_predicted_category: str = "") -> Dict[str, Any]:
        """Runs the agentic reasoning loop for a specific student."""
        
        # 1. Observe
        if custom_student is not None:
            student = custom_student
        elif student_id is not None:
            try:
                student = self.analyzer.get_student(student_id)
            except Exception as e:
                return {"error": str(e)}
        else:
            return {"error": "Must provide either student_id or custom_student"}

        # 2. Analyze
        performance = self.analyzer.analyze_performance(student)
        
        # 3. Plan
        eligible_courses = self.rule_engine.get_eligible_courses(student)
        core_pending = self.rule_engine.get_core_requirements_pending(student)

        # 4. Recommend
        # Pass the extracted Machine Learning prediction (Observe -> Plan/Recommend)
        recommendation_result = self.recommender.generate_recommendations(student, eligible_courses, ml_predicted_category)
        
        # 5. Explain
        explanation = self._generate_explanation(student, performance, recommendation_result)

        return {
            "student_demo": {
                "id": student.student_id,
                "name": student.name,
                "cgpa": student.cgpa,
                "credits": student.credits_earned
            },
            "analysis": performance,
            "planning": {
                "eligible_courses_count": len(eligible_courses),
                "core_pending_count": len(core_pending)
            },
            "recommendation": {
                "courses": [c.course_id + " - " + c.course_name for c in recommendation_result['recommended_courses']],
                "total_credits": recommendation_result['total_credits'],
                "total_difficulty": recommendation_result['total_difficulty'],
                "predicted_gpa": recommendation_result['predicted_gpa_trend'],
                "ml_predicted_category": recommendation_result.get('ml_predicted_category', 'None')
            },
            "explanation": explanation
        }

    def _generate_explanation(self, student, performance_data, recommendation_data) -> str:
        """Generates natural language justification for the recommended courses."""
        
        course_names = [c.course_name for c in recommendation_data['recommended_courses']]
        course_list_str = ", ".join(course_names) if course_names else "none"
        
        interests_str = ", ".join(student.interests) if student.interests else "general subjects"

        explanation = f"Based on your current CGPA of {student.cgpa}, "
        
        if performance_data['backlogs'] > 0:
            explanation += f"the priority is to clear your {performance_data['backlogs']} backlog(s). "
            
        explanation += f"Considering your completed prerequisites and expressed interest in {interests_str}, "
        explanation += f"the recommended electives and core courses for your next semester are: {course_list_str}. "
        
        explanation += f"This selection satisfies academic constraints and maintains a balanced credit load of {recommendation_data['total_credits']} credits "
        explanation += f"(Difficulty score: {recommendation_data['total_difficulty']}/15). "
        
        if recommendation_data.get('ml_predicted_category') and recommendation_data['ml_predicted_category'] != "General":
            explanation += f"An integrated ML Decision Tree also identified '{recommendation_data['ml_predicted_category']}' as an optimal elective category for you. "
        
        if recommendation_data['predicted_gpa_trend'] > student.cgpa:
            explanation += f"If completed successfully, your GPA is projected to increase to {recommendation_data['predicted_gpa_trend']}."
        else:
            explanation += f"With this balanced load, your GPA should remain stable around {student.cgpa}."

        return explanation

    def chat_with_ollama(self, student: Student, agent_result: Dict[str, Any], chat_history: list, latest_prompt: str) -> str:
        """Interacts with the local Ollama API to answer user questions about their academic plan."""
        import requests
        
        url = "http://localhost:11434/api/generate"
        
        # Build the system context
        course_names = [c for c in agent_result['recommendation']['courses']]
        sys_prompt = (
            f"You are a helpful, expert Academic Advisor AI. You are talking to a student named {student.name}. "
            f"Their CGPA is {student.cgpa}. They have earned {student.credits_earned} credits. "
            f"Their interests are: {', '.join(student.interests)}. "
            f"You have recommended the following courses for their next semester: {', '.join(course_names)}. "
            f"Your goal is to answer their questions about their academic plan, explain your recommendations, and give helpful advice. "
            f"Keep your answers concise, encouraging, and directly related to their academic profile.\n"
        )
        
        # Manually assemble prompt string since we are using /generate
        full_prompt = sys_prompt + "\n"
        for msg in chat_history:
            role = "Student" if msg["role"] == "user" else "Advisor"
            full_prompt += f"{role}: {msg['content']}\n"
            
        full_prompt += f"Student: {latest_prompt}\nAdvisor:"
        
        payload = {
            "model": "llama3:8b", 
            "prompt": full_prompt,
            "stream": False
        }
        
        try:
            response = requests.post(url, json=payload, timeout=30)
            response.raise_for_status()
            data = response.json()
            return data.get("response", "Error parsing response.")
        except requests.exceptions.RequestException as e:
            return f"Sorry, I couldn't reach the Ollama service. Make sure Ollama is running locally on port 11434 with the 'llama3' model pulled. Error: {str(e)}"
