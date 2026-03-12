# Autonomous Academic Advisor Agent

This project implements an intelligent AI agent that helps university students plan their academic courses and electives based on performance, interests, and prerequisites. It demonstrates Agentic AI principles by showing a clear observing, reasoning, planning, validating, and explaining loop.

## Features
- **Student Performance Analyzer**: Extracts current standing and interests.
- **Curriculum Rule Engine**: Validates prerequisite constraints and CGPA limits.
- **Recommendation Engine**: Balances semester credit load and difficulty based on student interests.
- **Agentic AI Behaviour**: Orchestrates the analysis and provides explainable natural-language output.
- **Streamlit UI**: Intuitive UI to select students and see the agent's reasoning trace.

## Architecture

```mermaid
graph TD
    A[Streamlit UI] -->|Selects Student| B[AcademicAdvisorAgent]
    
    subgraph Reasoning Loop
        B -->|1. Observe| C[Analyzer]
        C -->|Extracts| C1(Student Data & Standing)
        
        B -->|2. Analyze| D[Rule Engine]
        C1 --> D
        D -->|Validates Configs| D1(Eligible Courses, Core Pending)
        
        B -->|3. Plan & Recommend| E[Recommender]
        D1 --> E
        E -->|Decision Tree & Logic| E1(Optimized Courses)
        
        B -->|4. Explain| F[Explanation Generator]
        E1 --> F
        F -->|Justifies| F1(Natural Language Output)
    end
    
    F1 --> A
```

## Project Structure
```text
academic_advisor_agent/
├── data/                    # Contains CSV files dataset
│   ├── curriculum.csv       
│   └── students.csv         
├── modules/                 # Core AI agent components
│   ├── models.py            # Data models
│   ├── analyzer.py          # Data extraction module
│   ├── rule_engine.py       # Rule constraint logic
│   ├── recommender.py       # Optimization & balancing
│   └── agent.py             # Main agent reasoning loop
├── app.py                   # Streamlit Frontend
└── requirements.txt         # Dependencies
```

## How to run locally

1. Open a terminal and navigate to the `academic_advisor_agent` directory.
2. Ensure you have Python installed.
3. Install dependencies:
```bash
pip install -r requirements.txt
```
4. Run the Streamlit application:
```bash
streamlit run app.py
```
5. Open the provided `localhost` URL in your browser.
