import streamlit as st
import pandas as pd
import os
import joblib

from modules.agent import AcademicAdvisorAgent
from modules.models import Student

def get_agent():
    # Cache or load agent ensuring data paths are correct relative to app.py
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    students_path = os.path.join(curr_dir, 'data', 'students.csv')
    curriculum_path = os.path.join(curr_dir, 'data', 'curriculum.csv')
    return AcademicAdvisorAgent(students_path, curriculum_path)

def load_ml_components():
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(curr_dir, 'data', 'model.pkl')
    encoders_path = os.path.join(curr_dir, 'data', 'encoders.pkl')
    
    if os.path.exists(model_path) and os.path.exists(encoders_path):
        model = joblib.load(model_path)
        encoders = joblib.load(encoders_path)
        return model, encoders
    return None, None

st.set_page_config(page_title="Autonomous Academic Advisor", layout="wide")

st.title("🎓 Autonomous Academic Advisor Agent")
st.markdown("This AI agent simulates a university advisor. It observes student records, analyzes performance, reasons over curriculum rules, and generates optimized course recommendations.")

try:
    agent = get_agent()
except FileNotFoundError as e:
    st.error(f"Dataset not found: {e}")
    st.stop()

st.sidebar.header("Agent Configuration")
student_data = agent.analyzer.students_df

input_mode = st.sidebar.radio("Input Mode", ["Select Existing Student", "Enter Custom Student"])

selected_student_id = None
custom_student = None

if input_mode == "Select Existing Student":
    selected_student_id = st.sidebar.selectbox("Observe Student Record:", student_data['student_id'].tolist())
else:
    st.sidebar.subheader("New Student Details")
    c_name = st.sidebar.text_input("Name", "Jane Doe")
    c_cgpa = st.sidebar.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.5)
    c_credits = st.sidebar.number_input("Credits Earned", min_value=0, value=45)
    c_completed = st.sidebar.text_input("Completed Courses", "CS101, CS102")
    c_failed = st.sidebar.text_input("Failed Courses", "")
    c_interests = st.sidebar.text_input("Interests", "AI, Software")
    
    if st.sidebar.button("Save Custom Profile"):
        st.session_state['custom_student'] = Student(
            student_id="NEW_S",
            name=c_name,
            cgpa=c_cgpa,
            credits_earned=c_credits,
            completed_courses=[c.strip() for c in c_completed.split(',') if c.strip()],
            failed_courses=[c.strip() for c in c_failed.split(',') if c.strip()],
            interests=[c.strip() for c in c_interests.split(',') if c.strip()]
        )
        st.sidebar.success("Profile saved! Click 'Run Advisor Agent' to trigger.")

if st.button("Run Advisor Agent", type="primary"):
    with st.spinner("Agent is reasoning..."):
        
        # 1. Determine the student profile to use
        student_obj = None
        s_id = None
        
        if input_mode == "Enter Custom Student" and 'custom_student' in st.session_state:
            student_obj = st.session_state['custom_student']
        elif input_mode == "Select Existing Student":
            s_id = selected_student_id
        else:
            st.warning("Please configure student data before running.")
            st.stop()
            
        # 2. Extract ML Predictive Insights
        ml_model, encoders = load_ml_components()
        predicted_category = ""
        
        if ml_model and encoders:
            # Reconstruct student object temporarily if using existing student for prediction inputs
            if not student_obj and s_id:
                student_temp = agent.analyzer.get_student(s_id)
            else:
                student_temp = student_obj
                
            if student_temp and student_temp.interests:
                primary = student_temp.interests[0].strip()
                interest_enc = encoders['interest_encoder']
                cat_enc = encoders['category_encoder']
                
                # Handle unseen effectively
                if primary in interest_enc.classes_:
                    x_input = interest_enc.transform([primary]).reshape(-1, 1)
                    pred_label_idx = ml_model.predict(x_input)
                    predicted_category = str(cat_enc.inverse_transform(pred_label_idx)[0])
                else:
                    predicted_category = "General"

        # 3. Run the agent loop
        result = agent.determine_student_plan(student_id=s_id, custom_student=student_obj, ml_predicted_category=predicted_category)
        
        if "error" in result:
            st.error(result["error"])
        else:
            # Save to session state so it survives chat reruns
            st.session_state['agent_result'] = result
            st.session_state['active_student_obj'] = student_obj
            st.session_state['active_s_id'] = s_id
            
# Render the results if they exist in session state
if 'agent_result' in st.session_state:
    result = st.session_state['agent_result']
    student_obj = st.session_state.get('active_student_obj')
    s_id = st.session_state.get('active_s_id')
    
    # Layout the Agent Reasoning Loop visually
    st.header(f"Results for {result['student_demo']['name']}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("1. 👁️ Observation")
        st.write(f"**ID:** {result['student_demo']['id']}")
        st.write(f"**CGPA:** {result['student_demo']['cgpa']}")
        st.write(f"**Credits Earned:** {result['student_demo']['credits']}")
        
        st.subheader("2. 📊 Analysis")
        st.json(result['analysis'])
        
    with col2:
        st.subheader("3. 🧠 Planning")
        st.write(f"**Eligible Courses Validated:** {result['planning']['eligible_courses_count']}")
        st.write(f"**Mandatory Core Pending:** {result['planning']['core_pending_count']}")
        
        st.subheader("4. 🎯 Recommendation")
        st.success(f"**Credits Planned:** {result['recommendation']['total_credits']} (Difficulty: {result['recommendation']['total_difficulty']}/15)")
        
        ml_cat = result['recommendation'].get('ml_predicted_category')
        if ml_cat and ml_cat != "General":
            st.info(f"**🤖 ML Recommended Category:** {ml_cat}")
            
        for course in result['recommendation']['courses']:
            st.markdown(f"- {course}")
            
    st.divider()
    st.subheader("5. 💡 Agent Explanation")
    st.info(result['explanation'])
    
    # --- OLLAMA CHAT INTERFACE ---
    st.divider()
    st.subheader("🗣️ Discuss with Your Advisor")
    st.markdown("Have questions about this plan? Chat with your AI advisor below!")
    
    # Initialize chat history unique to the current student
    chat_key = f"chat_history_{result['student_demo']['id']}"
    if chat_key not in st.session_state:
        st.session_state[chat_key] = [
            {"role": "assistant", "content": f"Hi {result['student_demo']['name'].split()[0]}! I'm your AI Academic Advisor. What questions do you have about the recommended courses?"}
        ]
    
    # Display chat messages from history
    for message in st.session_state[chat_key]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your curriculum..."):
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Add user message to chat history
        st.session_state[chat_key].append({"role": "user", "content": prompt})

        # Display assistant response in chat message container
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Get response from the agent (which pings Ollama)
                response_text = agent.chat_with_ollama(
                    student=student_obj if student_obj else agent.analyzer.get_student(s_id),
                    agent_result=result,
                    chat_history=st.session_state[chat_key][:-1], # exclude the latest prompt we just appended
                    latest_prompt=prompt
                )
                st.markdown(response_text)
        
        # Add assistant response to chat history
        st.session_state[chat_key].append({"role": "assistant", "content": response_text})

st.divider()
st.markdown("### Datasets Used")
with st.expander("View Curriculum Dataset"):
    st.dataframe(pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'curriculum.csv')))
    
with st.expander("View Students Dataset"):
    st.dataframe(student_data)
