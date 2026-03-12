import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

def generate_synthetic_data(num_samples=500):
    """Generates synthetic student interest data mapped to expected elective categories."""
    interests = ["AI", "Data Science", "Cybersecurity", "Software", "Management", "General"]
    
    # We'll create a simple rule: Primary interest dictates the ideal category
    data = []
    
    # Generate balanced samples
    for _ in range(num_samples):
        # Pick 1-3 random interests
        num_interests = np.random.randint(1, 4)
        student_interests = list(np.random.choice(interests, num_interests, replace=False))
        
        # Determine the primary interest (first one listed)
        primary = student_interests[0]
        
        # Map to an optimal category intuitively
        if primary == "AI":
            category = "AI"
        elif primary == "Data Science":
            category = "Data Science"
        elif primary == "Cybersecurity":
            category = "Cybersecurity"
        elif primary == "Software":
            category = "Software"
        elif primary == "Management":
            category = "Management"
        else:
            category = "General"
            
        data.append({
            "primary_interest": primary,
            "optimal_category": category
        })
        
    return pd.DataFrame(data)

def train_and_save_model():
    print("Generating synthetic student data...")
    df = generate_synthetic_data(1000)
    
    print("Encoding features...")
    interest_encoder = LabelEncoder()
    category_encoder = LabelEncoder()
    
    # Fit encoders on all possible classes
    all_classes = ["AI", "Data Science", "Cybersecurity", "Software", "Management", "General"]
    interest_encoder.fit(all_classes)
    category_encoder.fit(all_classes)
    
    X = interest_encoder.transform(df["primary_interest"]).reshape(-1, 1)
    y = category_encoder.transform(df["optimal_category"])
    
    print("Training Decision Tree Classifier...")
    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X, y)
    
    # Evaluate briefly
    acc = model.score(X, y)
    print(f"Training Accuracy: {acc * 100:.2f}%")
    
    # Create data directory if it doesn't exist (though it should)
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    # Save the model and the encoders to disk
    model_path = os.path.join(data_dir, 'model.pkl')
    encoders_path = os.path.join(data_dir, 'encoders.pkl')
    
    joblib.dump(model, model_path)
    joblib.dump({"interest_encoder": interest_encoder, "category_encoder": category_encoder}, encoders_path)
    
    print(f"Model saved successfully to {model_path}")
    print(f"Encoders saved successfully to {encoders_path}")

if __name__ == "__main__":
    train_and_save_model()
