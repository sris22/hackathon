import numpy as np
from typing import List, Dict

def extract_features(survey_responses: Dict) -> np.ndarray:
    """
    Extract numerical features from survey responses
    """
    features = [
        survey_responses['sleepSchedule'],
        survey_responses['cleanliness'],
        survey_responses['studyHabits'],
        survey_responses['socialPreferences'],
        1 if survey_responses['smoking'] else 0,
        1 if survey_responses['drinking'] else 0,
        survey_responses['musicVolume'],
        survey_responses['guestFrequency']
    ]
    return np.array(features)

def calculate_hobby_similarity(hobbies1: List[str], hobbies2: List[str]) -> float:
    """
    Calculate Jaccard similarity for hobbies
    """
    if not hobbies1 or not hobbies2:
        return 0.0
    
    set1 = set(h.lower() for h in hobbies1)
    set2 = set(h.lower() for h in hobbies2)
    
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    
    return intersection / union if union > 0 else 0.0

def identify_shared_preferences(resp1: Dict, resp2: Dict) -> List[str]:
    """
    Identify shared preferences between two students
    """
    shared = []
    
    # Sleep schedule
    if abs(resp1['sleepSchedule'] - resp2['sleepSchedule']) <= 1:
        if resp1['sleepSchedule'] <= 2:
            shared.append("Both are early birds")
        elif resp1['sleepSchedule'] >= 4:
            shared.append("Both are night owls")
    
    # Cleanliness
    if abs(resp1['cleanliness'] - resp2['cleanliness']) <= 1:
        if resp1['cleanliness'] <= 2:
            shared.append("Both prefer a tidy room")
        elif resp1['cleanliness'] >= 4:
            shared.append("Both have relaxed cleanliness standards")
    
    # Study habits
    if abs(resp1['studyHabits'] - resp2['studyHabits']) <= 1:
        if resp1['studyHabits'] <= 2:
            shared.append("Both prefer studying in library")
        elif resp1['studyHabits'] >= 4:
            shared.append("Both prefer studying in room")
    
    # Social preferences
    if abs(resp1['socialPreferences'] - resp2['socialPreferences']) <= 1:
        if resp1['socialPreferences'] <= 2:
            shared.append("Both prefer a quiet environment")
        elif resp1['socialPreferences'] >= 4:
            shared.append("Both enjoy socializing")
    
    # Smoking and drinking
    if resp1['smoking'] == resp2['smoking']:
        if not resp1['smoking']:
            shared.append("Both non-smokers")
    
    if resp1['drinking'] == resp2['drinking']:
        if not resp1['drinking']:
            shared.append("Both non-drinkers")
    
    # Hobbies
    hobby_sim = calculate_hobby_similarity(resp1['hobbies'], resp2['hobbies'])
    if hobby_sim > 0.3:
        common_hobbies = set(h.lower() for h in resp1['hobbies']).intersection(
            set(h.lower() for h in resp2['hobbies'])
        )
        if common_hobbies:
            shared.append(f"Share hobbies: {', '.join(list(common_hobbies)[:3])}")
    
    return shared
