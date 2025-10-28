import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from typing import List, Dict, Tuple
from ..utils.preprocessing import extract_features, calculate_hobby_similarity, identify_shared_preferences

class MatchingService:
    def __init__(self):
        self.scaler = StandardScaler()
    
    def calculate_compatibility(
        self, 
        student_responses: Dict, 
        other_responses: Dict
    ) -> Tuple[float, List[str]]:
        """
        Calculate compatibility score between two students
        Returns: (compatibility_score, shared_preferences)
        """
        # Extract numerical features
        features1 = extract_features(student_responses)
        features2 = extract_features(other_responses)
        
        # Normalize features
        features_combined = np.array([features1, features2])
        features_normalized = self.scaler.fit_transform(features_combined)
        
        # Calculate weighted distances for different categories
        weights = np.array([
            1.5,  # sleepSchedule - highly important
            1.5,  # cleanliness - highly important
            1.0,  # studyHabits - moderately important
            1.2,  # socialPreferences - important
            2.0,  # smoking - critical
            1.5,  # drinking - highly important
            0.8,  # musicVolume - less important
            1.0   # guestFrequency - moderately important
        ])
        
        # Calculate weighted euclidean distance
        diff = (features_normalized[0] - features_normalized[1]) * weights
        distance = np.sqrt(np.sum(diff ** 2))
        
        # Convert distance to similarity score (0-100)
        # Max possible distance with weights
        max_distance = np.sqrt(np.sum(weights ** 2) * 4)  # max diff per feature is 2 after normalization
        similarity = max(0, 100 * (1 - distance / max_distance))
        
        # Add hobby bonus
        hobby_similarity = calculate_hobby_similarity(
            student_responses['hobbies'],
            other_responses['hobbies']
        )
        similarity = min(100, similarity + hobby_similarity * 10)
        
        # Apply penalties for deal-breakers
        if student_responses['smoking'] != other_responses['smoking']:
            similarity *= 0.7  # 30% penalty
        
        if student_responses['drinking'] != other_responses['drinking']:
            similarity *= 0.85  # 15% penalty
        
        # Identify shared preferences
        shared_prefs = identify_shared_preferences(student_responses, other_responses)
        
        return round(similarity, 2), shared_prefs
    
    def get_recommendations(
        self,
        student_id: str,
        student_survey: Dict,
        all_surveys: List[Dict],
        top_n: int = 10
    ) -> List[Dict]:
        """
        Get top N compatible roommates for a student
        """
        recommendations = []
        
        for other_survey in all_surveys:
            if other_survey['student_id'] == student_id:
                continue
            
            score, shared_prefs = self.calculate_compatibility(
                student_survey,
                other_survey['responses']
            )
            
            recommendations.append({
                'student_id': other_survey['student_id'],
                'compatibility_score': score,
                'shared_preferences': shared_prefs
            })
        
        # Sort by compatibility score
        recommendations.sort(key=lambda x: x['compatibility_score'], reverse=True)
        
        return recommendations[:top_n]
