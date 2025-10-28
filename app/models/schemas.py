from pydantic import BaseModel, Field
from typing import List, Dict, Optional

class SurveyResponses(BaseModel):
    sleepSchedule: int = Field(..., ge=1, le=5)
    cleanliness: int = Field(..., ge=1, le=5)
    studyHabits: int = Field(..., ge=1, le=5)
    socialPreferences: int = Field(..., ge=1, le=5)
    smoking: bool
    drinking: bool
    musicVolume: int = Field(..., ge=1, le=5)
    guestFrequency: int = Field(..., ge=1, le=5)
    hobbies: List[str] = []

class StudentSurvey(BaseModel):
    student_id: str
    responses: SurveyResponses

class CompatibilityRequest(BaseModel):
    surveys: List[StudentSurvey]

class RecommendationRequest(BaseModel):
    student_id: str
    student_survey: SurveyResponses
    all_surveys: List[StudentSurvey]

class ClusterRequest(BaseModel):
    surveys: List[StudentSurvey]

class CompatibilityResult(BaseModel):
    student_id: str
    compatibility_score: float
    shared_preferences: List[str]

class RecommendationResponse(BaseModel):
    recommendations: List[CompatibilityResult]

class ClusterResponse(BaseModel):
    clusters: Dict[str, List[str]]
    cluster_info: Dict[str, Dict]
