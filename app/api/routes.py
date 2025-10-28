from fastapi import APIRouter, HTTPException
from ..models.schemas import (
    CompatibilityRequest,
    RecommendationRequest,
    ClusterRequest,
    RecommendationResponse,
    ClusterResponse
)
from ..services.matching_service import MatchingService
from ..services.clustering_service import ClusteringService

router = APIRouter()

matching_service = MatchingService()
clustering_service = ClusteringService()

@router.post("/calculate-compatibility")
async def calculate_compatibility(request: CompatibilityRequest):
    """
    Calculate compatibility scores for all pairs of students
    """
    try:
        if len(request.surveys) < 2:
            raise HTTPException(status_code=400, detail="At least 2 surveys required")
        
        results = []
        for i, survey1 in enumerate(request.surveys):
            for survey2 in request.surveys[i+1:]:
                score, shared_prefs = matching_service.calculate_compatibility(
                    survey1.responses.dict(),
                    survey2.responses.dict()
                )
                results.append({
                    'student1': survey1.student_id,
                    'student2': survey2.student_id,
                    'compatibility_score': score,
                    'shared_preferences': shared_prefs
                })
        
        return {'results': results}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/recommend", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest):
    """
    Get compatible roommate recommendations for a student
    """
    try:
        if len(request.all_surveys) == 0:
            return RecommendationResponse(recommendations=[])
        
        recommendations = matching_service.get_recommendations(
            request.student_id,
            request.student_survey.dict(),
            [{'student_id': s.student_id, 'responses': s.responses.dict()} 
             for s in request.all_surveys]
        )
        
        return RecommendationResponse(recommendations=recommendations)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/cluster", response_model=ClusterResponse)
async def cluster_students(request: ClusterRequest):
    """
    Cluster students based on compatibility for allocation
    """
    try:
        if len(request.surveys) == 0:
            raise HTTPException(status_code=400, detail="No surveys provided")
        
        survey_data = [
            {'student_id': s.student_id, 'responses': s.responses.dict()}
            for s in request.surveys
        ]
        
        result = clustering_service.cluster_students(survey_data)
        
        return ClusterResponse(
            clusters=result['clusters'],
            cluster_info=result['cluster_info']
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/health")
async def health_check():
    """
    Health check endpoint
    """
    return {"status": "healthy", "service": "ML Service"}
