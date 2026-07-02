from src.predict import business_recommendation, risk_bucket


def test_risk_bucket_segments_probabilities():
    assert risk_bucket(0.20) == "Low Risk"
    assert risk_bucket(0.50) == "Medium Risk"
    assert risk_bucket(0.80) == "High Risk"


def test_business_recommendation_returns_text():
    recommendation = business_recommendation(0.80)
    assert isinstance(recommendation, str)
    assert "retention" in recommendation.lower()
