from src.evaluate_model import choose_threshold, evaluate_binary_classifier


def test_evaluate_binary_classifier_returns_expected_keys():
    y_true = [0, 0, 1, 1]
    y_prob = [0.1, 0.3, 0.7, 0.9]
    result = evaluate_binary_classifier(y_true, y_prob, threshold=0.5)
    output = result.to_dict()
    assert output["tp"] == 2
    assert output["tn"] == 2
    assert output["recall"] == 1.0
    assert output["precision"] == 1.0


def test_choose_threshold_returns_float():
    y_true = [0, 0, 1, 1, 1]
    y_prob = [0.05, 0.25, 0.45, 0.75, 0.95]
    threshold = choose_threshold(y_true, y_prob, target_recall=0.80)
    assert isinstance(threshold, float)
    assert 0.0 <= threshold <= 1.0
