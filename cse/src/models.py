"""Model definitions used in the comparative experiment."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from cse.src.config import RANDOM_STATE


def build_models():
    """Define the three core model families for the study."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=18,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            alpha=1e-4,
            batch_size=1024,
            max_iter=200,
            early_stopping=True,
            n_iter_no_change=10,
            validation_fraction=0.1,
            random_state=RANDOM_STATE,
        ),
    }
