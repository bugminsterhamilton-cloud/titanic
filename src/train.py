import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .features import build_features


TARGET_COLUMN = 'Survived'
FEATURE_COLUMNS = [
    'Pclass',
    'Sex',
    'Age',
    'Fare',
    'Embarked',
    'FamilySize',
    'IsAlone',
    'Title',
    'Deck',
]

NUMERIC_FEATURES = ['Age', 'Fare', 'FamilySize', 'IsAlone']
CATEGORICAL_FEATURES = ['Pclass', 'Sex', 'Embarked', 'Title', 'Deck']
BEST_GRADIENT_BOOSTING_PARAMS = {
    'learning_rate': 0.03,
    'max_depth': 3,
    'n_estimators': 150,
    'subsample': 0.8,
}


def load_training_data(path: str = 'data/train.csv') -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    df = build_features(df)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    return X, y


def load_test_data(path: str = 'data/test.csv') -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    df = build_features(df)

    X = df[FEATURE_COLUMNS]
    passenger_ids = df['PassengerId']

    return X, passenger_ids


def build_baseline_pipeline() -> Pipeline:
    return build_model_pipeline(LogisticRegression(max_iter=2000, random_state=42))


def build_model_pipeline(model) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore')),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERIC_FEATURES),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        steps=[
            ('preprocessor', preprocessor),
            ('model', model),
        ]
    )


def train_baseline(test_size: float = 0.2, random_state: int = 42) -> tuple[Pipeline, dict]:
    X, y = load_training_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipeline = build_baseline_pipeline()
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    metrics = {
        'accuracy': accuracy_score(y_test, predictions),
        'report': classification_report(y_test, predictions),
    }

    return pipeline, metrics


def get_models() -> dict:
    return {
        'logistic_regression': LogisticRegression(max_iter=2000, random_state=42),
        'random_forest': RandomForestClassifier(n_estimators=300, random_state=42),
        'gradient_boosting': GradientBoostingClassifier(random_state=42),
        'decision_tree': DecisionTreeClassifier(random_state=42),
        'knn': KNeighborsClassifier(),
        'svc': SVC(random_state=42),
    }


def compare_models(cv_splits: int = 5, random_state: int = 42) -> pd.DataFrame:
    X, y = load_training_data()
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    rows = []
    for model_name, model in get_models().items():
        pipeline = build_model_pipeline(model)
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=['accuracy', 'f1'],
            n_jobs=None,
        )
        rows.append(
            {
                'model': model_name,
                'accuracy_mean': scores['test_accuracy'].mean(),
                'accuracy_std': scores['test_accuracy'].std(),
                'f1_mean': scores['test_f1'].mean(),
                'f1_std': scores['test_f1'].std(),
            }
        )

    return pd.DataFrame(rows).sort_values('accuracy_mean', ascending=False).reset_index(drop=True)


def tune_gradient_boosting(cv_splits: int = 5, random_state: int = 42) -> tuple[Pipeline, pd.DataFrame]:
    X, y = load_training_data()
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    pipeline = build_model_pipeline(GradientBoostingClassifier(random_state=random_state))
    param_grid = {
        'model__n_estimators': [50, 100, 150],
        'model__learning_rate': [0.03, 0.05, 0.1],
        'model__max_depth': [2, 3],
        'model__subsample': [0.8, 1.0],
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring='accuracy',
        cv=cv,
        n_jobs=None,
        refit=True,
    )
    search.fit(X, y)

    results = (
        pd.DataFrame(search.cv_results_)[
            [
                'mean_test_score',
                'std_test_score',
                'param_model__n_estimators',
                'param_model__learning_rate',
                'param_model__max_depth',
                'param_model__subsample',
            ]
        ]
        .rename(
            columns={
                'mean_test_score': 'accuracy_mean',
                'std_test_score': 'accuracy_std',
                'param_model__n_estimators': 'n_estimators',
                'param_model__learning_rate': 'learning_rate',
                'param_model__max_depth': 'max_depth',
                'param_model__subsample': 'subsample',
            }
        )
        .sort_values('accuracy_mean', ascending=False)
        .reset_index(drop=True)
    )

    return search.best_estimator_, results


def build_tuned_gradient_boosting_pipeline(random_state: int = 42) -> Pipeline:
    tuned_model = GradientBoostingClassifier(
        random_state=random_state,
        **BEST_GRADIENT_BOOSTING_PARAMS,
    )
    return build_model_pipeline(tuned_model)


def create_submission(
    output_path: str = 'submission.csv',
    random_state: int = 42,
) -> pd.DataFrame:
    X_train, y_train = load_training_data()
    X_test, passenger_ids = load_test_data()

    pipeline = build_tuned_gradient_boosting_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    submission = pd.DataFrame(
        {
            'PassengerId': passenger_ids,
            'Survived': predictions.astype(int),
        }
    )
    submission.to_csv(output_path, index=False)

    return submission


def run_full_workflow() -> dict:
    _, baseline_metrics = train_baseline()
    leaderboard = compare_models()
    best_model, tuning_results = tune_gradient_boosting()
    submission = create_submission()

    return {
        'baseline_metrics': baseline_metrics,
        'leaderboard': leaderboard,
        'best_model': best_model,
        'tuning_results': tuning_results,
        'submission': submission,
    }


if __name__ == '__main__':
    results = run_full_workflow()

    print(f"Baseline accuracy: {results['baseline_metrics']['accuracy']:.4f}")
    print(results['baseline_metrics']['report'])
    print('\nCross-validation leaderboard:')
    print(results['leaderboard'].round(4).to_string(index=False))
    print('\nBest Gradient Boosting params:')
    print(results['best_model'].named_steps['model'])
    print('\nGradient Boosting tuning results:')
    print(results['tuning_results'].head(10).round(4).to_string(index=False))
    print('\nSubmission preview:')
    print(results['submission'].head(10).to_string(index=False))
