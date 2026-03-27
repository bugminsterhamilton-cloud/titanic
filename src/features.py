import pandas as pd


TITLE_NORMALIZATION = {
    'Mlle': 'Miss',
    'Ms': 'Miss',
    'Mme': 'Mrs',
}


def extract_title(name_series: pd.Series, min_count: int = 10) -> pd.Series:
    title = name_series.str.extract(r',\s*([^\.]+)\.')[0]
    title = title.replace(TITLE_NORMALIZATION)

    title_counts = title.value_counts()
    common_titles = title_counts[title_counts >= min_count].index

    return title.where(title.isin(common_titles), 'Rare')


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    features_df = df.copy()

    features_df['FamilySize'] = features_df['SibSp'] + features_df['Parch'] + 1
    features_df['IsAlone'] = (features_df['FamilySize'] == 1).astype(int)
    features_df['Title'] = extract_title(features_df['Name'])
    features_df['Deck'] = features_df['Cabin'].str[0].fillna('Unknown')

    return features_df
