"""Показатели для вкладок и CSV. В витрине одна строка на сотрудника за год."""
import numpy as np
import pandas as pd

MIN_GROUP = 5
MOVED = 'перешёл в другую школу'
LEFT = 'ушёл из системы'
MOVE_ORDER = [MOVED, LEFT]
RISK_ORDER = ['Высокий', 'Средний', 'Низкий']
RISK_MID, RISK_HIGH = 0.25, 0.50
CAT_LABELS = {'высшая': 'Высшая', 'первая': 'Первая',
              'вторая': 'Вторая', 'не_найдено': 'Без категории'}


def subject_label(name: str) -> str:
    return name[:1].upper() + name[1:]


def mobility_year(df: pd.DataFrame, year: int) -> int:
    """Общий год сравнения для города, округа и школы."""
    known = df.loc[(df['year'] <= year) & df['movement_type'].notna(), 'year']
    return year if known.empty else int(known.max())


def with_movement(df: pd.DataFrame) -> pd.DataFrame:
    """Используем готовые исходы. Восстановление по годам допустимо только на полной истории."""
    if 'movement_type' in df:
        return df
    if 'mobility_status' in df:
        labels = df['mobility_status'].map({0: 'остался', 1: MOVED, 2: LEFT})
        return df.assign(movement_type=labels)

    following = df[['id', 'school_num']].assign(year=df['year'] - 1)
    schools = following.set_index(['id', 'year'])['school_num']
    next_school = df[['id', 'year']].join(schools, on=['id', 'year'])['school_num']
    labels = np.select([next_school.isna(), next_school != df['school_num']],
                       [LEFT, MOVED], default='остался')
    last_year = df['year'] == df['year'].max()
    return df.assign(movement_type=pd.Series(labels, index=df.index).mask(last_year))


def pct(values) -> float:
    return values.mean() * 100


def staff_kpis(part: pd.DataFrame) -> dict:
    """Показатели кадрового состава среза (один год)."""
    if part.empty:
        return {}
    return {
        'teachers': len(part),
        'age_mean': part['age'].mean(),
        'age_median': part['age'].median(),
        'exp_ped_median': part['experience_age_pedagogic_clean'].median(),
        'exp_all_median': part['experience_age_all_clean'].median(),
        'cat_high': pct(part['category_qual_cat'] == 'высшая'),
        'cat_first': pct(part['category_qual_cat'] == 'первая'),
        'degree': pct(part['academic_degree_cat'] != 'не_найдено'),
        'class_manager': pct(part['class_manager'] == 1),
        'pk_recent': pct(part['pk_recent'] == 1),
        'men': pct(part['sex'] == 1),
        'per_school': len(part) / part['school_num'].nunique(),
    }


def mobility_kpis(part: pd.DataFrame) -> dict:
    known = part['movement_type'].dropna()
    if known.empty:
        return {}
    moved, left = known == MOVED, known == LEFT
    return {
        'moved': pct(moved), 'left': pct(left), 'stayed': pct(~(moved | left)),
        'moved_n': int(moved.sum()), 'left_n': int(left.sum()),
    }


def mobility_counts(part: pd.DataFrame, by) -> pd.DataFrame:
    """Численность и два вида оттока. В знаменателе только известные исходы."""
    known = part.dropna(subset=['movement_type'])
    status = known['movement_type']
    return known.assign(moved=status == MOVED, left=status == LEFT).groupby(by).agg(
        n=('id', 'size'), moved=('moved', 'sum'), left=('left', 'sum'))


def mobility_shares(counts: pd.DataFrame) -> pd.DataFrame:
    return counts[['moved', 'left']].div(counts['n'], axis=0) * 100


def probabilities(part: pd.DataFrame) -> pd.Series:
    """Неверные и отсутствующие вероятности не участвуют в расчёте риска."""
    if 'prob_leave' not in part:
        return pd.Series(index=part.index, dtype=float)
    p = pd.to_numeric(part['prob_leave'], errors='coerce')
    return p.where(p.between(0, 1))


def add_risk(df: pd.DataFrame) -> pd.DataFrame:
    levels = pd.cut(probabilities(df), [-np.inf, RISK_MID, RISK_HIGH, np.inf],
                    labels=list(reversed(RISK_ORDER)), right=False)
    return df.assign(risk_level=levels.astype('string'))


def risk_kpis(part: pd.DataFrame) -> dict:
    p = probabilities(part).dropna()
    if p.empty:
        return {}
    high = p >= RISK_HIGH
    return {'risk_high': pct(high), 'risk_high_n': int(high.sum()),
            'prob_leave': pct(p), 'prob_remain': pct(1 - p),
            'predicted_n': len(p), 'total_n': len(part)}


def subject_risk(part: pd.DataFrame) -> pd.DataFrame:
    """Единый рейтинг для графика и таблицы. Округление выполняется при выводе."""
    part = part[part['speciality'] != 'не указано']
    groups = probabilities(part).groupby(part['speciality']).agg(n='count', leave='mean')
    return groups[groups['n'] >= MIN_GROUP].sort_values('leave', ascending=False)


def schools_above_city(df: pd.DataFrame, year: int, district: str | None) -> tuple[int, int]:
    """Сколько школ (от MIN_GROUP педагогов) с оттоком выше среднего по Москве: (выше, всего)."""
    part = df[(df['year'] == year) & df['movement_type'].notna()]
    outflow = part['movement_type'].isin(MOVE_ORDER)
    city = outflow.mean()
    if district:
        outflow = outflow[part['district'] == district]
    schools = outflow.groupby(part['school_num']).agg(['mean', 'size'])
    eligible = schools[schools['size'] >= MIN_GROUP]
    return int((eligible['mean'] > city).sum()), len(eligible)


def district_tiles(df: pd.DataFrame, year: int) -> tuple[pd.DataFrame, float, str]:
    """Доля высокого риска по округам. Если прогноза нет, показываем последний известный отток."""
    part = df[df['year'] == year]
    p = probabilities(part)
    if p.notna().any():
        flag = p.dropna() >= RISK_HIGH
        name = 'Высокий риск ухода из системы по округам'
    else:
        actual_year = mobility_year(df, year)
        part = df[(df['year'] == actual_year) & df['movement_type'].notna()]
        flag = part['movement_type'].isin(MOVE_ORDER)
        name = f'Фактический отток по округам за {actual_year}'
    city = pct(flag)
    tiles = (flag.groupby(part['district']).mean() * 100).reset_index(name='value')
    tiles['delta'] = tiles['value'] - city
    return tiles, city, name


def tile_level(delta: float) -> int:
    """0 - ниже на 1,5+ п.п., 1 - немного ниже, 2 - выше среднего, 3 - выше на 2,5+ п.п."""
    if delta <= -1.5:
        return 0
    if delta < 0:
        return 1
    return 3 if delta >= 2.5 else 2


def _staff_groups(part: pd.DataFrame, by, **extra) -> pd.DataFrame:
    """Общие показатели школ и направлений после фильтров."""
    groups = part.assign(high=part['category_qual_cat'] == 'высшая').groupby(by).agg(
        teachers=('id', 'size'), age_mean=('age', 'mean'),
        exp_ped_median=('experience_age_pedagogic_clean', 'median'),
        cat_high_pct=('high', 'mean'), pk_recent_pct=('pk_recent', 'mean'), **extra)
    groups[['cat_high_pct', 'pk_recent_pct']] *= 100
    return groups[groups['teachers'] >= MIN_GROUP]


def school_summary(part: pd.DataFrame, mob_part: pd.DataFrame,
                   year: int, mob_year: int) -> pd.DataFrame:
    """CSV: годы и знаменатели указаны явно, доли малых групп не публикуются."""
    columns = ['school_num', 'district', 'snapshot_year', 'mobility_year',
               'teachers', 'experience_known_n', 'mobility_teachers', 'age_mean',
               'exp_ped_median', 'cat_high_pct', 'pk_recent_pct',
               'students_per_teacher', 'staff_complete', 'moved_pct', 'left_pct']
    by = ['school_num', 'district']
    schools = _staff_groups(
        part, by,
        experience_known_n=('experience_age_pedagogic_clean', 'count'),
        students_per_teacher=('students_per_teacher', 'first'),
        staff_complete=('school_staff_complete', 'first'))
    history = mobility_counts(mob_part, by).reindex(schools.index, fill_value=0)
    schools['mobility_teachers'] = history['n']
    schools[['moved_pct', 'left_pct']] = mobility_shares(history[history['n'] >= MIN_GROUP])
    schools['snapshot_year'] = year
    schools['mobility_year'] = mob_year
    return schools.round(1).reset_index()[columns]


SUBJECT_TABLE_COLS = ['Предмет', 'Педагогов', 'Ср. возраст', 'Стаж, медиана',
                      'Высшая кат., %', 'ПК 3 года, %', 'Перешли / ушли']


def subject_table(part: pd.DataFrame, mob_part: pd.DataFrame) -> pd.DataFrame:
    """Состав за выбранный год и число переходов и уходов за год с известным исходом."""
    part = part[part['speciality'] != 'не указано']
    groups = _staff_groups(part, 'speciality').sort_values('teachers', ascending=False)
    history = mobility_counts(mob_part, 'speciality')
    outcomes = history['moved'].astype(str) + ' / ' + history['left'].astype(str)
    groups['age_mean'] = groups['age_mean'].round(1)
    groups['exp_ped_median'] = groups['exp_ped_median'].round().astype('Int64')
    for column in ('cat_high_pct', 'pk_recent_pct'):
        groups[column] = groups[column].round().astype(int)
    groups['outcomes'] = outcomes.reindex(groups.index, fill_value='Нет данных')
    groups.index = groups.index.map(subject_label)
    table = groups.reset_index()
    table.columns = SUBJECT_TABLE_COLS
    return table
