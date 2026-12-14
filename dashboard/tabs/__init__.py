"""Данные одной вкладки с учётом выбора пользователя."""
from dataclasses import dataclass, replace
from functools import cached_property

import pandas as pd

import metrics as mt


@dataclass(frozen=True)
class Selection:
    """Все годы после дополнительных фильтров. Срезы сохраняются только на время запроса."""
    df: pd.DataFrame
    year: int
    district: str | None = None
    school: int | None = None
    role: str = 'city'
    actual_year: int | None = None
    before: pd.DataFrame | None = None
    statuses: tuple = ()
    levels: tuple = ()
    search: tuple = ()

    @cached_property
    def reference(self) -> 'Selection':
        """Знаменатели до отбора по исходу или уровню риска, с прочими условиями."""
        if self.before is None:
            return self
        return replace(self, df=self.before, before=None, statuses=(), levels=())

    @cached_property
    def scope(self) -> pd.DataFrame:
        """В сравнении учителя своя школа остаётся рядом со школами выбранных округов."""
        if self.role != 'teacher':
            return self.unit
        if not self.search:
            return self.city
        return self.city[self.city['district'].isin(self.search) |
                         self.city['school_num'].eq(self.school)]

    @cached_property
    def city(self) -> pd.DataFrame:
        return self.df[self.df['year'] == self.year]

    @cached_property
    def unit(self) -> pd.DataFrame:
        if self.school is not None:
            return self.city[self.city['school_num'] == self.school]
        if self.district:
            return self.city[self.city['district'] == self.district]
        return self.city

    @cached_property
    def mobility(self) -> 'Selection':
        year = self.actual_year or mt.mobility_year(self.df, self.year)
        return self if year == self.year else replace(self, year=year)

    @cached_property
    def city_staff(self) -> dict:
        return mt.staff_kpis(self.city)

    @cached_property
    def unit_staff(self) -> dict:
        return mt.staff_kpis(self.unit) if self.comparison_label else self.city_staff

    @cached_property
    def subject_risk(self) -> pd.DataFrame:
        return mt.subject_risk(self.unit)

    @property
    def comparison_district(self) -> str | None:
        if self.school is not None and not self.unit.empty:
            return self.unit['district'].iloc[0]
        return self.district

    @property
    def comparison_label(self) -> str | None:
        return 'Школа' if self.school is not None else self.district

    @cached_property
    def district_rows(self) -> pd.DataFrame:
        if self.school is None:
            return self.unit
        return self.city[self.city['district'] == self.comparison_district]

    @property
    def unit_name(self) -> str:
        if self.school is not None:
            return f'Школа № {self.school}'
        return self.district or 'Москва'
