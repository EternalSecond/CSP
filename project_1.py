import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from seaborn import boxplot

df = pd.read_csv('covid_data.csv')

print(df.head(5))
print(df.info())
print(df.columns)

df_clean = df.isnull().sum()
df_clean = df_clean[df_clean > 0].sort_values(ascending=False)
print(('Нульові значення'), df_clean)
print(('Дублікати'), df.duplicated().sum())

cols = ['total_cases', 'new_cases', 'total_deaths', 'new_deaths']
print(('Статистика по колонках'), df[cols].describe())
print(('Медіана по колонках'), df[cols].median())

plt.figure(figsize=(10, 6))

df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d')
ua = df[df['location'] == 'Ukraine'].sort_values('date')

plt.subplot(1, 2, 1)
plt.plot(ua['date'], ua['total_cases'], label='Total Cases')
plt.title('Total COVID-19 Cases — Ukraine')
plt.xlabel('Date')
plt.ylabel('Total Cases')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(ua['date'], ua['total_deaths'], color='orange', label='Total Deaths')
plt.title('Total COVID-19 Deaths — Ukraine')
plt.xlabel('Date')
plt.ylabel('Total Deaths')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

regions = ['Ukraine', 'United States', 'India', 'Brazil', 'Russia', 'United Kingdom', 'France', 'Germany', 'Italy', 'Spain']
plt.figure(figsize=(12, 8))
for region in regions:
    region_data = df[df['location'] == region].sort_values('date')
    plt.bar(region_data['date'], region_data['total_cases'], label=region)
plt.title('Total COVID-19 Cases by Region')
plt.xlabel('Date')
plt.ylabel('Total Cases')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 8))
sns.boxplot(x='continent', y='total_deaths_per_million', data=df)
plt.title('Total COVID-19 Deaths per Region')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

target_countries = ['United States', 'Ukraine', 'Germany']
df_trends = df[df['location'].isin(target_countries)]

print("Дати з найвищими та найнижчими значеннями:")
for country in target_countries:
    c_data = df_trends[df_trends['location'] == country]
    if not c_data.empty:
        max_c = c_data.loc[c_data['new_cases'].idxmax(), 'date'].date()
        min_c = c_data.loc[c_data['new_cases'].idxmin(), 'date'].date()
        max_d = c_data.loc[c_data['new_deaths'].idxmax(), 'date'].date()
        min_d = c_data.loc[c_data['new_deaths'].idxmin(), 'date'].date()
        print(
            f"\n{country}:\n  new_cases:  макс -> {max_c}, мін -> {min_c}\n  new_deaths: макс -> {max_d}, мін -> {min_d}")


