import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('covid_data.csv')

for column in ['iso_code', 'location', 'continent']:
    df[column] = df[column].str.strip().replace('', pd.NA)
df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d', errors='coerce')

df = df.dropna(subset=['iso_code', 'location', 'date']).drop_duplicates().sort_values(['iso_code', 'date'])
df.to_csv('covid_clean.csv', index=False)

columns = [
    'new_cases_smoothed_per_million',
    'new_deaths_smoothed_per_million',
    'total_cases_per_million',
    'total_deaths_per_million',
    'people_fully_vaccinated_per_hundred',
    'population_density',
    'median_age',
    'aged_65_older',
    'life_expectancy',
    'gdp_per_capita',
    'extreme_poverty',
    'hospital_beds_per_thousand',
]

corr_matrix = df.loc[df['continent'].notna(), columns].corr()
plt.figure(figsize=(12, 10))
plt.imshow(corr_matrix, cmap='coolwarm', interpolation='nearest', vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(columns)), columns, rotation=45, ha='right')
plt.yticks(range(len(columns)), columns)
plt.title('Кореляційна матриця')
plt.tight_layout()
countries = ['Ukraine', 'United States', 'Brazil', 'India', 'South Africa']

for country in countries:
    country_data = df[df['location'] == country].sort_values('date')
    fig, (ax_cases, ax_deaths) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    fig.suptitle(f'COVID-19 Trends in {country}')

    ax_cases.plot(country_data['date'], country_data['new_cases_smoothed'])
    ax_cases.set_ylabel('New cases')

    ax_deaths.plot(country_data['date'], country_data['new_deaths_smoothed'], color='orange')
    ax_deaths.set_ylabel('New deaths')
    ax_deaths.set_xlabel('Date')

    fig.tight_layout()
plt.show()


