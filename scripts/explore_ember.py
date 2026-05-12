import pandas as pd
from config import RAW_DIR

df = pd.read_csv(str(RAW_DIR / "ember_europe_monthly_generation.csv"))
countries = ['Spain', 'Portugal', 'Italy']
df_sel = df[df['Area'].isin(countries)]

print('Variables:')
print(sorted(df_sel['Variable'].unique()))
print()
print('Categories:')
print(df_sel['Category'].unique())
print()
print('Subcategories:')
print(df_sel['Subcategory'].unique())
print()
print('Date range:', df_sel['Date'].min(), 'to', df_sel['Date'].max())
print()
# Show solar and wind rows
solar = df_sel[df_sel['Variable'].str.contains('Solar|Wind', case=False, na=False)]
print('Solar/Wind sample:')
print(solar[['Area','Date','Variable','Unit','Value']].head(10))
