import pandas as pd

ROUTE_EXCEL_BANK=r"/Users/enriqueaguilar/Documents/MBA - KU/4TH SEMESTER/NEW APPLICATIONS/Applications bank.xlsx"
df=pd.read_excel(ROUTE_EXCEL_BANK, header=None)
df.columns = df.iloc[0]
df = df[1:]

print(df)

df.to_csv("1. Application Bank.csv", index=False)