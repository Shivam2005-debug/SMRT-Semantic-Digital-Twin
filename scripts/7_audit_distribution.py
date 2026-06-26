import pandas as pd
import json

CSV_FILE = "data/final_operational_data.csv"

def audit():
    print("Loading operational data...")
    df = pd.read_csv(CSV_FILE)
    
    print("\n" + "="*40)
    print("1. INSPECTION OUTCOMES")
    print("="*40)
    print(df['inspection_outcome'].value_counts(normalize=True).mul(100).round(2).astype(str) + '%')
    print(f"Raw Counts:\n{df['inspection_outcome'].value_counts()}")

    categories = []
    strategies = []
    
    for _, row in df.iterrows():
        try:
            fault_data = json.loads(row['fault_data_json'])
            for fd in fault_data:
                categories.append(fd.get('category'))
                strategies.append(fd.get('pairing_strategy'))
        except:
            continue

    print("\n" + "="*40)
    print("2. FAULT CATEGORY DISTRIBUTION")
    print("="*40)
    cat_series = pd.Series(categories)
    print(cat_series.value_counts(normalize=True).mul(100).round(2).astype(str) + '%')
    
    print("\n" + "="*40)
    print("3. PAIRING STRATEGY USAGE")
    print("="*40)
    strat_series = pd.Series(strategies)
    print(strat_series.value_counts(normalize=True).mul(100).round(2).astype(str) + '%')
    
    print("\n" + "="*40)
    print("4. SEVERITY DISTRIBUTION (Post-Governance)")
    print("="*40)
    print(df['severity'].value_counts(normalize=True).mul(100).round(2).astype(str) + '%')

if __name__ == "__main__":
    audit()