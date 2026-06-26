import pandas as pd
import json
from collections import defaultdict
from tqdm import tqdm
import datetime

INPUT_CSV = "data/final_operational_data.csv"
OUTPUT_JSON = "data/health_simulation.json"

def run_simulation():
    print("Running Health Simulation...")
    df = pd.read_csv(INPUT_CSV)

    # 1. Safely handle dates and nulls
    # Use flexible parsing to catch all formats, coerce errors to NaT
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date', 'car_id']).copy()

    # 2. Strict Date Validation (Remove corrupted future/past dates)
    current_year = datetime.datetime.now().year
    valid_date_mask = (df['date'].dt.year >= 2000) & (df['date'].dt.year <= current_year)
    
    invalid_dates_count = len(df) - valid_date_mask.sum()
    df = df[valid_date_mask].sort_values('date')

    # 3. Print Diagnostic Information
    print("\n--- Diagnostic Info ---")
    print(f"Invalid/Corrupted dates removed: {invalid_dates_count}")
    if not df.empty:
        print(f"Minimum valid date: {df['date'].min().strftime('%Y-%m-%d')}")
        print(f"Maximum valid date: {df['date'].max().strftime('%Y-%m-%d')}")
    print(f"Final dataset size: {len(df)} logs")
    print("-----------------------\n")

    if df.empty:
        print("No valid logs left to simulate!")
        return

    # Ensure strings for categorical fields to prevent iteration crashes
    df['inspection_outcome'] = df['inspection_outcome'].fillna('Unknown')
    df['severity'] = df['severity'].fillna('Low')
    df['action_type'] = df['action_type'].fillna('None')

    # Strict Filtering: Only actual faults affect the simulation
    valid_logs = df[df['inspection_outcome'] == 'Fault_Found']

    # Pre-index logs by date and car for O(1) lookups
    logs_by_date = defaultdict(lambda: defaultdict(list))
    for _, row in valid_logs.iterrows():
        date_str = row['date'].strftime('%Y-%m-%d')
        car_str = str(row['car_id'])
        logs_by_date[date_str][car_str].append({
            'severity': row['severity'],
            'action_type': row['action_type']
        })

    all_cars = [str(c) for c in df['car_id'].unique()]
    current_health = {car: 100.0 for car in all_cars}
    history = {car:[] for car in all_cars}

    # --- REDESIGNED SIMULATION CONFIGURATION ---
    DECAY_RATE = 0.02  
    PENALTIES = {'Low': 2, 'Medium': 4, 'High': 7, 'Critical': 12, 'Unknown': 2}
    RECOVERY_ACTIONS = {'Replace': 15, 'Repair': 10, 'Reset': 5, 'Clean': 3}

    start_date = df['date'].min()
    end_date = df['date'].max()
    date_range = pd.date_range(start_date, end_date)

    print(f"Simulating {len(date_range)} days for {len(all_cars)} cars...")

    # Run the Time-Series Simulation
    for single_date in tqdm(date_range):
        date_str = single_date.strftime('%Y-%m-%d')
        day_events = logs_by_date.get(date_str, {})

        for car in all_cars:
            # A. Apply natural daily decay
            current_health[car] -= DECAY_RATE

            # B. Process specific fault events for this car today
            if car in day_events:
                for event in day_events[car]:
                    # Apply penalty
                    sev = event['severity']
                    current_health[car] -= PENALTIES.get(sev, 2)

                    # Apply recovery if action is taken
                    action = str(event['action_type']).title()
                    for rec_act, bump in RECOVERY_ACTIONS.items():
                        if rec_act in action:  # Substring match
                            current_health[car] += bump
                            break 

            # C. Prevent permanent death (Slow natural recovery)
            if current_health[car] < 20.0:
                current_health[car] += 0.5

            # D. Enforce strict bounds [0, 100]
            current_health[car] = max(0.0, min(100.0, current_health[car]))

            # E. Record state
            history[car].append({
                "date": date_str,
                "health": round(current_health[car], 2)
            })

    # Save Output
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(history, f)

    print(f"Simulation saved to {OUTPUT_JSON} successfully.")

if __name__ == "__main__":
    run_simulation()