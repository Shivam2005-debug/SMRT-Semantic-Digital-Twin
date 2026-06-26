import pandas as pd
import re
from datetime import datetime

# --- CONFIGURATION ---
INPUT_FILE = "data/train.parquet"  # Ensure this matches your file name
OUTPUT_FILE = "data/smrt_cleaned.csv"

def extract_date(text):
    # Regex for dates: DD/MM/YY or DD/MM/YYYY or DD-MM-YY
    # Matches: 18/11/2020, 15-08-22
    match = re.search(r'(\d{2}[/-]\d{2}[/-]\d{2,4})', text)
    if match:
        return match.group(1)
    return None

def extract_car_id(text, date_str):
    # Strategy: Remove the date from text first to avoid confusing Year (2020) with Car ID (2020)
    text_clean = text
    if date_str:
        text_clean = text.replace(date_str, "")
    
    # Regex: Look for isolated 4-digit numbers (SMRT Car IDs)
    # \b ensures we don't catch 5-digit numbers
    matches = re.findall(r'\b(\d{4})\b', text_clean)
    
    # Filter logic: 
    # - Ignore typical years if they still slip through (199x, 20xx) unless confirmed Car ID
    # - For now, take the first valid 4-digit number found
    for m in matches:
        if 1000 <= int(m) <= 9999:
            return m
    return None

def clean_dataset():
    print(f"Loading {INPUT_FILE}...")
    try:
        df = pd.read_parquet(INPUT_FILE)
    except Exception as e:
        print(f"Error reading parquet: {e}")
        return

    # Check for text column (usually 'text' or similar)
    text_col = [c for c in df.columns if 'text' in c.lower() or 'log' in c.lower()]
    if not text_col:
        print(f"Could not find text column. Columns are: {df.columns}")
        return
    col_name = text_col[0]
    
    print("Processing logs...")
    cleaned_rows = []

    for index, row in df.iterrows():
        raw_text = str(row[col_name])
        
        # 1. The Split (Complaint vs Action)
        if "~~~~~" in raw_text:
            parts = raw_text.split("~~~~~")
            complaint = parts[0].strip()
            action = parts[1].strip() if len(parts) > 1 else ""
        else:
            complaint = raw_text
            action = ""

        # 2. Extract Metadata
        # We search in both complaint and action for date/ID
        full_text = f"{complaint} {action}"
        date_found = extract_date(full_text)
        car_id = extract_car_id(full_text, date_found)

        # 3. Standardize Date
        formatted_date = None
        if date_found:
            try:
                # Try parsing known formats
                for fmt in ("%d/%m/%Y", "%d/%m/%y", "%d-%m-%Y", "%d-%m-%y"):
                    try:
                        dt = datetime.strptime(date_found, fmt)
                        formatted_date = dt.strftime("%Y-%m-%d") # Standard SQL format
                        break
                    except ValueError:
                        continue
            except:
                pass

        # Only keep rows with a Car ID (Crucial for Digital Twin)
        if car_id:
            cleaned_rows.append({
                "raw_text": raw_text,
                "complaint": complaint,
                "action": action,
                "car_id": car_id,
                "date": formatted_date, # Can be null, we will forward-fill later
                "fleet_gen": f"Gen-{car_id[0]}000" # Heuristic: 1xxx -> Gen-1000
            })

    # Create new DF
    clean_df = pd.DataFrame(cleaned_rows)
    
    # Forward Fill Dates (Logs are often sequential)
    clean_df['date'] = clean_df['date'].ffill()
    
    # Drop rows that still have no date after fill
    clean_df = clean_df.dropna(subset=['date'])

    print(f"Success! Extracted {len(clean_df)} valid logs from {len(df)} originals.")
    clean_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    clean_dataset()