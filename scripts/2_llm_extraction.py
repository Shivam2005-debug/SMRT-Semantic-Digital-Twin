import pandas as pd
import requests
import json
import os
import time
from tqdm import tqdm

# --- CONFIG ---
INPUT_CSV = "data/smrt_cleaned.csv"
OUTPUT_JSON = "data/llm_extracted_data.json"
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3" 
BATCH_SAVE_INTERVAL = 50  # Save every 50 rows to prevent data loss

def get_system_prompt():
    return """
    You are an expert SMRT Maintenance Engineer and Data Stylist.
Your task is to extract structured technical data from unstructured maintenance logs.

INPUT: A raw text log containing a Fault Description and an Action Taken.
OUTPUT: A valid JSON object.

### EXTRACTION RULES:
1. "Components": Extract ONLY physical hardware parts (e.g., "Air Dryer", "Gangway Latch", "BCU"). 
   - Normalize abbreviations (e.g., "A/C" -> "Air Conditioner").
   - IGNORE actors (e.g., "TC", "Staff", "Manager").
   - IGNORE locations (e.g., "Depot", "Turnback").
   
2. "Faults": Extract the specific technical defect (e.g., "Water Leak", "Communication Error", "Loose").
   - IGNORE maintenance actions (e.g., "Checked", "Found", "Monitor").
   - If the log says "No abnormality found", set Faults to [].

3. "Severity": Assess risk based on the log content.
   - "Critical": Fire, Smoke, Explosion, Brake Failure, Service Disruption.
   - "High": Heavy Leak, Door Unable to Close, Power Trip, System Failure.
   - "Medium": Minor Leak, Light Not Working, Component Worn.
   - "Low": Routine Check, No Fault Found, Cleaning.

4. "Action_Type": Classify the action taken into ONE of: ["Replaced", "Repaired", "Reset", "Cleaned", "Inspected", "None"].

### JSON SCHEMA:
{
  "components": ["Component1", "Component2"],
  "faults": ["Fault1", "Fault2"],
  "severity": "Critical" | "High" | "Medium" | "Low",
  "action_type": "String"
}

### EXAMPLES:
Input: "TC reported smoke from undercarriage. Fire brigade activated."
Output: {"components": ["Undercarriage"], "faults": ["Smoke"], "severity": "Critical", "action_type": "None"}

Input: "Saloon light flickering. Replaced fluorescent tube."
Output: {"components": ["Saloon Light", "Fluorescent Tube"], "faults": ["Flickering"], "severity": "Medium", "action_type": "Replaced"}

Response must be JSON ONLY. No markdown formatting.
    """

def query_ollama(text):
    prompt = f"{get_system_prompt()}\n\nLOG: \"{text}\"\nOUTPUT JSON:"
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1} # Low temp for consistency
    }
    
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=30)
        if response.status_code == 200:
            return json.loads(response.json()['response'])
    except Exception as e:
        print(f" Err: {e}")
        return None
    return None

def main():
    print(f"Loading {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    
    # Check for existing progress
    extracted_data = []
    if os.path.exists(OUTPUT_JSON):
        print("Found existing extraction file. Resuming...")
        with open(OUTPUT_JSON, 'r') as f:
            try:
                extracted_data = json.load(f)
                print(f"Resuming from row {len(extracted_data)}")
            except json.JSONDecodeError:
                print("Existing file corrupted. Starting fresh.")
    
    start_index = len(extracted_data)
    
    print(f"Starting LLM Extraction on {len(df) - start_index} remaining rows...")
    
    try:
        for index, row in tqdm(df.iloc[start_index:].iterrows(), total=(len(df)-start_index)):
            text = f"{row['complaint']} {row['action']}"
            result = query_ollama(text)
            
            # Default fallback if LLM fails
            entry = {
                "car_id": row['car_id'],
                "date": row['date'],
                "raw_text": text,
                "components": [],
                "faults": [],
                "severity": "Low",
                "action_type": "None"
            }
            
            if result:
                entry.update(result)
            
            extracted_data.append(entry)
            
            # Checkpointing
            if index % BATCH_SAVE_INTERVAL == 0:
                with open(OUTPUT_JSON, 'w') as f:
                    json.dump(extracted_data, f, indent=2)
                    
    except KeyboardInterrupt:
        print("\nStopping early. Saving progress...")
    finally:
        with open(OUTPUT_JSON, 'w') as f:
            json.dump(extracted_data, f, indent=2)
        print(f"Saved {len(extracted_data)} rows to {OUTPUT_JSON}")

if __name__ == "__main__":
    main()