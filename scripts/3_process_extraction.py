import pandas as pd
import json
import re

INPUT_JSON = "data/llm_extracted_data.json"
OUTPUT_CSV = "data/final_operational_data.csv"

ACRONYMS = {"BCU", "ACU", "TIMS", "WFL", "DT", "PM", "TC", "CE", "SM", "DMI", "ATC", "PCB", "FCP", "SDR", "MPV"}
COMP_MAP = {
    r"\bassy\b": "assembly", r"\ba/c\b": "air conditioner", r"\bacu\b": "air conditioning unit",
    r"\bbcu\b": "brake control unit", r"\bwfl\b": "wheel flat", r"\btims\b": "train information management system"
}



# ORDER MATTERS: Evaluated top-to-bottom. Specific physical flaws first, then subsystems, then generic fallbacks.
FAULT_CATEGORIES = {
    r"fire|smoke|burn|spark|melt|overheat": "Thermal/Fire",
    r"leak|seep|water|condensation|drip|ponding": "Leak/Fluid Issue",
    r"pressure|pneumatic|purge|compressor|discharge|bar\b|psi\b": "Pressure/Pneumatic Anomaly",
    r"broken|crack|snap|shatter|shear|damage|bent|dent|burst": "Structural Damage",
    r"worn|wear|tear|spalling|flat|pitting|rust|corrod|delaminat|scratch": "Wear/Degradation",
    r"stuck|jam|bind|wobble|rub|tight|loose|obstruct|drag|stiff|friction|sluggish": "Mechanical Binding",
    r"misalign|tilt|gap|adjust|uneven|clearance|differential|shift": "Alignment/Calibration",
    r"trip|power|short|fuse|voltage|current|resist|breaker|contactor|wire|cable|circuit": "Electrical/Power",
    r"sensor|detector|probe|tacho|indicator|false|trigger|switch": "Sensor/Instrument Fault",
    r"comm\b|signal|timeout|lost|tims|vobc|atc|network|software|logic|display|code": "Communication/System Error",
    r"noise|sound|screech|rattle|knock|squeak": "Acoustic Anomaly",
    r"flicker|blown|light\b|dim\b|illum|dark": "Lighting Issue",
    r"choke|block|clog|dirty|dust|stain": "Blockage/Contamination",
    r"slip|slide|jerk|traction|brake": "Traction/Braking Anomaly",
    r"open|close|isolate|latch|proven": "Door/Hatch Operation",
    # STRICT FALLBACK: Only applies if no physical/subsystem match, but explicit failure words exist.
    r"unable|fail|fault|error|not working|abnormal|defect|issue|reject|stop|shut|down|drop|warm|cold|cycling": "Functional Failure"
}


FALSE_FAULTS = ["no fault", "no abnormal", "ok", "normal", "unable to duplicate", "nil", "none", "clear", "false alarm", "satis"]

def smart_title(text):
    if not text: return ""
    return " ".join([w.upper() if w.upper() in ACRONYMS else w.capitalize() for w in str(text).split()])

def normalize_components(comp_list):
    cleaned = []
    for c in comp_list:
        c_clean = str(c).lower().strip()
        if c_clean in ["tc", "staff", "sm", "ce", "pm", "train", "car"]: continue
        for pattern, replacement in COMP_MAP.items():
            c_clean = re.sub(pattern, replacement, c_clean)
        if c_clean.endswith('s') and not c_clean.endswith('ss') and not c_clean.endswith('is'):
            c_clean = c_clean[:-1]
        if len(c_clean) > 2:
            cleaned.append(smart_title(c_clean))
    seen = set()
    return [x for x in cleaned if not (x in seen or seen.add(x))]

def process_faults_and_pair(raw_faults, clean_comps, text_context):
    unique_faults = []
    seen_f = set()
    text_lower = str(text_context).lower()
    is_false_alarm = any(false_phrase in text_lower for false_phrase in FALSE_FAULTS)
    
    for f in raw_faults:
        f_lower = str(f).lower().strip()
        if len(f_lower) < 3 or any(false_phrase in f_lower for false_phrase in FALSE_FAULTS): 
            continue
        mapped_category = "Unknown_Defect"
        for pattern, cat in FAULT_CATEGORIES.items():
            if re.search(pattern, f_lower):
                mapped_category = cat
                break
        f_title = smart_title(f_lower)
        if f_title not in seen_f:
            seen_f.add(f_title)
            unique_faults.append({"subtype": f_title, "category": mapped_category})

    if len(unique_faults) > 0: outcome = "Fault_Found"
    elif is_false_alarm: outcome = "No_Fault_Observed"
    else: outcome = "Extraction_Failed"

    paired_data = []
    if not clean_comps:
        for uf in unique_faults:
            paired_data.append({"component": None, "subtype": uf["subtype"], "category": uf["category"], "pairing_strategy": "none"})
    elif len(clean_comps) == len(unique_faults) and len(clean_comps) > 0:
        for i in range(len(clean_comps)):
            paired_data.append({"component": clean_comps[i], "subtype": unique_faults[i]["subtype"], "category": unique_faults[i]["category"], "pairing_strategy": "1_to_1"})
    else:
        primary_comp = clean_comps[0]
        for uf in unique_faults:
            paired_data.append({"component": primary_comp, "subtype": uf["subtype"], "category": uf["category"], "pairing_strategy": "primary_fallback"})
            
    return paired_data, outcome

def process():
    print(f"Loading {INPUT_JSON}...")
    with open(INPUT_JSON, 'r') as f: data = json.load(f)
    rows = []
    for entry in data:
        raw_comps = entry.get('components', [])
        if isinstance(raw_comps, str): raw_comps = [raw_comps]
        clean_comps = normalize_components(raw_comps)
        
        raw_faults = entry.get('faults', [])
        if isinstance(raw_faults, str): raw_faults = [raw_faults]
        
        paired_faults, outcome = process_faults_and_pair(raw_faults, clean_comps, entry.get('raw_text', ''))
        
        severity = entry.get('severity', 'Unknown')
        
        # --- EXPANDED SEVERITY GOVERNANCE ---
        if outcome == "No_Fault_Observed": 
            severity = "Low"
        else:
            for pf in paired_faults:
                cat = pf['category']
                if cat in ["Thermal/Fire", "Structural Damage", "Electrical/Power"]:
                    if severity in ["Low", "Medium", "Unknown"]: severity = "High"
                elif cat in ["Mechanical Binding/Clearance", "Leak/Fluid Issue"]:
                    if severity in ["Low", "Unknown"]: severity = "Medium"
                
        if severity not in ["Critical", "High", "Medium", "Low", "Unknown"]: severity = "Unknown"
            
        row = {
            "car_id": entry.get('car_id', ''), "date": entry.get('date', ''), "complaint": entry.get('raw_text', ''),
            "severity": severity, "action_type": smart_title(entry.get('action_type', 'None')), "inspection_outcome": outcome,
            "extracted_components": ";".join(clean_comps), "fault_data_json": json.dumps(paired_faults),
            "fleet_gen": f"Gen-{str(entry.get('car_id', '0000'))[0]}000"
        }
        rows.append(row)
        
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Success. Cleaned and Converted {len(df)} logs to {OUTPUT_CSV}")

if __name__ == "__main__":
    process()