import pandas as pd
import spacy
from spacy.tokens import DocBin
from spacy.util import filter_spans
from tqdm import tqdm
import re

# CONFIGURATION
INPUT_CSV = "data/silver_labels.csv" # Rename your cleaned CSV to this
TRAIN_OUTPUT = "data/train.spacy"
DEV_OUTPUT = "data/dev.spacy"
SPLIT_RATIO = 0.8

def generate_spacy_data():
    print(f"Loading data from {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV)
    
    # Ensure columns exist and fill NAs
    df['extracted_components'] = df['extracted_components'].fillna('')
    df['extracted_faults'] = df['extracted_faults'].fillna('')
    df['complaint'] = df['complaint'].fillna('')

    nlp = spacy.blank("en")
    doc_bin = DocBin()
    
    valid_docs = 0
    errors = 0

    print("Aligning Silver Labels to Raw Text...")
    
    # Iterate through every log entry
    for _, row in tqdm(df.iterrows(), total=len(df)):
        text = str(row['complaint']).strip()
        if not text:
            continue

        doc = nlp.make_doc(text)
        ents = []

        # Helper to find matches
        def find_matches(label_str, label_type):
            if not label_str: return
            terms = [t.strip() for t in label_str.split(';') if t.strip()]
            
            for term in terms:
                # Escape regex characters to treat string literally
                # We use regex to find the term ignoring case
                pattern = re.compile(re.escape(term), re.IGNORECASE)
                for match in pattern.finditer(text):
                    start, end = match.span()
                    span = doc.char_span(start, end, label=label_type, alignment_mode="contract")
                    if span:
                        ents.append(span)

        # 1. Align Components
        find_matches(str(row['extracted_components']), "COMPONENT")
        
        # 2. Align Faults
        find_matches(str(row['extracted_faults']), "FAULT")

        # 3. Handle Overlaps (spaCy requirement)
        try:
            filtered_ents = filter_spans(ents)
            doc.ents = filtered_ents
            doc_bin.add(doc)
            valid_docs += 1
        except Exception as e:
            errors += 1

    print(f"Processed {valid_docs} docs. Skipped {errors} due to alignment errors.")

    # Save to disk
    docs = list(doc_bin.get_docs(nlp.vocab))
    train_size = int(len(docs) * SPLIT_RATIO)
    
    train_db = DocBin(docs=docs[:train_size])
    train_db.to_disk(TRAIN_OUTPUT)
    
    dev_db = DocBin(docs=docs[train_size:])
    dev_db.to_disk(DEV_OUTPUT)
    
    print(f"Saved {len(docs[:train_size])} training examples to {TRAIN_OUTPUT}")
    print(f"Saved {len(docs[train_size:])} validation examples to {DEV_OUTPUT}")

if __name__ == "__main__":
    generate_spacy_data()