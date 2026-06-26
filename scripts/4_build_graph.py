import os
import pandas as pd
import json
from neo4j import GraphDatabase
from tqdm import tqdm
from dotenv import load_dotenv

# --- LOAD ENVIRONMENT VARIABLES ---
load_dotenv()

URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
AUTH = (os.environ.get("NEO4J_USERNAME", "neo4j"), os.environ.get("NEO4J_PASSWORD", "password"))
CSV_FILE = "data/final_operational_data.csv"


class GraphBuilder:
    def __init__(self):
        self.driver = GraphDatabase.driver(URI, auth=AUTH)

    def close(self):
        self.driver.close()

    def run(self, query, params=None):
        with self.driver.session() as session:
            session.run(query, params)

    def build(self):
        print("Clearing DB...")
        self.run("MATCH (n) DETACH DELETE n")
        
        print("Creating Constraints...")
        self.run("CREATE CONSTRAINT IF NOT EXISTS FOR (c:Car) REQUIRE c.id IS UNIQUE")
        self.run("CREATE CONSTRAINT IF NOT EXISTS FOR (cp:Component) REQUIRE cp.name IS UNIQUE")
        self.run("CREATE CONSTRAINT IF NOT EXISTS FOR (fs:FaultSubtype) REQUIRE fs.name IS UNIQUE")
        self.run("CREATE CONSTRAINT IF NOT EXISTS FOR (fc:FaultCategory) REQUIRE fc.name IS UNIQUE")
        
        print(f"Loading {CSV_FILE}...")
        df = pd.read_csv(CSV_FILE).fillna("")
        
        query = """
        MERGE (c:Car {id: $car_id})
        SET c.generation = $gen
        
        CREATE (l:Log {
            date: date($date),
            severity: $severity,
            action_type: $action,
            outcome: $outcome,
            text: $text
        })
        MERGE (c)-[:HAS_LOG]->(l)
        
        FOREACH (comp_name IN $components |
            MERGE (cp:Component {name: comp_name})
            MERGE (l)-[:AFFECTS]->(cp)
        )
        
        FOREACH (fd IN $fault_data |
            MERGE (cat:FaultCategory {name: fd.category})
            MERGE (sub:FaultSubtype {name: fd.subtype})
            MERGE (sub)-[:IS_A]->(cat)
            MERGE (l)-[:REPORTED_ISSUE]->(sub)
            
            // Conditional mapping: Only create Component and Edge if component is NOT NULL
            FOREACH (c_name IN CASE WHEN fd.component IS NOT NULL THEN [fd.component] ELSE [] END |
                MERGE (cp:Component {name: c_name})
                MERGE (cp)-[r:HAS_FAULT]->(sub)
                SET r.pairing_strategy = fd.pairing_strategy
            )
        )
        """
        
        with self.driver.session() as session:
            for _, row in tqdm(df.iterrows(), total=len(df)):
                comps = [x.strip() for x in str(row['extracted_components']).split(';') if x.strip()]
                try: fault_data = json.loads(row['fault_data_json'])
                except: fault_data = []
                
                try: date_val = str(row['date'])
                except: date_val = "2023-01-01"

                session.run(query, 
                            car_id=str(row['car_id']), gen=str(row['fleet_gen']), date=date_val,
                            severity=str(row['severity']), action=str(row['action_type']),
                            outcome=str(row['inspection_outcome']), text=str(row['complaint'])[:500],
                            components=comps, fault_data=fault_data)
        print("Graph Build Complete.")

if __name__ == "__main__":
    gb = GraphBuilder()
    gb.build()
    gb.close()