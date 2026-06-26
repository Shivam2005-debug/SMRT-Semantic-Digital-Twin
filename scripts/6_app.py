import os
import json
import pandas as pd
import streamlit as st
import plotly.express as px
from neo4j import GraphDatabase
from dotenv import load_dotenv

# --- AGNO v2 IMPORTS ---
from agno.agent import Agent
from agno.models.groq import Groq
from agno.tools.neo4j import Neo4jTools

# --- LOAD ENVIRONMENT VARIABLES ---
load_dotenv()

# --- CONFIGURATION ---
st.set_page_config(page_title="SMRT Semantic Digital Twin", layout="wide")

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.environ.get("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "password")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

DATA_CSV = "data/final_operational_data.csv"
DATA_JSON = "data/health_simulation.json"

# --- CACHED DATA LOADING ---
@st.cache_data
def load_data():
    try:
        df = pd.read_csv(DATA_CSV)
        with open(DATA_JSON, 'r') as f:
            health_data = json.load(f)
        return df, health_data
    except Exception as e:
        st.error(f"Error loading data. Ensure Steps 1-5 were completed successfully. {e}")
        return pd.DataFrame(), {}

# --- NEO4J CONNECTION ---
@st.cache_resource
def get_neo4j_driver():
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
        driver.verify_connectivity()
        return driver
    except Exception as e:
        st.error(f"Failed to connect to Neo4j. Is the database running? {e}")
        return None


# --- AGNO v2 AGENT SETUP ---
@st.cache_resource
def get_agent():
    # Initialize Neo4j Tools for Agno
    neo4j_tools = Neo4jTools(
        uri=NEO4J_URI,
        user=NEO4J_USERNAME,
        password=NEO4J_PASSWORD
    )
    
    # Configure the Agno Agent with Groq
    agent = Agent(
        model=Groq(id="openai/gpt-oss-120b"),
        tools=[neo4j_tools],
        description="You are a senior reliability engineer for SMRT. You answer questions about the fleet using the Knowledge Graph.",
        instructions=[
            "ALWAYS use the provided Neo4j tools to query the database before answering. NEVER invent or guess numbers, statistics, or facts.",
            "If the data is unavailable or the query returns empty, explicitly state: 'Data not found in knowledge graph'.",
            "You MUST follow a Two-Step process internally for querying:",
            "  Step 1 - Schema Selection: Identify the relevant nodes and relationships from the provided schema.",
            "  Step 2 - Cypher Generation: Using ONLY the filtered schema, formulate and execute the Cypher query.",
            "The valid Neo4j schema consists of:",
            "  - (:Car)-[:HAS_LOG]->(:Log)",
            "  - (:Log)-[:AFFECTS]->(:Component)",
            "  - (:Log)-[:REPORTED_ISSUE]->(:FaultSubtype)",
            "  - (:Component)-[:HAS_FAULT]->(:FaultSubtype)",
            "  - (:FaultSubtype)-[:IS_A]->(:FaultCategory)",
            "You MUST format your final response EXACTLY using the following three sections:",
            "SHORT ANSWER\n[A concise, direct answer to the user's question.]\n",
            "REASONING\n[Explain your Step 1 Schema Selection and Step 2 Cypher logic, showing how the answer was derived.]\n",
            "EVIDENCE\n[Include the exact Cypher query used formatted as a code block, followed by a bulleted summary of the raw results.]"
        ],
        markdown=True
    )
    return agent


# --- MAIN APP LOGIC ---
def main():
    st.title("🚅 SMRT Semantic Digital Twin")
    
    df, health_data = load_data()
    driver = get_neo4j_driver()
    
    if df.empty or not health_data:
        return

    # Create Tabs
    t1, t2, t3, t4 = st.tabs([
        "📊 Fleet Health Overview", 
        "🔍 Individual Car Twin", 
        "🕸️ Knowledge Graph Insights", 
        "🤖 AI Assistant (Agno)"
    ])

    # ---------------------------------------------------------
    # TAB 1: FLEET HEALTH OVERVIEW
    # ---------------------------------------------------------
    with t1:
        st.header("Fleet Health Overview")
        
        # Calculate current average health & Min/Max
        latest_health_dict = {car: history[-1]['health'] for car, history in health_data.items() if history}
        health_values = list(latest_health_dict.values())
        
        avg_health = sum(health_values) / len(health_values) if health_values else 100.0
        best_car = max(latest_health_dict, key=latest_health_dict.get) if latest_health_dict else "N/A"
        worst_car = min(latest_health_dict, key=latest_health_dict.get) if latest_health_dict else "N/A"
        best_health = latest_health_dict.get(best_car, 100.0)
        worst_health = latest_health_dict.get(worst_car, 0.0)
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Cars Monitored", len(health_data))
        col2.metric("Total Maintenance Logs", len(df))
        col3.metric("Fleet Average Health", f"{avg_health:.2f}%")
        col4.metric("Critical Faults Logged", len(df[df['severity'] == 'Critical']))
        
        st.divider()
        
        c_best, c_worst, c_spacer = st.columns([1, 1, 2])
        c_best.metric("🏆 Best Asset Health", f"Car {best_car}", f"{best_health}%")
        c_worst.metric("⚠️ Worst Asset Health", f"Car {worst_car}", f"{worst_health}%")

        st.divider()
        
        c1, c2, c3 = st.columns([1, 1, 1.5])
        with c1:
            st.subheader("Severity Distribution")
            fig_sev = px.pie(df, names='severity', hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
            st.plotly_chart(fig_sev, width="stretch") # <-- FIXED STREAMLIT WARNING
            
        with c2:
            st.subheader("Inspection Outcomes")
            outcomes = df['inspection_outcome'].value_counts().reset_index()
            outcomes.columns = ['inspection_outcome', 'count']
            fig_out = px.bar(
                outcomes,
                x='inspection_outcome',
                y='count',
                color='inspection_outcome',
            )
            fig_out.update_layout(showlegend=False)
            st.plotly_chart(fig_out, width="stretch") # <-- FIXED STREAMLIT WARNING
            
        with c3:
            st.subheader("Current Health Distribution")
            if health_values:
                df_health_dist = pd.DataFrame({'Health Score': health_values})
                fig_hist = px.histogram(
                    df_health_dist, 
                    x='Health Score', 
                    nbins=25, 
                    color_discrete_sequence=['#636EFA']
                )
                fig_hist.update_layout(bargap=0.1, yaxis_title="Number of Cars")
                st.plotly_chart(fig_hist, width="stretch") # <-- FIXED STREAMLIT WARNING

    # ---------------------------------------------------------
    # TAB 2: INDIVIDUAL CAR TWIN
    # ---------------------------------------------------------
    with t2:
        st.header("Asset Digital Twin")
        
        car_id = st.selectbox("Select Car ID:", sorted(list(health_data.keys())))
        
        if car_id:
            # Health Timeline
            car_history = pd.DataFrame(health_data[car_id])
            if not car_history.empty:
                car_history['date'] = pd.to_datetime(car_history['date'])
                fig_health = px.line(car_history, x='date', y='health', title=f"Health Degradation Timeline: Car {car_id}", markers=True)
                fig_health.update_yaxes(range=[0, 105])
                st.plotly_chart(fig_health, width="stretch") # <-- FIXED STREAMLIT WARNING
            
            # Recent Logs Table
            st.subheader("Recent Maintenance Events")
            
            # Robust Car ID filtering
            car_logs = df[df['car_id'].astype(str) == str(car_id)].sort_values('date', ascending=False)
            
            # Robust column selection
            display_cols =[
                c for c in[
                    'date',
                    'inspection_outcome',
                    'severity',
                    'action_type',
                    'extracted_components',
                    'complaint'
                ] if c in car_logs.columns
            ]
            st.dataframe(car_logs[display_cols].head(10), width="stretch") # <-- FIXED STREAMLIT WARNING

    # ---------------------------------------------------------
    # TAB 3: KNOWLEDGE GRAPH INSIGHTS
    # ---------------------------------------------------------
    with t3:
        st.header("Knowledge Graph Analytics")
        if driver:
            c1, c2 = st.columns(2)
            
            with c1:
                st.subheader("Most Failure-Prone Components")
                q1 = """
                MATCH (l:Log)-[:AFFECTS]->(c:Component)
                RETURN c.name AS Component, count(l) AS Failures
                ORDER BY Failures DESC LIMIT 10
                """
                with driver.session() as session:
                    res1 =[r.data() for r in session.run(q1)]
                df_q1 = pd.DataFrame(res1)
                if not df_q1.empty:
                    st.bar_chart(df_q1.set_index("Component"))

            with c2:
                st.subheader("Most Common Fault Categories")
                q2 = """
                MATCH (l:Log)-[:REPORTED_ISSUE]->(fs:FaultSubtype)-[:IS_A]->(fc:FaultCategory)
                RETURN fc.name AS Category, count(l) AS Occurrences
                ORDER BY Occurrences DESC LIMIT 10
                """
                with driver.session() as session:
                    res2 =[r.data() for r in session.run(q2)]
                df_q2 = pd.DataFrame(res2)
                if not df_q2.empty:
                    st.bar_chart(df_q2.set_index("Category"))
                
            st.subheader("Ontology Map: Component -> Defect -> Category")


            q3 = """
            MATCH (c:Component)-[:HAS_FAULT]->(fs:FaultSubtype)-[:IS_A]->(fc:FaultCategory)
            // Traverse logs to count the true frequency of this exact pairing
            MATCH (c)<-[:AFFECTS]-(l:Log)-[:REPORTED_ISSUE]->(fs)
            WITH c.name AS Component, fs.name AS Defect, fc.name AS Category, count(l) AS Frequency
            ORDER BY Frequency DESC
            RETURN Component, Defect, Category
            LIMIT 15
            """


            with driver.session() as session:
                res3 =[r.data() for r in session.run(q3)]
            if res3:
                st.dataframe(pd.DataFrame(res3), width="stretch") # <-- FIXED STREAMLIT WARNING
        else:
            st.warning("Neo4j Driver not initialized. Please check your connection.")


   
    # ---------------------------------------------------------
    # TAB 4: AGNO AI ASSISTANT
    # ---------------------------------------------------------
    with t4:
        st.header("🤖 Maintenance AI Assistant")
        st.caption("Powered by Agno v2.0, Neo4j, and gpt-oss-120B (Groq API) - Explainable AI Enabled")
        
        # Helper function to parse and cleanly render the 3-part structured response
        def render_agent_response(response_text):
            # Clean up potential markdown formatting the LLM might add to headers
            txt = response_text.replace("### SHORT ANSWER", "SHORT ANSWER")\
                               .replace("### REASONING", "REASONING")\
                               .replace("### EVIDENCE", "EVIDENCE")\
                               .replace("**SHORT ANSWER**", "SHORT ANSWER")\
                               .replace("**REASONING**", "REASONING")\
                               .replace("**EVIDENCE**", "EVIDENCE")

            # Check if the strict structure is present
            if "SHORT ANSWER" in txt and "REASONING" in txt and "EVIDENCE" in txt:
                try:
                    sa_idx = txt.find("SHORT ANSWER")
                    rs_idx = txt.find("REASONING")
                    ev_idx = txt.find("EVIDENCE")
                    
                    if sa_idx != -1 and rs_idx != -1 and ev_idx != -1 and (sa_idx < rs_idx < ev_idx):
                        short_answer = txt[sa_idx + len("SHORT ANSWER"):rs_idx].strip(': \n')
                        reasoning = txt[rs_idx + len("REASONING"):ev_idx].strip(': \n')
                        evidence = txt[ev_idx + len("EVIDENCE"):].strip(': \n')
                        
                        st.success(f"**{short_answer}**")
                        with st.expander("🧠 Reasoning"):
                            st.write(reasoning)
                        with st.expander("📊 Evidence & Cypher Query"):
                            st.markdown(evidence)
                        return
                except Exception:
                    pass # Fallback to standard markdown if parsing fails
            
            # Fallback: if the LLM disobeys the format, render standard markdown
            st.markdown(response_text)

        # Chat input - Stateless Interaction Mode
        if prompt := st.chat_input("Ask a question about the SMRT fleet (e.g., 'What is the most common issue?')..."):
            
            # Display current user prompt
            with st.chat_message("user"):
                st.markdown(prompt)

            # Generate and display assistant response
            with st.chat_message("assistant"):
                with st.spinner("Consulting the Knowledge Graph..."):
                    try:
                        agent = get_agent()
                        # Run the Agno v2 agent
                        response_obj = agent.run(prompt)
                        answer = response_obj.content
                        
                        # Render structured output
                        render_agent_response(answer)
                        
                    except Exception as e:
                        err_msg = f"Agent failed to execute. Ensure Ollama is running (`ollama serve`). Error: {e}"
                        st.error(err_msg)


if __name__ == "__main__":
    main()