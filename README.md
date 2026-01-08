# F1 Conversational AI Chatbot

An intelligent conversational AI chatbot designed to answer a wide range of Formula 1-related queries using structured historical F1 data. The system allows users to ask natural language questions about drivers, constructors, circuits, races, and season results, and receive accurate, human-readable answers. The project demonstrates the application of Natural Language Processing (NLP) techniques for building domain-specific conversational agents.

---

## Features

- **Driver and Constructor Info:** Answers questions like “Which team does Lewis Hamilton drive for?” or “Who drives for Red Bull Racing?”  
- **Race Results:** Provides winners, podium finishers, points, and standings for specific races or seasons.  
- **Circuit Information:** Gives location, country, and basic details of F1 circuits.  
- **Driver and Constructor Standings:** Provides championship standings, points, and positions for any season.  
- **Semantic Search:** Uses embeddings and cosine similarity for matching user queries with relevant facts, instead of relying on simple keyword search like TF-IDF.  
- **Interactive Interface:** Can be deployed as a web application using Streamlit or Gradio for easy user interaction.  

---

## Dataset

The chatbot is powered by structured CSV datasets covering multiple aspects of F1 history, including:

- `drivers.csv`, `constructors.csv`, `circuits.csv`, `races.csv`  
- `results.csv`, `driver_standings.csv`, `constructor_standings.csv`  
- `lap_times.csv`, `pit_stops.csv`, `qualifying.csv`, `sprint_results.csv`, `status.csv`, `seasons.csv`  

These datasets provide comprehensive coverage of F1 seasons, races, driver and constructor performance, and circuit details.

---

## Methodology

The chatbot uses a four-step NLP pipeline:

1. **Fact Extraction:**  
   Extracts structured facts from the CSV datasets, e.g., “Lewis Hamilton drives for Mercedes,” or “Max Verstappen won the 2022 Monaco Grand Prix.”

2. **Embedding Generation:**  
   Converts each fact into a vector representation using **sentence transformers**. This enables semantic understanding rather than simple keyword matching.

3. **Semantic Search:**  
   Matches user queries with the most relevant facts using cosine similarity in embedding space. This allows the system to answer natural language questions accurately, even if phrased differently from the stored facts.

4. **Answer Generation:**  
   Returns clear, natural language answers based on the top-matched facts. The system can handle multiple types of queries about races, drivers, constructors, standings, and circuits.

---

## Tech Stack

- **Python 3.11+**  
- Libraries: `pandas`, `numpy`, `sentence-transformers`, `scikit-learn`  
- Deployment: `Streamlit` or `Gradio` for web interface  

---

## Usage

1. Clone the repository:

```bash
git clone https://github.com/17tahakhan/F1-Chatbot.git
