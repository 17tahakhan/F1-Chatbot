"""
Fact Builder Module
Converts raw CSV data into human-readable facts by merging related datasets.
"""
import os
import pickle
import pandas as pd
from sentence_transformers import SentenceTransformer
from core.data_loader import load_all_data

EMBEDDING_DIR = "embeddings"
EMBEDDINGS_PATH = os.path.join(EMBEDDING_DIR, "f1_facts_embeddings.pkl")
FACTS_PATH = os.path.join(EMBEDDING_DIR, "facts.pkl")
MODEL_PATH = os.path.join(EMBEDDING_DIR, "sbert_model.pkl")


def generate_facts():
    """
    Generate comprehensive human-readable facts from F1 data by merging CSVs.
    Returns a list of fact strings.
    """
    print("[INFO] Loading all F1 data...")
    data = load_all_data()
    
    drivers_df = data["drivers"]
    constructors_df = data["constructors"]
    races_df = data["races"]
    results_df = data["results"]
    circuits_df = data["circuits"]
    driver_standings_df = data["driver_standings"]
    constructor_standings_df = data["constructor_standings"]
    seasons_df = data["seasons"]
    
    facts = []
    
    print("[INFO] Generating driver facts...")
    # Driver basic info
    for _, driver in drivers_df.iterrows():
        if pd.notna(driver["forename"]) and pd.notna(driver["surname"]):
            name = f"{driver['forename']} {driver['surname']}"
            facts.append(f"{name} is a Formula 1 driver.")
            if pd.notna(driver["nationality"]):
                facts.append(f"{name} is {driver['nationality']}.")
            if pd.notna(driver["code"]):
                facts.append(f"{name} has the driver code {driver['code']}.")
    
    print("[INFO] Generating constructor facts...")
    # Constructor basic info
    for _, constructor in constructors_df.iterrows():
        if pd.notna(constructor["name"]):
            name = constructor["name"]
            facts.append(f"{name} is a Formula 1 constructor.")
            if pd.notna(constructor["nationality"]):
                facts.append(f"{name} is a {constructor['nationality']} constructor.")
    
    print("[INFO] Generating circuit facts...")
    # Circuit facts
    for _, circuit in circuits_df.iterrows():
        if pd.notna(circuit["name"]):
            name = circuit["name"]
            facts.append(f"{name} is a Formula 1 circuit.")
            if pd.notna(circuit["location"]) and pd.notna(circuit["country"]):
                facts.append(f"The {name} circuit is located in {circuit['location']}, {circuit['country']}.")
            elif pd.notna(circuit["country"]):
                facts.append(f"The {name} circuit is located in {circuit['country']}.")
    
    print("[INFO] Generating race and result facts (merging CSVs)...")
    # Merge results with drivers, constructors, and races for comprehensive facts
    results_merged = results_df.merge(
        drivers_df[["driverId", "forename", "surname"]], 
        on="driverId", 
        how="left"
    ).merge(
        constructors_df[["constructorId", "name"]], 
        on="constructorId", 
        how="left"
    ).merge(
        races_df[["raceId", "name", "year", "circuitId"]], 
        on="raceId", 
        how="left"
    ).merge(
        circuits_df[["circuitId", "name"]], 
        on="circuitId", 
        how="left",
        suffixes=("_race", "_circuit")
    )
    
    # Race winner facts
    winners = results_merged[
        (results_merged["position"] == 1) & 
        (pd.notna(results_merged["forename"])) & 
        (pd.notna(results_merged["surname"])) &
        (pd.notna(results_merged["name_race"])) &
        (pd.notna(results_merged["year"]))
    ]
    
    for _, row in winners.iterrows():
        driver_name = f"{row['forename']} {row['surname']}"
        race_name = row["name_race"]
        year = int(row["year"])
        constructor_name = row["name"] if pd.notna(row["name"]) else "their team"
        facts.append(f"{driver_name} won the {race_name} in {year} driving for {constructor_name}.")
        facts.append(f"{driver_name} won the {year} {race_name}.")
    
    # Driver-constructor relationships from results
    driver_constructor = results_merged[
        (pd.notna(results_merged["forename"])) & 
        (pd.notna(results_merged["surname"])) &
        (pd.notna(results_merged["name"])) &
        (pd.notna(results_merged["year"]))
    ].drop_duplicates(subset=["driverId", "constructorId", "year"])
    
    for _, row in driver_constructor.iterrows():
        driver_name = f"{row['forename']} {row['surname']}"
        constructor_name = row["name"]
        year = int(row["year"])
        facts.append(f"{driver_name} drove for {constructor_name} in {year}.")
        facts.append(f"{driver_name} drives for {constructor_name}.")
    
    print("[INFO] Generating driver standings facts...")
    # Driver standings with points
    driver_standings_merged = driver_standings_df.merge(
        drivers_df[["driverId", "forename", "surname"]], 
        on="driverId", 
        how="left"
    ).merge(
        races_df[["raceId", "year"]], 
        on="raceId", 
        how="left"
    )
    
    for _, row in driver_standings_merged.iterrows():
        if pd.notna(row["forename"]) and pd.notna(row["surname"]) and pd.notna(row["points"]) and pd.notna(row["year"]):
            driver_name = f"{row['forename']} {row['surname']}"
            points = int(row["points"])
            year = int(row["year"])
            facts.append(f"{driver_name} scored {points} points in {year}.")
            if pd.notna(row["wins"]) and int(row["wins"]) > 0:
                wins = int(row["wins"])
                facts.append(f"{driver_name} won {wins} race(s) in {year}.")
    
    print("[INFO] Generating constructor standings facts...")
    # Constructor standings
    constructor_standings_merged = constructor_standings_df.merge(
        constructors_df[["constructorId", "name"]], 
        on="constructorId", 
        how="left"
    ).merge(
        races_df[["raceId", "year"]], 
        on="raceId", 
        how="left"
    )
    
    for _, row in constructor_standings_merged.iterrows():
        if pd.notna(row["name"]) and pd.notna(row["points"]) and pd.notna(row["year"]):
            constructor_name = row["name"]
            points = int(row["points"])
            year = int(row["year"])
            facts.append(f"{constructor_name} scored {points} points in {year}.")
    
    print("[INFO] Generating season facts...")
    # Season facts
    for _, season in seasons_df.iterrows():
        if pd.notna(season["year"]):
            year = int(season["year"])
            facts.append(f"The {year} Formula 1 season took place.")
            facts.append(f"Formula 1 season {year}.")
    
    print(f"[INFO] Generated {len(facts)} total facts.")
    return facts


def build_embeddings():
    """
    Generate facts and convert them to sentence embeddings using sentence-transformers.
    Saves embeddings, facts, and model to disk for fast lookup.
    """
    os.makedirs(EMBEDDING_DIR, exist_ok=True)

    print("[INFO] Generating facts from F1 data...")
    facts = generate_facts()
    print(f"[INFO] Total facts generated: {len(facts)}")

    print("[INFO] Loading SentenceTransformer model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("[INFO] Generating sentence embeddings...")
    embeddings = model.encode(
        facts,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    print("[INFO] Saving embeddings and facts to disk...")
    with open(EMBEDDINGS_PATH, "wb") as f:
        pickle.dump(embeddings, f)

    with open(FACTS_PATH, "wb") as f:
        pickle.dump(facts, f)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"[SUCCESS] Embeddings generated and saved to {EMBEDDING_DIR}/")
    print(f"[SUCCESS] Total facts: {len(facts)}, Embedding shape: {embeddings.shape}")


if __name__ == "__main__":
    build_embeddings()
