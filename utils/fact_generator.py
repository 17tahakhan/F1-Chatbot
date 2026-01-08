import sys
import pandas as pd
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from core.data_loader import load_all_data


def generate_facts():
    """
    Generate natural language facts from F1 data.
    Returns a list of fact strings.
    """
    data = load_all_data()
    facts = []
    
    # Driver facts
    drivers = data["drivers"]
    for _, driver in drivers.iterrows():
        if pd.notna(driver["forename"]) and pd.notna(driver["surname"]):
            name = f"{driver['forename']} {driver['surname']}"
            facts.append(f"{name} is a Formula 1 driver.")
            if pd.notna(driver["nationality"]):
                facts.append(f"{name} is {driver['nationality']}.")
            if pd.notna(driver["dob"]):
                facts.append(f"{name} was born on {driver['dob']}.")
            if pd.notna(driver["code"]):
                facts.append(f"{name} has the driver code {driver['code']}.")
    
    # Constructor facts
    constructors = data["constructors"]
    for _, constructor in constructors.iterrows():
        if pd.notna(constructor["name"]):
            name = constructor["name"]
            facts.append(f"{name} is a Formula 1 constructor.")
            if pd.notna(constructor["nationality"]):
                facts.append(f"{name} is a {constructor['nationality']} constructor.")
    
    # Race facts
    races = data["races"]
    results = data["results"]
    drivers = data["drivers"]
    
    for _, race in races.iterrows():
        if pd.notna(race["name"]) and pd.notna(race["year"]):
            race_name = race["name"]
            year = int(race["year"])
            facts.append(f"The {race_name} was held in {year}.")
            
            # Get race results
            race_results = results[results["raceId"] == race["raceId"]]
            if not race_results.empty:
                winner = race_results[race_results["position"] == 1]
                if not winner.empty and pd.notna(winner.iloc[0]["driverId"]):
                    driver_id = int(winner.iloc[0]["driverId"])
                    driver_info = drivers[drivers["driverId"] == driver_id]
                    if not driver_info.empty:
                        driver_name = f"{driver_info.iloc[0]['forename']} {driver_info.iloc[0]['surname']}"
                        facts.append(f"{driver_name} won the {race_name} in {year}.")
    
    # Circuit facts
    circuits = data["circuits"]
    for _, circuit in circuits.iterrows():
        if pd.notna(circuit["name"]):
            name = circuit["name"]
            facts.append(f"{name} is a Formula 1 circuit.")
            if pd.notna(circuit["location"]):
                facts.append(f"{name} is located in {circuit['location']}.")
            if pd.notna(circuit["country"]):
                facts.append(f"{name} is in {circuit['country']}.")
    
    # Season facts
    seasons = data["seasons"]
    for _, season in seasons.iterrows():
        if pd.notna(season["year"]):
            year = int(season["year"])
            facts.append(f"The {year} Formula 1 season took place.")
    
    return facts


if __name__ == "__main__":
    facts = generate_facts()
    print(f"Generated {len(facts)} facts.")
    for i, fact in enumerate(facts[:10], 1):
        print(f"{i}. {fact}")
