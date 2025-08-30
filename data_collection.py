"""
Fetch SpaceX launches + payload + rocket + launchpad info and produce a CSV with features.
Uses: https://api.spacexdata.com/v4 (open API)
"""

import requests
import pandas as pd
import os
from datetime import datetime

BASE = "https://api.spacexdata.com/v4"
OUT_DIR = "data"
OUT_CSV = os.path.join(OUT_DIR, "spacex_launches.csv")

def fetch(endpoint):
    url = f"{BASE}/{endpoint}"
    print("GET", url)
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()

def build_payload_map(payloads):
    # map payload id -> {mass_kg, orbit}
    pm = {}
    for p in payloads:
        pm[p.get("id")] = {
            "mass_kg": p.get("mass_kg"),
            "orbit": p.get("orbit"),
            "name": p.get("name")
        }
    return pm

def build_simple_map(items, id_key="id", name_key="name"):
    d = {}
    for it in items:
        d[it.get(id_key)] = it.get(name_key)
    return d

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    launches = fetch("launches")
    payloads = fetch("payloads")
    rockets = fetch("rockets")
    launchpads = fetch("launchpads")

    payload_map = build_payload_map(payloads)
    rocket_map = build_simple_map(rockets, id_key="id", name_key="name")
    launchpad_map = {}
    for lp in launchpads:
        launchpad_map[lp.get("id")] = {
            "name": lp.get("name"),
            "full_name": lp.get("full_name"),
            "lat": lp.get("latitude"),
            "lon": lp.get("longitude")
        }

    rows = []
    for l in launches:
        # basic fields
        name = l.get("name")
        date_utc = l.get("date_utc")
        date = None
        try:
            date = datetime.fromisoformat(date_utc.replace("Z", "+00:00"))
        except Exception:
            pass

        rocket_name = rocket_map.get(l.get("rocket"))
        launchpad_info = launchpad_map.get(l.get("launchpad"), {})
        payload_ids = l.get("payloads", [])

        # payload derived values
        masses = []
        orbits = []
        for pid in payload_ids:
            p = payload_map.get(pid, {})
            if p.get("mass_kg") is not None:
                masses.append(p.get("mass_kg"))
            if p.get("orbit"):
                orbits.append(p.get("orbit"))
        total_payload_mass = sum(masses) if masses else None
        num_payloads = len(payload_ids)
        # choose the most common orbit
        orbit = None
        if orbits:
            orbit = max(set(orbits), key=orbits.count)

        cores = l.get("cores", []) or []
        num_cores = len(cores)
        core_flights = [c.get("flight") for c in cores if c.get("flight") is not None]
        core_flights_mean = float(sum(core_flights) / len(core_flights)) if core_flights else None
        core_reused_any = any(c.get("reused") for c in cores)
        landing_attempt_any = any(c.get("landing_attempt") for c in cores)
        landing_success_any = any(c.get("landing_success") for c in cores if c.get("landing_success") is not None)

        rows.append({
            "id": l.get("id"),
            "mission_name": name,
            "date_utc": date_utc,
            "date": date,
            "payload_ids": payload_ids,
            "num_payloads": num_payloads,
            "total_payload_mass_kg": total_payload_mass,
            "orbit": orbit,
            "rocket_id": l.get("rocket"),
            "rocket_name": rocket_name,
            "launchpad_id": l.get("launchpad"),
            "launchpad_name": launchpad_info.get("name"),
            "launchpad_full_name": launchpad_info.get("full_name"),
            "launchpad_lat": launchpad_info.get("lat"),   
            "launchpad_lon": launchpad_info.get("lon"),   
            "num_cores": num_cores,
            "core_flights_mean": core_flights_mean,
            "core_reused_any": core_reused_any,
            "landing_attempt_any": landing_attempt_any,
            # target
            "landing_success_any": 1 if landing_success_any else 0 if landing_attempt_any else None,
            # keep whole cores/payloads JSON if needed
            "cores": cores,
            "payload_map": [payload_map.get(pid) for pid in payload_ids]
        })

    df = pd.DataFrame(rows)

    cols = [
        "id", "mission_name", "date_utc", "date", "rocket_name", "launchpad_name",
        "launchpad_full_name", "launchpad_lat", "launchpad_lon",
        "orbit", "num_payloads", "total_payload_mass_kg",
        "num_cores", "core_flights_mean", "core_reused_any",
        "landing_attempt_any", "landing_success_any", "cores", "payload_map"
    ]
    df = df[cols]

    df.to_csv(OUT_CSV, index=False)
    print("✅ Saved:", OUT_CSV)
    print("Rows:", len(df))
    print(df.head(5).to_dict(orient="records"))

if __name__ == "__main__":
    main()
