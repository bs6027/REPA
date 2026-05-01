import urllib.request, json, time

BASE = "http://localhost:8000"

def get(path):
    r = urllib.request.urlopen(BASE + path, timeout=8)
    return json.loads(r.read())

def post(path):
    req = urllib.request.Request(BASE + path, method="POST", headers={"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=10)
    return json.loads(r.read())

# Start replay
try:
    replay = post("/dataset/replay-csv?speed=200&loop=true")
    print("Replay:", replay["status"], "| ticks_total:", replay["ticks_total"])
except Exception as e:
    print("Replay start (may already be running):", e)

print("Waiting 6s for replay to process ticks...")
time.sleep(6)

# Agent status
status = get("/agent/status")
print("\n=== /agent/status ===")
for ag in status["agents"]:
    name = ag["name"]
    running = ag["running"]
    weight = ag["weight"]
    signal = ag.get("last_signal", "")
    print(f"  {name}: running={running}, weight={weight:.3f}, signal={signal}")
print(f"  alpha={status['alpha']} beta={status['beta']} gamma={status['gamma']}")
print(f"  time_since_post_min={status['time_since_post_minutes']:.1f}")
print(f"  active_alerts={status['active_alerts']}")

# Alerts
alerts = get("/alerts?page=1&page_size=5")
print(f"\nTotal alerts in DB: {alerts['total']}")
if alerts["items"]:
    for a in alerts["items"][:2]:
        print(f"  [{a['alert_type']}] {a['brand_name']}: {a['message'][:80]}")

# Replay state
rstate = get("/replay/state")
print(f"\nReplay: status={rstate['status']} ticks={rstate['ticks_sent']}/{rstate['ticks_total']} brand={rstate['current_brand']}")
