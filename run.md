REPA Run Guide (Live Demo)

1) Data + Feature Validation

Set-Location 'D:\Project\Social Media Engagement Prediction'
c:/python314/python.exe data/data_loader.py --config data/config.yaml
c:/python314/python.exe data/preprocessor.py --config data/config.yaml
c:/python314/python.exe data/splitter.py --config data/config.yaml
c:/python314/python.exe -m pytest data/test_component1.py -v

py features/feature_fusion.py --config data/config.yaml --bert-mode offline
py -m pytest features/test_component2.py -v --tb=short


2) API (Component 5)

pip install fastapi uvicorn aiosqlite redis pydantic

# Redis Cloud mode (recommended for live demo)
$env:REDIS_URL='redis://<user>:<password>@<host>:<port>/0'

py api/main.py

# API docs:
# http://localhost:8000/docs
# Health:
# http://localhost:8000/health
# WebSocket:
# ws://localhost:8000/live/stream/dashboard


3) Frontend (Component 6)

# Main dashboard
py -m http.server 8080 --directory frontend

# Open:
# http://localhost:8080

# Visitor interaction page (new live demo page)
# http://localhost:8080/visitor_demo.html

# Core pages
# http://localhost:8080/command_center.html
# http://localhost:8080/instant_scoring.html
# http://localhost:8080/What-If_Lab.html


4) Agent (Component 4)

# Persistent service mode
Set-Location 'D:\Project\Social Media Engagement Prediction\agent'
py agent_orchestrator.py --service --pulse-seconds 15

# Replay demo mode (finite run)
py agent_orchestrator.py --demo --brand Nike --n-posts 3 --speed 120


5) Visitor Interaction Demo Flow

Type-a-post demo:
- Open http://localhost:8080/visitor_demo.html
- Visitor writes post text
- Instant score appears (auto-score + Score Now)

QR phone demo:
- Same page shows QR code
- Visitor scans QR and opens mobile mode
- Phone submits and receives score via API /predict

A/B post comparison:
- Fill Post A and Post B
- Click Compare A vs B
- Winner card shows which post wins and by how many points


6) Accuracy / Reliability Checks

Run full smoke + integration suite:
py -m pytest model/test_component3_smoke.py api/test_component5_smoke.py api/test_component5_real_inference.py api/test_predict_endpoint_integration.py api/test_replay_real_runtime_integration.py -q

Expected:
- All tests pass
- /health returns status=ok, redis_ok=true, db_ok=true, model_loaded=true


7) Project Component Map

project/
|-- data/        (Component 1)
|-- features/    (Component 2)
|-- model/       (Component 3)
|-- agent/       (Component 4)
|-- api/         (Component 5)
`-- dashboard/   (Component 6)