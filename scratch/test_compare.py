import requests
import json

URL = "http://localhost:8000/predict-batch"

payload = [
    {
        "text_content": "The event held in honor of our Serpenti 75th anniversary exhibition in Korea was made even more glamorous with the appearance of nan #Jungwon #Niki nan #Jungwon #Niki",
        "brand_name": "Variant A",
        "mentions": [],
        "hashtags": ["#Jungwon", "#Niki"],
        "has_image": False,
        "followers_count": 33600,
        "timestamp": "2026-04-26T15:16:00Z"
    },
    {
        "text_content": "nan Soaring simplicity. The new Santos-Dumont watch pays tribute to the original 1904 design by Louis Cartier. #SantosdeCartier",
        "brand_name": "Variant B",
        "mentions": [],
        "hashtags": ["#SantosdeCartier"],
        "has_image": False,
        "followers_count": 21600,
        "timestamp": "2026-04-26T15:16:00Z"
    }
]

response = requests.post(URL, json=payload)
print(json.dumps(response.json(), indent=2))
