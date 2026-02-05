

import os
from glob import glob

import requests

LABEL_STUDIO_URL = "http://localhost:8080"   # hoặc URL server của bạn
PROJECT_ID = 1                               # đổi theo project
PERSONAL_ACCESS_TOKEN = "c3277b4ad049f4515d1ebe3c6be76177fddeae3e"

url = f"{LABEL_STUDIO_URL}/api/projects/{PROJECT_ID}/import"


# for i in range(3):
#     for path in glob(f'output/stream_{i}/*.jpg'):

#         hour = int(os.path.basename(path).split('_')[3])
#         if 10 < hour < 18:
#             payload = {}
#             files=[
#             ('file',(os.path.basename(path),
#                     open(path, 'rb'),'image/jpeg'))
#             ]
#             headers = {
#                 'Authorization': f'Token {PERSONAL_ACCESS_TOKEN}',
#             }

#             response = requests.request("POST", url, headers=headers, data=payload, files=files)
#             print(response.json())




for path in glob(f'data/31012026/stream_1/*.jpg'):

    hour = int(os.path.basename(path).split('_')[3])
    if 10 < hour < 18:
        payload = {}
        files=[
        ('file',(os.path.basename(path),
                open(path, 'rb'),'image/jpeg'))
        ]
        headers = {
            'Authorization': f'Token {PERSONAL_ACCESS_TOKEN}',
        }

        response = requests.request("POST", url, headers=headers, data=payload, files=files)
        print(response.json())
