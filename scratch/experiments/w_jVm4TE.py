import os

path = r"C:\Users\HP DRAGONFLY\Downloads\SurgiVerse\ai\surgivideorag-vs-surgmotion\surgVideoRAG-firebase\public\surgmotion\app.js"

with open(path, "r", encoding="utf-8") as f:
    content = f.read()

content = content.replace("\\\\\"", "\"")
content = content.replace("\\\\u", "\u")

with open(path, "w", encoding="utf-8") as f:
    f.write(content)

import subprocess
result = subprocess.run(["node", "-c", path], capture_output=True, text=True)
print("STDOUT:", result.stdout)
print("STDERR:", result.stderr)
print("Return code:", result.returncode)

