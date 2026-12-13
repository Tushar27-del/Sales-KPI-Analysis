import os
from app import app, init_db

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

init_db()