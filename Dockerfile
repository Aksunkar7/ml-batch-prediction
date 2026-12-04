# Optional: run the pipeline in a container.
# Not required by the task, but convenient — the schedule ships inside the
# image.
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train the model at build time so the artifact is baked into the image.
RUN python train.py

CMD ["python", "scheduler.py"]
