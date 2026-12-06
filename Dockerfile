# Install the built wheel (not copied source) and supply the model separately.
# Python version matches the environment that trained the model.
FROM python:3.13-slim
WORKDIR /app
COPY dist/attrition_risk-0.3.0-py3-none-any.whl /tmp/
COPY models/best_model.pkl ./models/best_model.pkl
RUN python -m pip install --no-cache-dir /tmp/attrition_risk-0.3.0-py3-none-any.whl
ENV ATTRITION_THRESHOLD=0.5
EXPOSE 8000
CMD ["attrition-api", "--host", "0.0.0.0", "--port", "8000"]
