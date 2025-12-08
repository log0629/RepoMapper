FROM python:3.13-slim

# Install system dependencies
# git: required for cloning repos and grep-ast
# build-essential, python3-dev: required for building some python extensions (like tree-sitter)
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy project files
COPY . .

# Install dependencies and the package itself
RUN pip install --no-cache-dir .

# Expose port
EXPOSE 8000

# Run the server
CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8000"]
