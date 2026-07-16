# ARGUS AI-Assisted Dockerfile Hardening for Enhanced Container Security

**An intelligent, multi-stage agentic system for scanning, remodeling, and building zero-vulnerability Docker containers using local Large Language Models (LLMs).**

---

## 🌟 Overview

**ARGUS** is an automated container DevSecOps security orchestrator. It executes real-time vulnerability scans, dynamically remodels Dockerfile structures using a local LLM, and tests builds to guarantee syntax correctness.

The system is focused strictly on securing workloads based on **Ubuntu, Debian, and Alpine Linux** base architectures, and leverages a local **Llama-3 (8B)** model as its primary inference agent.

### Core Pipelines:
*   **Mode A (Auto-Fixer):** Remodels an uploaded Dockerfile by applying security patches and outputting two variants: **Compatibility Mode** (preserving original package constraints) and **Strict Security Mode** (applying strict LTS upgrades).
*   **Mode B (Smart Generator):** Generates optimized, hardened Dockerfiles from scratch given an application name and parameters (Port, Install Command, Run Command), using a language-agnostic scaffolder or LLM generator.

---

## 📸 User Interface Preview

### 🖥️ Scanning Dashboard (Mode A & Mode B)
Provides Dockerfile uploads, package parameter inputs, and streams real-time pipeline execution progress via Server-Sent Events (SSE).
![ARGUS Mode A](docs/images/Mode_A.png)
![ARGUS Mode B](docs/images/Mode_B.png)

### 📊 Security Report Analysis
Compare the original versus hardened Dockerfiles side-by-side and review the vulnerability delta charts showing critical and high CVE reductions.
![ARGUS Security Report 1](docs/images/report_ui_1.png)
![ARGUS Security Report 2](docs/images/report_ui_2.png)
![ARGUS Security Report 3](docs/images/report_ui_3.png)

### 📈 System Metrics & Live Monitor
Real-time tracking of CPU, RAM, and GPU VRAM consumption paired with live-scrolling backend execution terminal logs.
![ARGUS System Monitor](docs/images/monitor_ui.png)

---

## 🛠️ Architecture

![Argus Platform Architecture](docs/images/Architecture.png)

### 📂 Platform Files Description

| File Name | Operations & Responsibilities |
| :--- | :--- |
| **`app.py`** | Serves as the main orchestrator and entry point of the system. Uses Flask API Gateway to handle HTTP REST requests (Mode A & Mode B), controls the SQLite database for job history, and streams real-time logs via Server-Sent Events (SSE) (served by Waitress WSGI server in production). |
| **`services/ai_service.py`** | Interacts with the local Ollama REST API to execute DevSecOps pre-analysis for choosing hardening strategies (Multi-stage, Non-root, Patching) and assembles the compatibility and strict secure Dockerfile variants. |
| **`services/cache_service.py`** | Implements local MD5 file-based caching (24-hour TTL) for Trivy scan reports to bypass redundant vulnerability audits and reduce network latency. |
| **`services/docker_service.py`** | Coordinates with the local Docker daemon via the Python Docker SDK to execute build verifications and run Trivy CLI containers. Features the **Ultimate Sanitizer & Mock Creator** to mock application structures and source files to guarantee build verification success. |
| **`services/dockerhub_service.py`** | Queries the Docker Hub Registry API (v2) to fetch, score, and recommend stable base image tags (filtering out alpha, beta, rc, edge, or debian-sid variants, and calculating variant density to verify tag stability). |
| **`services/monitor_service.py`** | Streams real-time compute resources statistics (CPU, RAM, GPU VRAM via `nvidia-smi`) and hooks logger events to a Thread-safe FIFO Queue to push real-time status updates of the pipeline's agent robots. |
| **`services/scan_service.py`** | Parses and filters large-scale Trivy JSON reports to isolate critical CVE and configuration defects, condensing the payload size so it fits inside the local LLM's context window. |
| **`engines/analysis_engine.py`** | Classifies base images (differentiating between OS base images and specific application runtimes) and matches secure OS version variants to guide the tag selector. |

---

## 🖥️ System Requirements

*   **Supported OS:** Windows 10/11 (with WSL2) or Linux (Ubuntu/Debian)
*   **Docker Engine:** Docker Desktop (Windows) or Docker CE (Linux)
*   **Ollama:** v0.1.30 or newer
*   **Primary LLM Model:** `llama3` (Llama 3 8B)
*   **Python:** v3.8 or newer
*   **Hardware:** 8GB RAM minimum (16GB RAM / Nvidia GPU with 6GB+ VRAM recommended for fast inference)

---

## 🚀 Installation & Setup Guide

Follow these instructions to install, configure, and launch the entire ARGUS environment from scratch.

### 1. Prerequisite Installations

#### 🔹 Installing Docker
*   **Windows:**
    1. Download and run the [Docker Desktop Installer](https://www.docker.com/products/docker-desktop/).
    2. During installation, verify that the **WSL2 backend** option is checked.
    3. Restart your computer if prompted. Launch Docker Desktop and wait for the status indicator to turn green.
*   **Linux (Ubuntu/Debian):**
    ```bash
    # Update packages and install dependencies
    sudo apt-get update
    sudo apt-get install -y ca-certificates curl gnupg

    # Add Docker's official GPG key
    sudo install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
    sudo chmod a+r /etc/apt/keyrings/docker.gpg

    # Set up repository source
    echo \
      "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
      $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
      sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

    # Install Docker Engine
    sudo apt-get update
    sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

    # Enable and start Docker service
    sudo systemctl enable docker
    sudo systemctl start docker

    # Add current user to docker group & apply group changes immediately
    sudo usermod -aG docker $USER
    newgrp docker
    
    # Verify docker runs without sudo
    docker ps
    ```

#### 🔹 Installing Ollama & Pulling the Llama-3 8B Model
*   **Windows:**
    1. Download the [Ollama Windows Installer](https://ollama.com/download/OllamaSetup.exe).
    2. Run the installer and launch the Ollama tray application.
    3. Open PowerShell and download the primary Llama-3 8B model:
       ```powershell
       ollama pull llama3
       ```
*   **Linux:**
    1. Install Ollama via the automated script:
       ```bash
       curl -fsSL https://ollama.com/install.sh | sh
       ```
    2. Verify the service is running:
       ```bash
       sudo systemctl status ollama
       ```
    3. Download the primary Llama-3 8B model:
       ```bash
       ollama pull llama3
       ```

---

### 2. Project Installation & Setup

#### Step 1: Clone the Repository
Open a terminal and clone this project:
```bash
git clone https://github.com/Jao07Nxne/ARGUS.git
cd ARGUS
```

#### Step 2: Set Up Virtual Environment
Create and activate a Python virtual environment:
*   **Windows (PowerShell):**
    ```powershell
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    ```
*   **Linux/MacOS:**
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

#### Step 3: Install Required Dependencies
Ensure your pip manager is upgraded, then install all Python libraries:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

### 3. Running the Platform

1.  **Verify Services are Active:**
    Ensure Docker is running (`docker info`) and Ollama is active (`ollama list` shows `llama3:latest`).
2.  **Launch ARGUS Orchestrator:**
    From your virtual environment, execute:
    ```bash
    python app.py
    ```
3.  **Access the Dashboard:**
    Open your web browser and navigate to:
    ```
    http://localhost:5000
    ```

---

## 🔍 Troubleshooting

### ❌ Ollama "Connection Refused"
*   **Error:** `requests.exceptions.ConnectionError: Max retries exceeded...`
*   **Fix:** Ensure Ollama is running. On Windows, verify that the Ollama icon is visible in the system tray. On Linux, run `sudo systemctl start ollama`.

### ❌ Docker Daemon Not Found
*   **Error:** `docker.errors.DockerException: Error while fetching server API version`
*   **Fix:** Ensure Docker is started. If running on Linux, verify your user has group access (`groups` should show `docker`). If not, run `sudo chmod 666 /var/run/docker.sock` as a quick permissions fix.

### ❌ Trivy Scanner Fails to Pull
*   **Error:** `docker.errors.ImageNotFound: aquasec/trivy:latest not found`
*   **Fix:** Manually pull the Trivy container image from Docker Hub before scanning:
    ```bash
    docker pull aquasec/trivy:latest
    ```

### ❌ Low VRAM / Slow LLM Generation Times
*   **Symptom:** Ollama takes more than a minute to return results or crashes with an HTTP 500 code.
*   **Fix:** Ensure that the context window size isn't overloaded. You can adjust the context token cap in your terminal environment before running `app.py`:
    ```bash
    # Windows PowerShell
    $env:OLLAMA_NUM_CTX="2048"
    
    # Linux
    export OLLAMA_NUM_CTX=2048
    ```
    
---

## 📄 License Agreement

This software is a work developed by Thatchai Limpitak from King Mongkut's Institute of Technology Ladkrabang under the provision of Act. Sub-Lt. Dr. Chaichana Kulworatit under ARGUS AI-Assisted Dockerfile Hardening for Enhanced Container Security, which has been supported by the National Science and Technology Development Agency (NSTDA), in order to encourage pupils and students to learn and practice their skills in developing software. Therefore, the intellectual property of this software shall belong to the developer and the developer gives NSTDA a permission to distribute this software as an “as is” and non-modified software for a temporary and non-exclusive use without remuneration to anyone for his or her own purpose or academic purpose, which are not commercial purposes. In this connection, NSTDA shall not be responsible to the user for taking care, maintaining, training, or developing the efficiency of this software. Moreover, NSTDA shall not be liable for any error, software efficiency and damages in connection with or arising out of the use of the software.
