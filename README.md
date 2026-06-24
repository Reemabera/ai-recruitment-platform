# AI Recruitment & Career Intelligence Platform

A **fully free, offline-capable** Streamlit application for recruiters and students. Powered by **Ollama (llama3)** — no OpenAI or paid APIs required.

## Features

### Recruiter Portal
- Multi-PDF resume screening (up to 20 files, 10 MB each)
- AI scoring (0–100) + ATS compatibility score
- Rank, filter, and sort candidates
- Shortlist toggle with persistent storage
- Analytics dashboard (Plotly charts)
- Export all or shortlisted candidates to CSV

### Student Portal
- Resume ATS analysis with missing keywords and improvement tips
- Hybrid salary prediction (rules + Ollama refinement)
- AI Career Coach chat interface
- GitHub profile analyzer (public API + LLM evaluation)
- LinkedIn profile improver (headline + summary)

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     app.py (Streamlit)                   │
│  ┌──────────────────┐    ┌──────────────────────────┐  │
│  │ Recruiter Portal │    │     Student Portal        │  │
│  │ · Screening      │    │ · Resume Analysis         │  │
│  │ · Dashboard      │    │ · Salary Prediction       │  │
│  │ · Export         │    │ · Career Coach            │  │
│  └────────┬─────────┘    │ · GitHub / LinkedIn       │  │
│           │              └────────────┬───────────────┘  │
└───────────┼───────────────────────────┼──────────────────┘
            │                           │
     ┌──────▼──────┐             ┌──────▼──────┐
     │ analytics.py│             │  utils.py   │
     │ (Plotly)    │             │ · PDF extract│
     └─────────────┘             │ · ATS score  │
                                 │ · Ollama AI  │
     ┌─────────────┐             │ · Embeddings │
     │ database.py │◄────────────│ · Analyzers  │
     │ (SQLite)    │             └──────┬──────┘
     └─────────────┘                    │
                                  ┌─────▼─────┐
                                  │  Ollama   │
                                  │  llama3   │
                                  │ (local)   │
                                  └───────────┘
```

## Quick Start

### 1. Install Ollama

Download and install from [https://ollama.com](https://ollama.com).

### 2. Pull the llama3 model

```bash
ollama pull llama3
```

### 3. Start the Ollama server

```bash
ollama serve
```

Keep this terminal open. The app connects to `http://localhost:11434`.

### 4. Install Python dependencies

```bash
cd ai-recruitment-platform
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> **Note:** The first run downloads the `all-MiniLM-L6-v2` embedding model (~90 MB) for ATS scoring. After that, everything runs offline.

### 5. Run the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

## Project Structure

| File | Purpose |
|------|---------|
| `app.py` | Main Streamlit UI (Recruiter + Student portals) |
| `config.py` | Constants, theme colors, Ollama settings |
| `database.py` | SQLAlchemy models (`Screening`, `Candidate`) |
| `utils.py` | PDF extraction, Ollama AI, ATS scoring, analyzers |
| `analytics.py` | Plotly chart builders and metrics |
| `requirements.txt` | Python dependencies |
| `data/` | SQLite database (auto-created) |

## ATS Score Formula

```
ATS = (Skill Match × 0.4 + Experience Match × 0.3
     + Keyword Density × 0.2 + Format Score × 0.1) × 100
```

- **Skill Match** — sentence-transformer cosine similarity
- **Experience Match** — detected years vs. role requirement
- **Keyword Density** — job keyword hits in resume
- **Format Score** — section headers, bullets, length heuristics

## Database Schema

### `screenings`
`id`, `job_title`, `job_description`, `created_at`

### `candidates`
`id`, `screening_id`, `filename`, `text`, `score`, `ats_score`,
`experience_years`, `location`, `predicted_salary`, `recommendation`,
`strengths` (JSON), `weaknesses` (JSON), `skills_found` (JSON),
`shortlisted` (Boolean), `created_at`

**Indexes:** `score DESC`, `ats_score DESC`, `shortlisted`

## Environment Variables (Optional)

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | `llama3` | Ollama model name |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |

## Troubleshooting

| Problem | Fix |
|---------|-----|
| "Please start Ollama server" | Run `ollama serve` in a terminal |
| Model not found | Run `ollama pull llama3` |
| PDF extraction fails | Ensure PDF is text-based, not a scanned image |
| Slow first run | Embedding model downloads on first use (~90 MB) |
| GitHub analyzer fails | Check internet connection (uses GitHub public API) |

## License

MIT
