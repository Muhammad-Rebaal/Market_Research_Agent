# Market Research Agent

An AI-powered market research tool built with **Google ADK** (Agent Development Kit) and **Gemini**. Give it any industry or market and it generates a comprehensive research report covering market size, competitors, and trends.

## How It Works

The agent uses a multi-agent pipeline under the hood:

1. **Three specialist agents** (Market Size, Competitor, and Trend analysts) research the topic **in parallel**
2. A **Report Synthesizer** combines their findings into a single executive briefing
3. **Input & output guardrails** block harmful queries and filter sensitive data

## Setup

### 1. Get a Gemini API Key

Go to **https://aistudio.google.com/apikey**, sign in, and create a free API key.

### 2. Install Dependencies

```bash
python -m venv venv
venv\Scripts\activate          # Windows
 source venv/bin/activate     # Mac / Linux

pip install -r requirements.txt
```

### 3. Configure Your API Key

```bash
copy .env.example .env         # Windows
cp .env.example .env         # Mac / Linux
```

Open `.env` and replace the placeholder with your actual key:

```
GOOGLE_API_KEY=your_key_here
```

### 4. Run

```bash
python main.py "electric vehicles"
python main.py "AI chatbots market"
python main.py                     # prompts for input
```

## Project Structure

```
Market_Research_Agent/
├── main.py                        # CLI entry point
├── requirements.txt               # Dependencies
├── .env.example                   # API key template
└── market_research_agent/
    ├── __init__.py
    ├── agent.py                   # Agent definitions & pipeline
    ├── tools.py                   # Custom tools for each analyst
    └── guardrails.py              # Input & output safety callbacks
```

