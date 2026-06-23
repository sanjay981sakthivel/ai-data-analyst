# AI Data Analyst — Marketing Intelligence Tool

An AI-powered marketing data analyst built with **Python**, **Streamlit**, and **Azure OpenAI** that enables natural-language querying of marketing datasets, auto-computes KPIs, and returns AI-driven insights with actionable recommendations.

## Features

- **Natural-Language Querying** — Ask questions about your marketing data in plain English
- **Auto-Computed KPIs** — Automatically calculates CTR, CPC, CVR, ROAS, VTR from your dataset
- **Intelligent Entity Detection** — Detects campaigns, platforms, or channels from your question and filters data accordingly
- **Subset Metric Isolation** — When querying a specific entity, only the relevant subset metrics are used for accurate analysis
- **AI-Driven Insights** — Returns structured analysis with headline KPIs, interpretation, patterns, and actionable recommendations

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit |
| AI/LLM | Azure OpenAI (GPT) |
| Data Processing | Pandas, NumPy |
| Language | Python 3.10+ |

## How It Works

1. **Upload** a marketing dataset (Excel format) containing campaign performance data
2. The app **auto-detects numeric columns** and computes global KPIs (CTR, CPC, CVR, ROAS, VTR)
3. **Ask a question** in natural language (e.g., "How did Facebook perform?" or "Show me Google Ads results")
4. The app **detects entities** in your question and filters the dataset to the relevant subset
5. **Azure OpenAI** analyzes the metrics and returns structured insights with recommendations

## Architecture

```
User Query
    │
    ▼
Entity Detection (regex patterns)
    │
    ├── Entity Found → Subset Filtering → Compute Subset Metrics
    │                                            │
    └── No Entity → Use Global Metrics           │
                        │                         │
                        ▼                         ▼
                 Build AI Context (metrics + structural preview)
                        │
                        ▼
                 Azure OpenAI API Call
                        │
                        ▼
                 Structured AI Insights
```

## Setup

### Prerequisites

- Python 3.10 or higher
- Azure OpenAI API access

### Installation

1. Clone the repository:
```bash
git clone https://github.com/sanjay981sakthivel/ai-data-analyst.git
cd ai-data-analyst
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file using the template:
```bash
cp .env.example .env
```

4. Add your Azure OpenAI credentials to the `.env` file.

5. Run the app:
```bash
streamlit run app.py
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `AZURE_OPENAI_API_KEY` | Your Azure OpenAI API key |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI endpoint URL |
| `AZURE_OPENAI_DEPLOYMENT` | Model deployment name |
| `AZURE_OPENAI_API_VERSION` | API version (e.g., 2024-02-01) |

## Sample Questions

- "What is the overall performance?"
- "How did Facebook perform?"
- "Show me Google Ads results"
- "Performance of Display campaigns"
- "What is the CTR?"

## Dataset Format

The app works best with marketing datasets containing columns like:

- `Impressions`, `Clicks`, `Spend`, `Conversions`, `Revenue`, `Video Views`
- Categorical columns for platforms, campaigns, or channels (e.g., `Platform`, `Campaign Name`, `Channel`)

## Screenshots

*Coming soon*

## Author

**Sanjay Sakthivel**
- [LinkedIn](https://www.linkedin.com/in/sanjay-sakthivel)
- [GitHub](https://github.com/sanjay981sakthivel)

## License

This project is open source and available under the [MIT License](LICENSE).
