# Community Essentials Navigator

Community Essentials Navigator is a Streamlit application that helps people in the Twin Cities find food shelves and other food assistance resources.

The application has two ways to search:

- **Find resources** uses keyword or meaning-based semantic search.
- **Ask the Navigator** retrieves relevant records from the local CSV and sends that limited context to Google's Gemini API for a conversational answer.

This is a small, independent pilot directory rather than a complete or real-time source of food assistance information. Before visiting an organization, users should confirm current hours, appointments, eligibility, and availability with the provider.

## Features

- Search resources by organization name, city, ZIP code, services, or free-text terms
- Filter results by city and resource type
- Choose between:
  - **Keyword search**, which ranks matching records by the number of meaningful terms found
  - **Semantic search**, which uses Sentence-BERT and cosine similarity to find results with similar meaning
- View a resource's address, description, hours, phone number, notes, source status, and source links
- Ask follow-up questions in a session-local conversational interface
- Retrieve and display the local resource records that support a Gemini response
- Clear the conversational chat without deleting the local resource data
- Can continue to use the resource finder even when Gemini is not configured

## How It Works

The app loads `data/resources.csv` and creates two text representations of each record:

- `search_text` for case-insensitive keyword matching
- `semantic_text` for Sentence-BERT embeddings

In **Keyword** mode, the app extracts the user's search terms, removes common stop words, and counts matches across the searchable fields. In **Semantic** mode, it uses `sentence-transformers/all-MiniLM-L6-v2` to embed both the user's query and the resource records, then ranks them with cosine similarity. City and resource-type filters are applied before or alongside ranking, and semantic search returns up to five records.

In **Ask the Navigator** mode, the app follows a retrieval-augmented generation (RAG) flow:

1. It combines a short follow-up with the previous user question when needed.
2. It uses semantic search to retrieve up to five relevant resource records.
3. It sends bounded conversation history, the user's question, selected filters, and retrieved CSV fields to Gemini.
4. Gemini receives instructions to use only the supplied records and to clearly state unknown or missing information.
5. The app removes generated URLs from the response and displays the matching resource cards from the local CSV instead.

Chat messages are stored only in Streamlit session state for the duration of the browser session. The app does not use a permanent application database. Requests to Gemini use `store=False`, although Google may still process or log API requests according to its own policies.

## Concepts/Tech Used

- Python
- Streamlit
- pandas
- NumPy
- Sentence-BERT through `sentence-transformers`
- Google Gemini API through `google-genai`

## Run Locally on Windows

Open PowerShell in the project directory, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit normally opens the app in your browser at:

```text
http://localhost:8501
```

If PowerShell prevents virtual-environment activation, enable local scripts for your current Windows user, then activate and rerun the app:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## Run Locally on macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

To stop the server, press `Ctrl+C` in the terminal.

To deactivate the virtual environment later:

```bash
deactivate
```

## Configure Gemini

Gemini configuration is optional for search, but required for the **Ask the Navigator** tab.

### 1. Create a local secrets file

From the project root, copy the example file:

**Windows PowerShell**

```powershell
Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
```

**macOS or Linux**

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

### 2. Add the API key

Edit `.streamlit/secrets.toml` and replace the placeholder:

```toml
GEMINI_API_KEY = "YOUR_API_KEY_HERE"
```

Never commit `.streamlit/secrets.toml` or publish the key in source code, screenshots, chat prompts, or deployment logs. The repository's `.gitignore` excludes this file.

### 3. Restart Streamlit

Stop and restart `streamlit run app.py` after changing the secrets file. The app reads the key from Streamlit's secrets at the start of each rerun.

If Gemini is unavailable or the key is missing, the app shows a configuration or request error in the conversational tab while leaving the resource finder usable.

## Using the Streamlit Site

### Find resources tab

1. Open **Find resources**.
2. Choose **Keyword** or **Semantic** search in the sidebar.
3. Enter a search term, organization name, ZIP code, city, or description of the assistance needed.
4. Optionally limit results by city and resource type.
5. Review the metric cards for the directory size and number of matches.
6. Open organization websites or listing sources directly from a resource card.

Examples:

- `food shelf`
- `groceries in St. Paul`
- `55104`
- `Saturday`
- `meals`
- `mobile distribution`

#### Keyword search

Keyword search matches searchable text such as names, descriptions, addresses, cities, ZIP codes, hours, and notes. It ranks records by the number of meaningful terms found and ignores common words such as "the," "for," "where," and "help."

#### Semantic search

Semantic search tries to find records based on meaning rather than exact spelling or term overlap. It displays a cosine similarity score on each matching card. A higher score indicates a closer match to the user's query within this local model.

The model and resource embeddings are cached by Streamlit after the first load. The first semantic search may take longer while dependencies and model files are initialized.

### Ask the Navigator tab

1. Open **Ask the Navigator**.
2. If Gemini is configured, enter a question in the chat input.
3. Optionally limit retrieval to a city or resource type.
4. Review Gemini's answer and the retrieved resource cards displayed below it.
5. Ask a short follow-up question if needed. The app considers the previous user question for short follow-ups.
6. Use **Clear chat** to remove messages held in the current Streamlit session.

Example questions:

- Which food shelves are in St. Paul?
- Are appointments required?
- What resources are available for a Saturday?
- Tell me about organizations in Minneapolis.
- Which details are missing for this listing?

The assistant is instructed not to invent organizations or facts, but users should still verify all operational details directly with a provider. Gemini answers are not official eligibility determinations or confirmations that food is available now.

## Data

The resource data is stored in `data/resources.csv`. It is a manually maintained Twin Cities pilot directory and is not a complete or real-time source.

Each resource can include:

- A unique resource ID
- Name and resource type
- Description
- Address, city, state, and ZIP code
- Published or listed hours
- Phone number
- Organization and source URLs
- Notes
- Verification/source status
- Last-reviewed date

Source statuses are displayed so users can understand the strength of the listing:

| Status | Meaning |
|---|---|
| `provider_website` | Information comes from the organization's published website |
| `provider_website_and_state_directory` | Information uses both provider and state-directory sources |
| `state_directory_updated_2026_02` | Information comes from a Minnesota state-directory listing |
| `food_group_directory_only` | A directory listing that is not independently provider-confirmed |
| `metro_gis_directory_only` | A regional directory listing that is not independently provider-confirmed |
| `loaves_and_fishes_directory` | A Loaves & Fishes meal-listing directory; confirm current details before visiting |

The `last_checked` date means the listing was assembled or reviewed on that date. It does not prove that a provider confirmed its listing on that date.

See [data/DATA_NOTES.md](data/DATA_NOTES.md) for the data limitations and update guidance.

## Semantic relevance filtering

Semantic search uses the existing all-MiniLM-L6-v2 model and cosine similarity. Results below `SEMANTIC_MIN_SIMILARITY` in `app.py` are removed rather than presented as recommendations. This is a similarity cutoff, not a probability or confidence score.

Weak or ambiguous chatbot questions receive no resource records, and Gemini is instructed not to invent recommendations.

Irrelevant requests are rejected with a lightweight domain check for food-assistance terms rather than a growing list of unrelated topics. Ambiguous requests such as "Help me" or "Food" are handled separately.

For appointment-specific questions, the application distinguishes required, recommended, walk-in, and unknown information using only published hours and notes. Unknown appointment details are not described as requirements.

## Tests and retrieval evaluation

Install dependencies and run the test suite:

```powershell
python -m pytest
```

Run the offline retrieval evaluation:

```powershell
python evaluate_retrieval.py
```

The evaluation does not require Gemini or an API key. Detailed per-query results are written to `retrieval_evaluation_results.csv`.
