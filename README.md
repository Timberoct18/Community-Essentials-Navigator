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
- Continue using the resource finder even when Gemini is not configured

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

## Tech Stack

- Python
- Streamlit
- pandas
- NumPy
- Sentence-BERT through `sentence-transformers`
- Google Gemini API through `google-genai`

## Project Structure

```text
.
|-- app.py                         # Streamlit UI, search logic, RAG flow, and Gemini integration
|-- requirements.txt               # Python dependencies
|-- README.md
|-- .gitignore
|-- .streamlit/
|   |-- config.toml                # Streamlit theme and server settings
|   `-- secrets.toml.example       # Example Gemini secret configuration
`-- data/
    |-- resources.csv              # Pilot resource directory
    `-- DATA_NOTES.md              # Data sources, limitations, and update guidance
```

## Prerequisites

- Python 3.10 or newer is recommended
- `pip`
- Internet access
  - Required to install packages
  - Required the first time the Sentence-BERT model is downloaded
  - Required for Gemini chat responses
- A Gemini API key for the conversational tab

No API key is needed to use keyword or semantic search.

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

The starter resource data is stored in `data/resources.csv`. It currently contains a limited Twin Cities pilot directory.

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

The `last_checked` date means the starter file was assembled or reviewed on that date. It does not prove that a provider confirmed its listing on that date.

See [data/DATA_NOTES.md](data/DATA_NOTES.md) for the data limitations and update guidance.

## Updating the Resource Directory

To add or update a resource:

1. Back up `data/resources.csv`.
2. Preserve the existing column names and required fields.
3. Give each row a unique `id`, for example `FS021`.
4. Use `YYYY-MM-DD` for `last_checked`.
5. Keep unconfirmed fields blank rather than guessing.
6. Update source URLs and verification status based on the actual source.
7. Restart or refresh the Streamlit app so Streamlit's cache can detect the file modification.

The required CSV columns are defined in `app.py` and include:

- `id`
- `name`
- `resource_type`
- `description`
- `address`
- `city`
- `state`
- `zip_code`
- `hours`
- `phone`
- `website_url`
- `notes`
- `source_url`
- `verification_status`
- `last_checked`

The app will report a clear error and stop loading if required columns are missing.

## Streamlit Cloud or Other Deployment

Before deploying, confirm that the host can download the Sentence-BERT model and has enough memory for the package and model.

For Streamlit Community Cloud:

1. Push the project to a public or private GitHub repository.
2. Create a new Streamlit app using `app.py` as the entrypoint.
3. Add the Gemini key in Streamlit's secrets management interface:

   ```toml
   GEMINI_API_KEY = "YOUR_API_KEY_HERE"
   ```

4. Deploy the app.

Do not commit a real key in `.streamlit/secrets.toml` or in repository files. The resource finder can remain available if Gemini configuration is later removed.

## Troubleshooting

### Streamlit cannot find `app.py`

Run the command from the repository root, where `app.py` is located:

```powershell
streamlit run app.py
```

### A package fails to install

Activate the virtual environment, upgrade `pip`, and install from the lock-equivalent requirements:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Semantic search reports a model-loading error

Confirm that packages installed successfully and that the server can access Hugging Face or another configured model source. If the model has never been downloaded, the first semantic search requires internet access.

### Gemini says it is not configured

Create `.streamlit/secrets.toml` from `.streamlit/secrets.toml.example`, set `GEMINI_API_KEY`, and restart Streamlit.

### Gemini requests fail

Check that:

- The API key is valid
- The key has access to Gemini
- The server has internet access
- The configured model is available to the key
- The Google API account and project have the needed API or billing access

### Resource data does not reload

Confirm that `data/resources.csv` uses the expected column names and valid text values. The loader uses the file modification time as part of its Streamlit cache key, so editing or replacing the file should trigger a refresh.

### The app reports missing columns

Compare `resources.csv` with the required-column list in this README or `REQUIRED_COLUMNS` in `app.py`. Add any missing headers without changing existing header names.

## Privacy and Safety

- Do not enter unnecessary personal, financial, medical, immigration, or other sensitive information into the chat.
- The app sends chat context and retrieved resource fields to Gemini when a message is submitted.
- Conversation history is not persisted by the application in a local database.
- Gemini prompts and responses are processed under Google's terms and policies.
- Resource cards are generated from local CSV data, not from invented or fetched response URLs.
- Links and resource details may become outdated; users should contact organizations directly.

## Limitations

- The CSV is a small pilot and does not cover every Twin Cities resource.
- Resource hours and availability can change.
- Keyword search is simple term-based matching, not full NLP analysis.
- Semantic search depends on an external model and can return conceptually similar rather than operationally relevant records.
- Gemini can make mistakes even when grounded in retrieved records.
- The app cannot confirm real-time inventory, appointments, eligibility, or operating status.
- Conversation history lasts only in the current Streamlit session and is reset after a session refresh or restart.

## Repository

- GitHub: `Timberoct18/Community-Essentials-Navigator`
