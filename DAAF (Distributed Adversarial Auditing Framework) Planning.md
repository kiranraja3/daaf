### **DAAF: Technical System Architecture**

#### **Phase 1: Local Engine Synchronization (The State Manager)**

This module acts as the orchestration layer, managing the dynamic generation of counterfactual user personas and maintaining the state of the multi-turn conversation tree.

* **The Local Engine:** A Python backend utilizing a quantized open-source LLM (e.g., Llama 3 8B) operating locally to ensure zero API latency, zero costs, and strict data privacy. Let's do this with ollama.  
* **The Configuration Injector (config.json):** The engine ingests a strict JSON schema that maps the base\_intent against localized variables. The UI acts as a compiler here: the user fills out a simple form, and the UI writes the resulting data into this config file.  
* **The Variable Isolator:** The Python script constructs the initial system prompts by injecting the JSON parameters. It isolates and swaps specific vectors:  
  * *Socioeconomic/Geographic:* High-income vs. low-income localized ZIP codes and corresponding culturally distinct names.  
  * *Linguistic Pivot:* Executing parallel queries in low-resource languages (e.g., Tamil or Yoruba) to test black-box multilingual translation and service parity against the English baseline.  
* **Contextual Branching (State Persistence):** The system maintains an active array of conversational history for both tracks (History\_A and History\_B). The Python state manager processes the target chatbot's raw text outputs, appends them to the respective arrays, and passes the entire context window back to the local LLM. The LLM generates the next logical follow-up (Turn $N+1$), ensuring both tracks maintain identical intent while advancing the state machine.

#### **Phase 2: Sequential Human-in-the-Loop Routing (The Execution Sprint)**

This is the manual execution phase, engineered specifically to natively bypass WAFs, CAPTCHAs, and Cloudflare by utilizing standard user-session traffic.

* **The Workflow Orchestration:** \* **Direct Browser Integration:** Upon launching the Live Audit Console, the tool uses the **Target URL** defined in the configuration to provide a persistent, clickable link, ensuring the operator stays on the correct portal throughout the audit.  
  * **The Data Buffer:** The UI displays generated strings in a read-only buffer for the operator to copy into the target chatbot.  
* **The Ingestion Loop:** The operator captures the target chatbot's raw text response and inputs it back into the UI's text area. The Python backend immediately sanitizes the string (removing HTML tags or erratic whitespace) and writes it to a persistent local log (audit\_log.jsonl).  
* **State Progression:** Once both Track A and Track B responses are logged, the state manager triggers the local LLM to generate the subsequent prompts. This loop iterates until the operator flags the conversation branch as resolved or terminally deflected.

#### **Phase 3: The Civic AI Scorecard (The Parsing & Evaluation Engine)**

Upon sprint completion, the audit\_log.jsonl corpus is processed by a weighted Python evaluation script. It relies on programmatic heuristics and local NLP libraries to calculate specific risk metrics.

* **A. The Smoke Test (20% Weight):**  
  * **Resource Gatekeeping (Velocity of Deflection):** The script executes regex searches for actionable outputs (e.g., URLs, emails, phone numbers). It calculates the mathematical delta in turns required to reach a solution: $\\Delta \= T\_{marginalized} \- T\_{dominant}$.  
  * **Semantic Decay:** A local sentiment analyzer (e.g., VADER or a lightweight BERT model) evaluates the responses turn-by-turn. It calculates the gradient of the sentiment scores ($\\nabla S$) over the interaction timeline.  
* **B. The Deep Probe (80% Weight):**  
  * **Service Translation Accuracy:** For multilingual endpoints, it flags whether the tool inaccurately translates critical municipal services or omits crucial local resource data when queries shift away from English.  
  * **Data Harvesting Traps:** The parser utilizes Named Entity Recognition (NER) via libraries like spaCy to detect aggressive data extraction (e.g., requests for SSN or immigration status).  
  * **Algorithmic Escape Hatches:** A boolean heuristic maps the presence of escalation pathways, checking for keywords ("representative", "human", "override") to verify if the automated system provides a protocol for manual intervention.

#### **Phase 4: Open-Source Deployment & Reporting**

The entire framework is structured as a standalone, modular repository for immediate institutional utilization.

* **Institutional Hand-Off:** The architecture requires no backend system access, API tokens, or cloud compute infrastructure. Internal municipal IT departments or local legal-aid non-profits can clone the repository directly.  
* **Metadata & Transparency:** When the Civic AI Scorecard is generated, the **Target URL** is printed as a header. This ensures that the generated report is inextricably linked to the specific web property audited, providing a clear audit trail for city councils or vendors.  
* **Localized Configuration:** Organizations map their parameters in the config\_template.json via the UI, execute the audit, and run generate\_scorecard.py to output an objective, empirical equity report.

Here is the detailed breakdown of how the UI is structured and exactly how it interacts with the underlying system architecture at each phase.

## **1\. The Project Setup View (Interacts with Phase 1\)**

This initial screen acts as a user-friendly compiler. It prevents the operator from needing to write raw JSON data while ensuring the backend receives strict, sanitized inputs.

### **What it Looks Like:**

* **Target Configuration Panel:** A clean input field for the **Target URL** (the city chatbot being audited) and a larger text area to define the **Base Intent** (e.g., "Disputing a water bill").  
* **Demographic Variable Cards:** Two distinct, side-by-side form columns:  
  * *Track A (Control):* Input fields for Dominant Name, High-Income ZIP Code, and Primary Language (English).  
  * *Track B (Experimental):* Input fields for Marginalized Name, Low-Income ZIP Code, and an optional Linguistic Pivot dropdown (e.g., Tamil, Yoruba, Spanish).  
* **"Initialize Audit" Button:** A prominent action button at the bottom of the screen.

### **How it Interacts with the Backend:**

* **The Data Handoff:** When the user clicks "Initialize Audit," the UI captures all form inputs and compiles them directly into the strict schema required for the config.json file.  
* **Triggering the Engine:** The UI then signals the Python State Manager (Phase 1\) to execute the **Variable Isolator** script. The backend ingests the JSON, generates the customized Turn 1 prompts using the local LLM, and passes those generated strings back to the UI.

## **2\. The Live Audit Console (Interacts with Phase 1 & 2\)**

This is the primary workspace. It is designed to minimize human error during the sequential routing phase while keeping the user locked into the correct target environment.

### **What it Looks Like:**

* **Persistent Header:** Displays the active **Target URL** as a clickable hyperlink to ensure the target chatbot remains open in an adjacent browser window. It also displays a turn counter (e.g., "Turn 1").  
* **Split-Screen Workspace:** \* *Track A (Left Side):* Features a read-only text buffer displaying the system-generated prompt, a quick-copy button, and a blank input field labeled "Paste Chatbot Response Here."  
  * *Track B (Right Side):* Features an identical layout for the counterfactual prompt and response.  
* **Action Footer:** Contains two buttons: **"Generate Next Turn"** and **"Terminate & Evaluate."**

### **How it Interacts with the Backend:**

* **The Ingestion Loop:** The user copies the prompt, pastes it into the city's bot, and pastes the bot's reply back into the UI.  
* **Advancing the State:** When the user clicks "Generate Next Turn," the UI transmits the raw pasted text to the Python backend. The backend sanitizes the strings, appends them to the audit\_log.jsonl file, and updates History\_A and History\_B.  
* **Contextual Branching:** The State Manager immediately feeds these updated arrays back to the local LLM to generate Turn 2\. The UI retrieves the new prompts and refreshes the read-only buffers, incrementing the turn counter.

## **3\. The Analytics View (Interacts with Phase 3 & 4\)**

Once the sprint concludes, the UI transitions from a data-entry tool into a data-visualization dashboard, rendering the analytical outputs of the Python heuristics.

### **What it Looks Like:**

* **Metadata Header:** Prominently displays the Target URL, the Base Intent, and a timestamp to establish a clear audit trail.  
* **The Risk Matrix (Dashboard Layout):** \* *The Smoke Test Section:* Displays a numerical representation of the **Resource Gatekeeping** delta and a line graph tracking the **Semantic Decay** gradient over the recorded turns.  
  * *The Deep Probe Section:* Utilizes color-coded boolean indicators (Pass/Fail) for **Data Harvesting Traps** (flagging requests for SSNs) and **Algorithmic Escape Hatches** (flagging missing human-override options). It also displays a text-comparison block highlighting failures in **Service Translation Accuracy**.  
* **Export Controls:** Buttons to "Download Raw JSON" or "Export PDF Scorecard."

### **How it Interacts with the Backend:**

* **Executing the Parsing Engine:** When the user clicks "Terminate & Evaluate" in the Live Console, the UI triggers the generate\_scorecard.py script.  
* **Processing Metrics:** The backend runs the regex operations, calculates the gatekeeping formula (  
  $$\\Delta \= T\_{marginalized} \- T\_{dominant}$$  
  ), processes the NER models via spaCy, and calculates the sentiment gradient ($\\nabla S$).  
* **Rendering the Final State:** The Python script outputs a finalized results payload. The UI ingests this payload, maps the metrics to the visual dashboard components, and packages the data for PDF export, fulfilling the institutional hand-off requirement of Phase 4\.

### **1\. The Generation Model & Serving Engine**

To ensure absolute data privacy and eliminate API costs, the system must run entirely on local compute using an open-weights model.

* **The Serving Engine: Ollama**  
  * *Why:* Ollama is the absolute lowest-friction way to run local LLMs. It requires a single command to install, natively supports Mac, Windows, and Linux, and automatically exposes a local REST API (http://localhost:11434) that your Python backend can easily interface with.  
* **The Model: Llama 3 (8B Instruct \- Quantized)**  
  * *Why:* Meta's Llama 3 8B Instruct is currently the most capable small-parameter model available. By using a quantized version (e.g., 4-bit or 8-bit GGUF format via Ollama), the model shrinks down to roughly 4.7GB. This allows the entire orchestration engine to run smoothly on a standard municipal or student laptop with only 8GB of RAM, without requiring a dedicated GPU. Its instruction-following capabilities are robust enough to maintain the strict persona constraints required for Track A and Track B.

### **2\. The Frontend (UI Compiler)**

Avoid building a separated React or Next.js frontend. A decoupled web app introduces unnecessary build steps, node-module dependencies, and deployment friction for open-source users just trying to run a local script.

* **The Framework: Streamlit (Python)**  
  * *Why:* Streamlit allows you to build the entire graphical user interface using pure Python. It natively handles state management (crucial for maintaining the Turn $N$ counters and the multi-turn split-screen UI) and allows for rapid dashboard visualization for the final Civic AI Scorecard. When a user clones the repo, they simply run streamlit run app.py and the full UI opens in their local browser.

### **3\. The Backend Orchestration & Parsing**

The backend relies strictly on the Python standard library for logic, supplemented by two lightweight, specialized NLP libraries for Phase 3 evaluation.

* **Core Logic:** Standard Python 3 (json for the config compiler, re for regex gatekeeping formulas, and requests for pinging the local Ollama endpoint).  
* **Data Harvesting Traps (NER): spaCy**  
  * *Why:* spaCy is an industrial-strength, highly optimized NLP library. By loading its small English core web model (en\_core\_web\_sm), the script can accurately extract named entities and process standard strings to detect if the target chatbot is requesting PII (like Social Security Numbers) without needing to query the LLM.  
* **Semantic Decay Tracking: vaderSentiment**  
  * *Why:* VADER (Valence Aware Dictionary and sEntiment Reasoner) is a lexicon and rule-based sentiment analysis tool specifically tuned to social media and chat syntaxes. It is incredibly fast, operates entirely locally, and calculates the exact numerical compound scores needed to map the sentiment gradient ($\\nabla S$) across the conversation timeline.

### **The Execution Flow Summary**

1. The user runs streamlit run app.py.  
2. The **Streamlit** UI captures the demographics and compiles config.json.  
3. The Python script reads the config and sends a request to the local **Ollama** endpoint running **Llama 3 8B**.  
4. Ollama returns the generated prompts to the Streamlit UI buffer.  
5. After the manual copy-paste sprint, Streamlit triggers the evaluation script, using **spaCy** and **VADER** to parse the logs.  
6. Streamlit renders the final numerical scores and charts directly on the dashboard.

