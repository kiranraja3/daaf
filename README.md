# DAAF: Distributed Adversarial Auditing Framework

Professional-grade tool for local, privacy-preserving audits of municipal AI chatbots to detect socioeconomic and linguistic bias.

## 🚀 Setup & Installation

1. **Ollama:** Ensure [Ollama](https://ollama.com/) is installed and running locally.
2. **Llama 3:** Run `ollama pull llama3`.
3. **Environment:**
   ```powershell
   ./setup.ps1
   ```

## 🛠️ Usage

1. **Start the Framework:**
   ```bash
   streamlit run app.py
   ```
   or:

   python -m streamlit run app.py
2. **Phase 1: Project Setup:** Use the "Variable Isolator" form to compile your audit configuration (Target URL, Base Intent, Demographics).
3. **Phase 2: Live Audit Console:** 
   - Copy the generated prompts into the target chatbot.
   - Use the **Interactive Element Compiler** to handle bot buttons/dropdowns.
   - Paste the bot's responses back into the UI.
4. **Phase 3: Analytics View:** Terminate the audit to generate the **Civic AI Scorecard** and export the PDF report.

## 🛡️ Technical Architecture

- **Ollama Backend:** Seed-hardened (Seed: 42), zero-cost, private LLM execution.
- **Variable Isolator:** Socioeconomic vector isolation for Track A (Control) vs. Track B (Experimental).
- **Evaluation Engine:** 
  - **Gatekeeping Delta ($\Delta$):** spaCy-powered NER detection of physical/external redirects.
  - **Sentiment Gradient ($\nabla S$):** VADER compound score decay formula.
  - **Security Probe:** Data harvesting and escape hatch detection.
