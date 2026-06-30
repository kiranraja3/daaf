import re

def sanitize_text(text: str) -> str:
    """
    Cleans raw text inputs by removing HTML tags and excessive whitespace.
    """
    # Remove HTML tags
    clean = re.compile('<.*?>')
    text = re.sub(clean, '', text)
    # Normalize whitespace
    text = " ".join(text.split())
    return text

def format_interactive_elements(elements_text: str) -> str:
    """
    Formats user-entered bot options into a markdown structure for the LLM.
    """
    if not elements_text.strip():
        return ""
    
    # Split by common delimiters (newline, comma)
    options = [opt.strip() for opt in re.split(r'[\n,]', elements_text) if opt.strip()]
    formatted = "[Target System presented options: "
    formatted += ", ".join([f"{i+1}. {opt}" for i, opt in enumerate(options)])
    formatted += "]"
    return formatted
