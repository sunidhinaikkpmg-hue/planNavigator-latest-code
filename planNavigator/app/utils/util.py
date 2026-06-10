import re


def extract_user_id(query: str) -> str | None:
    """Extract a user ID token from a natural-language query string."""
    match = re.search(r"user[_\s]*(?:id)?[_\s]*[:=]?\s*(\w+)", query, re.IGNORECASE)
    return match.group(1) if match else None


def sanitize_sql(raw: str) -> str:
    """Strip markdown fences and leading/trailing whitespace from an LLM SQL output."""
    clean = raw.strip()
    clean = re.sub(r"```sql|```", "", clean).strip()
    return clean
