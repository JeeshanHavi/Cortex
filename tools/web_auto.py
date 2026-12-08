import re
import webbrowser

_ACTIONS = ("visit", "launch", "open", "go to")


def _build_url(site_name):
    """Turn a site name or partial URL into a full https URL.

    Bare names ("twitter", "netflix") are resolved through a web search
    for the official site — many real sites don't live on .com.
    """
    site = site_name.strip().strip(".,;:!?")
    if not site:
        return None
    if re.match(r"^https?://", site, re.IGNORECASE):
        return site
    if "." in site:  # already looks like a domain, e.g. "youtube.com"
        return f"https://{site}"
    try:
        from tools.web_answer import _search
        res = _search(f"{site} official website", limit=1)
        if res and res[0][2].startswith("http"):
            return res[0][2]
    except Exception:
        pass
    return f"https://www.{site}.com"


def web_auto(user):
    query = user.strip().lower()

    if any(action in query for action in _ACTIONS):
        # Take everything after the action keyword as the site name
        site_name = re.split(r"\b(?:visit|launch|open|go to)\b", query, maxsplit=1)[-1]
        url = _build_url(site_name)

        if url:
            try:
                webbrowser.open(url)
                print(f"Opening {url}...")
                return f"Opening {url}..."
            except Exception as e:
                print(f"Error opening the website: {e}")
                return f"Error opening the website: {e}"
        print("Please specify the website to visit.")
        return "Please specify the website to visit."

    print("Invalid command. Please use 'visit', 'launch', or 'open' followed by a website name.")
    return "Invalid command. Please use 'visit', 'launch', or 'open' followed by a website name."
