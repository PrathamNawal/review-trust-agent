"""API keys, per visitor.

A hosted Streamlit app is one process shared by everyone using it, so a key a visitor types must
never go into os.environ or any other module-level state, and no key is ever written back into a
text box. Visitor keys live in that visitor's st.session_state. The host may still provide keys
through the environment, Streamlit secrets or a local .env; those are used but never displayed.
"""

import os
from pathlib import Path

VISITOR_KEYS = "visitor_api_keys"


def set_visitor_key(env_name, value):
    """Remember, or forget, the key this visitor typed."""
    import streamlit as st

    keys = st.session_state.setdefault(VISITOR_KEYS, {})
    if value:
        keys[env_name] = value
    else:
        keys.pop(env_name, None)


def _visitor_key(env_name):
    try:
        import streamlit as st

        return st.session_state.get(VISITOR_KEYS, {}).get(env_name)
    except Exception:  # scripts and tests run without Streamlit
        return None


def host_key(env_name):
    """A key the person running the app supplied. Never show this value to a visitor."""
    key = os.environ.get(env_name)
    if key:
        return key
    try:
        import streamlit as st

        key = st.secrets.get(env_name)
        if key:
            return key
    except Exception:
        pass
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith(f"{env_name}="):
                return stripped.split("=", 1)[1].strip().strip("\"'") or None
    return None


def get_key(env_name):
    return _visitor_key(env_name) or host_key(env_name)
