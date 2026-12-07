"""ImplyVol – superfici di volatilità implicita da opzioni quotate su indici (Eurex, Euronext).

`volsurf` è il package Python dell'app ImplyVol. Nome, versione e crediti sono
definiti solo qui: app Streamlit, report, export e notebook li leggono da questo modulo.
"""
import html as _html
import sys as _sys

__version__ = "1.1.0"  # versionamento semantico: MAJOR.MINOR.PATCH

APP_NAME = "ImplyVol"
APP_TAGLINE = "Superfici di volatilità implicita da opzioni quotate su indici (Eurex, Euronext)"
AUTHOR = "Alessandro Caforio"
AUTHOR_URL = "https://www.linkedin.com/in/alessandrocaforio/"
AUTHOR_NOTE = "con supporto AI"
__license__ = "Apache-2.0"   # testo in LICENSE, crediti e note sui dati di terzi in NOTICE


def stack() -> str:
    """Tecnologie usate, con la versione di Python in esecuzione (es. 'Python 3.14 · Streamlit · Plotly')."""
    return f"Python {_sys.version_info.major}.{_sys.version_info.minor} · Streamlit · Plotly"


def app_label() -> str:
    """Nome e versione, es. 'ImplyVol 1.0.0'."""
    return f"{APP_NAME} {__version__}"


def credits_text() -> str:
    """Nota di credito in testo semplice (una riga)."""
    return f"{app_label()} · {stack()} · Sviluppato da {AUTHOR} ({AUTHOR_NOTE})"


def credits_markdown() -> str:
    """Nota di credito in Markdown, con link al profilo dell'autore."""
    return f"{app_label()} · {stack()} · Sviluppato da [{AUTHOR}]({AUTHOR_URL}) ({AUTHOR_NOTE})"


def credits_html() -> str:
    """Nota di credito in HTML (testo e link senza stile: lo stile è di chi la incorpora)."""
    e = _html.escape
    return (f"{e(app_label())} · {e(stack())} · Sviluppato da "
            f"<a href=\"{e(AUTHOR_URL)}\" target=\"_blank\" rel=\"noopener noreferrer\">{e(AUTHOR)}</a> "
            f"({e(AUTHOR_NOTE)})")
