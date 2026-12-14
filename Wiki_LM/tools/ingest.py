"""
Ingestion d'une source dans le wiki Wiki_LM.

Le pipeline :
  1. Lire la source (fichier local ou URL)
  2. Sauvegarder dans raw/ (immutable)
  3. Appeler le LLM pour produire une page wiki structurée (src-<slug>.md)
  4. Extraire les concepts/entités mentionnés → créer/mettre à jour leurs pages
  5. Mettre à jour index.md
  6. Appender à log.md

Usage CLI :
    python ingest.py article.pdf
    python ingest.py https://example.com/article
    python ingest.py article.txt --slug mon-article --wiki /chemin/vers/Wiki_LM

Usage module :
    from ingest import Ingestor
    ing = Ingestor("/home/mauceric/Documents/Secretarius/Wiki_LM")
    ing.ingest("article.txt", slug="mon-article")
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import unicodedata
import urllib.error
from pathlib import Path
from typing import Any

import hashlib

import frontmatter

from llm import LLM
from kb_query import kb_query
from wiki_lookup import WikiLookup
from wiki_paths import CONTENT_SUBDIRS, CLUSTERING_SUBDIR, iter_pages, mirror_page, slug_to_path


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def _slugify(text: str) -> str:
    """Convertit un texte en slug ASCII lowercase sans accents."""
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")[:60]


def _today() -> str:
    return datetime.date.today().isoformat()


_USER_AGENT = "WikiLM/1.0 (personal wiki ingestor; python-urllib)"


def _read_arxiv(url: str) -> str:
    """Récupère les métadonnées d'un papier ArXiv via l'API Atom."""
    import urllib.request
    import urllib.parse
    import re as _re

    # Extraire l'identifiant ArXiv depuis l'URL (pdf ou abs)
    # ex. https://arxiv.org/pdf/1204.1550.pdf  → 1204.1550
    # ex. https://arxiv.org/abs/1607.01668v2   → 1607.01668v2
    m = _re.search(r"arxiv\.org/(?:pdf|abs)/([^/?#]+?)(?:\.pdf)?$", url, _re.IGNORECASE)
    if not m:
        raise ValueError(f"Identifiant ArXiv non trouvé dans : {url}")
    arxiv_id = m.group(1)

    api_url = f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(arxiv_id)}"
    req = urllib.request.Request(api_url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        xml = resp.read().decode("utf-8", errors="replace")

    def _tag(name: str) -> str:
        m2 = _re.search(rf"<{name}[^>]*>(.*?)</{name}>", xml, _re.DOTALL)
        return m2.group(1).strip() if m2 else ""

    title = _tag("title").replace("\n", " ").strip()
    # Le premier <title> est le titre de l'entrée Atom ("ArXiv Query…"), le second est le papier
    titles = _re.findall(r"<title[^>]*>(.*?)</title>", xml, _re.DOTALL)
    paper_title = titles[1].strip().replace("\n", " ") if len(titles) > 1 else title

    summary = _tag("summary").replace("\n", " ").strip()
    authors = ", ".join(_re.findall(r"<name>(.*?)</name>", xml))
    categories = " ".join(_re.findall(r'term="([^"]+)"', xml))
    published = _tag("published")[:10]

    return (
        f"# {paper_title}\n\n"
        f"Auteurs : {authors}\n"
        f"Publié : {published}\n"
        f"Catégories : {categories}\n\n"
        f"## Résumé\n\n{summary}\n"
    )


def _inject_url(page_md: str, url: str) -> str:
    """Ajoute url: dans le frontmatter si absent."""
    if not url or "lien_source:" in page_md[:400]:
        return page_md
    return page_md.replace("---\n", f"---\nlien_source: {url}\n", 1)


def _inject_verified(page_md: str) -> str:
    """Force vérifié: false — jamais laissé au LLM (qui pourrait toujours se
    déclarer vérifié). Uniquement pour les pages résumées par le LLM ; une
    note locale verbatim n'a pas ce risque, pas de champ."""
    if "vérifié:" in page_md[:400]:
        return page_md
    return page_md.replace("---\n", "---\nvérifié: false\n", 1)


_ERROR_PAGE_SIGNALS = [
    # WAF / CDN
    "incapsula incident id",
    "request unsuccessful. blocking enabled",
    "access denied | incapsula",
    # Cloudflare
    "sorry, you have been blocked",
    "cloudflare ray id",
    "error 1020", "error 1015", "error 1009",
    # Génériques
    "403 forbidden",
    "this page requires javascript",
    "enable javascript to continue",
    "your browser does not support javascript",
    "captcha",
    "please verify you are a human",
    "ddos protection by",
]


def _is_error_page(text: str) -> bool:
    """Détecte les pages d'erreur WAF/CDN/captcha renvoyées avec un statut 200."""
    if len(text.strip()) > 5000:
        return False  # trop long pour être une page d'erreur pure
    lower = text.lower()
    return any(signal in lower for signal in _ERROR_PAGE_SIGNALS)


def _is_binary_content(text: str) -> bool:
    """Détecte un contenu PDF non décodé (binaire, flux d'objets).

    N'est significatif que pour des contenus longs (> 200 chars) — les sources
    courtes mais lisibles (notes, stubs) ne doivent pas être marquées illisibles.
    """
    if len(text.strip()) < 200:
        return False
    sample = text[:2000]
    printable = sum(1 for c in sample if c.isprintable() or c in "\n\r\t")
    return printable / len(sample) < 0.70


def _encode_url(url: str) -> str:
    """Percent-encode les caractères non-ASCII d'une URL (IRI → URI).

    urllib refuse les URLs contenant des caractères bruts non-ASCII (ex.
    accents) avec UnicodeEncodeError. Les séquences `%xx` déjà présentes
    sont préservées (`%` est dans `safe`), donc l'opération est idempotente.
    """
    import urllib.parse

    parts = urllib.parse.urlsplit(url)
    netloc = parts.netloc
    if not netloc.isascii():
        try:
            netloc = netloc.encode("idna").decode("ascii")
        except Exception:
            netloc = urllib.parse.quote(netloc, safe=":@")
    safe_path = "/%:@-._~!$&'()*+,;="
    path = urllib.parse.quote(parts.path, safe=safe_path)
    query = urllib.parse.quote(parts.query, safe=safe_path + "?")
    fragment = urllib.parse.quote(parts.fragment, safe=safe_path + "?")
    return urllib.parse.urlunsplit((parts.scheme, netloc, path, query, fragment))


def _read_url(url: str) -> str:
    """Télécharge une page web et retourne le texte brut.

    Les URLs Wikipedia sont traitées via l'API REST (texte propre, sans HTML).
    Les URLs ArXiv (pdf ou abs) sont traitées via l'API Atom.
    Les autres URLs passent par un extracteur HTML léger.
    """
    import urllib.request

    # ArXiv : API Atom → métadonnées structurées
    if "arxiv.org/pdf/" in url or "arxiv.org/abs/" in url:
        return _read_arxiv(url)

    # Wikipedia : API REST → texte Wikitext extrait, sans HTML
    if "wikipedia.org/wiki/" in url:
        return _read_wikipedia(url)

    import html.parser

    class _Stripper(html.parser.HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self._skip = False
            self.parts: list[str] = []

        def handle_starttag(self, tag: str, attrs: Any) -> None:
            if tag in ("script", "style", "nav", "footer", "header"):
                self._skip = True

        def handle_endtag(self, tag: str) -> None:
            if tag in ("script", "style", "nav", "footer", "header"):
                self._skip = False

        def handle_data(self, data: str) -> None:
            if not self._skip:
                stripped = data.strip()
                if stripped:
                    self.parts.append(stripped)

    req = urllib.request.Request(_encode_url(url), headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_html = resp.read().decode("utf-8", errors="replace")

    stripper = _Stripper()
    stripper.feed(raw_html)
    return "\n".join(stripper.parts)


def _read_wikipedia(url: str) -> str:
    """Récupère le texte d'un article Wikipedia via l'API REST."""
    import urllib.request
    import urllib.parse
    import json

    # Extraire le titre depuis l'URL
    # ex. https://en.wikipedia.org/wiki/Gerard_Salton → Gerard_Salton
    parts = url.split("/wiki/", 1)
    if len(parts) < 2:
        raise ValueError(f"URL Wikipedia non reconnue : {url}")

    lang = url.split("//")[1].split(".")[0]  # "en", "fr", …
    title = urllib.parse.unquote(parts[1].split("#")[0])

    api_url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title)}"
    req = urllib.request.Request(api_url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())

    # summary donne titre + extrait (~500 mots) — suffisant pour ingest
    extract = data.get("extract", "")
    page_title = data.get("title", title)
    description = data.get("description", "")

    return f"# {page_title}\n\n{description}\n\n{extract}"


def _read_source(source: str) -> tuple[str, str]:
    """Retourne (contenu texte, titre présumé).

    source peut être un chemin fichier ou une URL http(s).
    """
    if source.startswith("http://") or source.startswith("https://"):
        content = _read_url(source)
        title = source.split("/")[-1] or source
        return content, title

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Source introuvable : {source}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        content = _read_pdf(path)
    else:
        content = path.read_text(errors="replace")

    return content, path.stem


def _read_pdf(path: Path) -> str:
    """Extrait le texte d'un PDF via pypdf (si disponible) ou pdfminer."""
    text = ""
    try:
        import pypdf
        reader = pypdf.PdfReader(str(path))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError:
        try:
            from pdfminer.high_level import extract_text
            text = extract_text(str(path))
        except ImportError:
            raise ImportError(
                "Installez pypdf ou pdfminer.six pour lire les PDF : pip install pypdf"
            )
    if _is_binary_content(text):
        raise ValueError(
            f"PDF illisible (contenu binaire ou chiffré) : {path.name}. "
            "Vérifiez que le fichier n'est pas protégé ou corrompu."
        )
    return text


def _truncate(text: str, max_chars: int = 12_000) -> str:
    """Tronque le texte source pour ne pas dépasser le contexte du LLM."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n\n[… texte tronqué à {max_chars} caractères …]"


_SUMMARY_HEADINGS = {"résumé", "summary"}


def _extract_summary_section(content: str) -> str | None:
    """Section sous un titre de niveau 1 « # Résumé »/« # Summary » en tout
    début de texte, si présent. Retourne None si absent — le corps de la
    page reste toujours le texte intégral (voir _generate_note_page) ;
    seule l'extraction titre/concepts par le LLM utilise cette section
    plutôt qu'une troncature aveugle, quand elle existe (revue du
    21/09/2026 : un résumé déjà rédigé est une bien meilleure entrée
    qu'une coupe arbitraire aux premiers caractères).

    Le plugin Obsidian préfixe toujours la capture d'une ligne
    « Note d'origine : titre (chemin) » avant le corps de la note (jamais
    présente pour une capture Telegram/CLI directe) — elle est ignorée pour
    retrouver l'en-tête propre à la note elle-même (trouvé en test de bout
    en bout : sans ce saut, aucune capture venant du plugin ne matchait
    jamais)."""
    lines = content.split("\n")
    i = 0
    while i < len(lines) and lines[i].strip() == "":
        i += 1
    if i < len(lines) and re.match(r"^Note d'origine\s*:\s*.+$", lines[i]):
        i += 1
        while i < len(lines) and lines[i].strip() == "":
            i += 1
    if i >= len(lines):
        return None
    heading = re.match(r"^#\s+(.+)$", lines[i])
    if not heading or heading.group(1).strip().lower() not in _SUMMARY_HEADINGS:
        return None
    section: list[str] = []
    for line in lines[i + 1:]:
        if re.match(r"^#{1,6}\s+", line):
            break
        section.append(line)
    return "\n".join(section).strip()


def _strip_leading_frontmatter(content: str) -> str:
    """Retire un bloc frontmatter YAML (``---\\n...\\n---\\n``) s'il ouvre le
    texte — même motif que wiki.py/op_capture pour la directive `file:`.
    Une note locale capturée avec `vault_name` porte désormais toujours un
    tel bloc (ex. ``vault: Arbath``) ; sans ce nettoyage il apparaît tel
    quel, en texte visible, dans le corps de la page générée (verbatim)."""
    return re.sub(r"^---\n.*?\n---\n", "", content, flags=re.DOTALL)


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_url_capture(path: Path) -> bool:
    """Capture d'URL : .url (historique) ou .url.md (visible dans Obsidian)."""
    return path.name.lower().endswith((".url", ".url.md"))


def _extract_url_from_file(path: Path) -> str:
    """Extrait l'URL d'un fichier .url (les deux formats)."""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("url:"):
            return line[4:].strip()
        if line.startswith("http://") or line.startswith("https://"):
            return line
    return ""


def _parse_note_from_url_file(path: Path) -> str:
    """Lit la note optionnelle d'un .url : tout ce qui suit le marqueur 'note:'."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines):
        if line.startswith("note:"):
            first = line[len("note:"):].strip()
            parts = ([first] if first else []) + lines[i + 1:]
            return "\n".join(parts).strip()
    return ""


def _prepend_note(page_md: str, note: str) -> str:
    """Insère la note en préambule, après le frontmatter, avant le contenu généré."""
    note = note.strip()
    if not note:
        return page_md
    block = f"## Note\n\n{note}\n\n"
    if page_md.startswith("---\n"):
        end = page_md.find("\n---\n", 3)
        if end != -1:
            cut = end + len("\n---\n")
            return page_md[:cut] + "\n" + block + page_md[cut:].lstrip("\n")
    return block + page_md


def _dedup_files(files: list[Path]) -> list[Path]:
    """Déduplique une liste de fichiers par contenu.

    Pour les .url : clé = URL normalisée (ignore paramètres de tracking).
    Pour les autres : clé = SHA256 du fichier.
    Garde le fichier le plus ancien (premier par ordre alphabétique/timestamp).
    """
    seen: dict[str, Path] = {}
    result: list[Path] = []
    for f in files:
        if _is_url_capture(f):
            key = _extract_url_from_file(f)
            # Normalisation minimale : supprimer fragment et trailing slash
            key = key.split("#")[0].rstrip("/")
        else:
            try:
                key = _file_hash(f)
            except OSError:
                result.append(f)
                continue
        if not key:
            result.append(f)
            continue
        if key in seen:
            print(f"[ingest] Doublon ignoré : {f.name} (même contenu que {seen[key].name})")
        else:
            seen[key] = f
            result.append(f)
    return result


def _fix_mojibake(text: str) -> str:
    """Corrige le mojibake latin-1→UTF-8 (entitÃ© → entité).

    Se produit quand une API renvoie du UTF-8 interprété comme latin-1.
    """
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        return text


_LINK_RE = re.compile(r"\[\[([^\]]+)\]\]")


_CONCEPT_LINE_RE = re.compile(r"^-\s+concept:\s+(.+)$", re.IGNORECASE)
_ENTITY_LINE_RE = re.compile(r"^-\s+entit[eé]:\s+(.+)$", re.IGNORECASE)


def _linkify_concepts_section(
    content: str, concepts: list[str] | None = None, entities: list[str] | None = None
) -> str:
    """Linkifie les concepts/entités effectivement traités et retire les
    mentions au-delà.

    concepts/entities sont déjà tronqués à max_concepts par l'appelant (seuls
    ces éléments-là ont une page créée). Les garder en texte brut au-delà de
    cette limite laissait des « noms fantômes » — plus de lien mort après un
    /repair! broken-link, mais toujours aucune page pour eux (2026-09-28).
    """
    limits = {"concept": len(concepts or []), "entité": len(entities or [])}
    seen = {"concept": 0, "entité": 0}
    out_lines = []
    for line in content.splitlines():
        m = _CONCEPT_LINE_RE.match(line)
        kind, prefix = ("concept", "c-") if m else (None, None)
        if not m:
            m = _ENTITY_LINE_RE.match(line)
            if m:
                kind, prefix = "entité", "e-"
        if m:
            seen[kind] += 1
            if seen[kind] > limits[kind]:
                continue
            name = m.group(1).strip()
            if not name.startswith("[["):
                line = f"- {kind}: [[{prefix}{_slugify(name)}]]"
        out_lines.append(line)
    return "\n".join(out_lines) + ("\n" if content.endswith("\n") else "")


def _append_lines_after_heading(content: str, heading: str, new_lines: list[str]) -> str:
    """Ajoute des lignes juste après `heading`, avant la section suivante
    (prochain `## `) ou en fin de fichier — sans toucher au reste du
    contenu. Utilisé par reingest_source() pour un ajout pur, jamais une
    réécriture de section existante."""
    if not new_lines:
        return content
    addition = "\n".join(new_lines)
    if heading not in content:
        sep = "" if content.endswith("\n") else "\n"
        return content + f"{sep}\n{heading}\n\n{addition}\n"

    idx = content.index(heading) + len(heading)
    rest = content[idx:]
    m = re.search(r"\n## ", rest)
    insert_at = idx + (m.start() if m else len(rest))

    before = content[:insert_at].rstrip("\n")
    after = content[insert_at:].lstrip("\n")
    last_line = before.rsplit("\n", 1)[-1]
    sep = "\n" if last_line.strip().startswith("-") else "\n\n"
    if after:
        return f"{before}{sep}{addition}\n\n{after}"
    return f"{before}{sep}{addition}\n"


_YAML_UNSAFE = re.compile(r":\s|[#{}[\]]")


def _fix_yaml_scalars(content: str) -> str:
    """Quote les valeurs scalaires YAML non-quotées qui contiennent des caractères spéciaux.

    Cible principalement le champ `title` que le LLM écrit souvent sans guillemets
    même quand la valeur contient `: ` (ex. "Guest Post: Enhancing...").
    """
    def _quote(m: re.Match) -> str:
        key, value = m.group(1), m.group(2).strip()
        if not value or value[0] in ('"', "'"):
            return m.group(0)
        if _YAML_UNSAFE.search(value):
            escaped = value.replace("\\", "\\\\").replace('"', '\\"')
            return f"{key}: \"{escaped}\""
        return m.group(0)

    # Appliqué uniquement aux scalaires simples (pas aux listes ni aux valeurs vides)
    return re.sub(
        r"^(title|description):\s+(.+)$",
        _quote,
        content,
        flags=re.MULTILINE,
    )


def _merge_tags(page_md: str, extra_tags: list[str]) -> str:
    """Injecte extra_tags dans le frontmatter YAML sans doublons."""
    if not extra_tags:
        return page_md
    try:
        post = frontmatter.loads(page_md)
        existing = list(post.get("tags", []))
        post["tags"] = existing + [t for t in extra_tags if t not in existing]
        return frontmatter.dumps(post)
    except Exception:
        return page_md


def _normalize_links(content: str, known_slugs: set[str]) -> str:
    """Normalise les [[liens]] LLM vers des slugs réels du wiki.

    Stratégie :
    1. Si le lien correspond déjà à un slug connu → inchangé
    2. Sinon slugifie le texte et cherche une correspondance avec préfixes
    3. Sinon garde le texte slugifié (lien vers page future)
    """
    def _resolve(m: re.Match) -> str:
        raw = m.group(1).strip()
        # Supprimer les annotations parenthétiques ajoutées par le LLM
        # ex. "concept-memex (Memex)" → "concept-memex"
        raw = re.sub(r"\s*\([^)]*\)", "", raw).strip()
        slug = _slugify(raw)

        if slug in known_slugs:
            return f"[[{slug}]]"
        for prefix in ("c-", "e-", "src-", "synth-"):
            candidate = prefix + slug
            if candidate in known_slugs:
                return f"[[{candidate}]]"
        # Aucune correspondance — garder slugifié pour cohérence
        return f"[[{slug}]]"

    return _LINK_RE.sub(_resolve, content)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM_INGEST = """\
Tu es l'assistant d'un wiki personnel (Wiki_LM). \
Tu reçois une source textuelle et tu produis des pages Markdown structurées. \
Respecte scrupuleusement les formats demandés — frontmatter YAML complet, \
pas de prose hors des blocs demandés, slugs en minuscules sans accents.

Fidélité au texte source (OBLIGATOIRE) :
- Ne substitue jamais un terme par un autre, même proche ou plausible — \
espèces, noms propres, nombres, dates, lieux, relations. Une erreur de ce \
genre rend la page fausse tout en restant fluide, donc invisible à la \
relecture.
- En cas d'incertitude sur la traduction d'un terme technique ou rare, \
conserve-le dans sa langue d'origine plutôt que de deviner une traduction.
- Ne comble jamais un manque d'information par une déduction présentée \
comme un fait.

Conventions de liens internes (OBLIGATOIRE) :
- Format [[slug-exact]] avec préfixe selon la catégorie : c-, e-, src-, synth-
- Slugs : minuscules, tirets, sans accents, sans espaces
- Exemples corrects : [[c-memex]], [[e-vannevar-bush]], [[src-as-we-may-think]]
- Exemples INTERDITS : [[Memex]], [[Vannevar Bush]], [[mémex]]
- Ne pas inventer de liens vers des pages qui n'existent pas encore"""


_PROMPT_SOURCE_PAGE = """\
Voici le contenu d'une source à intégrer dans le wiki.

Source : {source_name}
Date d'ingestion : {today}
{required_tags_line}{kb_context_line}---
{content}
---

Produis une page wiki au format Markdown strict :

```yaml
---
title: <titre complet de la source>
category: source
tags: [<3 à 6 tags pertinents>]
created: {today}
sources: []
---
```

# <Titre>

## Résumé

<3 à 5 paragraphes résumant les idées principales>

## Points clés

- <point 1>
- <point 2>
- …

## Concepts et entités mentionnés

Liste les concepts abstraits et entités (personnes, outils, organisations) \
importants, un par ligne, au format :
- concept: <nom du concept>
- entité: <nom de l'entité>

## Liens internes suggérés

<Liens wiki [[slug]] vers des pages existantes si pertinent, sinon "Aucun">
"""


# Notes courtes (typiquement Telegram sans URL) : sous ce seuil, on saute
# l'extraction concepts/entités — coût réel de l'ingestion d'une note
# (jusqu'à 5+5 appels LLM en aval dans _update_concept_page/_update_entity_page,
# pas l'appel d'extraction lui-même). Politique LLM Secretarius, 2026-09-30.
SHORT_NOTE_MAX_CHARS = 300


_PROMPT_NOTE_ITEMS = """\
Voici une note personnelle. Tu ne dois PAS la résumer ni la reformuler : \
son texte sera conservé tel quel. Tu dois seulement l'analyser pour en extraire \
un titre court et les concepts/entités mentionnés (pour créer des liens wiki).

Note :
---
{content}
---

Réponds EXACTEMENT dans ce format, rien d'autre :
TITRE: <titre court résumant le sujet de la note>
- concept: <nom d'un concept abstrait mentionné>
- entité: <nom d'une entité mentionnée (personne, outil, organisation)>

Une ligne par concept/entité. S'il n'y en a aucun, n'écris que la ligne TITRE.
"""


_PROMPT_REEXTRACT_ITEMS = """\
Voici le contenu d'une page de wiki déjà rédigée. Identifie les concepts \
abstraits et entités (personnes, outils, organisations) importants qui y \
sont mentionnés — y compris ceux qui ne sont pas encore liés dans une \
section dédiée.

Contenu :
---
{content}
---

Réponds UNIQUEMENT avec des lignes au format :
- concept: <nom du concept>
- entité: <nom de l'entité>

Une ligne par concept/entité. N'invente rien qui ne soit pas mentionné \
dans le contenu ci-dessus."""


_WIKI_ANCHOR_RE = re.compile(
    r"\n*R[eé]f[eé]rence Wikipedia\b.*",
    re.DOTALL | re.IGNORECASE,
)


def _format_wiki_abstract(abstract: str) -> str:
    """Nettoie l'abstract Wikipedia pour un rendu Markdown propre."""
    lines = []
    for line in abstract.splitlines():
        # Listes wikicode séparées par ";" → tirets Markdown
        stripped = line.strip()
        if stripped.startswith(";"):
            lines.append("- " + stripped[1:].strip())
        elif stripped:
            lines.append(stripped)
    return "\n".join(lines)


def _append_wiki_section(page_md: str, wp: dict) -> str:
    """Ajoute une section ## Extrait Wikipedia en bas de page."""
    url_line = f"\n*[Source Wikipedia]({wp['url']})*\n" if wp.get("url") else ""
    abstract = _format_wiki_abstract(wp["abstract"])
    section = f"\n## Extrait Wikipedia\n\n{abstract}\n{url_line}"
    return page_md.rstrip() + "\n" + section


def _strip_wiki_anchor(content: str) -> str:
    """Supprime le bloc ancre Wikipedia si le LLM l'a recopié dans sa sortie."""
    return _WIKI_ANCHOR_RE.sub("", content).rstrip() + "\n"


_PROMPT_WIKI_ANCHOR = """\

Référence Wikipedia (contexte factuel — utiliser comme base, ne pas recopier verbatim) :
{abstract}
"""


_PROMPT_CONCEPT_PAGE = """\
Tu enrichis la page wiki du concept "{concept}" à partir d'une nouvelle source.

Page actuelle (peut être vide si nouvelle page) :
---
{existing}
---

Source qui mentionne ce concept :
  Titre : {source_title}
  Slug  : {source_slug}
  Extrait pertinent :
---
{excerpt}
---

Produis la page wiki complète mise à jour, format Markdown strict :

```yaml
---
title: <Nom du concept>
category: concept
tags: [<tags>]
created: <date originale ou {today}>
sources: [{source_slug}<, anciens sources>]
status: nouveau
---
```

# <Nom du concept>

<Corps de la page : définition factuelle et historique du concept, 2 à 4 paragraphes.>

RÈGLES STRICTES :
- Rester factuel et encyclopédique. Ne pas interpréter l'importance du concept pour ce wiki.
- Ne pas écrire de phrases du type "dans le contexte de ce wiki" ou "ce concept est important car".
- Ne pas spéculer sur les usages futurs ou la pertinence pour l'utilisateur.
- Si le concept a plusieurs acceptions distinctes (ex. Jung peut désigner un psychanalyste \
ou une querelle théorique), les traiter séparément sans en privilégier une.
- S'en tenir strictement à ce que l'extrait source permet d'affirmer.

## Liens

<Liens [[slug]] vers pages connexes, uniquement si clairement établis par la source>
"""


_PROMPT_ENTITY_PAGE = """\
Tu enrichis la page wiki de l'entité "{entity}" à partir d'une nouvelle source.

Page actuelle (peut être vide si nouvelle page) :
---
{existing}
---

Source qui mentionne cette entité :
  Titre : {source_title}
  Slug  : {source_slug}
  Extrait pertinent :
---
{excerpt}
---

Produis la page wiki complète mise à jour, format Markdown strict :

```yaml
---
title: <Nom de l'entité>
category: entité
tags: [<tags>]
created: <date originale ou {today}>
sources: [{source_slug}<, anciens sources>]
status: nouveau
---
```

# <Nom de l'entité>

<Corps : identité factuelle, dates, domaine d'activité, faits établis. 1 à 3 paragraphes.>

RÈGLES STRICTES :
- Rester factuel. Ne pas écrire "dans le contexte de ce wiki" ni juger de l'importance pour l'utilisateur.
- Ne pas spéculer au-delà de ce que l'extrait source permet d'affirmer.
- Si l'entité a plusieurs facettes distinctes (ex. une personne connue pour plusieurs œuvres \
ou controverses), les mentionner toutes sans en privilégier une arbitrairement.

## Liens

<Liens [[slug]] vers pages connexes, uniquement si clairement établis par la source>
"""


# ---------------------------------------------------------------------------
# Parseurs de la sortie LLM
# ---------------------------------------------------------------------------

def _parse_frontmatter_block(llm_output: str) -> str:
    """Extrait le contenu Markdown brut depuis la sortie du LLM.

    Le LLM peut encapsuler la page dans un bloc ```markdown … ```.
    """
    # Retirer le bloc ```markdown ... ``` si présent
    match = re.search(r"```(?:markdown|yaml)?\n(.*?)```", llm_output, re.DOTALL)
    if match:
        # Si c'était juste le frontmatter, concaténer avec le reste
        rest = llm_output[match.end():].strip()
        if rest:
            return match.group(1) + "\n" + rest
        return match.group(1)
    # Bloc ouvert mais jamais refermé (glitch LLM) : retirer la seule ligne
    # d'ouverture plutôt que de laisser tout le texte — frontmatter et corps
    # inclus — piégé comme corps de page (régression du 2026-09-09).
    stripped = llm_output.strip()
    unclosed = re.match(r"```(?:markdown|yaml)?\n", stripped)
    if unclosed:
        return stripped[unclosed.end():].strip()
    return stripped


def _extract_items(llm_output: str, prefix: str) -> list[str]:
    """Extrait les lignes `- prefix: <valeur>` de la sortie LLM."""
    pattern = re.compile(rf"^-\s+{re.escape(prefix)}:\s+(.+)$", re.MULTILINE | re.IGNORECASE)
    return [m.group(1).strip() for m in pattern.finditer(llm_output)]


def _extract_title_from_page(content: str) -> str:
    """Lit le titre depuis le frontmatter YAML d'une page."""
    try:
        post = frontmatter.loads(content)
        return str(post.get("title", ""))
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Moteur d'ingestion
# ---------------------------------------------------------------------------

_DEFAULT_RAW = Path(os.environ.get("WIKI_PATH", str(Path.home() / "Documents" / "Secretarius" / "Wiki_LM"))).expanduser() / "raw"


class Ingestor:
    def __init__(
        self,
        wiki_path: str | Path,
        llm: LLM | None = None,
        raw_path: str | Path | None = None,
        web_llm: LLM | None = None,
    ) -> None:
        self.wiki_root = Path(wiki_path)
        self.wiki_dir = self.wiki_root / "wiki"
        # raw/ hors du vault Obsidian — non synchronisé, local uniquement
        self.raw_dir = Path(
            raw_path
            or os.environ.get("WIKI_RAW_PATH", str(_DEFAULT_RAW))
        )

        for d in (self.wiki_dir, self.raw_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._last_related_slugs: list[str] = []

        for subdir in CONTENT_SUBDIRS + [CLUSTERING_SUBDIR]:
            (self.wiki_dir / subdir).mkdir(parents=True, exist_ok=True)

        self.llm = llm or LLM()
        # Politique LLM Secretarius (2026-09-30) : le contenu web n'est pas
        # confidentiel par définition, donc pas besoin du même modèle local
        # que les notes personnelles — self.llm reste utilisé si absent
        # (comportement inchangé pour tout appelant qui ne le fournit pas).
        self.web_llm = web_llm
        self.today = _today()
        self._wiki_lookup = WikiLookup(wiki_path)
        self._kb_dir = self.wiki_root / "knowledge_base"
        self._embed_model = None  # BGE-M3 chargé paresseusement par _kb_context

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    # Fichier manifeste des fichiers raw/ déjà ingérés
    # Format TSV : filename\tslug\thash  (rétrocompatible : lignes sans tab = ancien format)
    _MANIFEST = ".ingested"

    def _load_manifest(self) -> dict[str, dict]:
        """Retourne {filename: {"slug": str, "hash": str}} pour les fichiers déjà ingérés."""
        path = self.raw_dir / self._MANIFEST
        if not path.exists():
            return {}
        result: dict[str, dict] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            parts = line.split("\t")
            filename = parts[0]
            result[filename] = {
                "slug": parts[1] if len(parts) > 1 else "",
                "hash": parts[2] if len(parts) > 2 else "",
            }
        return result

    def _mark_ingested(self, filename: str, slug: str = "", file_hash: str = "") -> None:
        """Ajoute ou met à jour une entrée dans le manifeste."""
        manifest_path = self.raw_dir / self._MANIFEST
        existing = self._load_manifest()
        existing[filename] = {"slug": slug, "hash": file_hash}
        lines = [
            f"{fn}\t{meta['slug']}\t{meta['hash']}"
            for fn, meta in sorted(existing.items())
        ]
        manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _trash_page(self, page: Path, poubelle_dir: Path, dry_run: bool) -> None:
        """Déplace une page vers poubelle/ avec status: archivé."""
        if dry_run:
            return
        poubelle_dir.mkdir(exist_ok=True)
        dest = poubelle_dir / page.name
        page.rename(dest)
        try:
            post = frontmatter.loads(dest.read_text(encoding="utf-8"))
            post["status"] = "archivé"
            dest.write_text(frontmatter.dumps(post), encoding="utf-8")
        except Exception:
            pass

    def _sync_deletions(self, dry_run: bool = False) -> list[str]:
        """Détecte les fichiers raw supprimés, met à jour les pages c-/e- dépendantes.

        Pour chaque fichier raw disparu :
        - La page src- correspondante → poubelle/
        - Les pages c-/e- qui la référencent :
            - Si sources: devient vide → poubelle/
            - Sinon → retire le slug de sources: + status: à-réviser
        - index.md, tags.md et log.md sont mis à jour en conséquence.

        Retourne la liste des slugs mis en poubelle ou marqués à-réviser.
        """
        manifest = self._load_manifest()
        actual_files = {f.name for f in self.raw_dir.iterdir() if f.is_file()}
        poubelle_dir = self.wiki_dir / "poubelle"
        affected = []

        deleted_slugs: set[str] = set()
        for filename, meta in manifest.items():
            if filename in actual_files:
                continue
            slug = meta.get("slug", "")
            if not slug:
                continue
            src_page = slug_to_path(self.wiki_dir, slug)
            if not src_page.exists():
                deleted_slugs.add(slug)
                continue
            try:
                post = frontmatter.loads(src_page.read_text(encoding="utf-8"))
                if post.get("status") == "immuable":
                    continue
            except Exception:
                pass
            deleted_slugs.add(slug)
            self._trash_page(src_page, poubelle_dir, dry_run)
            affected.append(slug)
            print(f"[ingest] {'[dry]' if dry_run else '[trash]'} {slug} → poubelle/")

        if not deleted_slugs:
            return affected

        affected.extend(self._cascade_deleted_slugs(deleted_slugs, dry_run))
        self._finalize_deletions(affected, dry_run)
        return affected

    def _cascade_deleted_slugs(self, deleted_slugs: set[str], dry_run: bool = False) -> list[str]:
        """Répercute la suppression de deleted_slugs sur les pages c-/e- qui les référencent.

        Retourne la liste des slugs de pages c-/e- affectées (poubelle ou à-réviser).
        N'écrit pas index.md/tags.md/log.md — voir _finalize_deletions.
        """
        poubelle_dir = self.wiki_dir / "poubelle"
        affected = []

        for page in iter_pages(self.wiki_dir, subdirs=["concepts", "entités"]):
            try:
                content = page.read_text(encoding="utf-8")
                post = frontmatter.loads(content)
            except Exception:
                continue
            if post.get("status") == "immuable":
                continue

            sources = post.get("sources", []) or []
            if not isinstance(sources, list):
                sources = [sources]
            # Le champ sources: est parfois malformé (ex. liste imbriquée
            # écrite par erreur) — un élément non-chaîne (liste, dict) ne
            # peut de toute façon pas être un slug, et ferait planter la
            # comparaison ci-dessous (unhashable).
            sources = [s for s in sources if isinstance(s, str)]
            remaining = [s for s in sources if s not in deleted_slugs]
            if len(remaining) == len(sources):
                continue

            if not remaining:
                self._trash_page(page, poubelle_dir, dry_run)
                affected.append(page.stem)
                print(f"[ingest] {'[dry]' if dry_run else '[trash]'} {page.stem} → poubelle/ (plus de sources)")
            else:
                if not dry_run:
                    post["sources"] = remaining
                    post["status"] = "à-réviser"
                    page.write_text(frontmatter.dumps(post), encoding="utf-8")
                affected.append(page.stem)
                removed = set(sources) - set(remaining)
                print(f"[ingest] {'[dry]' if dry_run else '[réviser]'} {page.stem} : "
                      f"retrait {removed}, status → à-réviser")

        return affected

    def _remove_from_index(self, slug: str) -> None:
        """Retire la ligne du slug dans index.md, si présente."""
        index_path = self.wiki_dir / "index.md"
        if not index_path.exists():
            return
        text = index_path.read_text(encoding="utf-8")
        pattern = re.compile(rf"^- \[\[{re.escape(slug)}\]\].*\n?", re.MULTILINE)
        new_text = pattern.sub("", text)
        if new_text != text:
            index_path.write_text(new_text, encoding="utf-8")

    def _finalize_deletions(self, affected: list[str], dry_run: bool = False) -> None:
        """Met à jour index.md, tags.md et log.md pour les slugs affectés.

        Partagé par _sync_deletions et _trash_page_full — seul point qui écrit
        ces trois fichiers pour une opération de dé-ingestion.
        """
        if dry_run or not affected:
            return
        for slug in affected:
            if slug_to_path(self.wiki_dir, slug).exists():
                # Page toujours sur disque (à-réviser) : reste dans l'index.
                continue
            self._remove_from_index(slug)
        self._rebuild_tags_index()
        for slug in affected:
            self._append_log("dé-ingestion", slug)

    def _trash_page_full(self, slug: str, dry_run: bool = False) -> list[str]:
        """Retrait manuel et délibéré d'une page précise (sans exiger que son
        fichier raw/ ait disparu). Déclenche la même cascade que _sync_deletions.

        Lève FileNotFoundError si le slug n'existe pas.
        """
        page = slug_to_path(self.wiki_dir, slug)
        if not page.exists():
            raise FileNotFoundError(f"Page introuvable pour le slug {slug!r}")

        poubelle_dir = self.wiki_dir / "poubelle"
        self._trash_page(page, poubelle_dir, dry_run)
        affected = [slug] + self._cascade_deleted_slugs({slug}, dry_run)
        self._finalize_deletions(affected, dry_run)
        return affected

    def _reset_wiki(self) -> None:
        """Supprime toutes les pages non-immuables et réinitialise index.md.

        Appelé avant une reconstruction complète (--raw --force).
        Les pages avec status: immuable sont préservées.
        Les fichiers meta (log.md, schema.md) sont préservés.
        """
        deleted = 0
        for page in iter_pages(self.wiki_dir):
            try:
                post = frontmatter.loads(page.read_text(encoding="utf-8"))
                if post.get("status") == "immuable":
                    print(f"[ingest] Page immuable conservée : {page.name}")
                    continue
            except Exception:
                pass
            page.unlink()
            deleted += 1
        print(f"[ingest] reset : {deleted} page(s) supprimée(s)")
        # Réinitialiser index.md
        (self.wiki_dir / "index.md").write_text("# Index\n\n", encoding="utf-8")
        print("[ingest] index.md réinitialisé")

    def ingest_raw_dir(
        self,
        max_concepts: int = 5,
        force: bool = False,
        update: bool = False,
        sync: bool = False,
    ) -> list[str]:
        """Ingère les fichiers de raw/ non encore traités (mode incrémental par défaut).

        - .url  → lit l'URL et ingère la page web
        - .md   → ingère comme note locale
        - .pdf  → ingère le PDF
        - Autres extensions reconnues (.txt, .html) → ingère comme texte

        force=True  : réinitialise le wiki (pages + index) et retraite tout.
        update=True : ré-ingère les fichiers dont le hash a changé depuis la dernière ingestion.
        sync=True   : déplace en poubelle les pages dont le fichier raw a été supprimé.
        Retourne la liste des slugs créés ou mis à jour.
        """
        if sync:
            self._sync_deletions()

        if force:
            self._reset_wiki()

        manifest = {} if force else self._load_manifest()
        already_done_names = set(manifest.keys())

        files = sorted(self.raw_dir.iterdir())
        processable = [
            f for f in files
            if f.is_file()
            and f.suffix.lower() in (".url", ".md", ".pdf", ".txt", ".html")
            and f.name != self._MANIFEST
        ]
        # .md compagnon d'un document (capture_file : tags et note) : lu avec
        # le document, jamais ingéré comme page à part.
        _DOC_SUFFIXES = (".pdf", ".txt", ".html")
        companions = {
            f.with_suffix(".md") for f in processable
            if f.suffix.lower() in _DOC_SUFFIXES and f.with_suffix(".md").is_file()
        }
        processable = [f for f in processable if f not in companions]

        def _needs_processing(f: Path) -> bool:
            if f.name not in already_done_names:
                return True
            if update:
                stored_hash = manifest[f.name].get("hash", "")
                return stored_hash != _file_hash(f)
            return False

        pending = _dedup_files([f for f in processable if _needs_processing(f)])
        skipped = len(processable) - len(pending)

        if skipped:
            print(f"[ingest] raw/ : {len(pending)} nouveau(x) fichier(s) "
                  f"({skipped} déjà ingéré(s), ignorés)")
        else:
            print(f"[ingest] raw/ : {len(pending)} fichier(s) à traiter")

        if not pending:
            print("[ingest] Rien de nouveau à ingérer.")
            return []

        slugs = []
        for i, path in enumerate(pending, 1):
            ts = datetime.datetime.now().strftime("%H:%M:%S")
            print(f"\n[ingest] ({i}/{len(pending)}) {ts} — {path.name}")
            try:
                if _is_url_capture(path):
                    url = self._parse_url_file(path)
                    if not url:
                        print(f"[ingest] Fichier .url vide ou invalide : {path.name}")
                        self._mark_ingested(path.name, slug="", file_hash=_file_hash(path))
                        continue
                    user_tags = self._parse_raw_tags(path)
                    simple = self._parse_raw_simple(path)
                    note = _parse_note_from_url_file(path)
                    # Avec un texte (/c #tag texte url) : si le serveur refuse le
                    # contenu (HTTP 4xx/5xx, page de blocage), la page est tirée
                    # du texte seul, l'URL gardée en lien_source.
                    web_content = None
                    refused = False
                    if note:
                        try:
                            web_content, _ = _read_source(url)
                            refused = _is_error_page(web_content)
                        except urllib.error.HTTPError as e:
                            refused = True
                            print(f"[ingest] Serveur : {e}")
                    if refused:
                        print("[ingest] Contenu refusé → page tirée du texte de la capture")
                        # Texte de l'utilisateur, pas du web : modèle par défaut.
                        slug = self.ingest(url, content=note, max_concepts=max_concepts, extra_tags=user_tags or None, rename_raw=False, local_note=True)
                    else:
                        # Contenu web, pas confidentiel par définition (politique LLM
                        # Secretarius, 2026-09-30) : bascule temporaire sur web_llm
                        # si fourni, restaurée après l'appel (self.llm est partagé
                        # par toutes les méthodes internes, pas un paramètre passé).
                        _prev_llm = self.llm
                        if self.web_llm is not None:
                            self.llm = self.web_llm
                        try:
                            slug = self.ingest(url, content=web_content, max_concepts=max_concepts, extra_tags=user_tags or None, rename_raw=False, note=note, local_note=simple)
                        finally:
                            self.llm = _prev_llm
                else:
                    user_tags = self._parse_raw_tags(path)
                    companion = path.with_suffix(".md")
                    companion_note = ""
                    if companion in companions:
                        user_tags = self._parse_raw_tags(companion)
                        companion_note = _strip_leading_frontmatter(
                            companion.read_text(encoding="utf-8")).strip()
                    # .md = note en texte libre → page verbatim (pas de résumé) ;
                    # .pdf/.txt/.html = document → résumé conservé.
                    is_note = path.suffix.lower() == ".md"
                    url_hint = self._extract_embedded_url(path.read_text(encoding="utf-8")) if is_note else ""
                    slug = self.ingest(str(path), max_concepts=max_concepts, extra_tags=user_tags or None, rename_raw=False, local_note=is_note, url_hint=url_hint, note=companion_note)
                slugs.append(slug)
                self._mark_ingested(path.name, slug=slug, file_hash=_file_hash(path))
                # Après _mark_ingested : une ingestion déjà réussie et payée
                # (LLM) ne doit jamais être re-traitée juste parce que le
                # miroir échoue (revue finale du 22/09/2026).
                vault_name = self._parse_raw_vault(path)
                if vault_name:
                    mirror_page(self.wiki_root, vault_name, slug)
                    for related_slug in self._last_related_slugs:
                        mirror_page(self.wiki_root, vault_name, related_slug)
            except Exception as e:
                print(f"[ingest] ERREUR sur {path.name} : {e}")
                # Pas de _mark_ingested : un échec (souvent transitoire — fetch/LLM
                # momentanément KO) laisse le fichier en attente pour un réessai.

        return slugs

    @staticmethod
    def _parse_url_file(path: Path) -> str:
        """Lit l'URL depuis un fichier .url (deux formats supportés).

        Format capture.py : première ligne = URL nue
        Format _save_raw() : ligne "url: https://..."
        """
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("url:"):
                return line[4:].strip()
            if line.startswith("http://") or line.startswith("https://"):
                return line
        return ""

    @staticmethod
    def _extract_embedded_url(text: str) -> str:
        """Cherche une URL nue dans le corps d'une capture texte+URL.

        capture_mixed() (capture.py) écrit texte et URL dans un même .md,
        l'URL sur sa propre ligne — mais ingest_raw_dir() traite tout .md
        comme note locale sans jamais relire cette ligne, perdant
        lien_source. Corrige à la lecture, sans changer le format écrit.
        """
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("http://") or line.startswith("https://"):
                return line
        return ""

    @staticmethod
    def _parse_raw_tags(path: Path) -> list[str]:
        """Lit la ligne `tags: tag1, tag2` d'un fichier raw si présente.

        Tolère aussi le style liste `tags: [tag1, tag2]`.
        """
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line.lower().startswith("tags:"):
                raw = line[5:].strip()
                raw = raw.strip("[]")
                return [t.strip() for t in raw.split(",") if t.strip()]
        return []

    @staticmethod
    def _parse_raw_simple(path: Path) -> bool:
        """Lit la ligne `simple: true` d'un fichier raw si présente."""
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line.lower().startswith("simple:"):
                return line[len("simple:"):].strip().lower() == "true"
        return False

    @staticmethod
    def _parse_raw_vault(path: Path) -> str | None:
        """Lit la ligne `vault: <nom>` d'un fichier raw si présente — coffre
        d'origine de la capture, pour repousser au bon miroir après
        ingestion (sous-wikis par coffre, 2026-09-22)."""
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line.lower().startswith("vault:"):
                value = line[len("vault:"):].strip()
                return value or None
        return None

    def ingest_batch(self, url_file: str | Path, max_concepts: int = 5) -> list[str]:
        """Ingère toutes les URLs listées dans un fichier texte.

        Format du fichier : une URL par ligne, les lignes vides et commençant
        par '#' sont ignorées.
        Retourne la liste des slugs créés.
        """
        path = Path(url_file)
        urls = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        print(f"[ingest] Batch : {len(urls)} URL(s) dans {path.name}")
        slugs = []
        for i, url in enumerate(urls, 1):
            print(f"\n[ingest] ({i}/{len(urls)}) {url}")
            try:
                slug = self.ingest(url, max_concepts=max_concepts)
                slugs.append(slug)
            except Exception as e:
                print(f"[ingest] ERREUR sur {url} : {e}")
        return slugs

    def ingest(
        self,
        source: str,
        content: str | None = None,
        slug: str = "",
        max_concepts: int = 5,
        extra_tags: list[str] | None = None,
        rename_raw: bool = True,
        note: str = "",
        local_note: bool = False,
        url_hint: str = "",
    ) -> str:
        """Ingère une source et retourne le slug de la page créée.

        url_hint : URL trouvée dans le corps d'une note locale (capture
        texte+URL) — reportée dans lien_source même quand `source` est un
        chemin de fichier local, pas l'URL elle-même.
        """
        self._last_related_slugs = []
        print(f"[ingest] Lecture de la source : {source}")
        if content is None:
            content, title = _read_source(source)
        else:
            title = source.split("/")[-1] or source
        source_url = source if source.startswith("http") else url_hint

        # Slug de la page source (éviter le double préfixe si le titre commence déjà par src-)
        base_slug = slug or _slugify(title)
        base_slug = re.sub(r"^src-", "", base_slug)
        src_slug = f"src-{base_slug}"
        print(f"[ingest] Slug : {src_slug}")

        # 1. Sauvegarder dans raw/ (immutable)
        self._save_raw(source, content, src_slug, from_raw=not rename_raw)

        # 2. Générer la page source (ou stub si contenu dégradé/inaccessible)
        stub_status = None
        if _is_binary_content(content):
            stub_status = "illisible"
        elif _is_error_page(content):
            stub_status = "inaccessible"
        if stub_status:
            print(f"[ingest] Contenu {stub_status} → page stub")
            source_page_md = self._stub_page(title, src_slug, extra_tags, status=stub_status)
            if source_url:
                source_page_md = _inject_url(source_page_md, source_url)
            source_title = title
            self._write_wiki_page(src_slug, source_page_md)
            self._update_index(src_slug, source_title, "source")
            self._append_log(stub_status, source_title)
            self._rebuild_tags_index()
            print(f"[ingest] Stub créé → wiki/{src_slug}.md")
            return src_slug

        if local_note:
            print("[ingest] Note locale → page verbatim (pas de résumé)…")
            content = _strip_leading_frontmatter(content)
            source_page_md = self._generate_note_page(content, title, extra_tags=extra_tags)
        else:
            print("[ingest] Génération de la page source…")
            source_page_md = self._generate_source_page(content, title, extra_tags=extra_tags)
        source_page_md = _parse_frontmatter_block(source_page_md)
        if extra_tags:
            source_page_md = _merge_tags(source_page_md, extra_tags)
        source_title = _extract_title_from_page(source_page_md) or title

        # Recalculer le slug depuis le titre LLM (plus lisible que le titre brut)
        if not slug:
            llm_base = re.sub(r"^src-", "", _slugify(source_title))
            llm_slug = f"src-{llm_base}"
            if llm_slug != src_slug:
                # Remplacer le slug provisoire dans le contenu généré
                source_page_md = source_page_md.replace(src_slug, llm_slug)
                # Renommer le fichier raw si déjà écrit (pas quand vient de ingest_raw_dir)
                if rename_raw:
                    for old in self.raw_dir.glob(f"{src_slug}.*"):
                        old.rename(old.with_name(llm_slug + old.suffix))
                print(f"[ingest] Slug renommé : {src_slug} → {llm_slug}")
                src_slug = llm_slug

        if not local_note:
            source_page_md = _inject_verified(source_page_md)
        if source_url:
            source_page_md = _inject_url(source_page_md, source_url)
        if note:
            source_page_md = _prepend_note(source_page_md, note)
        self._write_wiki_page(src_slug, source_page_md)

        # 3. Extraire concepts et entités
        concepts = _extract_items(source_page_md, "concept")[:max_concepts]
        entities = _extract_items(source_page_md, "entité")[:max_concepts]
        print(f"[ingest] Concepts : {concepts}")
        print(f"[ingest] Entités  : {entities}")

        # 4. Mettre à jour / créer les pages de concepts et entités
        for concept in concepts:
            self._update_concept_page(concept, source_title, src_slug, content)
            self._last_related_slugs.append(f"c-{_slugify(concept)}")

        for entity in entities:
            self._update_entity_page(entity, source_title, src_slug, content)
            self._last_related_slugs.append(f"e-{_slugify(entity)}")

        # 4b. Réécrire la page source avec des [[liens]] dans la section concepts/entités
        if concepts or entities:
            source_page_md = _linkify_concepts_section(source_page_md, concepts, entities)
            self._write_wiki_page(src_slug, source_page_md)

        # 5. Mettre à jour index.md
        self._update_index(src_slug, source_title, "source")

        # 6. Appender à log.md
        self._append_log("ingest", source_title)

        # 7. Reconstruire l'index des tags
        self._rebuild_tags_index()

        print(f"[ingest] Terminé → wiki/{src_slug}.md")
        return src_slug

    def reingest_source(self, slug: str, max_concepts: int = 5, dry_run: bool = True) -> dict:
        """Réingestion non-destructive d'une page source existante : ré-extrait
        les concepts/entités depuis son propre contenu et n'AJOUTE que ceux
        qui manquent encore (nouvelle page de concept/entité + lien dans
        "## Concepts et entités mentionnés") — ne régénère ni ne supprime
        jamais rien du contenu déjà présent sur la page source elle-même.
        Cas d'origine : src-jade-divers-of-big-sur-county-highway-dispatch,
        dont l'extraction initiale a échoué (section vide), 30/09/2026.

        dry_run=True (défaut) : ne modifie rien, retourne juste ce qui
        serait ajouté."""
        if not slug.startswith("src-"):
            return {"error": f"réingestion réservée aux pages source (préfixe src-) : {slug!r}"}
        path = slug_to_path(self.wiki_dir, slug)
        if not path.exists():
            return {"error": f"page introuvable : {slug}"}

        raw_content = path.read_text(encoding="utf-8")
        post = frontmatter.loads(raw_content)
        body = post.content
        source_title = str(post.get("title", "")) or slug

        already_linked = {m.split("|", 1)[0].split("#", 1)[0].strip() for m in _LINK_RE.findall(body)}

        extraction = self.llm.complete(
            _PROMPT_REEXTRACT_ITEMS.format(content=body[:6000]),
            system=_SYSTEM_INGEST, max_tokens=500,
        )
        concepts = [c for c in _extract_items(extraction, "concept")[:max_concepts]
                    if f"c-{_slugify(c)}" not in already_linked]
        entities = [e for e in _extract_items(extraction, "entité")[:max_concepts]
                    if f"e-{_slugify(e)}" not in already_linked]

        if not concepts and not entities:
            return {"status": "nothing_to_add", "slug": slug}

        if dry_run:
            return {
                "status": "preview", "slug": slug,
                "concepts_to_add": concepts, "entities_to_add": entities,
            }

        for concept in concepts:
            self._update_concept_page(concept, source_title, slug, body)
        for entity in entities:
            self._update_entity_page(entity, source_title, slug, body)

        new_lines = [f"- concept: [[c-{_slugify(c)}]]" for c in concepts]
        new_lines += [f"- entité: [[e-{_slugify(e)}]]" for e in entities]
        updated = _append_lines_after_heading(
            raw_content, "## Concepts et entités mentionnés", new_lines
        )
        self._write_wiki_page(slug, updated)
        self._append_log("reingest", source_title)

        return {
            "status": "applied", "slug": slug,
            "concepts_added": concepts, "entities_added": entities,
        }

    # ------------------------------------------------------------------
    # Helpers internes
    # ------------------------------------------------------------------

    def _save_raw(self, source: str, content: str, slug: str, from_raw: bool = False) -> None:
        """Sauvegarde la source dans raw/ (immutable).

        - URL  → fichier .url contenant l'URL et la date de récupération
        - Fichier local → copie du fichier original (ou .txt si contenu déjà extrait)
        """
        if source.startswith("http://") or source.startswith("https://"):
            # Si la source provient déjà d'un .url de raw/, ne pas recréer de copie :
            # ce doublon non marqué dans le manifeste serait réingéré au prochain
            # wiki_ingest (et perdrait les tags manuels).
            if from_raw:
                return
            raw_path = self.raw_dir / f"{slug}.url"
            if not raw_path.exists():
                raw_path.write_text(
                    f"url: {source}\nfetched: {self.today}\n", encoding="utf-8"
                )
        else:
            src_path = Path(source)
            # Si le fichier source est déjà dans raw/, pas de copie nécessaire
            if src_path.parent.resolve() == self.raw_dir.resolve():
                return
            raw_path = self.raw_dir / f"{slug}{src_path.suffix or '.txt'}"
            if not raw_path.exists():
                # Ne pas copier si un fichier de même contenu existe déjà dans raw/
                src_hash = _file_hash(src_path) if src_path.exists() else None
                already_there = src_hash and any(
                    p != src_path and _file_hash(p) == src_hash
                    for p in self.raw_dir.iterdir()
                    if p.is_file() and p.suffix == src_path.suffix
                )
                if not already_there:
                    import shutil
                    try:
                        shutil.copy2(src_path, raw_path)
                    except Exception:
                        raw_path.with_suffix(".txt").write_text(content, encoding="utf-8")

    def _stub_page(
        self,
        title: str,
        slug: str,
        extra_tags: list[str] | None = None,
        status: str = "illisible",
    ) -> str:
        """Génère une page minimale pour une source illisible ou inaccessible."""
        tags = [status] + (extra_tags or [])
        tags_yaml = "[" + ", ".join(tags) + "]"
        reason_text = {
            "illisible":    "Source illisible — contenu binaire, chiffré ou corrompu.",
            "inaccessible": "Source inaccessible — page d'erreur WAF/CDN ou contenu protégé.",
        }.get(status, "Source non disponible.")
        return (
            f"---\n"
            f"title: \"{title}\"\n"
            f"category: source\n"
            f"tags: {tags_yaml}\n"
            f"created: {self.today}\n"
            f"sources: []\n"
            f"status: {status}\n"
            f"---\n\n"
            f"# {title}\n\n"
            f"{reason_text}\n"
            f"À réingérer manuellement si le document devient accessible.\n"
        )

    def _kb_context(self, content: str) -> str:
        """Retourne une ligne de contexte thématique depuis la base de connaissance, ou ''."""
        if not self._kb_dir.exists():
            return ""
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
            if self._embed_model is None:
                print("[ingest] Chargement du modèle BGE-M3 pour kb_query…")
                self._embed_model = SentenceTransformer("BAAI/bge-m3")
            vec = self._embed_model.encode(
                content[:2000], normalize_embeddings=True
            ).astype(np.float32)
            axes = kb_query(vec, self._kb_dir, top_k=3)
            if not axes:
                return ""
            lines = ", ".join(f"{a['title']} ({a['score']:.2f})" for a in axes)
            return f"Axes thématiques proches : {lines}\n"
        except Exception:
            return ""

    def _generate_source_page(
        self, content: str, source_name: str, extra_tags: list[str] | None = None
    ) -> str:
        required_tags_line = ""
        if extra_tags:
            tags_str = ", ".join(extra_tags)
            required_tags_line = f"Tags requis (à inclure dans le frontmatter) : {tags_str}\n"
        kb_context_line = self._kb_context(content)
        if kb_context_line:
            kb_context_line += "\n"
        prompt = _PROMPT_SOURCE_PAGE.format(
            source_name=source_name,
            today=self.today,
            content=_truncate(content),
            required_tags_line=required_tags_line,
            kb_context_line=kb_context_line,
        )
        return self.llm.complete(prompt, system=_SYSTEM_INGEST, max_tokens=3000)

    def _generate_note_page(
        self, content: str, source_name: str, extra_tags: list[str] | None = None
    ) -> str:
        """Page d'une note en texte libre : texte VERBATIM + liens, sans résumé.

        Le LLM ne sert qu'à extraire un titre et la liste des concepts/entités
        (pour le linking en aval) ; le corps de la page reste le texte tel
        quel, intégral. Si la note porte une section « # Résumé »/« # Summary »
        en tête, c'est elle (et non une troncature aveugle du texte complet)
        qui sert d'entrée à cette extraction — mais le corps de la page reste
        toujours l'intégralité de content, résumé compris."""
        summary_section = _extract_summary_section(content)
        llm_input = _truncate(summary_section if summary_section else content)
        raw = self.llm.complete(
            _PROMPT_NOTE_ITEMS.format(content=llm_input),
            system=_SYSTEM_INGEST,
            # 600 était trop court pour un modèle « raisonneur » (reasoning_content) :
            # sur une note longue/complexe, le raisonnement interne épuisait le budget
            # avant qu'une seule ligne de réponse ne soit écrite (finish_reason=length,
            # contenu vide) — trouvé le 22/09/2026 sur une capture de ~13 000 caractères.
            max_tokens=1500,
        )
        title = source_name
        item_lines: list[str] = []
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.upper().startswith("TITRE:"):
                candidate = stripped.split(":", 1)[1].strip()
                if candidate:
                    title = candidate
            elif re.match(r"^-\s*(concept|entit[eé])\s*:", stripped, re.IGNORECASE):
                item_lines.append(stripped)
        # Note courte : jamais de concepts/entités dans la page, même si le LLM
        # en a proposé — sinon _extract_items() les retrouverait et déclencherait
        # les 5+5 appels _update_concept_page/_update_entity_page qu'on veut
        # justement éviter (et laisser la section sans les lister éviterait un
        # texte fantôme jamais linkifié, cf. mentions fantômes du 28/09/2026).
        if len(content.strip()) < SHORT_NOTE_MAX_CHARS:
            item_lines = []
        items_block = "\n".join(item_lines) if item_lines else "Aucun"
        tags_str = ", ".join(extra_tags or [])
        return (
            "---\n"
            f"title: {title}\n"
            "category: source\n"
            f"tags: [{tags_str}]\n"
            f"created: {self.today}\n"
            "sources: []\n"
            "---\n\n"
            f"# {title}\n\n"
            f"{content.strip()}\n\n"
            "## Concepts et entités mentionnés\n\n"
            f"{items_block}\n"
        )

    def _load_tag_variants(self) -> tuple[dict[str, str], set[str]]:
        """Retourne ({variante: canonique}, {canoniques}) depuis tags_dict.json.

        Retourne deux dicts vides si le fichier est absent.
        """
        dict_path = self._kb_dir / "tags" / "tags_dict.json"
        if not dict_path.exists():
            return {}, set()
        try:
            data = json.loads(dict_path.read_text(encoding="utf-8"))
            variants = {v: canon for canon, vs in data.items() for v in vs}
            canonicals = set(data.keys())
            return variants, canonicals
        except Exception:
            return {}, set()

    def _rebuild_tags_index(self) -> None:
        """Reconstruit tags.md en n'indexant que les pages src- sous leurs tags canoniques.

        - Seules les pages src- sont indexées (concepts/entités accessibles à un rebond).
        - Les variantes sont fusionnées sous leur canonique.
        - Les hapax (tags absents du dictionnaire) sont ignorés.
        - Si le dictionnaire est absent, tous les tags src- sont conservés (comportement legacy).
        """
        variants_to_canon, known_canonicals = self._load_tag_variants()
        filter_hapax = bool(known_canonicals)

        tag_map: dict[str, list[tuple[str, str, str]]] = {}
        for page in sorted(iter_pages(self.wiki_dir)):
            if not page.stem.startswith("src-"):
                continue
            try:
                post = frontmatter.loads(page.read_text(encoding="utf-8"))
                tags = post.get("tags", [])
                title = str(post.get("title", page.stem))
                category = str(post.get("category", ""))
                for tag in tags:
                    canon = variants_to_canon.get(str(tag), str(tag))
                    if filter_hapax and canon not in known_canonicals:
                        continue
                    tag_map.setdefault(canon, []).append((page.stem, category, title))
            except Exception:
                continue

        lines = ["# Tags\n"]
        for tag in sorted(tag_map):
            pages = tag_map[tag]
            lines.append(f"\n## {tag} ({len(pages)})\n\n")
            for slug, cat, title in sorted(pages):
                lines.append(f"- [[{slug}]] | {cat} | {title}\n")

        (self.wiki_dir / "tags.md").write_text("".join(lines), encoding="utf-8")

        kw_lines = ["# Mots-clés\n\n"]
        for tag, pages in sorted(tag_map.items(), key=lambda x: -len(x[1])):
            kw_lines.append(f"- {tag} ({len(pages)})\n")
        (self.wiki_dir / "liste_mots_clés.md").write_text("".join(kw_lines), encoding="utf-8")

    def _update_concept_page(
        self, concept: str, source_title: str, src_slug: str, full_content: str
    ) -> None:
        concept_slug = f"c-{_slugify(concept)}"
        page_file = slug_to_path(self.wiki_dir, concept_slug)
        existing = page_file.read_text(encoding="utf-8") if page_file.exists() else ""

        # Extrait contextuel : premières occurrences du concept dans la source
        excerpt = self._find_excerpt(full_content, concept)

        wiki_anchor = ""
        wp = self._wiki_lookup.lookup(concept)
        if wp:
            wiki_anchor = _PROMPT_WIKI_ANCHOR.format(abstract=wp["abstract"])
            print(f"[ingest] Wikipedia trouvé pour concept '{concept}' ({wp['lang']})")

        prompt = _PROMPT_CONCEPT_PAGE.format(
            concept=concept,
            existing=existing or "(nouvelle page)",
            source_title=source_title,
            source_slug=src_slug,
            excerpt=excerpt,
            today=self.today,
        ) + wiki_anchor
        print(f"[ingest] Mise à jour concept : {concept_slug}")
        page_md = self.llm.complete(prompt, system=_SYSTEM_INGEST, max_tokens=1500)
        page_md = _parse_frontmatter_block(page_md)
        page_md = _strip_wiki_anchor(page_md)
        if wp:
            page_md = _append_wiki_section(page_md, wp)
        self._write_wiki_page(concept_slug, page_md)

        if not existing:
            self._update_index(concept_slug, concept, "concept")

    def _update_entity_page(
        self, entity: str, source_title: str, src_slug: str, full_content: str
    ) -> None:
        entity_slug = f"e-{_slugify(entity)}"
        page_file = slug_to_path(self.wiki_dir, entity_slug)
        existing = page_file.read_text(encoding="utf-8") if page_file.exists() else ""

        excerpt = self._find_excerpt(full_content, entity)

        wiki_anchor = ""
        wp = self._wiki_lookup.lookup(entity)
        if wp:
            wiki_anchor = _PROMPT_WIKI_ANCHOR.format(abstract=wp["abstract"])
            print(f"[ingest] Wikipedia trouvé pour entité '{entity}' ({wp['lang']})")

        prompt = _PROMPT_ENTITY_PAGE.format(
            entity=entity,
            existing=existing or "(nouvelle page)",
            source_title=source_title,
            source_slug=src_slug,
            excerpt=excerpt,
            today=self.today,
        ) + wiki_anchor
        print(f"[ingest] Mise à jour entité : {entity_slug}")
        page_md = self.llm.complete(prompt, system=_SYSTEM_INGEST, max_tokens=1500)
        page_md = _parse_frontmatter_block(page_md)
        page_md = _strip_wiki_anchor(page_md)
        if wp:
            page_md = _append_wiki_section(page_md, wp)
        self._write_wiki_page(entity_slug, page_md)

        if not existing:
            self._update_index(entity_slug, entity, "entité")

    def _write_wiki_page(self, slug: str, content: str) -> None:
        path = slug_to_path(self.wiki_dir, slug)
        # Respecter le statut immuable : ne jamais écraser une page verrouillée
        if path.exists():
            try:
                existing = frontmatter.loads(path.read_text(encoding="utf-8"))
                if existing.get("status") == "immuable":
                    print(f"[ingest] Page immuable, ignorée : {slug}.md")
                    return
            except Exception:
                pass
        content = _fix_mojibake(content)
        content = _fix_yaml_scalars(content)
        known_slugs = {p.stem for p in iter_pages(self.wiki_dir)}
        content = _normalize_links(content, known_slugs)
        # Re-sérialiser via PyYAML pour normaliser le frontmatter
        try:
            post = frontmatter.loads(content)
            content = frontmatter.dumps(post)
        except Exception:
            pass
        path.write_text(content, encoding="utf-8")

    def _update_index(self, slug: str, title: str, category: str) -> None:
        """Ajoute ou met à jour la ligne du slug dans index.md."""
        index_path = self.wiki_dir / "index.md"
        if not index_path.exists():
            index_path.write_text("# Index\n\n", encoding="utf-8")

        text = index_path.read_text(encoding="utf-8")
        entry = f"- [[{slug}]] | {category} | {title}"

        # Remplace l'entrée existante ou ajoute en fin de fichier
        pattern = re.compile(rf"^- \[\[{re.escape(slug)}\]\].*$", re.MULTILINE)
        if pattern.search(text):
            text = pattern.sub(entry, text)
        else:
            text = text.rstrip() + "\n" + entry + "\n"

        index_path.write_text(text, encoding="utf-8")

    def _append_log(self, operation: str, title: str) -> None:
        log_path = self.wiki_dir / "log.md"
        if not log_path.exists():
            return
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"\n## [{ts}] {operation} | {title}\n"
        with log_path.open("a", encoding="utf-8") as f:
            f.write(entry)

    @staticmethod
    def _find_excerpt(text: str, term: str, window: int = 400) -> str:
        """Retourne un extrait du texte autour de la première occurrence du terme."""
        idx = text.lower().find(term.lower())
        if idx == -1:
            return text[:window]
        start = max(0, idx - window // 2)
        end = min(len(text), idx + window // 2)
        excerpt = text[start:end]
        if start > 0:
            excerpt = "…" + excerpt
        if end < len(text):
            excerpt += "…"
        return excerpt


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Ingère une source dans Wiki_LM")
    parser.add_argument(
        "source", nargs="?", default="",
        help="Chemin fichier ou URL https://… (omis si --raw)"
    )
    parser.add_argument("--slug", default="", help="Slug personnalisé (sans préfixe src-)")
    parser.add_argument("--top-entities", type=int, default=5, help="Nombre max de concepts/entités à enrichir")
    parser.add_argument(
        "--wiki",
        default=os.environ.get("WIKI_PATH", str(Path.home() / "Documents/Secretarius/Wiki_LM")),
        help="Chemin vers Wiki_LM (défaut : $WIKI_PATH ou ~/Documents/Secretarius/Wiki_LM)",
    )
    parser.add_argument("--backend", default="", help="Backend LLM : claude | ollama | openai")
    parser.add_argument("--model", default="", help="Modèle LLM (ex: qwen2.5:7b)")
    parser.add_argument(
        "--raw", action="store_true",
        help="Ingère les nouveaux fichiers de raw/ (.url, .md, .pdf, .txt)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Avec --raw : retraite tous les fichiers, même déjà ingérés",
    )
    parser.add_argument(
        "--update", action="store_true",
        help="Avec --raw : ré-ingère les fichiers dont le contenu a changé depuis la dernière ingestion",
    )
    parser.add_argument(
        "--sync", action="store_true",
        help="Avec --raw : déplace en poubelle les pages dont le fichier raw a été supprimé",
    )
    args = parser.parse_args()

    llm = LLM(backend=args.backend, model=args.model) if (args.backend or args.model) else LLM()
    ing = Ingestor(args.wiki, llm=llm)

    # Mode --raw : ingestion incrémentale (ou complète avec --force)
    if args.raw:
        slugs = ing.ingest_raw_dir(
            max_concepts=args.top_entities,
            force=args.force,
            update=args.update,
            sync=args.sync,
        )
        print(f"\n{len(slugs)} page(s) créée(s) ou mises à jour : {', '.join(slugs)}")
        return

    if not args.source:
        parser.error("Fournir une source ou utiliser --raw")

    # Détection automatique : fichier local dont toutes les lignes non-vides
    # sont des URLs → batch mode
    source = args.source
    _TEXT_EXTS = {".txt", ".md", ""}
    if not source.startswith("http") and Path(source).is_file() \
            and Path(source).suffix.lower() in _TEXT_EXTS:
        lines = [
            l.strip() for l in Path(source).read_text(encoding="utf-8", errors="replace").splitlines()
            if l.strip() and not l.strip().startswith("#")
        ]
        if lines and all(l.startswith("http://") or l.startswith("https://") for l in lines):
            slugs = ing.ingest_batch(source, max_concepts=args.top_entities)
            print(f"\n{len(slugs)} page(s) créée(s) : {', '.join(slugs)}")
            return

    slug = ing.ingest(source, slug=args.slug, max_concepts=args.top_entities)
    print(f"\nPage créée : wiki/{slug}.md")


if __name__ == "__main__":
    main()
