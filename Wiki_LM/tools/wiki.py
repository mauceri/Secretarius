#!/usr/bin/env python3
"""wiki.py — Façade CLI JSON pour l'agent wiki SLM.

Usage : wiki.py <capture|ingest|status|query> [arg]
Sortie : JSON sur stdout ; code retour 0 (erreurs encodées dans le JSON).
"""
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

def _bootstrap_api_key() -> None:
    # OpenClaw 6.1 efface les valeurs de secret du templating de sandbox.docker.env :
    # ${INFOMANIAK_API_KEY} arrive vide dans le conteneur. La clé est donc fournie via un
    # fichier monté (convention Docker _FILE), lu ici avant toute construction de LLM.
    key_file = os.environ.get("OPENAI_API_KEY_FILE")
    if key_file and not os.environ.get("OPENAI_API_KEY"):
        try:
            os.environ["OPENAI_API_KEY"] = Path(key_file).read_text(encoding="utf-8").strip()
        except OSError:
            pass


_bootstrap_api_key()

sys.path.insert(0, str(Path(__file__).parent))
import frontmatter
from capture import _parse_hashtags, capture_urls, capture_comment, capture_file, slugify, timestamp, _write_note
from ingest import Ingestor
from lint import WikiLint
from llm import LLM
from query import WikiQuery
from repair import WikiRepair
from search import WikiSearch
from kb_tags import collect_tags
from kb_update import update_kb, _DEFAULT_EMBED_DIR
from wiki_paths import slug_to_path

_INGESTABLE_SUFFIXES = {".url", ".md", ".pdf", ".txt"}


def _wiki_root() -> Path:
    return Path(os.environ.get("WIKI_PATH", str(Path.home() / "Documents" / "Secretarius" / "Wiki_LM")))


def _raw_dir() -> Path:
    return Path(os.environ.get("WIKI_RAW_PATH", str(_wiki_root() / "raw")))


def op_capture(text: str, vault_name: str | None = None) -> dict:
    directives = [m.group(1).lower() for m in re.finditer(r"@(\w+)", text)]
    text = re.sub(r"@\w+\s*", "", text).strip()
    tags, remaining = _parse_hashtags(text)
    urls = re.findall(r"https?://\S+", remaining)
    note = re.sub(r"https?://\S+", "", remaining).strip()
    refs = re.findall(r"\bref:(\S+)", note)
    if refs:
        note = re.sub(r"\s*\bref:\S+", "", note).strip()
    wiki_root = _wiki_root()
    # file:chemin, ou file:'chemin avec espaces' / file:"chemin avec espaces"
    file_re = r"""\bfile:(?:'([^']+)'|"([^"]+)"|(\S+))"""
    file_paths = ["".join(m) for m in re.findall(file_re, note)]
    pdf_files: list[str] = []
    if file_paths:
        note = re.sub(r"\s*" + file_re, "", note).strip()
        for fpath in file_paths:
            try:
                # file: est prévu pour relire une pièce jointe déjà déposée
                # par le pont Telegram/le plugin (sous wiki_root), pas pour
                # lire un chemin arbitraire de l'hôte — sans cette vérif,
                # combiné à wiki-lm-server sans jeton (accessible sur tout le
                # tailnet), n'importe qui pourrait faire lire puis relire un
                # fichier de l'hôte via /run + /c file:<chemin> (revue DSH du
                # 16/09/2026).
                p = Path(fpath).expanduser()
                if not p.is_absolute():
                    p = wiki_root / p
                resolved = p.resolve()
                resolved.relative_to(wiki_root.resolve())
            except (OSError, ValueError):
                continue
            if not resolved.is_file():
                return {"error": f"Fichier introuvable dans le wiki : {fpath}"}
            suffix = resolved.suffix.lower()
            if suffix == ".pdf":
                raw = _raw_dir()
                raw.mkdir(parents=True, exist_ok=True)
                dest, sidecar = capture_file(resolved, raw, comment=note, tags=tags or None)
                if dest is None:
                    return {"error": f"PDF déjà capturé : {resolved.name}"}
                pdf_files.extend(p.name for p in (dest, sidecar) if p is not None)
                note = ""
                continue
            if suffix not in (".md", ".txt"):
                return {"error": f"Type de fichier non pris en charge par /c file: ({resolved.name}) : seuls .md, .txt et .pdf le sont."}
            try:
                content = resolved.read_text(encoding="utf-8")
                if fpath.endswith(".md"):
                    content = re.sub(r"^---\n.*?\n---\n", "", content, flags=re.DOTALL).strip()
                if content:
                    note = (note + "\n\n" + content).strip() if note else content.strip()
            except OSError:
                pass
    if "simple" in directives:
        sources_dir = wiki_root / "wiki" / "sources"
        sources_dir.mkdir(parents=True, exist_ok=True)
        ts = timestamp()
        slug = slugify(note or (Path(refs[0]).stem if refs else "note"))
        path = sources_dir / f"src-{ts}-{slug}.md"
        _write_note(path, note, tags or None, refs or None, wiki_root)
        return {"files": [path.name], "dest": "sources"}
    raw = _raw_dir()
    raw.mkdir(parents=True, exist_ok=True)
    created = []
    if urls:
        # texte + URL → un seul .url embarquant la note (combiné à l'ingestion)
        created.extend(capture_urls(urls, raw, tags=tags or None, note=note or None, vault_name=vault_name))
        if refs:
            created.append(capture_comment("", raw, tags=None, refs=refs, vault_name=vault_name))
    elif note or refs:
        created.append(capture_comment(note, raw, tags=tags or None, refs=refs or None, vault_name=vault_name))
    return {"files": pdf_files + [p.name for p in created if p is not None]}


def _history_path(history_slug: str) -> str:
    """Chemin de la note d'historique, relatif à la racine du coffre.

    Un lien obsidian:// n'est cliquable dans aucune messagerie (seuls les
    schémas standards le sont) et n'y est même pas copiable partiellement :
    on renvoie donc un chemin en clair, lisible et collable tel quel.
    """
    return f"{_wiki_root().name}/historique/{history_slug}.md"


def op_query(question: str, vault_name: str | None = None) -> dict:
    try:
        result = WikiQuery(_wiki_root()).query(question, vault_name=vault_name)
        if not result.text:
            return {"error": "KB vide — lancer ingest d'abord"}
        return {
            "synthesis": result.text,
            "references": result.references,
            "brief": result.brief,
            "history_path": _history_path(result.history_slug),
        }
    except Exception as exc:
        return {"error": str(exc)}


# Alias exposés à /switch-wiki-model. api_key_env pointe vers la variable
# d'environnement qui porte la clé réelle (déjà propagée par /maj côté
# OpenClaw) — vide pour "obfusque", qui n'exige aucune clé client (proxy
# local en écoute sur 127.0.0.1, cf. openai_proxy.py).
MODEL_ALIASES: dict[str, dict[str, str]] = {
    "deepseek": {
        "backend": "openai",
        "model": "deepseek-v4-flash",
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "infomaniak": {
        "backend": "openai",
        "model": "mistralai/Mistral-Small-4-119B-2603",
        "base_url": "https://api.infomaniak.com/2/ai/109005/openai/v1",
        "api_key_env": "INFOMANIAK_API_KEY",
    },
    "obfusque": {
        "backend": "openai",
        "model": "aloepri-qwen3-14b",
        # Profil léger : un seul proxy, sur docker0 (OBFUSQUE_BASE_URL posée par l'installateur).
        "base_url": os.environ.get("OBFUSQUE_BASE_URL", "http://127.0.0.1:8001/v1"),
        "api_key_env": "",
    },
    # Préférence de l'utilisateur (2026-10-06) : local > obfusqué > Infomaniak.
    "local": {
        "backend": "ollama",
        "model": "qwen3:8b",
        "base_url": "http://localhost:11434",
        "api_key_env": "",
    },
}


def _cles_env(backend: str) -> tuple[str, str]:
    """Variables lues par le moteur : Ollama natif (OLLAMA_*) ou compatible OpenAI."""
    return ("OLLAMA_MODEL", "OLLAMA_BASE_URL") if backend == "ollama" else ("OPENAI_MODEL", "OPENAI_BASE_URL")


def _wiki_env_path() -> Path:
    return Path(__file__).parent.parent / ".env"


def _current_model_status() -> dict:
    env_path = _wiki_env_path()
    if not env_path.exists():
        return {"error": f"{env_path} introuvable"}
    content = env_path.read_text(encoding="utf-8")

    def _read(key: str) -> str:
        m = re.search(rf"^{key}=(.*)$", content, re.MULTILINE)
        return m.group(1) if m else ""

    backend = _read("WIKI_LLM_BACKEND")
    cle_model, cle_url = _cles_env(backend)
    model = _read(cle_model)
    base_url = _read(cle_url)
    alias = next(
        (
            name for name, cfg in MODEL_ALIASES.items()
            if cfg["backend"] == backend and cfg["model"] == model and cfg["base_url"] == base_url
        ),
        None,
    )
    return {
        "status": "current",
        "backend": backend,
        "model": model,
        "base_url": base_url,
        "alias": alias,
        "available": sorted(MODEL_ALIASES),
    }


def op_switch_model(alias: str) -> dict:
    alias = alias.strip().lower()
    if not alias:
        return _current_model_status()
    cfg = MODEL_ALIASES.get(alias)
    if not cfg:
        return {"error": f"Alias inconnu : {alias!r}. Disponibles : {', '.join(sorted(MODEL_ALIASES))}"}
    env_path = _wiki_env_path()
    if not env_path.exists():
        return {"error": f"{env_path} introuvable"}

    content = env_path.read_text(encoding="utf-8")
    cle_model, cle_url = _cles_env(cfg["backend"])
    updates = {
        "WIKI_LLM_BACKEND": cfg["backend"],
        cle_model: cfg["model"],
        cle_url: cfg["base_url"],
    }
    for key, value in updates.items():
        pattern = re.compile(rf"^{key}=.*$", re.MULTILINE)
        if pattern.search(content):
            content = pattern.sub(f"{key}={value}", content)
        else:
            content = content.rstrip("\n") + f"\n{key}={value}\n"
    env_path.write_text(content, encoding="utf-8")

    return {"alias": alias, **cfg}


_HELP_TEXT = """\
## Consultation (lecture seule)

- **/wikistatus** — état de l'ingestion (en cours, dernier run, en attente, fichiers bloqués).
- **/r `<mots-clés>`** — recherche BM25 (sans synthèse LLM), 5 meilleurs résultats.
- **/tags** — liste tous les tags présents dans le wiki.
- **/relire** — page source la plus ancienne, non vérifiée et déjà résumée, à relire.
- **/supprimer? `<slug>`** — essai à blanc d'une suppression en cascade (rien n'est modifié).
- **/lint** — audite le wiki (liens cassés, frontmatter manquant, pages orphelines...).
- **/repair? `<famille>`** — essai à blanc d'une réparation (`broken-link`, `missing-frontmatter`, `unlinked-mention` ou `unresolved-suggestion`). Sans argument : liste les familles disponibles.
- **/reingerer? `<slug>`** — essai à blanc d'une réingestion (concepts/entités qui seraient ajoutés, rien n'est modifié).
- **/help** — cette aide.

## Modification

- **/c `<texte>`** — capture (note ou URL, `#tag`, `ref:`, `file:`, `@simple` pour une page directe).
- **/q `<question>`** — recherche hybride + synthèse LLM (écrit aussi un enregistrement d'historique).
- **/ingest** — lance l'ingestion asynchrone des fichiers en attente.
- **/kbupdate** — reconstruit la base de connaissances depuis le dernier clustering.
- **/verifie `<slug>`** — marque une page comme vérifiée.
- **/supprimer! `<slug>`** — supprime réellement (déplace vers la poubelle), en cascade.
- **/repair! `<famille>`** — applique réellement la réparation (`broken-link`, `missing-frontmatter`, `unlinked-mention` ou `unresolved-suggestion`). Sans argument : liste les familles disponibles.
- **/reingerer! `<slug>`** — réingère réellement une page source : n'ajoute que les concepts/entités manquants (nouvelle page + lien), ne touche jamais au contenu déjà présent.
- **/switch-wiki-model `<alias>`** — bascule le LLM du wiki (`local`, `obfusque`, `infomaniak`, `deepseek` — préférence dans cet ordre). Sans argument : affiche le modèle actuel (lecture seule).

## Planification et courrier

- **/cron? `add <quand> [<canal>] <rappel|commande|consigne> <contenu>`** — aperçu d'une tâche planifiée (rien n'est créé).
- **/cron! `add <quand> [<canal>] <rappel|commande|consigne> <contenu>`** — crée réellement la tâche (canal par défaut : Obsidian, dossier `Réception/`).
- **/cron `list|rm|pause|reprendre [id]`** — gère les tâches planifiées.
- **/mail?** — aperçu d'un courriel : lignes `à :` et `objet :`, puis le corps (rien n'est envoyé).
- **/mail!** — envoie réellement le courriel, depuis tiron@secretarius.co.

## Porte Grok (Telegram seulement)

- **/jeton `ajouter|retirer <préfixe>` ou `lister`** — jetons des agents Grok (santiago). Le jeton s'affiche une seule fois : effacez le message après l'avoir collé dans Grok.
"""


def op_help() -> dict:
    return {"help": _HELP_TEXT}


def op_search(question: str) -> dict:
    try:
        results = WikiSearch(_wiki_root()).search(question, top_k=5)
        return {"results": [{"title": r.title, "excerpt": r.excerpt} for r in results]}
    except Exception as exc:
        return {"error": str(exc)}


def _state_path() -> Path:
    return _wiki_root() / ".ingest_state.json"


def _read_state() -> dict:
    p = _state_path()
    if not p.exists():
        return {"running": False, "last_run": None}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"running": False, "last_run": None}


def _write_state(state: dict) -> None:
    _state_path().write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")


# Un verrou running plus vieux que ce délai est considéré périmé (worker tué avant
# d'avoir libéré le verrou) et n'empêche plus un nouveau lancement.
_STALE_AFTER_SEC = 1800


def _worker_running() -> bool:
    """True seulement si un worker tourne ET que son verrou n'est pas périmé."""
    state = _read_state()
    if not state.get("running"):
        return False
    started = state.get("started_at")
    if started:
        try:
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(started)).total_seconds()
            if age > _STALE_AFTER_SEC:
                return False
        except Exception:
            pass
    return True


def _spawn_detached_worker() -> None:
    """Lance _ingest_worker en processus pleinement détaché (start_new_session), pour
    qu'il survive au nettoyage de l'outil exec d'OpenClaw (qui tue le groupe de l'exec)."""
    log = open(_wiki_root() / ".ingest_worker.log", "ab")
    subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "_ingest_worker"],
        stdin=subprocess.DEVNULL, stdout=log, stderr=log,
        start_new_session=True,
    )


def _pending_files(raw: Path) -> list[str]:
    if not raw.exists():
        return []
    ingestor = Ingestor(_wiki_root(), raw_path=raw)
    manifest = ingestor._load_manifest()
    # .md d'accompagnement d'un .pdf/.txt/.html de même nom : jamais ingéré seul
    # (même règle que ingest_raw_dir), donc jamais « en attente ».
    companions = {
        f.with_suffix(".md").name for f in raw.iterdir()
        if f.suffix.lower() in (".pdf", ".txt", ".html")
    }
    return [
        f.name for f in sorted(raw.iterdir())
        if f.suffix in _INGESTABLE_SUFFIXES
        and f.name not in manifest
        and f.name not in companions
        and f.name != ingestor._MANIFEST
    ]


def _blocked_files(raw: Path) -> list[str]:
    if not raw.exists():
        return []
    return sorted(f.name for f in raw.iterdir() if f.name.endswith(".url.error"))


def op_status() -> dict:
    state = _read_state()
    raw = _raw_dir()
    return {
        "running": bool(state.get("running")),
        "last_run": state.get("last_run"),
        "pending": len(_pending_files(raw)),
        "blocked_files": _blocked_files(raw),
    }


def op_ingest() -> dict:
    # Lance le worker détaché lui-même : un seul exec synchrone côté agent, pas de
    # dépendance au background:true d'OpenClaw (qui ne survit pas au nettoyage).
    pending = _pending_files(_raw_dir())
    if not pending:
        return {"status": "nothing_to_do", "queued": 0}
    if _worker_running():
        return {"status": "already_running", "queued": len(pending)}
    _spawn_detached_worker()
    return {"status": "launched", "queued": len(pending)}


def _ingest_llm_fallback() -> LLM | None:
    """Backend de repli, tenté quand WIKI_INGEST_LLM_BACKEND échoue (ex. timeout
    Ollama sur un texte long). Absent par défaut : aucun repli, comportement
    inchangé."""
    backend = os.environ.get("WIKI_INGEST_LLM_FALLBACK_BACKEND", "")
    if not backend:
        return None
    return LLM(
        backend=backend,
        model=os.environ.get("WIKI_INGEST_LLM_FALLBACK_MODEL", ""),
        base_url=os.environ.get("WIKI_INGEST_LLM_FALLBACK_BASE_URL", ""),
        api_key=os.environ.get("WIKI_INGEST_LLM_FALLBACK_API_KEY", ""),
    )


def _ingest_llm() -> LLM | None:
    """Backend LLM dédié à l'ingestion, distinct de WIKI_LLM_BACKEND (utilisé par
    /q et le reste de Wiki_LM). Absent par défaut : Ingestor retombe sur son
    propre LLM()/WIKI_LLM_BACKEND, comportement inchangé."""
    backend = os.environ.get("WIKI_INGEST_LLM_BACKEND", "")
    if not backend:
        return None
    return LLM(
        backend=backend,
        model=os.environ.get("WIKI_INGEST_LLM_MODEL", ""),
        fallback=_ingest_llm_fallback(),
    )


def _ingest_web_llm() -> LLM | None:
    """Backend pour le contenu web (source avec URL) : DeepSeek par défaut —
    politique LLM Secretarius (2026-09-30), un document web n'est pas
    confidentiel par définition, inutile de réserver le modèle local pour lui.
    Surchargeable (WIKI_INGEST_WEB_LLM_BACKEND vide = désactive la bascule,
    retombe sur WIKI_INGEST_LLM_BACKEND comme avant cette politique)."""
    backend = os.environ.get("WIKI_INGEST_WEB_LLM_BACKEND", "openai")
    if not backend:
        return None
    return LLM(
        backend=backend,
        model=os.environ.get("WIKI_INGEST_WEB_LLM_MODEL", "deepseek-v4-flash"),
        base_url=os.environ.get("WIKI_INGEST_WEB_LLM_BASE_URL", "https://api.deepseek.com/v1"),
        api_key=os.environ.get("WIKI_INGEST_WEB_LLM_API_KEY", "") or os.environ.get("DEEPSEEK_API_KEY", ""),
    )


def _do_ingest() -> dict:
    # ingest_raw_dir ne renvoie que les slugs des fichiers ingérés avec succès ;
    # les échecs sont marqués au manifeste mais absents de la liste. On dérive
    # donc le total des fichiers en attente avant traitement.
    raw = _raw_dir()
    queued = len(_pending_files(raw))
    ingestor = Ingestor(_wiki_root(), raw_path=raw, llm=_ingest_llm(), web_llm=_ingest_web_llm())
    slugs = ingestor.ingest_raw_dir()
    ingested = sum(1 for s in slugs if s)
    return {"status": "done", "ingested": ingested, "errors": queued - ingested, "total": queued}


def op_ingest_worker() -> dict:
    # Lancé détaché par op_ingest. Auto-gardé : pose le verrou running au début,
    # traite le batch (synchrone en interne), libère le verrou à la fin.
    if _worker_running():
        return {"status": "already_running"}
    _write_state({
        "running": True,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "last_run": None,
    })
    try:
        result = _do_ingest()
    except Exception as exc:
        result = {"status": "error", "error": str(exc)}
    _write_state({"running": False, "last_run": result})
    return {"status": "worker_done"}


def op_tags() -> dict:
    tags = collect_tags(_wiki_root() / "wiki")
    return {"tags": sorted(tags.keys())}


def op_lint() -> dict:
    report = WikiLint(_wiki_root()).run()
    from collections import Counter
    by_code = Counter(i.code for i in report.issues)
    return {
        "checked_pages": report.checked_pages,
        "errors": len(report.errors),
        "warnings": len(report.warnings),
        "by_code": dict(by_code),
    }


_REPAIR_FAMILIES = {"broken-link", "missing-frontmatter", "unlinked-mention", "unresolved-suggestion"}


def _repair(family: str, dry_run: bool) -> dict:
    family = family.strip()
    if not family:
        return {"status": "families", "available": sorted(_REPAIR_FAMILIES)}
    if family not in _REPAIR_FAMILIES:
        return {"error": f"Famille de réparation inconnue : {family!r}"}
    repairer = WikiRepair(_wiki_root())
    if family == "broken-link":
        report = repairer.repair_broken_links(dry_run=dry_run)
    elif family == "unlinked-mention":
        report = repairer.repair_unlinked_mentions(dry_run=dry_run)
    elif family == "unresolved-suggestion":
        report = repairer.repair_unresolved_suggestions(dry_run=dry_run)
    else:
        report = repairer.repair_frontmatter(dry_run=dry_run)
    return {
        "family": report.family,
        "dry_run": report.dry_run,
        "before_count": report.before_count,
        "after_count": report.after_count,
        "changes": report.changes,
    }


def op_repair_preview(family: str) -> dict:
    return _repair(family, dry_run=True)


def op_repair(family: str) -> dict:
    return _repair(family, dry_run=False)


def _delete(slug: str, dry_run: bool) -> dict:
    """Suppression propre d'une page (src-/c-/e-) et de sa cascade — voir
    Ingestor._trash_page_full. dry_run=True ne modifie rien sur disque."""
    if not slug:
        return {"error": "slug manquant"}
    try:
        ingestor = Ingestor(_wiki_root(), raw_path=_raw_dir())
        affected = ingestor._trash_page_full(slug, dry_run=dry_run)
        return {"status": "ok", "slug": slug, "affected": affected}
    except FileNotFoundError as exc:
        return {"error": str(exc)}


def op_delete_preview(slug: str) -> dict:
    return _delete(slug, dry_run=True)


def op_delete(slug: str) -> dict:
    return _delete(slug, dry_run=False)


def _reingest(slug: str, dry_run: bool) -> dict:
    if not slug:
        return {"error": "slug manquant"}
    ingestor = Ingestor(_wiki_root(), raw_path=_raw_dir())
    return ingestor.reingest_source(slug, dry_run=dry_run)


def op_reingest_preview(slug: str) -> dict:
    return _reingest(slug, dry_run=True)


def op_reingest(slug: str) -> dict:
    return _reingest(slug, dry_run=False)


def _pending_review(sources_dir: Path) -> list[Path]:
    """Pages src- résumées par le LLM (## Résumé présent — exclut les notes
    verbatim et les stubs, jamais réécrits par le LLM) et non vérifiées,
    triées de la plus ancienne à la plus récente (file FIFO)."""
    if not sources_dir.exists():
        return []
    out = []
    for p in sorted(sources_dir.glob("src-*.md")):
        try:
            post = frontmatter.load(p)
        except Exception:
            continue
        if "## Résumé" not in post.content:
            continue
        if post.get("vérifié", False):
            continue
        out.append(p)
    return sorted(out, key=lambda p: p.stat().st_mtime)


def op_review() -> dict:
    pending = _pending_review(_wiki_root() / "wiki" / "sources")
    if not pending:
        return {"status": "empty"}
    path = pending[0]
    return {"status": "ok", "slug": path.stem, "content": path.read_text(encoding="utf-8")}


def op_verify(slug: str) -> dict:
    if not slug:
        return {"error": "slug manquant"}
    path = slug_to_path(_wiki_root() / "wiki", slug)
    if not path.exists():
        return {"error": f"Page introuvable pour le slug {slug!r}"}
    try:
        post = frontmatter.load(path)
    except Exception as exc:
        return {"error": str(exc)}
    post["vérifié"] = True
    path.write_text(frontmatter.dumps(post), encoding="utf-8")
    return {"status": "ok", "slug": slug}


def _kb_update_state() -> Path:
    return _wiki_root() / ".kb_update_state.json"


def op_kb_update() -> dict:
    wiki_dir = _wiki_root() / "wiki"
    clusterings_dir = wiki_dir / "clusterings"
    if not clusterings_dir.exists():
        return {"status": "error", "reason": "répertoire clusterings/ introuvable"}
    candidates = sorted(
        (c for c in clusterings_dir.iterdir() if c.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return {"status": "error", "reason": "aucun clustering disponible"}
    clustering_name = candidates[0].name
    stats = update_kb(
        wiki_root=wiki_dir,
        clustering_name=clustering_name,
        embed_dir=_DEFAULT_EMBED_DIR,
        # _DEFAULT_KB_DIR (kb_update.py) pointe en dur vers l'ancien coffre
        # Arbath, ignorant WIKI_PATH — kb_dir doit suivre le wiki courant.
        kb_dir=_wiki_root() / "knowledge_base",
    )
    return {"status": "ok", "clustering": clustering_name, **stats}


def op_kb_update_worker() -> dict:
    state = _kb_update_state()
    try:
        result = op_kb_update()
    except Exception as exc:
        result = {"status": "error", "error": str(exc)}
    state.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return {"status": "worker_done"}


def main(argv: list[str]) -> dict:
    if not argv:
        return {"error": "usage: wiki.py <capture|ingest|status|query> [arg]"}
    op, arg = argv[0], (argv[1] if len(argv) > 1 else "")
    if op == "capture":
        return op_capture(arg)
    if op == "ingest":
        return op_ingest()
    if op == "status":
        return op_status()
    if op == "query":
        return op_query(arg)
    if op == "search":
        return op_search(arg)
    if op == "tags":
        return op_tags()
    if op == "kb_update":
        return op_kb_update()
    if op == "delete_preview":
        return op_delete_preview(arg)
    if op == "delete":
        return op_delete(arg)
    if op == "review":
        return op_review()
    if op == "verify":
        return op_verify(arg)
    if op == "_kb_update_worker":
        return op_kb_update_worker()
    if op == "_ingest_worker":
        return op_ingest_worker()
    return {"error": f"opération inconnue: {op}"}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:]), ensure_ascii=False))
    sys.exit(0)
