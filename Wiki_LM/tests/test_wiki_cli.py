"""Tests de la façade CLI wiki.py (agent wiki SLM)."""

import importlib
import os


def _wiki(monkeypatch, tmp_path):
    monkeypatch.setenv("WIKI_PATH", str(tmp_path))
    (tmp_path / "raw").mkdir(exist_ok=True)
    import wiki
    importlib.reload(wiki)
    return wiki


def test_bootstrap_api_key_from_file(monkeypatch, tmp_path):
    key_file = tmp_path / "infomaniak-key"
    key_file.write_text("secret-xyz\n")
    monkeypatch.setenv("OPENAI_API_KEY_FILE", str(key_file))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _wiki(monkeypatch, tmp_path)
    assert os.environ["OPENAI_API_KEY"] == "secret-xyz"


def test_bootstrap_keeps_existing_api_key(monkeypatch, tmp_path):
    key_file = tmp_path / "infomaniak-key"
    key_file.write_text("from-file\n")
    monkeypatch.setenv("OPENAI_API_KEY_FILE", str(key_file))
    monkeypatch.setenv("OPENAI_API_KEY", "already-set")
    _wiki(monkeypatch, tmp_path)
    assert os.environ["OPENAI_API_KEY"] == "already-set"


def test_capture_url_with_tags(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    out = wiki.op_capture("#a #b https://example.com note libre")
    # texte + URL → un seul .url combiné (note embarquée, pas de .md séparé)
    assert len(out["files"]) == 1
    fname = out["files"][0]
    assert fname.endswith(".url.md")
    content = (tmp_path / "raw" / fname).read_text()
    assert "https://example.com" in content
    assert "tags: a, b" in content
    assert "note libre" in content
    assert [p.name for p in (tmp_path / "raw").glob("*.md")] == [fname]


def test_capture_file_directive_reads_file_under_wiki_root(monkeypatch, tmp_path):
    """Usage légitime : file: pointe vers une pièce jointe déjà déposée sous
    le wiki (ex. attachments/), comme le fait le pont Telegram/le plugin."""
    wiki = _wiki(monkeypatch, tmp_path)
    attach_dir = tmp_path / "attachments"
    attach_dir.mkdir()
    attached = attach_dir / "piece-jointe.txt"
    attached.write_text("Contenu de la pièce jointe.", encoding="utf-8")

    out = wiki.op_capture(f"#tag file:{attached}")

    fname = out["files"][0]
    content = (tmp_path / "raw" / fname).read_text(encoding="utf-8")
    assert "Contenu de la pièce jointe." in content


def test_capture_file_directive_ignores_path_outside_wiki_root(monkeypatch, tmp_path):
    """Revue DSH du 16/09/2026 : file: lisait n'importe quel chemin de
    l'hôte — combiné à un serveur sans jeton, n'importe qui pouvait faire
    lire un fichier arbitraire via /run + /c file:<chemin>. Un chemin hors
    du wiki_root doit maintenant être silencieusement ignoré."""
    wiki = _wiki(monkeypatch, tmp_path)
    outside = tmp_path.parent / "hors-du-wiki-secret.txt"
    outside.write_text("CONTENU SENSIBLE HORS DU WIKI", encoding="utf-8")

    out = wiki.op_capture(f"#tag note libre file:{outside}")

    fname = out["files"][0]
    content = (tmp_path / "raw" / fname).read_text(encoding="utf-8")
    assert "CONTENU SENSIBLE" not in content
    outside.unlink()


def test_capture_file_relative_path_resolved_from_wiki_root(monkeypatch, tmp_path):
    """/c file:attachments/x.txt : chemin relatif à la racine du wiki, pas au
    répertoire de travail du serveur (tools/)."""
    wiki = _wiki(monkeypatch, tmp_path)
    (tmp_path / "attachments").mkdir()
    (tmp_path / "attachments" / "note.txt").write_text("Texte relatif.", encoding="utf-8")
    monkeypatch.chdir(tmp_path.parent)

    out = wiki.op_capture("#tag file:attachments/note.txt")

    content = (tmp_path / "raw" / out["files"][0]).read_text(encoding="utf-8")
    assert "Texte relatif." in content


def test_capture_file_relative_path_cannot_escape_wiki_root(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    outside = tmp_path.parent / "hors-du-wiki-relatif.txt"
    outside.write_text("CONTENU SENSIBLE", encoding="utf-8")

    out = wiki.op_capture(f"#tag note file:../{outside.name}")

    content = (tmp_path / "raw" / out["files"][0]).read_text(encoding="utf-8")
    assert "CONTENU SENSIBLE" not in content
    outside.unlink()


def test_capture_file_pdf_copied_to_raw(monkeypatch, tmp_path):
    """Un PDF n'est pas lu comme texte : il est copié dans raw/ pour
    l'ingestion, la note et les tags l'accompagnent."""
    wiki = _wiki(monkeypatch, tmp_path)
    (tmp_path / "attachments").mkdir()
    pdf = tmp_path / "attachments" / "facture.pdf"
    pdf.write_bytes(b"%PDF-1.4\n\xff\xfe binaire")

    out = wiki.op_capture("#compta à classer file:attachments/facture.pdf")

    assert "error" not in out
    copies = [f for f in out["files"] if f.endswith(".pdf")]
    assert len(copies) == 1
    assert (tmp_path / "raw" / copies[0]).read_bytes() == pdf.read_bytes()
    sidecar = (tmp_path / "raw" / copies[0]).with_suffix(".md").read_text(encoding="utf-8")
    assert "compta" in sidecar and "à classer" in sidecar


def test_capture_file_pdf_already_captured(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    (tmp_path / "attachments").mkdir()
    (tmp_path / "attachments" / "a.pdf").write_bytes(b"%PDF-1.4 meme contenu")
    wiki.op_capture("file:attachments/a.pdf")

    out = wiki.op_capture("file:attachments/a.pdf")

    assert "déjà" in out["error"]


def test_capture_file_unsupported_type_reports_error(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    (tmp_path / "attachments").mkdir()
    (tmp_path / "attachments" / "photo.jpg").write_bytes(b"\xff\xd8\xff")

    out = wiki.op_capture("#tag file:attachments/photo.jpg")

    assert "photo.jpg" in out["error"]
    assert list((tmp_path / "raw").iterdir()) == []


def test_capture_file_missing_reports_error(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)

    out = wiki.op_capture("#tag file:attachments/absent.pdf")

    assert "absent.pdf" in out["error"]
    assert list((tmp_path / "raw").iterdir()) == []


def test_query_returns_synthesis(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)

    class _R:
        text = "Synthèse."
        references = ["src-a"]
        history_slug = "20260908-120000-question"
        brief = "Résumé."

    class _Q:
        def __init__(self, *a, **k):
            pass

        def query(self, q, top_k=5, vault_name=None):
            return _R()

    monkeypatch.setattr(wiki, "WikiQuery", _Q)
    out = wiki.op_query("question ?")
    assert out["synthesis"] == "Synthèse."
    assert out["references"] == ["src-a"]
    assert out["brief"] == "Résumé."
    # chemin relatif à la racine du coffre : <nom du dossier wiki>/historique/<slug>.md
    assert out["history_path"] == f"{tmp_path.name}/historique/20260908-120000-question.md"


def test_query_empty_kb(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)

    class _R:
        text = ""
        references = []

    class _Q:
        def __init__(self, *a, **k):
            pass

        def query(self, q, top_k=5, vault_name=None):
            return _R()

    monkeypatch.setattr(wiki, "WikiQuery", _Q)
    assert "error" in wiki.op_query("q")


def test_help_lists_all_commands_including_itself(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)

    out = wiki.op_help()

    assert "help" in out
    text = out["help"]
    for command in [
        "/c", "/q", "/ingest", "/wikistatus", "/r", "/tags", "/kbupdate",
        "/relire", "/verifie", "/supprimer?", "/supprimer!", "/lint",
        "/repair?", "/repair!", "/switch-wiki-model", "/help",
    ]:
        assert command in text, f"{command} absent du texte d'aide"


def test_help_separates_read_only_from_writing_commands(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    text = wiki.op_help()["help"]

    read_only = ["/wikistatus", "/r", "/tags", "/relire", "/supprimer?", "/lint", "/repair?"]
    writes = ["/c", "/q", "/ingest", "/kbupdate", "/verifie", "/supprimer!", "/repair!", "/switch-wiki-model"]

    consultation_idx = text.index("Consultation")
    modification_idx = text.index("Modification")
    assert consultation_idx < modification_idx

    for command in read_only:
        idx = text.index(command)
        assert consultation_idx < idx < modification_idx, f"{command} hors de la section Consultation"
    for command in writes:
        idx = text.index(command)
        assert idx > modification_idx, f"{command} hors de la section Modification"


def test_switch_model_empty_arg_reports_current_status_without_writing(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "WIKI_LLM_BACKEND=openai\nOPENAI_MODEL=deepseek-v4-flash\n"
        "OPENAI_BASE_URL=https://api.deepseek.com/v1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(wiki, "_wiki_env_path", lambda: env_path)

    out = wiki.op_switch_model("")

    assert out == {
        "status": "current",
        "backend": "openai",
        "model": "deepseek-v4-flash",
        "base_url": "https://api.deepseek.com/v1",
        "alias": "deepseek",
        "available": ["deepseek", "infomaniak", "local", "obfusque"],
    }
    assert env_path.read_text(encoding="utf-8") == (
        "WIKI_LLM_BACKEND=openai\nOPENAI_MODEL=deepseek-v4-flash\n"
        "OPENAI_BASE_URL=https://api.deepseek.com/v1\n"
    )


def test_switch_model_empty_arg_with_unrecognized_values_has_no_alias(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "WIKI_LLM_BACKEND=ollama\nOPENAI_MODEL=qwen2.5\nOPENAI_BASE_URL=http://x\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(wiki, "_wiki_env_path", lambda: env_path)

    out = wiki.op_switch_model("  ")

    assert out["alias"] is None
    assert out["status"] == "current"


def test_switch_model_unknown_alias(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    env_path = tmp_path / ".env"
    env_path.write_text("WIKI_LLM_BACKEND=openai\n", encoding="utf-8")
    monkeypatch.setattr(wiki, "_wiki_env_path", lambda: env_path)

    out = wiki.op_switch_model("inconnu")

    assert "error" in out
    assert env_path.read_text(encoding="utf-8") == "WIKI_LLM_BACKEND=openai\n"


def test_switch_model_replaces_existing_keys(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "WIKI_LLM_BACKEND=openai\nOPENAI_MODEL=deepseek-v4-flash\n"
        "OPENAI_BASE_URL=https://api.deepseek.com/v1\nOTHER=untouched\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(wiki, "_wiki_env_path", lambda: env_path)

    out = wiki.op_switch_model("infomaniak")

    content = env_path.read_text(encoding="utf-8")
    assert "OPENAI_MODEL=mistralai/Mistral-Small-4-119B-2603" in content
    assert "OPENAI_BASE_URL=https://api.infomaniak.com/2/ai/109005/openai/v1" in content
    assert "OTHER=untouched" in content
    assert content.count("OPENAI_MODEL=") == 1
    assert out == {
        "alias": "infomaniak",
        "backend": "openai",
        "model": "mistralai/Mistral-Small-4-119B-2603",
        "base_url": "https://api.infomaniak.com/2/ai/109005/openai/v1",
        "api_key_env": "INFOMANIAK_API_KEY",
    }


def test_switch_model_appends_missing_keys(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    env_path = tmp_path / ".env"
    env_path.write_text("SOMETHING=else\n", encoding="utf-8")
    monkeypatch.setattr(wiki, "_wiki_env_path", lambda: env_path)

    wiki.op_switch_model("obfusque")

    content = env_path.read_text(encoding="utf-8")
    assert "SOMETHING=else" in content
    assert "WIKI_LLM_BACKEND=openai" in content
    assert "OPENAI_BASE_URL=http://127.0.0.1:8001/v1" in content


def test_switch_model_missing_env_file(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    monkeypatch.setattr(wiki, "_wiki_env_path", lambda: tmp_path / "absent.env")

    out = wiki.op_switch_model("deepseek")

    assert "error" in out


def test_history_path_is_relative_to_vault_root_in_sandbox(monkeypatch, tmp_path):
    # Dans le sandbox, WIKI_PATH pointe directement sur /Wiki_LM : le chemin
    # rendu doit rester relatif à la racine du coffre, pas absolu.
    wiki = _wiki(monkeypatch, tmp_path)
    from pathlib import Path
    monkeypatch.setattr(wiki, "_wiki_root", lambda: Path("/Wiki_LM"))
    assert wiki._history_path("20260908-120000-question") == (
        "Wiki_LM/historique/20260908-120000-question.md")


def test_search_returns_results(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)

    class _R:
        def __init__(self, title, excerpt):
            self.title = title
            self.excerpt = excerpt

    class _S:
        def __init__(self, *a, **k):
            pass

        def search(self, q, top_k=5):
            return [_R("Titre A", "extrait A"), _R("Titre B", "extrait B")]

    monkeypatch.setattr(wiki, "WikiSearch", _S)
    out = wiki.op_search("mots-clés")
    assert out == {"results": [
        {"title": "Titre A", "excerpt": "extrait A"},
        {"title": "Titre B", "excerpt": "extrait B"},
    ]}


def test_search_no_results(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)

    class _S:
        def __init__(self, *a, **k):
            pass

        def search(self, q, top_k=5):
            return []

    monkeypatch.setattr(wiki, "WikiSearch", _S)
    out = wiki.op_search("mots-clés")
    assert out == {"results": []}


def test_search_exception_returns_error(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)

    class _S:
        def __init__(self, *a, **k):
            raise FileNotFoundError("wiki/ introuvable")

    monkeypatch.setattr(wiki, "WikiSearch", _S)
    out = wiki.op_search("mots-clés")
    assert "error" in out


def test_main_search_dispatch(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)

    class _S:
        def __init__(self, *a, **k):
            pass

        def search(self, q, top_k=5):
            return []

    monkeypatch.setattr(wiki, "WikiSearch", _S)
    out = wiki.main(["search", "mots-clés"])
    assert "results" in out


def test_status_empty(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    out = wiki.op_status()
    assert out["running"] is False
    assert out["last_run"] is None
    assert out["pending"] == 0


def test_status_running_with_pending(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    (tmp_path / "raw" / "x.url").write_text("https://example.com\n")
    wiki._write_state({"running": True, "last_run": None})
    out = wiki.op_status()
    assert out["running"] is True
    assert out["pending"] == 1


def test_status_reports_blocked_files(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    (tmp_path / "raw" / "bad.url.error").write_text("https://x\n")
    out = wiki.op_status()
    assert out["blocked_files"] == ["bad.url.error"]
    assert out["pending"] == 0  # un .url.error n'est pas "pending"


def test_status_ignores_companion_md(monkeypatch, tmp_path):
    # Le .md d'accompagnement d'un PDF n'est jamais ingéré seul (ingest_raw_dir
    # l'écarte) : il ne doit pas compter comme en attente pour toujours.
    wiki = _wiki(monkeypatch, tmp_path)
    (tmp_path / "raw" / "doc.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "raw" / "doc.md").write_text("---\ntags: [x]\n---\n")
    (tmp_path / "raw" / "note.md").write_text("une note seule\n")
    assert wiki._pending_files(tmp_path / "raw") == ["doc.pdf", "note.md"]


def test_ingest_nothing_to_do_with_ingested_pdf_and_companion(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    raw = tmp_path / "raw"
    (raw / "doc.pdf").write_bytes(b"%PDF-1.4")
    (raw / "doc.md").write_text("---\ntags: [x]\n---\n")
    wiki.Ingestor(tmp_path, raw_path=raw)._mark_ingested("doc.pdf", "src-doc")
    assert wiki.op_ingest() == {"status": "nothing_to_do", "queued": 0}


def test_ingest_nothing_to_do(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    assert wiki.op_ingest() == {"status": "nothing_to_do", "queued": 0}


def test_ingest_launches_detached_worker(monkeypatch, tmp_path):
    # op_ingest lance le worker détaché lui-même (un seul exec synchrone côté agent).
    wiki = _wiki(monkeypatch, tmp_path)
    (tmp_path / "raw" / "x.url").write_text("https://example.com\n")
    spawned = {"n": 0}
    monkeypatch.setattr(wiki, "_spawn_detached_worker",
                        lambda: spawned.__setitem__("n", spawned["n"] + 1), raising=False)
    out = wiki.op_ingest()
    assert out == {"status": "launched", "queued": 1}
    assert spawned["n"] == 1


def test_ingest_already_running_does_not_launch(monkeypatch, tmp_path):
    from datetime import datetime, timezone
    wiki = _wiki(monkeypatch, tmp_path)
    (tmp_path / "raw" / "x.url").write_text("https://example.com\n")
    wiki._write_state({"running": True,
                       "started_at": datetime.now(timezone.utc).isoformat(),
                       "last_run": None})
    spawned = {"n": 0}
    monkeypatch.setattr(wiki, "_spawn_detached_worker",
                        lambda: spawned.__setitem__("n", spawned["n"] + 1), raising=False)
    assert wiki.op_ingest() == {"status": "already_running", "queued": 1}
    assert spawned["n"] == 0


def test_ingest_stale_lock_relaunches(monkeypatch, tmp_path):
    # Un verrou running vieux (worker tué) est considéré périmé -> on relance.
    from datetime import datetime, timezone, timedelta
    wiki = _wiki(monkeypatch, tmp_path)
    (tmp_path / "raw" / "x.url").write_text("https://example.com\n")
    old = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    wiki._write_state({"running": True, "started_at": old, "last_run": None})
    spawned = {"n": 0}
    monkeypatch.setattr(wiki, "_spawn_detached_worker",
                        lambda: spawned.__setitem__("n", spawned["n"] + 1), raising=False)
    out = wiki.op_ingest()
    assert out == {"status": "launched", "queued": 1}
    assert spawned["n"] == 1


def test_ingest_worker_skips_when_already_running(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    wiki._write_state({"running": True, "last_run": "sentinel"})
    called = {"ingest": False}

    class _Ing:
        _MANIFEST = ".ingested"

        def __init__(self, *a, **k):
            pass

        def _load_manifest(self):
            return {}

        def ingest_raw_dir(self, *a, **k):
            called["ingest"] = True
            return []

    monkeypatch.setattr(wiki, "Ingestor", _Ing)
    assert wiki.op_ingest_worker() == {"status": "already_running"}
    assert called["ingest"] is False
    assert wiki._read_state()["last_run"] == "sentinel"


def test_ingest_worker_backend_par_defaut_non_surchargé(monkeypatch, tmp_path):
    # WIKI_INGEST_LLM_BACKEND absent -> Ingestor reçoit llm=None (son propre
    # défaut LLM()/WIKI_LLM_BACKEND s'applique, comportement inchangé).
    wiki = _wiki(monkeypatch, tmp_path)
    monkeypatch.delenv("WIKI_INGEST_LLM_BACKEND", raising=False)
    captured = {}

    class _Ing:
        _MANIFEST = ".ingested"

        def __init__(self, *a, **k):
            captured.update(k)

        def _load_manifest(self):
            return {}

        def ingest_raw_dir(self, *a, **k):
            return []

    monkeypatch.setattr(wiki, "Ingestor", _Ing)
    wiki.op_ingest_worker()
    assert captured.get("llm") is None


def test_ingest_worker_backend_surchargeable(monkeypatch, tmp_path):
    # WIKI_INGEST_LLM_BACKEND=ollama -> Ingestor reçoit une instance LLM dédiée,
    # distincte de celle utilisée par /q (WIKI_LLM_BACKEND reste inchangée).
    wiki = _wiki(monkeypatch, tmp_path)
    monkeypatch.setenv("WIKI_INGEST_LLM_BACKEND", "ollama")
    monkeypatch.setenv("WIKI_INGEST_LLM_MODEL", "qwen3:8b")
    captured = {}

    class _Ing:
        _MANIFEST = ".ingested"

        def __init__(self, *a, **k):
            captured.update(k)

        def _load_manifest(self):
            return {}

        def ingest_raw_dir(self, *a, **k):
            return []

    monkeypatch.setattr(wiki, "Ingestor", _Ing)
    wiki.op_ingest_worker()
    llm = captured.get("llm")
    assert llm is not None
    assert llm._backend.__class__.__name__ == "_OllamaBackend"
    assert llm._backend.model == "qwen3:8b"


def test_ingest_worker_sans_fallback_configure(monkeypatch, tmp_path):
    # WIKI_INGEST_LLM_FALLBACK_BACKEND absente -> pas de repli (comportement
    # inchangé), même avec un backend d'ingestion dédié.
    wiki = _wiki(monkeypatch, tmp_path)
    monkeypatch.setenv("WIKI_INGEST_LLM_BACKEND", "ollama")
    captured = {}

    class _Ing:
        _MANIFEST = ".ingested"

        def __init__(self, *a, **k):
            captured.update(k)

        def _load_manifest(self):
            return {}

        def ingest_raw_dir(self, *a, **k):
            return []

    monkeypatch.setattr(wiki, "Ingestor", _Ing)
    wiki.op_ingest_worker()
    assert captured["llm"]._fallback is None


def test_ingest_worker_fallback_configure(monkeypatch, tmp_path):
    # Les 4 variables WIKI_INGEST_LLM_FALLBACK_* construisent un LLM de repli
    # attaché au LLM d'ingestion — cas réel : Qwen3-8B local (Ollama) en
    # principal, proxy OpenAI local vers Qwen3-14B obfusqué (Modal) en repli.
    wiki = _wiki(monkeypatch, tmp_path)
    monkeypatch.setenv("WIKI_INGEST_LLM_BACKEND", "ollama")
    monkeypatch.setenv("WIKI_INGEST_LLM_FALLBACK_BACKEND", "openai")
    monkeypatch.setenv("WIKI_INGEST_LLM_FALLBACK_MODEL", "qwen3-14b-h128-a1-h02")
    monkeypatch.setenv("WIKI_INGEST_LLM_FALLBACK_BASE_URL", "http://127.0.0.1:8001/v1")
    monkeypatch.setenv("WIKI_INGEST_LLM_FALLBACK_API_KEY", "local")
    captured = {}

    class _Ing:
        _MANIFEST = ".ingested"

        def __init__(self, *a, **k):
            captured.update(k)

        def _load_manifest(self):
            return {}

        def ingest_raw_dir(self, *a, **k):
            return []

    monkeypatch.setattr(wiki, "Ingestor", _Ing)
    wiki.op_ingest_worker()
    fallback = captured["llm"]._fallback
    assert fallback is not None
    assert fallback._backend.model == "qwen3-14b-h128-a1-h02"
    assert str(fallback._backend._client.base_url).rstrip("/") == "http://127.0.0.1:8001/v1"


def test_do_ingest_writes_last_run(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    # Deux fichiers en attente ; ingest_raw_dir ne renvoie que les succès
    # (les échecs n'apparaissent pas dans la liste — vrai contrat d'ingest.py).
    (tmp_path / "raw" / "a.url").write_text("https://a.example\n")
    (tmp_path / "raw" / "b.md").write_text("note\n")

    class _Ing:
        _MANIFEST = ".ingested"

        def __init__(self, *a, **k):
            pass

        def _load_manifest(self):
            return {}

        def ingest_raw_dir(self, *a, **k):
            return ["src-a"]  # un seul succès ; le second a échoué (absent)

    monkeypatch.setattr(wiki, "Ingestor", _Ing)
    wiki.op_ingest_worker()
    st = wiki._read_state()
    assert st["running"] is False
    assert st["last_run"]["total"] == 2
    assert st["last_run"]["ingested"] == 1
    assert st["last_run"]["errors"] == 1


def test_main_unknown_op(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    assert "error" in wiki.main(["nope"])


def test_main_no_args(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    assert "error" in wiki.main([])


def test_main_capture_dispatch(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    out = wiki.main(["capture", "https://example.com"])
    assert "files" in out


def test_cli_subprocess_outputs_json(monkeypatch, tmp_path):
    import subprocess as sp
    import sys as _sys
    env = {**__import__("os").environ, "WIKI_PATH": str(tmp_path)}
    (tmp_path / "raw").mkdir(exist_ok=True)
    wiki_py = __import__("pathlib").Path(__file__).parent.parent / "tools" / "wiki.py"
    r = sp.run([_sys.executable, str(wiki_py), "status"],
               capture_output=True, text=True, env=env)
    assert r.returncode == 0
    import json as _json
    data = _json.loads(r.stdout)
    assert data["running"] is False


def test_op_kb_update_kb_dir_suit_wiki_path(monkeypatch, tmp_path):
    # Régression (2026-09-10) : op_kb_update passait _DEFAULT_KB_DIR
    # (kb_update.py), qui pointe en dur vers ~/Documents/Arbath/Wiki_LM,
    # ignorant WIKI_PATH — /kbupdate échouait en prod (mkdir sur un
    # répertoire Arbath inexistant dans le sandbox).
    wiki = _wiki(monkeypatch, tmp_path)
    (tmp_path / "wiki" / "clusterings" / "clustering-embeddings-transfers-0.4").mkdir(parents=True)
    captured = {}

    def fake_update_kb(**kwargs):
        captured.update(kwargs)
        return {"created": 0, "updated": 0, "excluded": 0}

    monkeypatch.setattr(wiki, "update_kb", fake_update_kb)
    result = wiki.op_kb_update()

    assert result["status"] == "ok"
    assert captured["kb_dir"] == tmp_path / "knowledge_base"


def _write_wiki_page(tmp_path, subdir: str, slug: str, sources=None):
    import frontmatter
    post = frontmatter.Post("# Test", title=slug, category=subdir.rstrip("s"))
    if sources is not None:
        post["sources"] = sources
    d = tmp_path / "wiki" / subdir
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{slug}.md").write_text(frontmatter.dumps(post), encoding="utf-8")


def test_delete_preview_ne_modifie_rien(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    _write_wiki_page(tmp_path, "sources", "src-a")
    _write_wiki_page(tmp_path, "concepts", "c-related", sources=["src-a"])

    out = wiki.op_delete_preview("src-a")

    assert out["status"] == "ok"
    assert "src-a" in out["affected"]
    assert "c-related" in out["affected"]
    # Rien n'a bougé : essai à blanc.
    assert (tmp_path / "wiki" / "sources" / "src-a.md").exists()
    assert (tmp_path / "wiki" / "concepts" / "c-related.md").exists()


def test_delete_applique_pour_de_vrai(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    _write_wiki_page(tmp_path, "sources", "src-a")
    _write_wiki_page(tmp_path, "concepts", "c-related", sources=["src-a"])

    out = wiki.op_delete("src-a")

    assert out["status"] == "ok"
    assert set(out["affected"]) == {"src-a", "c-related"}
    assert not (tmp_path / "wiki" / "sources" / "src-a.md").exists()
    assert (tmp_path / "wiki" / "poubelle" / "src-a.md").exists()
    assert (tmp_path / "wiki" / "poubelle" / "c-related.md").exists()


def test_delete_slug_introuvable(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    out = wiki.op_delete_preview("src-inexistant")
    assert "error" in out


def test_delete_sans_slug(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    out = wiki.op_delete_preview("")
    assert "error" in out


def test_main_delete_preview_dispatch(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    _write_wiki_page(tmp_path, "sources", "src-a")
    out = wiki.main(["delete_preview", "src-a"])
    assert out["status"] == "ok"
    assert (tmp_path / "wiki" / "sources" / "src-a.md").exists()


def test_main_delete_dispatch(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    _write_wiki_page(tmp_path, "sources", "src-a")
    out = wiki.main(["delete", "src-a"])
    assert out["status"] == "ok"
    assert not (tmp_path / "wiki" / "sources" / "src-a.md").exists()


def _write_source_page(tmp_path, slug: str, resume: bool = True, verifie=None, mtime=None):
    import frontmatter
    body = "# Test\n\n## Résumé\n\nTexte.\n" if resume else "# Note\n\nTexte verbatim.\n"
    post = frontmatter.Post(body, title=slug, category="source")
    if verifie is not None:
        post["vérifié"] = verifie
    d = tmp_path / "wiki" / "sources"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{slug}.md"
    p.write_text(frontmatter.dumps(post), encoding="utf-8")
    if mtime is not None:
        import os
        os.utime(p, (mtime, mtime))
    return p


def test_review_rien_en_attente(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    out = wiki.op_review()
    assert out["status"] == "empty"


def test_review_ignore_les_pages_sans_resume(monkeypatch, tmp_path):
    # Note locale verbatim (pas de ## Résumé) : jamais résumée par le LLM,
    # aucun risque à relire — hors périmètre de la file.
    wiki = _wiki(monkeypatch, tmp_path)
    _write_source_page(tmp_path, "src-note", resume=False)
    out = wiki.op_review()
    assert out["status"] == "empty"


def test_review_ignore_les_pages_deja_verifiees(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    _write_source_page(tmp_path, "src-a", verifie=True)
    out = wiki.op_review()
    assert out["status"] == "empty"


def test_review_page_sans_champ_verifie_compte_comme_en_attente(monkeypatch, tmp_path):
    # Pages antérieures à la fonctionnalité : pas de champ du tout -> en attente.
    wiki = _wiki(monkeypatch, tmp_path)
    _write_source_page(tmp_path, "src-a")
    out = wiki.op_review()
    assert out["status"] == "ok"
    assert out["slug"] == "src-a"
    assert "content" in out


def test_review_ordre_fifo_plus_ancienne_dabord(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    _write_source_page(tmp_path, "src-recent", verifie=False, mtime=2000)
    _write_source_page(tmp_path, "src-ancien", verifie=False, mtime=1000)
    out = wiki.op_review()
    assert out["slug"] == "src-ancien"


def test_verify_marque_la_page(monkeypatch, tmp_path):
    import frontmatter
    wiki = _wiki(monkeypatch, tmp_path)
    _write_source_page(tmp_path, "src-a", verifie=False)
    out = wiki.op_verify("src-a")
    assert out["status"] == "ok"
    post = frontmatter.loads((tmp_path / "wiki" / "sources" / "src-a.md").read_text())
    assert post["vérifié"] is True


def test_verify_disparait_de_la_file(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    _write_source_page(tmp_path, "src-a", verifie=False)
    wiki.op_verify("src-a")
    out = wiki.op_review()
    assert out["status"] == "empty"


def test_verify_slug_introuvable(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    out = wiki.op_verify("src-inexistant")
    assert "error" in out


def test_verify_sans_slug(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    out = wiki.op_verify("")
    assert "error" in out


def test_main_review_dispatch(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    _write_source_page(tmp_path, "src-a")
    out = wiki.main(["review", ""])
    assert out["status"] == "ok"


def test_main_verify_dispatch(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    _write_source_page(tmp_path, "src-a", verifie=False)
    out = wiki.main(["verify", "src-a"])
    assert out["status"] == "ok"


class TestOpCaptureVaultName:
    def test_forwards_vault_name_to_raw_file(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)
        out = wiki.op_capture("note libre", vault_name="Arbath")
        raw_file = tmp_path / "raw" / out["files"][0]
        assert "vault: Arbath" in raw_file.read_text(encoding="utf-8")

    def test_no_vault_line_without_vault_name(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)
        out = wiki.op_capture("note libre")
        raw_file = tmp_path / "raw" / out["files"][0]
        assert "vault:" not in raw_file.read_text(encoding="utf-8")


class TestOpQueryVaultName:
    def test_forwards_vault_name_to_query(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)

        class _R:
            text = "Synthèse."
            references = []
            history_slug = "slug"
            brief = "Bref."

        calls = []

        class _Q:
            def __init__(self, *a, **k):
                pass

            def query(self, q, top_k=5, vault_name=None):
                calls.append(vault_name)
                return _R()

        monkeypatch.setattr(wiki, "WikiQuery", _Q)
        wiki.op_query("question ?", vault_name="Arbath")
        wiki.op_query("question ?")

        assert calls == ["Arbath", None]


class TestOpLint:
    def test_returns_counts_by_code(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)

        class _FakeIssue:
            def __init__(self, code):
                self.code = code

        class _FakeReport:
            checked_pages = 3
            issues = [_FakeIssue("broken-link"), _FakeIssue("broken-link"), _FakeIssue("missing-frontmatter")]

            @property
            def errors(self):
                return self.issues

            @property
            def warnings(self):
                return []

        class _FakeLint:
            def __init__(self, wiki_path):
                pass

            def run(self):
                return _FakeReport()

        monkeypatch.setattr(wiki, "WikiLint", _FakeLint, raising=False)
        out = wiki.op_lint()

        assert out["checked_pages"] == 3
        assert out["errors"] == 3
        assert out["by_code"] == {"broken-link": 2, "missing-frontmatter": 1}


class TestOpRepair:
    def test_preview_calls_dry_run(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)
        calls = []

        class _FakeReport:
            family = "broken-link"
            dry_run = True
            before_count = 5
            after_count = 0
            changes = ["src-a : 5 lien(s) cassé(s) retiré(s)"]

        class _FakeRepair:
            def __init__(self, wiki_path):
                pass

            def repair_broken_links(self, dry_run):
                calls.append(dry_run)
                return _FakeReport()

        monkeypatch.setattr(wiki, "WikiRepair", _FakeRepair, raising=False)
        out = wiki.op_repair_preview("broken-link")

        assert calls == [True]
        assert out["family"] == "broken-link"
        assert out["before_count"] == 5

    def test_apply_calls_real_run(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)
        calls = []

        class _FakeReport:
            family = "missing-frontmatter"
            dry_run = False
            before_count = 2
            after_count = 0
            changes = []

        class _FakeRepair:
            def __init__(self, wiki_path):
                pass

            def repair_frontmatter(self, dry_run):
                calls.append(dry_run)
                return _FakeReport()

        monkeypatch.setattr(wiki, "WikiRepair", _FakeRepair, raising=False)
        wiki.op_repair("missing-frontmatter")

        assert calls == [False]

    def test_unknown_family_returns_error(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)
        out = wiki.op_repair_preview("famille-inconnue")
        assert "error" in out

    def test_empty_family_lists_available_families_preview(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)
        out = wiki.op_repair_preview("")
        assert out == {
            "status": "families",
            "available": [
                "broken-link", "missing-frontmatter", "unlinked-mention", "unresolved-suggestion",
            ],
        }

    def test_empty_family_lists_available_families_apply(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)
        out = wiki.op_repair("   ")
        assert out["status"] == "families"

    def test_empty_family_does_not_touch_wikirepair(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)
        calls = []

        class _FakeRepair:
            def __init__(self, wiki_path):
                calls.append("constructed")

        monkeypatch.setattr(wiki, "WikiRepair", _FakeRepair, raising=False)
        wiki.op_repair_preview("")

        assert calls == []

    def test_dispatches_unlinked_mention_family(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)
        calls = []

        class _FakeReport:
            family = "unlinked-mention"
            dry_run = True
            before_count = 15
            after_count = 0
            changes = ["src-a : 15 mention(s) non liée(s) retirée(s)"]

        class _FakeRepair:
            def __init__(self, wiki_path):
                pass

            def repair_unlinked_mentions(self, dry_run):
                calls.append(dry_run)
                return _FakeReport()

        monkeypatch.setattr(wiki, "WikiRepair", _FakeRepair, raising=False)
        out = wiki.op_repair_preview("unlinked-mention")

        assert calls == [True]
        assert out["family"] == "unlinked-mention"
        assert out["before_count"] == 15

    def test_dispatches_unresolved_suggestion_family(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)
        calls = []

        class _FakeReport:
            family = "unresolved-suggestion"
            dry_run = True
            before_count = 7
            after_count = 0
            changes = ["src-jade : 7 suggestion(s) non résolue(s) retirée(s)"]

        class _FakeRepair:
            def __init__(self, wiki_path):
                pass

            def repair_unresolved_suggestions(self, dry_run):
                calls.append(dry_run)
                return _FakeReport()

        monkeypatch.setattr(wiki, "WikiRepair", _FakeRepair, raising=False)
        out = wiki.op_repair_preview("unresolved-suggestion")

        assert calls == [True]
        assert out["family"] == "unresolved-suggestion"
        assert out["before_count"] == 7


class TestOpReingest:
    def test_preview_calls_dry_run(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)
        calls = []

        class _FakeIngestor:
            def __init__(self, wiki_path, raw_path=None):
                pass

            def reingest_source(self, slug, dry_run):
                calls.append((slug, dry_run))
                return {"status": "preview", "slug": slug, "concepts_to_add": ["jade"], "entities_to_add": []}

        monkeypatch.setattr(wiki, "Ingestor", _FakeIngestor, raising=False)
        out = wiki.op_reingest_preview("src-jade")

        assert calls == [("src-jade", True)]
        assert out["status"] == "preview"
        assert out["concepts_to_add"] == ["jade"]

    def test_apply_calls_real_run(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)
        calls = []

        class _FakeIngestor:
            def __init__(self, wiki_path, raw_path=None):
                pass

            def reingest_source(self, slug, dry_run):
                calls.append((slug, dry_run))
                return {"status": "applied", "slug": slug, "concepts_added": [], "entities_added": []}

        monkeypatch.setattr(wiki, "Ingestor", _FakeIngestor, raising=False)
        out = wiki.op_reingest("src-jade")

        assert calls == [("src-jade", False)]
        assert out["status"] == "applied"

    def test_empty_slug_returns_error_without_constructing_ingestor(self, monkeypatch, tmp_path):
        wiki = _wiki(monkeypatch, tmp_path)
        calls = []

        class _FakeIngestor:
            def __init__(self, wiki_path, raw_path=None):
                calls.append("constructed")

        monkeypatch.setattr(wiki, "Ingestor", _FakeIngestor, raising=False)
        out = wiki.op_reingest_preview("")

        assert "error" in out
        assert calls == []


def test_switch_model_local_ecrit_les_variables_ollama(monkeypatch, tmp_path):
    # Préférence de l'utilisateur (2026-10-06) : modèle local d'abord. Le moteur
    # Ollama natif lit OLLAMA_MODEL/OLLAMA_BASE_URL (think:false indispensable
    # pour Qwen3), pas les variables OPENAI_*.
    wiki = _wiki(monkeypatch, tmp_path)
    env_path = tmp_path / ".env"
    env_path.write_text(
        "WIKI_LLM_BACKEND=openai\nOPENAI_MODEL=mistralai/Mistral-Small-4-119B-2603\n"
        "OPENAI_BASE_URL=https://api.infomaniak.com/2/ai/109005/openai/v1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(wiki, "_wiki_env_path", lambda: env_path)

    wiki.op_switch_model("local")

    content = env_path.read_text(encoding="utf-8")
    assert "WIKI_LLM_BACKEND=ollama" in content
    assert "OLLAMA_MODEL=qwen3:8b" in content
    assert "OLLAMA_BASE_URL=http://localhost:11434" in content
    assert wiki.op_switch_model("")["alias"] == "local"


def test_alias_obfusque_suit_obfusque_base_url(monkeypatch):
    import importlib
    import wiki
    monkeypatch.setenv("OBFUSQUE_BASE_URL", "http://172.17.0.1:8001/v1")
    importlib.reload(wiki)
    assert wiki.MODEL_ALIASES["obfusque"]["base_url"] == "http://172.17.0.1:8001/v1"
    monkeypatch.delenv("OBFUSQUE_BASE_URL")
    importlib.reload(wiki)


def test_capture_file_quoted_path_with_spaces(monkeypatch, tmp_path):
    wiki = _wiki(monkeypatch, tmp_path)
    (tmp_path / "attachments").mkdir()
    (tmp_path / "attachments" / "AI model collapse.txt").write_text("Texte à espaces.", encoding="utf-8")

    for q in ("'", '"'):
        out = wiki.op_capture(f"#tag file:{q}attachments/AI model collapse.txt{q} ma note")
        content = (tmp_path / "raw" / out["files"][0]).read_text(encoding="utf-8")
        assert "Texte à espaces." in content
        assert "ma note" in content
        assert "collapse.txt" not in content
