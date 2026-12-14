"""Tests du pipeline d'ingestion."""

from __future__ import annotations

from pathlib import Path

import frontmatter
import pytest

from ingest import Ingestor, _linkify_concepts_section


class TestLinkifyConceptsSection:
    """concepts/entities sont déjà tronqués à max_concepts par l'appelant
    (ingest.py) — la fonction ne doit traiter QUE ces éléments-là, et retirer
    toute mention au-delà (sinon : liens morts, puis "noms fantômes" en texte
    brut après un /repair! broken-link — incident du 2026-09-28)."""

    def test_linkifies_names_within_limit(self):
        content = (
            "## Concepts et entités mentionnés\n\n"
            "- concept: zettelkasten\n"
            "- entité: Vannevar Bush\n"
        )
        out = _linkify_concepts_section(content, ["zettelkasten"], ["Vannevar Bush"])
        assert "- concept: [[c-zettelkasten]]" in out
        assert "- entité: [[e-vannevar-bush]]" in out

    def test_leaves_already_bracketed_line_within_limit_untouched(self):
        content = "- concept: [[c-custom-slug]]\n"
        out = _linkify_concepts_section(content, ["peu importe"], [])
        assert out == "- concept: [[c-custom-slug]]\n"

    def test_drops_concept_lines_beyond_the_truncated_list(self):
        content = (
            "## Concepts et entités mentionnés\n\n"
            "- concept: a\n"
            "- concept: b\n"
            "- concept: c\n"
        )
        out = _linkify_concepts_section(content, ["a", "b"], [])
        assert "[[c-a]]" in out
        assert "[[c-b]]" in out
        assert "c-c" not in out
        assert "- concept: c" not in out

    def test_drops_entity_lines_beyond_the_truncated_list(self):
        content = "- entité: a\n- entité: b\n- entité: c\n"
        out = _linkify_concepts_section(content, [], ["a", "b"])
        assert "[[e-a]]" in out
        assert "[[e-b]]" in out
        assert "e-c" not in out

    def test_empty_lists_drop_all_concept_and_entity_lines(self):
        content = "Intro.\n- concept: a\n- entité: b\nConclusion.\n"
        out = _linkify_concepts_section(content, [], [])
        assert "concept" not in out
        assert "entité" not in out
        assert "Intro." in out and "Conclusion." in out


class TestIngestSingle:
    def test_creates_source_page(self, ingestor, wiki_dir, tmp_path):
        src = tmp_path / "article.txt"
        src.write_text("Contenu de l'article de test.", encoding="utf-8")
        slug = ingestor.ingest(str(src))
        assert slug.startswith("src-")
        assert (wiki_dir / "sources" / f"{slug}.md").exists()

    def test_source_page_has_valid_frontmatter(self, ingestor, wiki_dir, tmp_path):
        src = tmp_path / "article.txt"
        src.write_text("Contenu.", encoding="utf-8")
        slug = ingestor.ingest(str(src))
        post = frontmatter.loads((wiki_dir / "sources" / f"{slug}.md").read_text())
        assert post["category"] == "source"
        assert "title" in post

    def test_index_updated(self, ingestor, wiki_dir, tmp_path):
        src = tmp_path / "article.txt"
        src.write_text("Contenu.", encoding="utf-8")
        slug = ingestor.ingest(str(src))
        index = (wiki_dir / "index.md").read_text()
        assert f"[[{slug}]]" in index

    def test_log_updated(self, ingestor, wiki_dir, tmp_path):
        src = tmp_path / "article.txt"
        src.write_text("Contenu.", encoding="utf-8")
        ingestor.ingest(str(src))
        log = (wiki_dir / "log.md").read_text()
        assert "ingest" in log

    def test_source_page_verifie_false_par_defaut(self, ingestor, wiki_dir, tmp_path):
        src = tmp_path / "article.txt"
        src.write_text("Contenu.", encoding="utf-8")
        slug = ingestor.ingest(str(src))
        post = frontmatter.loads((wiki_dir / "sources" / f"{slug}.md").read_text())
        assert post["vérifié"] is False

    def test_note_locale_pas_de_champ_verifie(self, ingestor, wiki_dir, tmp_path):
        # Une note locale (verbatim, pas de résumé LLM) n'a pas ce risque —
        # pas de champ vérifié.
        note = tmp_path / "note.md"
        note.write_text("Ma note perso.", encoding="utf-8")
        slug = ingestor.ingest(str(note), local_note=True)
        post = frontmatter.loads((wiki_dir / "sources" / f"{slug}.md").read_text())
        assert "vérifié" not in post.metadata

    def test_concept_pages_created(self, ingestor, wiki_dir, tmp_path):
        src = tmp_path / "article.txt"
        src.write_text("Contenu.", encoding="utf-8")
        ingestor.ingest(str(src))
        # MockLLM extrait "zettelkasten" et "Vannevar Bush"
        assert (wiki_dir / "concepts" / "c-zettelkasten.md").exists()
        assert (wiki_dir / "entités" / "e-vannevar-bush.md").exists()

    def test_no_double_src_prefix(self, ingestor, wiki_dir, tmp_path):
        src = tmp_path / "src-already-prefixed.txt"
        src.write_text("Contenu.", encoding="utf-8")
        slug = ingestor.ingest(str(src))
        assert not slug.startswith("src-src-")

    def test_status_nouveau_on_new_page(self, ingestor, wiki_dir, tmp_path):
        src = tmp_path / "article.txt"
        src.write_text("Contenu.", encoding="utf-8")
        slug = ingestor.ingest(str(src))
        post = frontmatter.loads((wiki_dir / "sources" / f"{slug}.md").read_text())
        assert post.get("status") == "nouveau"

    def test_ingest_with_content_skips_read_source(self, ingestor, monkeypatch):
        called = []

        def fake_read_source(source):
            called.append(source)
            return "contenu fetché", "titre fetché"

        monkeypatch.setattr("ingest._read_source", fake_read_source)
        slug = ingestor.ingest("https://example.com", content="contenu pré-screené")
        assert not called, "_read_source ne doit pas être appelé quand content est fourni"
        assert slug.startswith("src-")


class TestImmuable:
    def test_immuable_page_not_overwritten(self, ingestor, wiki_dir, tmp_path):
        page = wiki_dir / "concepts" / "c-zettelkasten.md"
        page.write_text(
            "---\ntitle: Zettelkasten\ncategory: concept\nstatus: immuable\n---\n\nContenu protégé.\n",
            encoding="utf-8",
        )
        src = tmp_path / "article.txt"
        src.write_text("Contenu.", encoding="utf-8")
        ingestor.ingest(str(src))
        assert "Contenu protégé." in page.read_text()

    def test_non_immuable_page_overwritten(self, ingestor, wiki_dir, tmp_path):
        page = wiki_dir / "concepts" / "c-zettelkasten.md"
        page.write_text(
            "---\ntitle: Zettelkasten\ncategory: concept\nstatus: nouveau\n---\n\nAncien contenu.\n",
            encoding="utf-8",
        )
        src = tmp_path / "article.txt"
        src.write_text("Contenu.", encoding="utf-8")
        ingestor.ingest(str(src))
        assert "Ancien contenu." not in page.read_text()


class TestRawIncremental:
    def _populate_raw(self, raw_dir: Path) -> list[Path]:
        files = []
        for i in range(3):
            f = raw_dir / f"20260101-00000{i}-test.txt"
            f.write_text(f"Contenu source {i}", encoding="utf-8")
            files.append(f)
        return files

    def test_processes_all_new(self, ingestor, wiki_dir, raw_dir):
        self._populate_raw(raw_dir)
        slugs = ingestor.ingest_raw_dir()
        assert len(slugs) == 3

    def test_manifest_written(self, ingestor, raw_dir):
        self._populate_raw(raw_dir)
        ingestor.ingest_raw_dir()
        manifest = (raw_dir / ".ingested").read_text()
        assert manifest.count("\n") == 3

    def test_already_ingested_skipped(self, ingestor, raw_dir):
        self._populate_raw(raw_dir)
        ingestor.ingest_raw_dir()
        slugs2 = ingestor.ingest_raw_dir()
        assert slugs2 == []

    def test_raw_file_not_renamed_after_slug_update(self, ingestor, raw_dir):
        """Le fichier raw horodaté ne doit pas être renommé même si le slug LLM diffère."""
        f = raw_dir / "20260101-000000-source.txt"
        f.write_text("Contenu source.", encoding="utf-8")
        ingestor.ingest_raw_dir()
        # Le fichier original doit toujours exister sous son nom d'origine
        assert f.exists(), "Le fichier raw a été renommé — regression du bug rename_raw"

    def test_manifest_recorded_after_slug_update(self, ingestor, raw_dir):
        """Même si le slug est renommé, le fichier doit être enregistré dans le manifeste."""
        f = raw_dir / "20260101-000000-source.txt"
        f.write_text("Contenu source.", encoding="utf-8")
        ingestor.ingest_raw_dir()
        manifest = (raw_dir / ".ingested").read_text()
        assert "20260101-000000-source.txt" in manifest

    def test_no_reprocess_after_slug_update(self, ingestor, raw_dir):
        """Un fichier ingéré ne doit pas être retraité au second lancement."""
        f = raw_dir / "20260101-000000-source.txt"
        f.write_text("Contenu source.", encoding="utf-8")
        ingestor.ingest_raw_dir()
        slugs2 = ingestor.ingest_raw_dir()
        assert slugs2 == [], "Le fichier a été retraité après un slug renommé — regression"

    def test_new_file_only_processed(self, ingestor, raw_dir):
        self._populate_raw(raw_dir)
        ingestor.ingest_raw_dir()
        new = raw_dir / "20260102-000000-nouveau.txt"
        new.write_text("Nouvelle source", encoding="utf-8")
        slugs = ingestor.ingest_raw_dir()
        assert len(slugs) == 1


class TestRawForce:
    def test_force_resets_index(self, ingestor, wiki_dir, raw_dir):
        f = raw_dir / "20260101-000000-source.txt"
        f.write_text("Contenu.", encoding="utf-8")
        ingestor.ingest_raw_dir()
        # Ajouter une entrée parasite dans l'index
        idx = wiki_dir / "index.md"
        idx.write_text(idx.read_text() + "- [[src-fantome]] | source | Fantôme\n")
        ingestor.ingest_raw_dir(force=True)
        assert "src-fantome" not in (wiki_dir / "index.md").read_text()

    def test_force_deletes_non_immuable_pages(self, ingestor, wiki_dir, raw_dir):
        f = raw_dir / "20260101-000000-source.txt"
        f.write_text("Contenu.", encoding="utf-8")
        ingestor.ingest_raw_dir()
        pages_before = list((wiki_dir / "sources").glob("src-*.md"))
        assert len(pages_before) > 0
        ingestor.ingest_raw_dir(force=True)
        # Les pages sont recréées — pas de pages orphelines de l'ancien run
        old_slugs = {p.stem for p in pages_before}
        current_slugs = {p.stem for p in (wiki_dir / "sources").glob("src-*.md")}
        # Les pages de l'ancien run ne sont présentes que si recréées
        assert old_slugs == current_slugs or not (old_slugs - current_slugs)

    def test_force_preserves_immuable(self, ingestor, wiki_dir, raw_dir):
        page = wiki_dir / "c-precieux.md"
        page.write_text(
            "---\ntitle: Précieux\ncategory: concept\nstatus: immuable\n---\n\nContenu précieux.\n"
        )
        f = raw_dir / "20260101-000000-source.txt"
        f.write_text("Contenu.", encoding="utf-8")
        ingestor.ingest_raw_dir(force=True)
        assert page.exists()
        assert "Contenu précieux." in page.read_text()

    def test_force_preserves_log(self, ingestor, wiki_dir, raw_dir):
        (wiki_dir / "log.md").write_text("## [2026-01-01] ingest | Ancienne source\n")
        f = raw_dir / "20260101-000000-source.txt"
        f.write_text("Contenu.", encoding="utf-8")
        ingestor.ingest_raw_dir(force=True)
        assert (wiki_dir / "log.md").exists()


class TestTags:
    def test_extra_tags_in_frontmatter(self, ingestor, wiki_dir, tmp_path):
        src = tmp_path / "article.txt"
        src.write_text("Contenu.", encoding="utf-8")
        slug = ingestor.ingest(str(src), extra_tags=["ia", "local"])
        post = frontmatter.loads((wiki_dir / "sources" / f"{slug}.md").read_text())
        assert "ia" in post["tags"]
        assert "local" in post["tags"]

    def test_tags_md_created(self, ingestor, wiki_dir, tmp_path):
        src = tmp_path / "article.txt"
        src.write_text("Contenu.", encoding="utf-8")
        ingestor.ingest(str(src))
        assert (wiki_dir / "tags.md").exists()

    def test_tags_md_contains_links(self, ingestor, wiki_dir, tmp_path):
        src = tmp_path / "article.txt"
        src.write_text("Contenu.", encoding="utf-8")
        slug = ingestor.ingest(str(src), extra_tags=["ia"])
        tags_md = (wiki_dir / "tags.md").read_text()
        assert "## ia" in tags_md
        assert f"[[{slug}]]" in tags_md

    def test_parse_raw_tags_from_url_file(self, tmp_path):
        f = tmp_path / "test.url"
        f.write_text("https://example.com\ntags: ia, llm\n")
        from ingest import Ingestor
        assert Ingestor._parse_raw_tags(f) == ["ia", "llm"]

    def test_parse_raw_tags_missing(self, tmp_path):
        f = tmp_path / "test.url"
        f.write_text("https://example.com\n")
        from ingest import Ingestor
        assert Ingestor._parse_raw_tags(f) == []

    def test_tags_md_rebuilt_after_raw_ingest(self, ingestor, wiki_dir, raw_dir):
        f = raw_dir / "20260101-000000-source.txt"
        f.write_text("Contenu.\ntags: test-tag\n", encoding="utf-8")
        ingestor.ingest_raw_dir()
        tags_md = (wiki_dir / "tags.md").read_text()
        assert "## test-tag" in tags_md


class TestConceptLinks:
    def test_concepts_linked_in_source_page(self, ingestor, wiki_dir, tmp_path):
        src = tmp_path / "article.txt"
        src.write_text("Contenu.", encoding="utf-8")
        slug = ingestor.ingest(str(src))
        text = (wiki_dir / "sources" / f"{slug}.md").read_text()
        # MockLLM injecte "zettelkasten" et "Vannevar Bush"
        assert "[[c-zettelkasten]]" in text
        assert "[[e-vannevar-bush]]" in text

    def test_raw_names_replaced_not_duplicated(self, ingestor, wiki_dir, tmp_path):
        src = tmp_path / "article.txt"
        src.write_text("Contenu.", encoding="utf-8")
        slug = ingestor.ingest(str(src))
        text = (wiki_dir / "sources" / f"{slug}.md").read_text()
        # Les noms nus ne doivent plus apparaître dans la section
        import re
        section = re.search(
            r"## Concepts et entités mentionnés(.+?)(?=##|\Z)", text, re.DOTALL
        )
        assert section is not None
        body = section.group(1)
        assert "- concept: zettelkasten" not in body
        assert "- entité: Vannevar Bush" not in body


class TestParseUrlFile:
    def test_bare_url(self, tmp_path):
        f = tmp_path / "test.url"
        f.write_text("https://example.com/page\n")
        from ingest import Ingestor
        assert Ingestor._parse_url_file(f) == "https://example.com/page"

    def test_url_prefix_format(self, tmp_path):
        f = tmp_path / "test.url"
        f.write_text("url: https://example.com/page\nfetched: 2026-01-01\n")
        from ingest import Ingestor
        assert Ingestor._parse_url_file(f) == "https://example.com/page"

    def test_empty_file(self, tmp_path):
        f = tmp_path / "test.url"
        f.write_text("")
        from ingest import Ingestor
        assert Ingestor._parse_url_file(f) == ""


class TestEncodeUrl:
    def test_encodes_raw_accents(self):
        from ingest import _encode_url
        url = "https://fr.linkedin.com/pulse/usurpation-didentité-voix-clonée-x"
        out = _encode_url(url)
        assert out.isascii()
        assert "%C3%A9" in out  # é encodé
        assert out.startswith("https://fr.linkedin.com/pulse/")

    def test_leaves_encoded_url_unchanged(self):
        from ingest import _encode_url
        url = "https://fr.wikipedia.org/wiki/Philon_d%27Alexandrie"
        assert _encode_url(url) == url

    def test_leaves_plain_ascii_unchanged(self):
        from ingest import _encode_url
        url = "https://example.com/path?a=1&b=2"
        assert _encode_url(url) == url


class TestSaveRawNoDuplicate:
    def test_url_from_raw_skips_duplicate(self, ingestor):
        # Source venant déjà de raw/ : pas de copie .url (sinon réingestion + perte de tags)
        before = set(ingestor.raw_dir.glob("*.url"))
        ingestor._save_raw("https://example.com/page", "contenu", "src-example", from_raw=True)
        assert set(ingestor.raw_dir.glob("*.url")) == before

    def test_url_direct_creates_archive(self, ingestor):
        # Ingestion directe (pas depuis raw/) : on conserve l'archive immuable
        ingestor._save_raw("https://example.com/page2", "contenu", "src-example2", from_raw=False)
        assert (ingestor.raw_dir / "src-example2.url").exists()


def test_parse_frontmatter_block_bloc_ferme():
    from ingest import _parse_frontmatter_block
    llm = "```markdown\n---\ntitle: T\n---\n\n# T\n```"
    assert _parse_frontmatter_block(llm) == "---\ntitle: T\n---\n\n# T\n"


def test_parse_frontmatter_block_bloc_jamais_ferme():
    """Régression du 2026-09-09 : le LLM ouvre ```yaml mais ne le referme
    jamais — le frontmatter et le corps entiers restaient piégés comme
    texte littéral (5 pages réelles touchées, dont src-1706-03762)."""
    from ingest import _parse_frontmatter_block
    llm = "```yaml\n---\ntitle: Attention Is All You Need\ncategory: source\n---\n\n# Attention Is All You Need\n\n## Résumé\nTexte.\n"
    out = _parse_frontmatter_block(llm)
    assert out.startswith("---\ntitle: Attention Is All You Need")
    assert "```" not in out


def test_parse_frontmatter_block_sans_bloc():
    from ingest import _parse_frontmatter_block
    assert _parse_frontmatter_block("---\ntitle: T\n---\n\n# T\n") == "---\ntitle: T\n---\n\n# T"


def test_parse_note_from_url_file(tmp_path):
    from ingest import _parse_note_from_url_file
    p = tmp_path / "x.url"
    p.write_text("https://example.com\ntags: a, b\nnote: Ligne 1\nLigne 2\n", encoding="utf-8")
    assert _parse_note_from_url_file(p) == "Ligne 1\nLigne 2"


def test_parse_note_absent(tmp_path):
    from ingest import _parse_note_from_url_file
    p = tmp_path / "x.url"
    p.write_text("https://example.com\ntags: a\n", encoding="utf-8")
    assert _parse_note_from_url_file(p) == ""


def test_prepend_note_before_summary():
    from ingest import _prepend_note
    page = "---\ntitle: T\n---\n\n# T\n\n## Résumé\n\nabc\n"
    out = _prepend_note(page, "Ma note")
    assert out.startswith("---")
    assert "Ma note" in out
    assert out.index("Ma note") < out.index("## Résumé")


def test_prepend_note_empty_noop():
    from ingest import _prepend_note
    page = "# T\n\ncontenu\n"
    assert _prepend_note(page, "") == page


def test_errored_file_not_marked_for_retry(ingestor, raw_dir):
    # Un échec transitoire ne doit PAS marquer le fichier ingéré : il reste en
    # attente pour un réessai (sinon un phi-4/Infomaniak momentanément KO = skip permanent).
    (raw_dir / "a.txt").write_text("contenu", encoding="utf-8")

    def boom(*a, **k):
        raise RuntimeError("échec transitoire")

    ingestor.ingest = boom
    ingestor.ingest_raw_dir()
    assert "a.txt" not in ingestor._load_manifest()


class TestIngestLocalNote:
    """Bug 1 : une note en texte libre (.md) reste verbatim + liens, sans résumé."""

    def test_note_page_verbatim_no_resume(self, ingestor, wiki_dir, tmp_path):
        note = tmp_path / "note.md"
        texte = "Ceci est ma note perso sur le zettelkasten de Vannevar Bush."
        note.write_text(texte, encoding="utf-8")
        slug = ingestor.ingest(str(note), local_note=True)
        page = (wiki_dir / "sources" / f"{slug}.md").read_text()
        assert texte in page                                  # texte conservé tel quel
        assert "## Résumé" not in page                        # pas de résumé généré
        assert "## Points clés" not in page
        assert "## Concepts et entités mentionnés" in page    # liens conservés

    def test_note_creates_entity_link(self, ingestor, wiki_dir, tmp_path):
        # Texte volontairement > SHORT_NOTE_MAX_CHARS (sinon l'extraction
        # concepts/entités est sautée, cf. TestShortNoteSkipsExtraction).
        note = tmp_path / "note.md"
        note.write_text(
            "Note sur Vannevar Bush. " * 15 + "Il a inspiré le zettelkasten.",
            encoding="utf-8",
        )
        ingestor.ingest(str(note), local_note=True)
        assert (wiki_dir / "entités" / "e-vannevar-bush.md").exists()

    def test_note_items_extraction_uses_a_generous_token_budget(
        self, ingestor, wiki_dir, tmp_path
    ):
        """Trouvé le 22/09/2026 : 600 tokens suffisaient pour une note courte,
        mais un modèle « raisonneur » (reasoning_content) épuise ce budget
        rien qu'à raisonner sur une note longue/complexe, avant d'écrire la
        moindre ligne de réponse (finish_reason=length, contenu vide) — d'où
        titre et concepts/entités absents. 1500 tokens, même budget que la
        génération de page concept/entité (déjà généreuse pour ce cas)."""
        captured = {}

        def fake_complete(prompt, system="", max_tokens=2000):
            captured["max_tokens"] = max_tokens
            return "TITRE: Ma note\n"

        ingestor.llm.complete = fake_complete
        note = tmp_path / "note.md"
        note.write_text("Note sur Vannevar Bush.", encoding="utf-8")

        ingestor.ingest(str(note), local_note=True)

        assert captured["max_tokens"] == 1500

    def test_non_note_source_still_summarized(self, ingestor, wiki_dir, tmp_path):
        src = tmp_path / "doc.txt"
        src.write_text("Un document à résumer.", encoding="utf-8")
        slug = ingestor.ingest(str(src))                      # local_note=False par défaut
        page = (wiki_dir / "sources" / f"{slug}.md").read_text()
        assert "## Résumé" in page

    def test_md_dispatched_as_note(self, ingestor, wiki_dir, raw_dir):
        (raw_dir / "note.md").write_text(
            "Note libre mentionnant Vannevar Bush.", encoding="utf-8")
        ingestor.ingest_raw_dir()
        pages = list((wiki_dir / "sources").glob("src-*.md"))
        assert pages, "aucune page source créée"
        assert "## Résumé" not in pages[0].read_text()

    def test_url_marked_simple_passes_local_note_true(self, ingestor, raw_dir):
        (raw_dir / "test.url").write_text(
            "https://example.com\nsimple: true\n", encoding="utf-8")
        captured = {}

        def fake_ingest(source, **kwargs):
            captured.update(kwargs)
            return "src-test"

        ingestor.ingest = fake_ingest
        ingestor.ingest_raw_dir()
        assert captured.get("local_note") is True

    def test_url_without_marker_passes_local_note_false(self, ingestor, raw_dir):
        (raw_dir / "test.url").write_text("https://example.com\n", encoding="utf-8")
        captured = {}

        def fake_ingest(source, **kwargs):
            captured.update(kwargs)
            return "src-test"

        ingestor.ingest = fake_ingest
        ingestor.ingest_raw_dir()
        assert captured.get("local_note") is False

    def test_url_source_uses_web_llm_when_set(self, ingestor, raw_dir):
        # Politique LLM Secretarius (2026-09-30) : contenu web → web_llm
        # (DeepSeek en prod), pas le llm par défaut (local, réservé au
        # contenu personnel/confidentiel).
        default_llm = ingestor.llm
        web_llm = object()  # sentinelle : seule l'identité importe ici
        ingestor.web_llm = web_llm
        (raw_dir / "test.url").write_text("https://example.com\n", encoding="utf-8")
        seen = {}

        def fake_ingest(source, **kwargs):
            seen["llm_during_call"] = ingestor.llm
            return "src-test"

        ingestor.ingest = fake_ingest
        ingestor.ingest_raw_dir()

        assert seen["llm_during_call"] is web_llm
        assert ingestor.llm is default_llm  # restauré après l'appel

    def test_url_md_traite_comme_url_avec_web_llm(self, ingestor, raw_dir):
        """Capture au format .url.md (visible dans Obsidian) : page web, pas note."""
        web_llm = object()
        ingestor.web_llm = web_llm
        (raw_dir / "20261013-000000-example-com.url.md").write_text(
            "https://example.com/article\ntags: écriture\n", encoding="utf-8")
        seen = {}

        def fake_ingest(source, **kwargs):
            seen["source"] = source
            seen["llm"] = ingestor.llm
            seen["local_note"] = kwargs.get("local_note")
            return "src-test"

        ingestor.ingest = fake_ingest
        ingestor.ingest_raw_dir()
        assert seen == {"source": "https://example.com/article", "llm": web_llm, "local_note": False}

    def test_md_source_ignores_web_llm(self, ingestor, wiki_dir, raw_dir):
        default_llm = ingestor.llm
        ingestor.web_llm = object()  # ne doit jamais être utilisé ici
        (raw_dir / "note.md").write_text(
            "Note sur Vannevar Bush.", encoding="utf-8")
        seen = {}

        def fake_ingest(source, **kwargs):
            seen["llm_during_call"] = ingestor.llm
            return "src-test"

        ingestor.ingest = fake_ingest
        ingestor.ingest_raw_dir()

        assert seen["llm_during_call"] is default_llm

    def test_extract_embedded_url_trouve_une_ligne_url(self):
        from ingest import Ingestor
        texte = "Dessin du Christ en une seule ligne:\n\nhttps://x.com/trad_west_/status/1\n"
        assert Ingestor._extract_embedded_url(texte) == "https://x.com/trad_west_/status/1"

    def test_leading_frontmatter_stripped_from_note_body(self, ingestor, wiki_dir, tmp_path):
        # Le plugin envoie désormais toujours vault_name → _write_note() (capture.py)
        # émet un bloc frontmatter même pour une note sans tags ; il ne doit pas
        # se retrouver en texte visible dans la page générée (verbatim).
        note = tmp_path / "note.md"
        note.write_text(
            "---\nvault: Arbath\n---\n\nCeci est ma note.", encoding="utf-8"
        )
        slug = ingestor.ingest(str(note), local_note=True)
        page = (wiki_dir / "sources" / f"{slug}.md").read_text()
        assert "vault: Arbath" not in page
        assert "---\n---" not in page
        assert "Ceci est ma note." in page

    def test_note_without_frontmatter_still_works(self, ingestor, wiki_dir, tmp_path):
        note = tmp_path / "note.md"
        note.write_text("Ceci est ma note.", encoding="utf-8")
        slug = ingestor.ingest(str(note), local_note=True)
        page = (wiki_dir / "sources" / f"{slug}.md").read_text()
        assert "Ceci est ma note." in page

    def test_extract_embedded_url_absente(self):
        from ingest import Ingestor
        assert Ingestor._extract_embedded_url("Une note sans aucune URL.") == ""

    def test_md_avec_url_embarquee_passe_url_hint(self, ingestor, raw_dir):
        # Reproduit capture_mixed() (capture.py) : texte + URL dans un même .md.
        (raw_dir / "capture.md").write_text(
            "Dessin du Christ en une seule ligne:\n\nhttps://x.com/trad_west_/status/1\n",
            encoding="utf-8",
        )
        captured = {}

        def fake_ingest(source, **kwargs):
            captured.update(kwargs)
            return "src-test"

        ingestor.ingest = fake_ingest
        ingestor.ingest_raw_dir()
        assert captured.get("local_note") is True
        assert captured.get("url_hint") == "https://x.com/trad_west_/status/1"

    def test_md_avec_url_embarquee_produit_lien_source(self, ingestor, wiki_dir, raw_dir):
        # Bout en bout (sans fake_ingest) : la page produite porte lien_source.
        (raw_dir / "capture.md").write_text(
            "Dessin du Christ en une seule ligne:\n\nhttps://x.com/trad_west_/status/1\n",
            encoding="utf-8",
        )
        ingestor.ingest_raw_dir()
        pages = list((wiki_dir / "sources").glob("src-*.md"))
        assert pages, "aucune page source créée"
        assert "lien_source: https://x.com/trad_west_/status/1" in pages[0].read_text()


class TestShortNoteSkipsExtraction:
    """Politique LLM Secretarius (2026-09-30) : sous SHORT_NOTE_MAX_CHARS, une
    note locale saute l'extraction concepts/entités — même si le LLM en
    propose, ils ne doivent jamais atteindre la page ni déclencher de
    création de page concept/entité (coût réel de l'ingestion)."""

    def test_short_note_page_has_no_concepts(self, ingestor, wiki_dir, tmp_path):
        from ingest import SHORT_NOTE_MAX_CHARS

        note = tmp_path / "note.md"
        texte = "Coco est le perroquet de Madame Michu."
        assert len(texte) < SHORT_NOTE_MAX_CHARS
        note.write_text(texte, encoding="utf-8")

        slug = ingestor.ingest(str(note), local_note=True)

        page = (wiki_dir / "sources" / f"{slug}.md").read_text()
        assert texte in page  # texte conservé tel quel
        assert "## Concepts et entités mentionnés\n\nAucun" in page

    def test_short_note_creates_no_entity_page(self, ingestor, wiki_dir, tmp_path):
        # Le MockLLM propose toujours "Vannevar Bush" pour une note personnelle
        # (conftest.py) — sur une note courte, cette proposition ne doit jamais
        # se traduire en page entité créée.
        note = tmp_path / "note.md"
        note.write_text("Note sur Vannevar Bush.", encoding="utf-8")

        ingestor.ingest(str(note), local_note=True)

        assert not (wiki_dir / "entités" / "e-vannevar-bush.md").exists()

    def test_note_above_threshold_still_extracts(self, ingestor, wiki_dir, tmp_path):
        from ingest import SHORT_NOTE_MAX_CHARS

        note = tmp_path / "note.md"
        texte = "Note sur Vannevar Bush et le zettelkasten. " * 10
        assert len(texte) > SHORT_NOTE_MAX_CHARS
        note.write_text(texte, encoding="utf-8")

        ingestor.ingest(str(note), local_note=True)

        assert (wiki_dir / "entités" / "e-vannevar-bush.md").exists()


class TestParseRawTags:
    def test_plain_comma_separated(self, tmp_path: Path):
        from ingest import Ingestor
        f = tmp_path / "raw.url"
        f.write_text("https://example.com\ntags: documentation, secretarius\n", encoding="utf-8")
        assert Ingestor._parse_raw_tags(f) == ["documentation", "secretarius"]

    def test_bracket_wrapped_list_style(self, tmp_path: Path):
        """Régression : tags: [a, b] ne doit plus produire ['[a', 'b]']."""
        from ingest import Ingestor
        f = tmp_path / "raw.url"
        f.write_text("https://example.com\ntags: [documentation, secretarius]\n", encoding="utf-8")
        assert Ingestor._parse_raw_tags(f) == ["documentation", "secretarius"]

    def test_single_bracket_wrapped_tag(self, tmp_path: Path):
        """Régression : tags: [christianisme] (un seul tag, entre crochets)."""
        from ingest import Ingestor
        f = tmp_path / "raw.url"
        f.write_text("https://example.com\ntags: [christianisme]\n", encoding="utf-8")
        assert Ingestor._parse_raw_tags(f) == ["christianisme"]


class TestParseRawSimple:
    def test_true_when_marker_present(self, tmp_path: Path):
        from ingest import Ingestor
        f = tmp_path / "test.url"
        f.write_text("https://example.com\nsimple: true\n", encoding="utf-8")
        assert Ingestor._parse_raw_simple(f) is True

    def test_false_when_absent(self, tmp_path: Path):
        from ingest import Ingestor
        f = tmp_path / "test.url"
        f.write_text("https://example.com\n", encoding="utf-8")
        assert Ingestor._parse_raw_simple(f) is False

    def test_false_when_value_false(self, tmp_path: Path):
        from ingest import Ingestor
        f = tmp_path / "test.url"
        f.write_text("https://example.com\nsimple: false\n", encoding="utf-8")
        assert Ingestor._parse_raw_simple(f) is False

    def test_case_insensitive(self, tmp_path: Path):
        from ingest import Ingestor
        f = tmp_path / "test.url"
        f.write_text("https://example.com\nSimple: True\n", encoding="utf-8")
        assert Ingestor._parse_raw_simple(f) is True


class TestExtractSummarySection:
    def test_extracts_section_under_level1_resume_heading(self):
        from ingest import _extract_summary_section
        content = "# Résumé\n\nPhrase de résumé.\n\n## Autre section\n\nReste."
        assert _extract_summary_section(content) == "Phrase de résumé."

    def test_matches_summary_case_insensitively(self):
        from ingest import _extract_summary_section
        assert _extract_summary_section("# summary\nHello world.") == "Hello world."

    def test_returns_none_without_leading_resume_heading(self):
        from ingest import _extract_summary_section
        assert _extract_summary_section("Texte sans en-tête.") is None

    def test_ignores_a_level2_resume_heading(self):
        from ingest import _extract_summary_section
        assert _extract_summary_section("## Résumé\nTexte court.") is None

    def test_tolerates_leading_blank_lines(self):
        from ingest import _extract_summary_section
        content = "\n\n# Résumé\n\nContenu.\n"
        assert _extract_summary_section(content) == "Contenu."

    def test_skips_the_plugin_note_dorigine_prefix_line(self):
        """Trouvé en test de bout en bout : le plugin Obsidian préfixe
        toujours la capture de « Note d'origine : ... », ce qui masquait
        systématiquement l'en-tête Résumé sans ce saut."""
        from ingest import _extract_summary_section
        content = (
            "Note d'origine : ma-note (dossier/ma-note.md)\n\n"
            "# Résumé\n\nContenu.\n\n## Suite\n\nReste."
        )
        assert _extract_summary_section(content) == "Contenu."


class TestNotePageSummarySection:
    """Revue du 21/09/2026 : une note avec une section # Résumé en tête doit
    fournir cette section (pas une troncature aveugle du texte complet) à
    l'extraction titre/concepts par le LLM — mais le corps de la page reste
    toujours le texte intégral, résumé compris."""

    def test_llm_receives_only_the_resume_section(self, ingestor, wiki_dir, tmp_path):
        captured = {}

        def fake_complete(prompt, system="", max_tokens=2000):
            captured["prompt"] = prompt
            return "TITRE: Ma note\n"

        ingestor.llm.complete = fake_complete

        rest = "Texte non pertinent. " * 1000  # bien plus long que le résumé
        note = tmp_path / "note.md"
        note.write_text(
            f"# Résumé\n\nPhrase de résumé.\n\n## Suite\n\n{rest}", encoding="utf-8"
        )

        slug = ingestor.ingest(str(note), local_note=True)

        assert "Phrase de résumé." in captured["prompt"]
        assert "Texte non pertinent" not in captured["prompt"]
        page = (wiki_dir / "sources" / f"{slug}.md").read_text()
        assert "Texte non pertinent" in page  # corps intégral malgré tout
        assert "Phrase de résumé." in page

    def test_llm_receives_truncated_full_content_without_resume_heading(
        self, ingestor, wiki_dir, tmp_path
    ):
        captured = {}

        def fake_complete(prompt, system="", max_tokens=2000):
            captured["prompt"] = prompt
            return "TITRE: Ma note\n"

        ingestor.llm.complete = fake_complete

        note = tmp_path / "note.md"
        note.write_text("Note sans en-tête de résumé.", encoding="utf-8")

        ingestor.ingest(str(note), local_note=True)

        assert "Note sans en-tête de résumé." in captured["prompt"]

    def test_works_through_the_real_plugin_note_dorigine_prefix(
        self, ingestor, wiki_dir, tmp_path
    ):
        """Reproduit le format réel écrit par capture-text.ts : la ligne
        « Note d'origine : ... » précède toujours le corps capturé par le
        plugin Obsidian — trouvé cassé en test de bout en bout avant le
        correctif de _extract_summary_section."""
        captured = {}

        def fake_complete(prompt, system="", max_tokens=2000):
            captured["prompt"] = prompt
            return "TITRE: Ma note\n"

        ingestor.llm.complete = fake_complete

        rest = "Texte non pertinent. " * 1000
        note = tmp_path / "note.md"
        note.write_text(
            "Note d'origine : ma-note (dossier/ma-note.md)\n\n"
            f"# Résumé\n\nPhrase de résumé.\n\n## Suite\n\n{rest}",
            encoding="utf-8",
        )

        slug = ingestor.ingest(str(note), local_note=True)

        assert "Phrase de résumé." in captured["prompt"]
        assert "Texte non pertinent" not in captured["prompt"]
        page = (wiki_dir / "sources" / f"{slug}.md").read_text()
        assert "Texte non pertinent" in page


class TestParseRawVault:
    def test_reads_vault_line(self, tmp_path: Path):
        from ingest import Ingestor
        f = tmp_path / "test.url"
        f.write_text("https://example.com\nvault: Arbath\n", encoding="utf-8")
        assert Ingestor._parse_raw_vault(f) == "Arbath"

    def test_none_when_absent(self, tmp_path: Path):
        from ingest import Ingestor
        f = tmp_path / "test.url"
        f.write_text("https://example.com\n", encoding="utf-8")
        assert Ingestor._parse_raw_vault(f) is None


class TestIngestTracksRelatedSlugs:
    def test_last_related_slugs_populated_with_concepts_and_entities(
        self, ingestor, wiki_dir, tmp_path
    ):
        # Texte > SHORT_NOTE_MAX_CHARS, sinon l'extraction concepts/entités
        # est sautée (politique LLM Secretarius, 2026-09-30).
        note = tmp_path / "note.md"
        note.write_text("Note sur Vannevar Bush. " * 15, encoding="utf-8")
        # mock_llm (fixture ingestor) répond, pour une note personnelle :
        # "TITRE: Ma note de test\n- concept: zettelkasten\n- entité: Vannevar Bush\n"
        ingestor.ingest(str(note), local_note=True)

        assert ingestor._last_related_slugs == ["c-zettelkasten", "e-vannevar-bush"]

    def test_last_related_slugs_reset_on_stub_page(self, ingestor, wiki_dir, tmp_path):
        # Contenu binaire (caractères de contrôle, illisible) → page stub,
        # retour avant le calcul concepts/entités. Suffixe .txt (pas .pdf) :
        # un .pdf corrompu fait lever pypdf.errors.PdfStreamError avant même
        # d'atteindre _is_binary_content, un gap préexistant dans _read_pdf
        # hors périmètre de cette tâche.
        binary = tmp_path / "bin.txt"
        binary.write_bytes(bytes([0, 1, 2, 3, 4, 5]) * 60)
        ingestor.ingest(str(binary))

        assert ingestor._last_related_slugs == []


class TestIngestRawDirMirrorsToVault:
    def test_pushes_source_and_related_pages_to_known_mirror(
        self, ingestor, wiki_dir, raw_dir, monkeypatch, tmp_path
    ):
        from wiki_paths import mirror_page
        mirror = tmp_path / "mirror-vault"
        monkeypatch.setenv("WIKI_VAULT_MIRRORS", f"Arbath={mirror}")
        # Texte > SHORT_NOTE_MAX_CHARS, sinon l'extraction concepts/entités
        # est sautée (politique LLM Secretarius, 2026-09-30).
        (raw_dir / "note.md").write_text(
            "---\nvault: Arbath\n---\n\n" + "Note sur Vannevar Bush. " * 15,
            encoding="utf-8",
        )

        ingestor.ingest_raw_dir()

        pages = list((wiki_dir / "sources").glob("src-*.md"))
        assert pages, "aucune page source créée"
        mirrored_src = mirror / "Wiki_LM" / "wiki" / "sources" / pages[0].name
        assert mirrored_src.exists()
        mirrored_entity = mirror / "Wiki_LM" / "wiki" / "entités" / "e-vannevar-bush.md"
        assert mirrored_entity.exists()

    def test_no_mirror_push_without_vault_line(
        self, ingestor, wiki_dir, raw_dir, monkeypatch, tmp_path
    ):
        mirror = tmp_path / "mirror-vault"
        monkeypatch.setenv("WIKI_VAULT_MIRRORS", f"Arbath={mirror}")
        (raw_dir / "note.md").write_text("Note sans coffre.", encoding="utf-8")

        ingestor.ingest_raw_dir()

        assert not mirror.exists()

    def test_ingestion_marked_even_if_mirror_push_fails(
        self, ingestor, wiki_dir, raw_dir, monkeypatch, tmp_path
    ):
        # mirror_page() ne doit jamais lever, mais même si elle le faisait,
        # l'ingestion (déjà réussie et payée en LLM) doit rester marquée —
        # sinon elle est silencieusement retraitée à chaque /ingest suivant.
        import ingest as ingest_module
        mirror = tmp_path / "mirror-vault"
        monkeypatch.setenv("WIKI_VAULT_MIRRORS", f"Arbath={mirror}")
        monkeypatch.setattr(
            ingest_module, "mirror_page",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("miroir cassé")),
        )
        (raw_dir / "note.md").write_text(
            "---\nvault: Arbath\n---\n\nNote sur Vannevar Bush.", encoding="utf-8"
        )

        ingestor.ingest_raw_dir()  # le mirror push échoue, mais ne remonte pas

        manifest = ingestor._load_manifest()
        assert "note.md" in manifest
        assert manifest["note.md"]["slug"].startswith("src-")


def _write_source_page(wiki_dir: Path, slug: str, body: str, *, status: str = "") -> Path:
    path = wiki_dir / "sources" / f"{slug}.md"
    status_line = f"status: {status}\n" if status else ""
    path.write_text(
        f"---\ntitle: Jade\ncategory: source\n{status_line}---\n\n{body}\n",
        encoding="utf-8",
    )
    return path


class TestReingestSource:
    """Réingestion non-destructive (cas src-jade-divers-of-big-sur-county-
    highway-dispatch, 30/09/2026) : n'ajoute que les concepts/entités
    manquants, ne touche jamais au contenu déjà présent."""

    def test_rejects_non_source_slug(self, ingestor):
        result = ingestor.reingest_source("c-jade")
        assert "error" in result

    def test_rejects_missing_page(self, ingestor):
        result = ingestor.reingest_source("src-introuvable")
        assert "error" in result

    def test_dry_run_previews_without_writing(self, ingestor, mock_llm, wiki_dir):
        path = _write_source_page(
            wiki_dir, "src-jade",
            "## Résumé\n\nLe jade à Big Sur.\n\n## Concepts et entités mentionnés\n\n",
        )
        original = path.read_text(encoding="utf-8")
        mock_llm.reextract_response = "- concept: jade\n- entité: Don Wobber\n"

        result = ingestor.reingest_source("src-jade", dry_run=True)

        assert path.read_text(encoding="utf-8") == original
        assert result["status"] == "preview"
        assert result["concepts_to_add"] == ["jade"]
        assert result["entities_to_add"] == ["Don Wobber"]

    def test_apply_adds_missing_links_without_touching_existing_body(
        self, ingestor, mock_llm, wiki_dir
    ):
        path = _write_source_page(
            wiki_dir, "src-jade",
            "## Résumé\n\nLe jade à Big Sur.\n\n## Concepts et entités mentionnés\n\n"
            "## Liens internes suggérés\n\n- c-big-sur\n",
        )
        mock_llm.reextract_response = "- concept: jade\n- entité: Don Wobber\n"

        result = ingestor.reingest_source("src-jade", dry_run=False)

        content = path.read_text(encoding="utf-8")
        assert "Le jade à Big Sur." in content  # corps existant intact
        assert "- c-big-sur" in content  # section non touchée, même non résolue
        assert "[[c-jade]]" in content
        assert "[[e-don-wobber]]" in content
        assert result["status"] == "applied"
        assert (wiki_dir / "concepts" / "c-jade.md").exists()
        assert (wiki_dir / "entités" / "e-don-wobber.md").exists()

    def test_apply_skips_items_already_linked(self, ingestor, mock_llm, wiki_dir):
        path = _write_source_page(
            wiki_dir, "src-jade",
            "## Concepts et entités mentionnés\n\n- concept: [[c-jade]]\n",
        )
        mock_llm.reextract_response = "- concept: jade\n"

        result = ingestor.reingest_source("src-jade", dry_run=False)

        assert result["status"] == "nothing_to_add"
        assert path.read_text(encoding="utf-8").count("[[c-jade]]") == 1

    def test_immuable_page_never_overwritten(self, ingestor, mock_llm, wiki_dir):
        path = _write_source_page(
            wiki_dir, "src-jade",
            "## Concepts et entités mentionnés\n\n", status="immuable",
        )
        original = path.read_text(encoding="utf-8")
        mock_llm.reextract_response = "- concept: jade\n"

        ingestor.reingest_source("src-jade", dry_run=False)

        assert path.read_text(encoding="utf-8") == original

    def test_nothing_to_add_when_extraction_is_empty(self, ingestor, mock_llm, wiki_dir):
        _write_source_page(wiki_dir, "src-jade", "## Concepts et entités mentionnés\n\n")
        mock_llm.reextract_response = ""

        result = ingestor.reingest_source("src-jade", dry_run=True)

        assert result == {"status": "nothing_to_add", "slug": "src-jade"}


def test_ingestor_kb_dir_suit_wiki_path(wiki_root: Path, raw_dir: Path, mock_llm) -> None:
    # Régression (2026-11-13) : _kb_dir pointait en dur vers
    # ~/Documents/Secretarius/Wiki_LM/knowledge_base, ignorant WIKI_PATH.
    ing = Ingestor(wiki_root, llm=mock_llm, raw_path=raw_dir)
    assert ing._kb_dir == wiki_root / "knowledge_base"


class TestRawCompanionNote:
    """Un document déposé par /c file: (ou capture.py --file) est accompagné
    d'un .md du même nom portant tags et note : l'ingestion les applique au
    document et n'ingère pas ce .md comme une page à part."""

    def _depot(self, raw_dir: Path, note: str = "") -> None:
        (raw_dir / "20261128-120000-doc.txt").write_text("Contenu du document.", encoding="utf-8")
        (raw_dir / "20261128-120000-doc.md").write_text(
            f"---\ntags: [context_engineering]\n---\n{note}\n", encoding="utf-8")

    def test_companion_not_ingested_separately(self, ingestor, raw_dir):
        self._depot(raw_dir)
        slugs = ingestor.ingest_raw_dir()
        assert len(slugs) == 1
        assert ingestor.ingest_raw_dir() == []

    def test_companion_tags_applied_to_document(self, ingestor, wiki_dir, raw_dir):
        self._depot(raw_dir)
        [slug] = ingestor.ingest_raw_dir()
        post = frontmatter.loads((wiki_dir / "sources" / f"{slug}.md").read_text())
        assert "context_engineering" in post["tags"]

    def test_companion_note_applied_to_document(self, ingestor, wiki_dir, raw_dir):
        self._depot(raw_dir, note="À lire en priorité.")
        [slug] = ingestor.ingest_raw_dir()
        assert "À lire en priorité." in (wiki_dir / "sources" / f"{slug}.md").read_text()

    def test_lone_md_still_ingested(self, ingestor, raw_dir):
        (raw_dir / "20261128-120000-note.md").write_text("Une note seule.", encoding="utf-8")
        assert len(ingestor.ingest_raw_dir()) == 1


class TestUrlRefuseeRepliSurNote:
    """Serveur qui refuse le contenu (HTTP 4xx/5xx ou page de blocage) : si la
    capture porte un texte (/c #tag texte url), la page est tirée du texte
    seul, l'URL gardée en lien_source (2026-12-14, cas Medium 403)."""

    URL = "https://auteur.medium.com/article-123"
    NOTE = "un article sur différents moyens de générer un revenu silencieux"

    def _capture(self, raw_dir, note=True):
        contenu = f"{self.URL}\ntags: revenu_silencieux\n"
        if note:
            contenu += f"note: {self.NOTE}\n"
        f = raw_dir / "20261214-184907-auteur-medium-com.url.md"
        f.write_text(contenu, encoding="utf-8")
        return f

    @staticmethod
    def _refus_403(monkeypatch):
        import urllib.error

        def refuse(url):
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
        monkeypatch.setattr("ingest._read_url", refuse)

    def test_403_avec_note_page_tiree_du_texte(self, ingestor, wiki_dir, raw_dir, monkeypatch):
        self._refus_403(monkeypatch)
        f = self._capture(raw_dir)
        [slug] = ingestor.ingest_raw_dir()
        page = (wiki_dir / "sources" / f"{slug}.md").read_text()
        assert self.NOTE in page
        assert f"lien_source: {self.URL}" in page
        assert "revenu_silencieux" in page
        assert "inaccessible" not in page
        assert f.name in ingestor._load_manifest()

    def test_page_de_blocage_avec_note_page_tiree_du_texte(self, ingestor, wiki_dir, raw_dir, monkeypatch):
        monkeypatch.setattr("ingest._read_url",
                            lambda url: "Sorry, you have been blocked. Cloudflare Ray ID: 42")
        self._capture(raw_dir)
        [slug] = ingestor.ingest_raw_dir()
        page = (wiki_dir / "sources" / f"{slug}.md").read_text()
        assert self.NOTE in page
        assert "Cloudflare" not in page
        assert f"lien_source: {self.URL}" in page

    def test_403_sans_note_reste_en_attente(self, ingestor, raw_dir, monkeypatch):
        self._refus_403(monkeypatch)
        f = self._capture(raw_dir, note=False)
        assert ingestor.ingest_raw_dir() == []
        assert f.name not in ingestor._load_manifest()

    def test_contenu_fourni_article_ingere_avec_note_un_seul_telechargement(
            self, ingestor, wiki_dir, raw_dir, monkeypatch):
        appels = []

        def lit(url):
            appels.append(url)
            return "Texte complet de l'article sur le revenu passif. " * 20
        monkeypatch.setattr("ingest._read_url", lit)
        self._capture(raw_dir)
        [slug] = ingestor.ingest_raw_dir()
        page = (wiki_dir / "sources" / f"{slug}.md").read_text()
        assert "## Note" in page and self.NOTE in page
        assert appels == [self.URL]

    def test_repli_sur_note_n_utilise_pas_web_llm(self, ingestor, raw_dir, monkeypatch):
        # Le texte vient de l'utilisateur, pas du web : modèle par défaut.
        self._refus_403(monkeypatch)
        default_llm = ingestor.llm
        ingestor.web_llm = object()
        self._capture(raw_dir)
        seen = {}

        def fake_ingest(source, **kwargs):
            seen["llm"] = ingestor.llm
            seen["content"] = kwargs.get("content")
            seen["local_note"] = kwargs.get("local_note")
            return "src-test"
        ingestor.ingest = fake_ingest
        ingestor.ingest_raw_dir()
        assert seen == {"llm": default_llm, "content": self.NOTE, "local_note": True}
