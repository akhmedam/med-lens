"""Editorial metadata comes from structured PubMed records, never titles or citations."""

from dataclasses import asdict
import unittest

from medlens.parsing.pubmed import parse_pubmed_xml
from medlens.source_integrity import editorial_policy, source_records


def record(pmid, *, title="Example", abstract="A fictional finding.", types=(), links=(), version="1"):
    body = "" if abstract is None else f"<Abstract><AbstractText>{abstract}</AbstractText></Abstract>"
    tags = "".join(f"<PublicationType>{name}</PublicationType>" for name in types)
    relations = "".join(f'<CommentsCorrections RefType="{kind}"><RefSource>Journal</RefSource>'
                        + (f"<PMID>{target}</PMID>" if target else "") + "</CommentsCorrections>"
                        for kind, target in links)
    return (f'<PubmedArticle><MedlineCitation><PMID Version="{version}">{pmid}</PMID>'
            f'<Article><ArticleTitle>{title}</ArticleTitle>{body}<PublicationTypeList>{tags}'
            f'</PublicationTypeList></Article><CommentsCorrectionsList>{relations}</CommentsCorrectionsList>'
            '</MedlineCitation></PubmedArticle>')


def xml(*records):
    return ("<PubmedArticleSet>" + "".join(records) + "</PubmedArticleSet>").encode()


def inspect(*records, searches=None):
    rows = [asdict(article) for article in parse_pubmed_xml(xml(*records))]
    return source_records(rows, searches or [{"pmids": [r["pmid"] for r in rows]}])


class SourceIntegrityTests(unittest.TestCase):
    def test_keywords_keep_record_and_position_without_changing_text_identity(self):
        body = record("11")
        updated = body.replace("</MedlineCitation>", '<KeywordList><Keyword>Sleep</Keyword></KeywordList>'
            '<KeywordList><Keyword MajorTopicYN="Y">Diet</Keyword></KeywordList></MedlineCitation>')
        a, b = parse_pubmed_xml(xml(body))[0], parse_pubmed_xml(xml(updated))[0]
        self.assertEqual(a.text_version, b.text_version)
        self.assertEqual([k.label for k in b.keywords], ["Sleep", "Diet"])
        self.assertTrue(b.keywords[1].source_path.endswith("/KeywordList[2]/Keyword[1]"))
        self.assertEqual(b.keywords[1].attributes["MajorTopicYN"], "Y")

    def test_publication_metadata_preserves_supplied_designs_dates_and_status(self):
        body = record("11", types=["Journal Article", "Meta-Analysis", "Systematic Review", "Meta-Analysis"])
        body = body.replace("<Article>", "<DateRevised><Year>2026</Year></DateRevised><Article>"
            "<Journal><JournalIssue><PubDate><Year>2021</Year><Month>Jun</Month></PubDate></JournalIssue></Journal>"
            "<ArticleDate><Year>2020</Year></ArticleDate>")
        body = body.replace("</PubmedArticle>", "<PubmedData><PublicationStatus>ppublish</PublicationStatus>"
                            "</PubmedData></PubmedArticle>")
        row, = inspect(body)
        self.assertEqual(row["publication_date"], "2021-06")
        self.assertEqual(row["publication_date_source"], "journal_issue")
        self.assertEqual(row["study_designs"], ["Meta-Analysis", "Systematic Review"])
        self.assertEqual(row["publication_status"], "ppublish")

    def test_missing_metadata_is_unknown_even_if_title_names_a_trial(self):
        body = record("12", title="A randomized controlled trial", types=["Journal Article"])
        body = body.replace("<Article>", "<DateCompleted><Year>2024</Year></DateCompleted><Article>")
        row, = inspect(body)
        self.assertEqual(row["study_designs"], [])
        self.assertIsNone(row["publication_status"])
        self.assertIsNone(row["publication_date"])
        row, = inspect(body.replace("<Article>", "<Article><ArticleDate><Year>2019</Year></ArticleDate>"))
        self.assertEqual((row["publication_date"], row["publication_date_source"]), ("2019", "article_electronic"))

    def test_notice_only_link_flags_original_in_another_batch(self):
        for kind, notice, original in (
                ("RetractionOf", "retraction_notice", "retracted"),
                ("ErratumFor", "correction_notice", "correction_linked"),
                ("ExpressionOfConcernFor", "concern_notice", "concern_linked")):
            with self.subTest(kind=kind):
                rows = [asdict(parse_pubmed_xml(xml(item))[0]) for item in
                        (record("1"), record("2", links=[(kind, "1")]))]
                a, b = source_records(rows, [{"pmids": ["1", "2"]}])
                self.assertEqual(a["flags"], [original])
                self.assertEqual(b["flags"], [notice])
                self.assertEqual(a["related"], [{"pmid": "2", "status": notice}])
                self.assertFalse(b["eligible_for_answer"])
                self.assertEqual(a["eligible_for_answer"], kind == "ErratumFor")
                self.assertEqual(editorial_policy(rows), ({"2"}, {"1"}) if kind == "ErratumFor"
                                 else ({"1", "2"}, set()))

    def test_original_and_linked_notices_have_distinct_roles(self):
        for kind, status, notice in (("RetractionIn", "retracted", "retraction_notice"),
                                     ("ExpressionOfConcernIn", "concern_linked", "concern_notice"),
                                     ("ErratumIn", "correction_linked", "correction_notice")):
            a, b = inspect(record("1", links=[(kind, "2")]), record("2"))
            self.assertEqual(a["flags"], [status])
            self.assertEqual(b["flags"], [notice])
            self.assertFalse(b["eligible_for_answer"])

    def test_publication_type_alone_can_disqualify_a_record(self):
        for name, flag in (("Retracted Publication", "retracted"),
                           ("Retraction of Publication", "retraction_notice"),
                           ("Retraction Notice", "retraction_notice"),
                           ("Published Erratum", "correction_notice"),
                           ("Expression of Concern", "concern_notice")):
            row, = inspect(record("17", types=["Journal Article", name]))
            self.assertFalse(row["eligible_for_answer"])
            self.assertEqual(row["exclusion_reasons"], [flag])

    def test_status_changes_without_text_do_not_reuse_record_identity(self):
        clean, = inspect(record("1"))
        updated, = inspect(record("1", links=[("RetractionIn", None)]))
        revised, = inspect(record("1", version="2"))
        self.assertEqual(updated["flags"], ["retracted"])
        self.assertFalse(updated["eligible_for_answer"])
        self.assertEqual(updated["related"], [])
        self.assertEqual(clean["text_version_id"], updated["text_version_id"])
        self.assertEqual(len({r["source_version_id"] for r in (clean, revised, updated)}), 3)
        self.assertEqual(clean["source_version_id"], inspect(record("1"), record("2"))[0]["source_version_id"])

    def test_multiple_signals_do_not_cancel_a_retraction(self):
        row, = inspect(record("9", types=["Retracted Publication"], links=[
            ("ErratumIn", "40"), ("ExpressionOfConcernIn", "50"), ("RetractionIn", "60")]))
        self.assertEqual(row["flags"], ["retracted", "concern_linked", "correction_linked"])
        self.assertFalse(row["eligible_for_answer"])
        self.assertEqual(len(row["related"]), 3)

    def test_republication_is_distinct_from_retracted_original(self):
        old, replacement = inspect(record("7"), record("8", links=[("RetractedandRepublishedFrom", "7")]))
        self.assertFalse(old["eligible_for_answer"])
        self.assertEqual(old["flags"], ["retracted"])
        self.assertEqual(replacement["flags"], ["republication"])
        self.assertTrue(replacement["eligible_for_answer"])

    def test_title_and_unrelated_comment_do_not_flag_a_paper(self):
        a, b = inspect(record("1", title="Retraction notices and expressions of concern",
                              links=[("CommentOn", "2")]), record("2"))
        self.assertTrue(a["eligible_for_answer"] and b["eligible_for_answer"])
        self.assertEqual(a["flags"], [])
        self.assertEqual(b["flags"], [])

    def test_missing_and_empty_primary_abstract_keep_their_own_links(self):
        for abstract, status in ((None, "missing"), ("", "empty")):
            row, = inspect(record("19", abstract=abstract))
            self.assertFalse(row["eligible_for_answer"])
            self.assertEqual(row["abstract_status"], status)
            self.assertEqual(row["exclusion_reasons"], [status + "_abstract"])
            self.assertEqual(row["url"], "https://pubmed.ncbi.nlm.nih.gov/19/")

    def test_membership_keeps_every_query_and_original_rank(self):
        searches = [{"pmids": ["12", "9"]}, {"pmids": ["9"]}]
        records = inspect(record("12"), record("9"), searches=searches)
        self.assertEqual(len(records), 2)
        row = records[1]
        self.assertEqual(row["occurrences"], [
            {"query_index": 1, "rank": 2, "source_version_id": row["source_version_id"]},
            {"query_index": 2, "rank": 1, "source_version_id": row["source_version_id"]}])
