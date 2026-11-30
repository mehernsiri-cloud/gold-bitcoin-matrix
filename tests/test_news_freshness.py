import unittest
import pandas as pd

from financial_intelligence_agent import COLUMNS, _decision_view, classify


class NewsFreshnessTests(unittest.TestCase):
    def test_sap_source_code_incident_is_cybersecurity_and_high_impact(self):
        result = classify(
            "SAP investigates suspected attack impacting source code",
            "SAP identified suspicious activity in its GitHub environment; employee tokens may have been compromised.",
            "Google News · SAP Cybersecurity · The Record",
            "therecord.media",
        )
        self.assertEqual(result["topic"], "Cybersecurity")
        self.assertGreaterEqual(result["impact_score"], 75)

    def test_front_page_keeps_multiple_recent_events_in_same_topic(self):
        now = pd.Timestamp.now(tz="UTC")
        rows = []
        for event_id, title, age_days in [
            ("cyber-1", "SAP security incident in GitHub", 3),
            ("cyber-2", "Critical infrastructure ransomware incident", 1),
            ("cyber-old", "Old cyber incident", 8),
        ]:
            row = {column: "" for column in COLUMNS}
            row.update({
                "event_id": event_id,
                "published_at": (now - pd.Timedelta(days=age_days)).isoformat(),
                "title": title,
                "summary": "Cybersecurity incident affecting software and systems.",
                "url": "https://example.com/" + event_id,
                "topic": "Cybersecurity",
                "impact_score": 80,
                "priority": "P1",
                "sentiment": "Negative",
                "confidence": 75,
                "corroboration_count": 1,
            })
            rows.append(row)

        result = _decision_view(pd.DataFrame(rows))
        self.assertEqual(set(result["event_id"]), {"cyber-1", "cyber-2"})
        self.assertEqual(len(result), 2)

    def test_recency_score_prefers_newer_event(self):
        now = pd.Timestamp.now(tz="UTC")
        rows = []
        for event_id, title, age_hours in [
            ("new", "New cybersecurity incident", 1),
            ("old", "Older cybersecurity incident", 48),
        ]:
            row = {column: "" for column in COLUMNS}
            row.update({
                "event_id": event_id,
                "published_at": (now - pd.Timedelta(hours=age_hours)).isoformat(),
                "title": title,
                "summary": "Cybersecurity incident.",
                "url": "https://example.com/" + event_id,
                "topic": "Cybersecurity",
                "impact_score": 80,
                "priority": "P1",
                "sentiment": "Negative",
                "confidence": 75,
                "corroboration_count": 1,
            })
            rows.append(row)

        result = _decision_view(pd.DataFrame(rows)).set_index("event_id")
        self.assertGreater(result.loc["new", "decision_score"], result.loc["old", "decision_score"])


if __name__ == "__main__":
    unittest.main()
