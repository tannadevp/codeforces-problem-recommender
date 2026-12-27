import unittest
from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

from src import difficulty

SOURCE = Path(__file__).resolve().parents[1]


class AppTests(unittest.TestCase):
    @patch("src.api.user_data")
    def test_all_goals(self, get_user):
        data = difficulty.catalog()
        cases = data[data.rating.eq(1000)].head(12)
        get_user.return_value = (1000, [
            dict(problem=dict(contestId=p.contestId,index=p.problemIndex),
                 verdict="OK" if i<8 else "WRONG_ANSWER", creationTimeSeconds=i+1)
            for i,p in enumerate(cases.itertuples())])
        app = AppTest.from_file(str(SOURCE/"app.py"), default_timeout=30).run()
        self.assertEqual(app.title[0].value, "CodeClimb")
        app.text_input[0].input("offline-example")
        for goal in app.selectbox[0].options:
            app.selectbox[0].select(goal)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.get("link_button"))
