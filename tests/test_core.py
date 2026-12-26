import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "script"))
import coach
import difficulty
import recommender


class RankingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = difficulty.load()
        cls.features = cls.data.tags.str.join(";").str.get_dummies(";")
        cls.empty = coach.proficiency(coach.history([]), cls.data, 1200)

    def test_identity(self):
        self.assertTrue(self.data.problemId.is_unique)
        self.assertTrue(self.data.rating.notna().all())
        event = coach.history([dict(problem=dict(contestId=2247,index="d1"),
                                    verdict="OK",creationTimeSeconds=1)])
        self.assertEqual(event.problemId.tolist(), ["2247D1"])
        rows = self.data[self.data.problemId.isin(["2247D1","2247D2"])]
        result = recommender.recommend(event.problemId,1500,rows,
                    self.features.loc[rows.index],self.empty,window=5000)
        self.assertEqual(result.problemId.tolist(), ["2247D2"])
        self.assertTrue(result.url.iloc[0].endswith("/2247/D2"))

    def test_full_pool_and_cold_start(self):
        for rating in (800,1400,1800,2200):
            for solved in ([], self.data.problemId.head(500)):
                result = recommender.recommend(solved,rating,self.data,self.features,self.empty)
                self.assertEqual(result.problemId.nunique(),5)
                self.assertFalse(result.problemId.isin(solved).any())
                self.assertTrue(result.rating.between(rating-200,rating+200).all())

    def test_modes(self):
        push = recommender.recommend([],1400,self.data,self.features,self.empty,mode="Rating push")
        self.assertTrue(push.rating.gt(1400).all())
        only = push.problemId.head(1)
        revision = recommender.recommend([],1400,self.data,self.features,self.empty,
                                         mode="Revision",attempted=only)
        self.assertEqual(revision.problemId.tolist(),only.tolist())

    def test_stop_counting_after_acceptance(self):
        p = self.data[self.data.rating.eq(1400)].iloc[0]
        events = coach.history([dict(problem=dict(contestId=p.contestId,index=p.problemIndex),
                                     verdict=v,creationTimeSeconds=i)
                                for i,v in enumerate(["WRONG_ANSWER","OK","OK"])])
        stats = coach.proficiency(events,self.data,1400)
        self.assertFalse(stats.empty)
        self.assertTrue(stats.submissions.eq(2).all())
        self.assertTrue(stats.solved.eq(1).all())
        self.assertTrue(stats.weakness.between(0,1).all())

