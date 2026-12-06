import unittest
from scripts.persistbench_rank_gate import permanence_rank_gate


def board():
    return {"metrics":["Permanence"],"score_unit":"percent","models":[
        {"entry_id":str(i),"all":[{"invisible":i,"valid_cases":{"invisible":2000}}]}
        for i in range(12)]}


class RankGateTest(unittest.TestCase):
    def test_strict_ties_do_not_count_as_beating(self):
        self.assertEqual(permanence_rank_gate(board())["score_to_exceed"],10)
        self.assertFalse(permanence_rank_gate(board(),10)["passes"])
        self.assertTrue(permanence_rank_gate(board(),10.01)["passes"])

    def test_missing_result_is_not_used_as_a_baseline(self):
        b=board()
        b["models"][0]["all"][0]["valid_cases"]["invisible"]=1999
        with self.assertRaises(ValueError):
            permanence_rank_gate(b)


if __name__ == "__main__":
    unittest.main()
