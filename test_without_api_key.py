"""
Practice: run deepeval WITHOUT any API key.

Two ways to do it:

  A) Built-in metrics that never call an LLM:
       - ExactMatchMetric   -> actual_output must equal expected_output
       - PatternMatchMetric -> actual_output must fully match a regex

  B) LLM-judged metrics (like AnswerRelevancyMetric) with a FAKE judge.
     Normally deepeval asks a real LLM (GPT / Claude) to grade the answer.
     Here FakeJudge returns canned "dummy" answers instead, so you can see
     how the metric works step by step. The scores are made up!

Run with:
    deepeval test run test_without_api_key.py
"""

from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, ExactMatchMetric, PatternMatchMetric
from deepeval.metrics.answer_relevancy.schema import (
    AnswerRelevancyScoreReason,
    AnswerRelevancyVerdict,
    Statements,
    Verdicts,
)
from deepeval.metrics.base_metric import Verdict
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase


# ==========================================================================
# A) Metrics that need no LLM at all
# ==========================================================================
def test_exact_match():
    test_case = LLMTestCase(
        input="What is 2 + 2?",
        actual_output="4",
        expected_output="4",
    )
    assert_test(test_case, [ExactMatchMetric()])


def test_pattern_match():
    # The whole answer must look like an email address.
    test_case = LLMTestCase(
        input="What is the support email?",
        actual_output="support@example.com",
    )
    assert_test(test_case, [PatternMatchMetric(pattern=r"[\w.+-]+@[\w-]+\.[\w.]+")])


# ==========================================================================
# B) A fake judge model, so LLM-judged metrics run offline
# ==========================================================================
class FakeJudge(DeepEvalBaseLLM):
    """Pretends to be an LLM judge. Never calls an API.

    AnswerRelevancyMetric asks its judge 3 questions, in this order:
      1. Statements                 -> "split the answer into statements"
      2. Verdicts                   -> "is each statement relevant? yes/no/borderline"
      3. AnswerRelevancyScoreReason -> "explain the score"

    Score = (number of "yes" + "borderline") / (number of statements)
    Change `verdicts` to control the dummy score.
    """

    def __init__(self, verdicts=("yes", "yes", "no")):
        self.verdicts = list(verdicts)
        super().__init__(model="fake-judge")

    def load_model(self):
        return self

    def generate(self, prompt: str, schema=None):
        if schema is Statements:
            return Statements(
                statements=[f"dummy statement {i + 1}" for i in range(len(self.verdicts))]
            )
        if schema is Verdicts:
            return Verdicts(
                verdicts=[
                    AnswerRelevancyVerdict(verdict=Verdict(v), reason=f"dummy verdict: {v}")
                    for v in self.verdicts
                ]
            )
        if schema is AnswerRelevancyScoreReason:
            relevant = sum(v != "no" for v in self.verdicts)
            return AnswerRelevancyScoreReason(
                reason=f"DUMMY: {relevant} of {len(self.verdicts)} statements were relevant."
            )
        raise ValueError(f"FakeJudge has no canned answer for {schema}")

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self):
        return "Fake Judge (no API)"


def test_answer_relevancy_with_fake_judge():
    test_case = LLMTestCase(
        input="What is the capital of France?",
        actual_output="The capital of France is Paris.",
    )
    # verdicts yes, yes, no -> score 2/3 = 0.67, threshold 0.5 -> PASS
    metric = AnswerRelevancyMetric(threshold=0.5, model=FakeJudge(verdicts=["yes", "yes", "no"]))
    assert_test(test_case, [metric])
