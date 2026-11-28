"""
Practice: DeepEval LLMTestCase basics.

An LLMTestCase holds ONE interaction with your LLM app:
  - input            -> what the user asked
  - actual_output    -> what your LLM app answered
  - expected_output  -> the ideal answer (optional, some metrics use it)
  - retrieval_context-> documents your RAG app retrieved (optional)

A metric scores a test case from 0 to 1. The test passes if score >= threshold.

Run with either:
    deepeval test run test_llm_test_case.py
    pytest test_llm_test_case.py -v
"""

import os

import pytest
from deepeval import assert_test
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


# --------------------------------------------------------------------------
# 1. The "LLM app" under test.
#    In a real project this would call your chatbot / RAG pipeline.
#    Here it returns canned answers so the example runs offline.
# --------------------------------------------------------------------------
def my_llm_app(question: str) -> str:
    canned_answers = {
        "What is the capital of France?": "The capital of France is Paris.",
        "How many days are in a leap year?": "A leap year has 366 days.",
        "Who wrote Romeo and Juliet?": "Romeo and Juliet was written by William Shakespeare.",
    }
    return canned_answers.get(question, "Sorry, I don't know.")


# --------------------------------------------------------------------------
# 2. A custom metric that needs NO API key.
#    Score = fraction of required keywords found in the answer.
# --------------------------------------------------------------------------
class KeywordMatchMetric(BaseMetric):
    def __init__(self, keywords: list[str], threshold: float = 0.5):
        self.keywords = keywords
        self.threshold = threshold

    def measure(self, test_case: LLMTestCase) -> float:
        answer = test_case.actual_output.lower()
        found = [k for k in self.keywords if k.lower() in answer]
        missing = [k for k in self.keywords if k.lower() not in answer]
        self.score = len(found) / len(self.keywords)
        self.reason = f"Found {found}, missing {missing}"
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case: LLMTestCase) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return self.success

    @property
    def __name__(self):
        return "Keyword Match"


# --------------------------------------------------------------------------
# 3. Test cases: (question, ideal answer, keywords the answer must contain)
# --------------------------------------------------------------------------
CASES = [
    ("What is the capital of France?", "Paris is the capital of France.", ["Paris", "France"]),
    ("How many days are in a leap year?", "366 days.", ["366"]),
    ("Who wrote Romeo and Juliet?", "William Shakespeare.", ["Shakespeare"]),
]


@pytest.mark.parametrize("question, expected, keywords", CASES)
def test_answer_contains_keywords(question, expected, keywords):
    test_case = LLMTestCase(
        input=question,
        actual_output=my_llm_app(question),
        expected_output=expected,
    )
    assert_test(test_case, [KeywordMatchMetric(keywords=keywords, threshold=0.5)])


# --------------------------------------------------------------------------
# 4. OPTIONAL: an LLM-judged metric, using Claude as the judge.
#    Skipped automatically unless ANTHROPIC_API_KEY is set.
#    Note: a claude.ai subscription does NOT include an API key; get one at
#    https://platform.claude.com (billed separately, pay-as-you-go).
# --------------------------------------------------------------------------
@pytest.mark.skipif(
    not os.getenv("ANTHROPIC_API_KEY"),
    reason="Set ANTHROPIC_API_KEY to run the Claude-judged test",
)
def test_answer_relevancy_with_claude_judge():
    from deepeval.metrics import AnswerRelevancyMetric
    from deepeval.models import AnthropicModel

    judge = AnthropicModel(model="claude-opus-5-5")
    question = "What is the capital of France?"
    test_case = LLMTestCase(input=question, actual_output=my_llm_app(question))
    assert_test(test_case, [AnswerRelevancyMetric(threshold=0.7, model=judge)])
